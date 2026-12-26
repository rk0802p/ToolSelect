"""Reproducible Phase 10 semantic tool retrieval, learned ranking & dynamic catalog runner.

Safety & anti-leakage protocol:
- Uses ``train`` and ``dev`` splits ONLY.
- ``test``, ``pilot_test``, and the AI-authored challenge set are strictly sealed
  and never loaded.
- Frozen Phase 9 policy artifacts are loaded read-only for integration diagnostics
  on ``dev`` without retuning thresholds or refitting calibrators.
- Unseen-tool evaluation excludes held-out tool IDs from ALL ranker training pairs,
  scalers, and classifier features; only catalog descriptions enter the retrieval
  index at evaluation time.
- Retrieval similarities and ranking scores are explicitly marked as
  non-probabilities (``is_probability=False``), and no execution is authorized
  (``execution_authorized=False``).
"""

from __future__ import annotations

import json
import platform
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from toolselect.baselines import prepare_text_input
from toolselect.calibration import load_calibrator_artifact, transform_scores
from toolselect.catalog import ToolCatalog, load_catalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash, load_and_validate_dataset
from toolselect.embeddings import FrozenMiniLMEncoder, load_embedding_config
from toolselect.evaluation import ScoreKind
from toolselect.experiments import (
    _measure_process_rss_mib,
    load_model_artifact,
)
from toolselect.feature_cache import load_cached_embeddings
from toolselect.ood import SUPPORTED_LABEL_TYPES, compute_classifier_uncertainty_signals
from toolselect.policy import decide_single, load_policy_artifact
from toolselect.ranker import (
    DESC_ONLY_FEATURE_NAMES,
    FULL_FEATURE_NAMES,
    build_ranker_estimator,
    build_training_pairs,
    build_unseen_tool_folds,
    load_ranker_artifact,
    precompute_tool_metadata,
    save_ranker_artifact,
    score_queries_with_ranker,
)
from toolselect.retrieval import (
    DynamicCatalogRegistry,
    RetrievalError,
    RetrievalIndex,
    _rank_scores,
    build_retrieval_index,
    build_tool_documents,
    compute_retrieval_metrics,
    load_retrieval_index,
    save_retrieval_index,
)
from toolselect.splits import assign_group_kfold, load_split_manifest

PHASE10_COMPARISON_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_PHASE10_CONFIG_PATH: Final[Path] = Path("configs/retrieval_v1_3.yaml")
FORBIDDEN_PHASE10_SPLITS: Final[frozenset[str]] = frozenset({"test", "pilot_test"})


class Phase10RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    default_strategy: str = "full_catalog"
    ablation_strategies: tuple[str, ...] = (
        "id_name_desc",
        "structured_core",
        "full_catalog",
        "full_with_examples",
    )
    methods: tuple[str, ...] = (
        "keyword",
        "tfidf_word",
        "tfidf_char",
        "tfidf_wordchar",
        "bm25",
        "minilm_dense",
        "hybrid_linear",
        "rrf_lexical_semantic",
    )
    rrf_k: int = Field(default=60, ge=1, le=1000)
    hybrid_alpha_dense: float = Field(default=0.65, ge=0.0, le=1.0)
    candidate_k: int = Field(default=10, ge=1, le=30)
    top_ks: tuple[int, ...] = (1, 3, 5, 10)


class Phase10RankerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int = Field(default=42, ge=0)
    n_cv_folds: int = Field(default=5, ge=2, le=10)
    n_unseen_tool_folds: int = Field(default=5, ge=2, le=10)
    max_hard_negatives: int = Field(default=6, ge=1, le=20)
    families: tuple[str, ...] = ("rank_lr", "rank_ridge", "rank_hgb")
    include_template_families: bool = True


class Phase10SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    suite_name: str = Field(min_length=1)
    train_split: str = "train"
    dev_split: str = "dev"
    sealed_splits: tuple[str, ...] = ("test", "pilot_test")
    dataset_file: str = Field(min_length=1)
    catalog_file: str = Field(min_length=1)
    split_manifest_file: str = Field(min_length=1)
    embeddings_config_file: str = Field(min_length=1)
    train_cache_dir: str = Field(min_length=1)
    dev_cache_dir: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    phase9_policy_dir: str = Field(min_length=1)
    phase9_base_model_dir: str = Field(min_length=1)
    phase9_calibrator_artifact: str = Field(min_length=1)
    phase9_baseline_config_name: str = Field(min_length=1)
    retrieval: Phase10RetrievalConfig = Field(default_factory=Phase10RetrievalConfig)
    ranker: Phase10RankerConfig = Field(default_factory=Phase10RankerConfig)


def load_phase10_config(path: str | Path = DEFAULT_PHASE10_CONFIG_PATH) -> Phase10SuiteConfig:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise RetrievalError(f"Phase 10 config not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return Phase10SuiteConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise RetrievalError(f"Invalid Phase 10 config {cfg_path}: {exc}") from exc


def _rss_mib_value() -> float:
    raw = _measure_process_rss_mib()
    return float(raw[0]) if isinstance(raw, tuple) else float(raw)


def _select_split_records(
    records: Sequence[DatasetRecord],
    split_ids: Sequence[str],
) -> list[DatasetRecord]:
    by_id = {r.example_id: r for r in records}
    return [by_id[eid] for eid in sorted(split_ids) if eid in by_id]


def _encode_tool_documents(
    encoder: FrozenMiniLMEncoder,
    docs: Sequence[str],
) -> np.ndarray:
    res = encoder.encode_texts(list(docs))
    return np.asarray(res, dtype=np.float32)


def _compute_all_score_mats(
    index: RetrievalIndex,
    queries: Sequence[str],
    query_embeddings: np.ndarray | None,
    catalog: ToolCatalog,
    *,
    rrf_k: int,
    hybrid_alpha_dense: float,
) -> dict[str, np.ndarray]:
    return {
        "keyword": index.score_batch("keyword", queries=queries, catalog=catalog),
        "tfidf_word": index.score_batch("tfidf_word", queries=queries),
        "tfidf_char": index.score_batch("tfidf_char", queries=queries),
        "tfidf_wordchar": index.score_batch("tfidf_wordchar", queries=queries),
        "bm25": index.score_batch("bm25", queries=queries),
        "minilm_dense": index.score_batch(
            "minilm_dense", queries=queries, query_embeddings=query_embeddings
        ),
        "hybrid_linear": index.score_batch(
            "hybrid_linear",
            queries=queries,
            query_embeddings=query_embeddings,
            hybrid_alpha_dense=hybrid_alpha_dense,
        ),
        "rrf_lexical_semantic": index.score_batch(
            "rrf_lexical_semantic",
            queries=queries,
            query_embeddings=query_embeddings,
            rrf_k=rrf_k,
        ),
    }


def _build_synthetic_dynamic_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 3 synthetic new tools + test queries for isolated dynamic catalog evaluation."""
    new_tools = [
        {
            "tool_id": "finance.export_ledger_csv",
            "name": "Export Ledger CSV",
            "domain": "finance",
            "version": "1.0.0",
            "description": (
                "Export general ledger accounting entries for a date range into a downloadable "
                "CSV spreadsheet file for bookkeeping reconciliation and audit review."
            ),
            "operation": "read",
            "capabilities": [
                "Export ledger entries as a CSV file",
                "Filter accounting export by start date and end date",
                "Include account codes and debit credit columns",
            ],
            "limitations": [
                "Read-only export; does not post journal entries",
                "Does not issue refunds or create customer invoices",
            ],
            "positive_examples": [
                "Export our Q3 general ledger entries as a CSV file.",
                "Download ledger accounting transactions from 2026-01-01 to 2026-03-31 in CSV.",
            ],
            "negative_examples": [
                {
                    "text": "Create a new invoice for Acme Corp for $500.",
                    "reason": "Creates an invoice rather than exporting ledger CSV.",
                    "better_tool_id": "finance.create_invoice",
                },
                {
                    "text": "Check whether payment PAY-900 cleared.",
                    "reason": "Checks single payment status rather than exporting ledger.",
                    "better_tool_id": "finance.get_payment_status",
                },
            ],
            "confused_with": ["finance.search_invoices"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Start date (YYYY-MM-DD).",
                        "format": "date",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date (YYYY-MM-DD).",
                        "format": "date",
                    },
                },
                "required": ["start_date", "end_date"],
                "additionalProperties": False,
            },
            "risk_level": "low",
            "required_permissions": ["finance:ledger:read"],
            "confirmation_policy": "none",
            "availability": "active",
        },
        {
            "tool_id": "support.reopen_ticket",
            "name": "Reopen Support Ticket",
            "domain": "support",
            "version": "1.0.0",
            "description": (
                "Reopen a previously closed or resolved customer support ticket when the customer "
                "reports the issue has returned or remains unresolved."
            ),
            "operation": "write",
            "capabilities": [
                "Reopen a closed or resolved support ticket",
                "Record a reopen reason note for support agents",
            ],
            "limitations": [
                "Cannot create brand new support tickets from scratch",
                "Does not escalate tickets to tier-3 engineering queues",
            ],
            "positive_examples": [
                "Reopen support ticket TKT-4412 because the login bug came back.",
                "The issue recurred, please reopen resolved ticket TKT-9012.",
            ],
            "negative_examples": [
                {
                    "text": "Escalate ticket TKT-4412 to security immediately.",
                    "reason": "Escalation rather than reopening.",
                    "better_tool_id": "support.escalate_ticket",
                },
                {
                    "text": "Add an internal agent note to ticket TKT-4412.",
                    "reason": "Adds note without reopening status.",
                    "better_tool_id": "support.add_internal_note",
                },
            ],
            "confused_with": ["support.update_ticket_status", "support.escalate_ticket"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "Ticket identifier to reopen (e.g. TKT-4412).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Reason why the ticket is being reopened.",
                    },
                },
                "required": ["ticket_id", "reason"],
                "additionalProperties": False,
            },
            "risk_level": "medium",
            "required_permissions": ["support:tickets:write"],
            "confirmation_policy": "optional",
            "availability": "active",
        },
        {
            "tool_id": "projects.archive_milestone",
            "name": "Archive Milestone",
            "domain": "projects",
            "version": "1.0.0",
            "description": (
                "Archive a completed project milestone so it is hidden from active sprint boards "
                "while preserving historical task records and completion dates."
            ),
            "operation": "write",
            "capabilities": [
                "Archive a completed project milestone",
                "Hide finished milestones from active planning views",
            ],
            "limitations": [
                "Does not permanently delete tasks or project history",
                "Cannot summarize current sprint velocity or active tasks",
            ],
            "positive_examples": [
                "Archive the completed Q2 Launch milestone on our project board.",
                "Hide finished milestone MS-204 from active sprint planning.",
            ],
            "negative_examples": [
                {
                    "text": "Summarize sprint progress for project Alpha.",
                    "reason": "Generates summary instead of archiving a milestone.",
                    "better_tool_id": "projects.summarize_sprint_progress",
                },
                {
                    "text": "Archive the onboarding wiki document.",
                    "reason": "Archives a knowledge document, not a project milestone.",
                    "better_tool_id": "documents.archive_document",
                },
            ],
            "confused_with": ["documents.archive_document", "projects.summarize_sprint_progress"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "milestone_id": {
                        "type": "string",
                        "description": "Milestone identifier (e.g. MS-204).",
                    }
                },
                "required": ["milestone_id"],
                "additionalProperties": False,
            },
            "risk_level": "medium",
            "required_permissions": ["projects:milestones:write"],
            "confirmation_policy": "optional",
            "availability": "active",
        },
    ]

    synthetic_queries = [
        {
            "query": "Can you download our general ledger transactions as a CSV for Q1?",
            "expected_tool": "finance.export_ledger_csv",
        },
        {
            "query": "Export bookkeeping ledger entries between 2026-04-01 and 2026-06-30 in CSV.",
            "expected_tool": "finance.export_ledger_csv",
        },
        {
            "query": "The customer says the crash returned, please reopen closed ticket TKT-5510.",
            "expected_tool": "support.reopen_ticket",
        },
        {
            "query": "Reopen resolved support ticket TKT-7781 because the fix did not hold.",
            "expected_tool": "support.reopen_ticket",
        },
        {
            "query": (
                "Please archive the finished Beta Release milestone so it leaves the active board."
            ),
            "expected_tool": "projects.archive_milestone",
        },
        {
            "query": "Archive completed project milestone MS-310 while keeping its history.",
            "expected_tool": "projects.archive_milestone",
        },
    ]
    return new_tools, synthetic_queries


def run_phase10_experiments(
    config: Phase10SuiteConfig,
    *,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 10 retrieval, ranking, unseen-tool & dynamic-catalog suite."""
    t_start = time.perf_counter()
    if (
        config.train_split in FORBIDDEN_PHASE10_SPLITS
        or config.dev_split in FORBIDDEN_PHASE10_SPLITS
    ):
        raise RetrievalError("Sealed splits (test/pilot_test) are forbidden in Phase 10.")

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(config.catalog_file)
    catalog_hash = catalog.content_hash()
    records = load_and_validate_dataset(config.dataset_file, catalog)
    dataset_hash = compute_dataset_hash(records)
    manifest = load_split_manifest(config.split_manifest_file)

    train_recs = _select_split_records(records, manifest.split_example_ids[config.train_split])
    dev_recs = _select_split_records(records, manifest.split_example_ids[config.dev_split])

    # Load verified frozen embedding caches (train/dev)
    emb_cfg = load_embedding_config(config.embeddings_config_file)
    emb_cfg = emb_cfg.model_copy(update={"local_files_only": local_files_only})
    spec_hash = emb_cfg.spec_hash()

    train_emb_ids, train_emb_all, _ = load_cached_embeddings(
        config.train_cache_dir,
        expected_dataset_hash=dataset_hash,
        expected_catalog_hash=catalog_hash,
        expected_spec_hash=spec_hash,
    )
    dev_emb_ids, dev_emb_all, _ = load_cached_embeddings(
        config.dev_cache_dir,
        expected_dataset_hash=dataset_hash,
        expected_catalog_hash=catalog_hash,
        expected_spec_hash=spec_hash,
    )
    train_emb_map = {eid: i for i, eid in enumerate(train_emb_ids)}
    dev_emb_map = {eid: i for i, eid in enumerate(dev_emb_ids)}

    # Partition supported vs non-supported
    train_sup = [r for r in train_recs if r.label_type.value in SUPPORTED_LABEL_TYPES]
    dev_sup = [r for r in dev_recs if r.label_type.value in SUPPORTED_LABEL_TYPES]
    dev_nonsup = [r for r in dev_recs if r.label_type.value not in SUPPORTED_LABEL_TYPES]

    train_sup_texts = [prepare_text_input(r.text, r.context) for r in train_sup]
    train_sup_targets = [str(r.target_tool) for r in train_sup]
    train_sup_domains = [str(r.domain) for r in train_sup]
    train_sup_groups = [
        str(r.template_family_id or r.group_id)
        if config.ranker.include_template_families
        else str(r.group_id)
        for r in train_sup
    ]
    train_sup_emb = np.vstack([train_emb_all[train_emb_map[r.example_id]] for r in train_sup])

    dev_sup_texts = [prepare_text_input(r.text, r.context) for r in dev_sup]
    dev_sup_targets = [str(r.target_tool) for r in dev_sup]
    dev_sup_domains = [str(r.domain) for r in dev_sup]
    dev_sup_emb = np.vstack([dev_emb_all[dev_emb_map[r.example_id]] for r in dev_sup])

    dev_all_texts = [prepare_text_input(r.text, r.context) for r in dev_recs]
    dev_all_emb = np.vstack([dev_emb_all[dev_emb_map[r.example_id]] for r in dev_recs])

    # Load frozen ONNX MiniLM encoder (for catalog tool documents & dynamic overlay)
    encoder = FrozenMiniLMEncoder(emb_cfg)

    # ------------------------------------------------------------------
    # Experiment A: Tool Representation Strategy Ablation (dev supported)
    # ------------------------------------------------------------------
    ablation_results: dict[str, Any] = {}
    strategy_indexes: dict[str, RetrievalIndex] = {}
    strategy_build_ms: dict[str, float] = {}

    for strat in config.retrieval.ablation_strategies:
        t0 = time.perf_counter()
        _tids, docs = build_tool_documents(catalog, strat, active_only=True)
        tool_embs = _encode_tool_documents(encoder, docs)
        idx = build_retrieval_index(
            catalog,
            strategy=strat,
            tool_embeddings=tool_embs,
            encoder_spec_hash=spec_hash,
            encoder_model_id=emb_cfg.model_id,
            encoder_revision=emb_cfg.revision,
            active_only=True,
        )
        strategy_build_ms[strat] = round((time.perf_counter() - t0) * 1000.0, 2)
        strategy_indexes[strat] = idx

        bm25_m = idx.score_batch("bm25", queries=dev_sup_texts)
        dense_m = idx.score_batch(
            "minilm_dense", queries=dev_sup_texts, query_embeddings=dev_sup_emb
        )
        rrf_m = idx.score_batch(
            "rrf_lexical_semantic",
            queries=dev_sup_texts,
            query_embeddings=dev_sup_emb,
            rrf_k=config.retrieval.rrf_k,
        )
        ablation_results[strat] = {
            "build_ms": strategy_build_ms[strat],
            "avg_doc_chars": round(float(np.mean([len(d) for d in docs])), 1),
            "bm25": compute_retrieval_metrics(
                bm25_m, idx.tool_ids, dev_sup_targets, ks=config.retrieval.top_ks
            )["overall"],
            "minilm_dense": compute_retrieval_metrics(
                dense_m, idx.tool_ids, dev_sup_targets, ks=config.retrieval.top_ks
            )["overall"],
            "rrf_lexical_semantic": compute_retrieval_metrics(
                rrf_m, idx.tool_ids, dev_sup_targets, ks=config.retrieval.top_ks
            )["overall"],
        }

    # Save canonical default index
    default_strat = config.retrieval.default_strategy
    default_index = strategy_indexes[default_strat]
    index_out_dir = out_dir / "index_v2_full"
    index_manifest = save_retrieval_index(default_index, index_out_dir)

    # ------------------------------------------------------------------
    # Experiment B: 30-Tool Retrieval Baselines (dev primary + train diag)
    # ------------------------------------------------------------------
    dev_sup_mats = _compute_all_score_mats(
        default_index,
        dev_sup_texts,
        dev_sup_emb,
        catalog,
        rrf_k=config.retrieval.rrf_k,
        hybrid_alpha_dense=config.retrieval.hybrid_alpha_dense,
    )
    train_sup_mats = _compute_all_score_mats(
        default_index,
        train_sup_texts,
        train_sup_emb,
        catalog,
        rrf_k=config.retrieval.rrf_k,
        hybrid_alpha_dense=config.retrieval.hybrid_alpha_dense,
    )

    retrieval_baselines_dev: dict[str, Any] = {}
    retrieval_baselines_train: dict[str, Any] = {}
    for method in config.retrieval.methods:
        retrieval_baselines_dev[method] = compute_retrieval_metrics(
            dev_sup_mats[method],
            default_index.tool_ids,
            dev_sup_targets,
            domains=dev_sup_domains,
            ks=config.retrieval.top_ks,
        )
        retrieval_baselines_train[method] = compute_retrieval_metrics(
            train_sup_mats[method],
            default_index.tool_ids,
            train_sup_targets,
            domains=train_sup_domains,
            ks=config.retrieval.top_ks,
        )["overall"]

    # ------------------------------------------------------------------
    # Leak-free 5-fold group OOF classifier probabilities for known-tool ranker
    # ------------------------------------------------------------------
    base_model_path = Path(config.phase9_base_model_dir)
    if base_model_path.is_dir():
        base_model_path = base_model_path / "model.joblib"
    base_model, _base_meta = load_model_artifact(base_model_path)
    calibrator, _cal_labels, _cal_meta = load_calibrator_artifact(config.phase9_calibrator_artifact)
    clf_template = base_model.pipeline
    clf_classes = [str(c) for c in _base_meta["classes"]]
    fold_map = assign_group_kfold(
        train_sup,
        n_folds=config.ranker.n_cv_folds,
        seed=config.ranker.seed,
        include_template_families=config.ranker.include_template_families,
    )
    eid_to_fold: dict[str, int] = {eid: f_idx for f_idx, eids in fold_map.items() for eid in eids}
    fold_ids = [eid_to_fold[r.example_id] for r in train_sup]
    train_oof_cal_probs = np.zeros((len(train_sup), len(clf_classes)), dtype=np.float32)
    train_idx_arr = np.arange(len(train_sup))
    for fold_k in range(config.ranker.n_cv_folds):
        val_mask = np.array([f == fold_k for f in fold_ids])
        tr_idx = train_idx_arr[~val_mask]
        va_idx = train_idx_arr[val_mask]
        fold_clf = clone(clf_template)
        fold_clf.fit([train_sup_texts[i] for i in tr_idx], [train_sup_targets[i] for i in tr_idx])
        fold_raw = np.asarray(
            fold_clf.decision_function([train_sup_texts[i] for i in va_idx]), dtype=np.float64
        )
        fold_cal = np.asarray(transform_scores(fold_raw, calibrator), dtype=np.float32)
        # Reorder to global clf_classes if needed
        fold_cls = [str(c) for c in fold_clf.classes_]
        if fold_cls == clf_classes:
            train_oof_cal_probs[va_idx] = fold_cal
        else:
            col_map = {c: j for j, c in enumerate(clf_classes)}
            for src_j, c in enumerate(fold_cls):
                train_oof_cal_probs[va_idx, col_map[c]] = fold_cal[:, src_j]

    # Dev calibrated probabilities from frozen base model + Phase 8 calibrator
    dev_all_raw = np.asarray(base_model.pipeline.decision_function(dev_all_texts), dtype=np.float64)
    dev_all_cal_probs = np.asarray(transform_scores(dev_all_raw, calibrator), dtype=np.float32)
    dev_sup_row_map = {r.example_id: idx for idx, r in enumerate(dev_recs)}
    dev_sup_cal_probs = np.vstack(
        [dev_all_cal_probs[dev_sup_row_map[r.example_id]] for r in dev_sup]
    )

    # ------------------------------------------------------------------
    # Experiment C: Learned Pairwise Ranking (Known Tools, CV + Dev)
    # ------------------------------------------------------------------
    tool_meta = precompute_tool_metadata(catalog, default_index.tool_ids)
    cand_k = config.retrieval.candidate_k
    ranker_results: dict[str, Any] = {}
    rankers_dir = out_dir / "rankers"
    rankers_dir.mkdir(parents=True, exist_ok=True)

    # Candidate-generation ceiling for RRF@cand_k
    cand_gen_ceiling_dev = compute_retrieval_metrics(
        dev_sup_mats["rrf_lexical_semantic"],
        default_index.tool_ids,
        dev_sup_targets,
        ks=(cand_k,),
    )["overall"]

    for mode_name, use_clf in (("desc_only", False), ("hybrid_clf", True)):
        feat_names = FULL_FEATURE_NAMES if use_clf else DESC_ONLY_FEATURE_NAMES
        x_tr_pairs, y_tr_pairs, g_tr_pairs, _pair_keys = build_training_pairs(
            queries=train_sup_texts,
            target_tools=train_sup_targets,
            groups=train_sup_groups,
            index=default_index,
            tool_meta=tool_meta,
            bm25_mat=train_sup_mats["bm25"],
            tfidf_word_mat=train_sup_mats["tfidf_word"],
            tfidf_char_mat=train_sup_mats["tfidf_char"],
            minilm_mat=train_sup_mats["minilm_dense"],
            rrf_mat=train_sup_mats["rrf_lexical_semantic"],
            max_hard_negatives=config.ranker.max_hard_negatives,
            include_clf_features=use_clf,
            clf_probs_matrix=train_oof_cal_probs if use_clf else None,
            clf_classes=clf_classes if use_clf else None,
        )

        for family in config.ranker.families:
            rname = f"{family}_{mode_name}"
            t_fit0 = time.perf_counter()
            est = build_ranker_estimator(family, seed=config.ranker.seed)
            est.fit(x_tr_pairs, y_tr_pairs)
            fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 2)

            # Group CV on train
            cv_mrrs: list[float] = []
            cv_r1s: list[float] = []
            for fold_k in range(config.ranker.n_cv_folds):
                va_q_mask = np.array([f == fold_k for f in fold_ids])
                tr_q_groups = {
                    train_sup_groups[i] for i in range(len(train_sup)) if not va_q_mask[i]
                }
                p_tr_mask = np.array([g in tr_q_groups for g in g_tr_pairs])
                va_indices = [i for i in range(len(train_sup)) if va_q_mask[i]]
                f_est = clone(build_ranker_estimator(family, seed=config.ranker.seed))
                f_est.fit(x_tr_pairs[p_tr_mask], y_tr_pairs[p_tr_mask])
                va_scores = score_queries_with_ranker(
                    estimator=f_est,
                    queries=[train_sup_texts[i] for i in va_indices],
                    index=default_index,
                    tool_meta=tool_meta,
                    bm25_mat=train_sup_mats["bm25"][va_indices],
                    tfidf_word_mat=train_sup_mats["tfidf_word"][va_indices],
                    tfidf_char_mat=train_sup_mats["tfidf_char"][va_indices],
                    minilm_mat=train_sup_mats["minilm_dense"][va_indices],
                    rrf_mat=train_sup_mats["rrf_lexical_semantic"][va_indices],
                    candidate_k=cand_k,
                    include_clf_features=use_clf,
                    clf_probs_matrix=train_oof_cal_probs[va_indices] if use_clf else None,
                    clf_classes=clf_classes if use_clf else None,
                )
                fm = compute_retrieval_metrics(
                    va_scores,
                    default_index.tool_ids,
                    [train_sup_targets[i] for i in va_indices],
                    ks=(1, 3, 5, 10),
                )["overall"]
                cv_mrrs.append(float(fm["mrr"]))
                cv_r1s.append(float(fm["recall_at_1"]))

            # Dev evaluation (reranking top-cand_k RRF candidates)
            dev_scores = score_queries_with_ranker(
                estimator=est,
                queries=dev_sup_texts,
                index=default_index,
                tool_meta=tool_meta,
                bm25_mat=dev_sup_mats["bm25"],
                tfidf_word_mat=dev_sup_mats["tfidf_word"],
                tfidf_char_mat=dev_sup_mats["tfidf_char"],
                minilm_mat=dev_sup_mats["minilm_dense"],
                rrf_mat=dev_sup_mats["rrf_lexical_semantic"],
                candidate_k=cand_k,
                include_clf_features=use_clf,
                clf_probs_matrix=dev_sup_cal_probs if use_clf else None,
                clf_classes=clf_classes if use_clf else None,
            )
            dev_metrics = compute_retrieval_metrics(
                dev_scores,
                default_index.tool_ids,
                dev_sup_targets,
                domains=dev_sup_domains,
                ks=config.retrieval.top_ks,
            )

            training_summary = {
                "n_train_pairs": int(x_tr_pairs.shape[0]),
                "n_positive_pairs": int(np.sum(y_tr_pairs == 1)),
                "n_negative_pairs": int(np.sum(y_tr_pairs == 0)),
                "fit_ms": fit_ms,
                "cv_mrr_mean": round(float(np.mean(cv_mrrs)), 6),
                "cv_mrr_std": round(float(np.std(cv_mrrs)), 6),
                "cv_recall_at_1_mean": round(float(np.mean(cv_r1s)), 6),
                "cv_recall_at_1_std": round(float(np.std(cv_r1s)), 6),
                "candidate_k": cand_k,
            }
            save_ranker_artifact(
                est,
                rankers_dir / rname,
                ranker_name=rname,
                family=family,
                feature_names=feat_names,
                include_clf_features=use_clf,
                representation_strategy=default_strat,
                catalog_hash=catalog_hash,
                dataset_hash=dataset_hash,
                encoder_spec_hash=spec_hash,
                seed=config.ranker.seed,
                training_summary=training_summary,
            )
            ranker_results[rname] = {
                "family": family,
                "mode": mode_name,
                "include_clf_features": use_clf,
                "n_features": len(feat_names),
                "training": training_summary,
                "dev": dev_metrics["overall"],
                "dev_per_domain": dev_metrics["per_domain"],
            }

    # ------------------------------------------------------------------
    # Experiment D: Genuine Unseen-Tool Generalization (5-fold tool holdout)
    # ------------------------------------------------------------------
    unseen_folds = build_unseen_tool_folds(
        catalog,
        n_folds=config.ranker.n_unseen_tool_folds,
        seed=config.ranker.seed,
    )
    unseen_eval_records: list[tuple[int, int]] = []  # (fold_idx, dev_sup_idx)
    dev_target_to_fold: dict[str, int] = {}
    for f_idx, held_out in enumerate(unseen_folds):
        for tid in held_out:
            dev_target_to_fold[tid] = f_idx

    unseen_scores_by_method: dict[str, np.ndarray] = {
        m: np.zeros_like(dev_sup_mats["bm25"])
        for m in (
            "bm25",
            "minilm_dense",
            "hybrid_linear",
            "rrf_lexical_semantic",
            "rank_lr_desc_only",
            "rank_ridge_desc_only",
            "rank_hgb_desc_only",
        )
    }
    unseen_fold_details: list[dict[str, Any]] = []

    for f_idx, held_out_list in enumerate(unseen_folds):
        held_out_set = set(held_out_list)
        allowed_train_tools = set(default_index.tool_ids) - held_out_set
        eval_dev_indices = [i for i, t in enumerate(dev_sup_targets) if t in held_out_set]
        # STRICT ISOLATION: ranker training pairs contain ZERO held-out tools
        ux_tr, uy_tr, _ug_tr, u_keys = build_training_pairs(
            queries=train_sup_texts,
            target_tools=train_sup_targets,
            groups=train_sup_groups,
            index=default_index,
            tool_meta=tool_meta,
            bm25_mat=train_sup_mats["bm25"],
            tfidf_word_mat=train_sup_mats["tfidf_word"],
            tfidf_char_mat=train_sup_mats["tfidf_char"],
            minilm_mat=train_sup_mats["minilm_dense"],
            rrf_mat=train_sup_mats["rrf_lexical_semantic"],
            allowed_tool_ids=allowed_train_tools,
            max_hard_negatives=config.ranker.max_hard_negatives,
            include_clf_features=False,
        )
        leaked_tools = {tid for tid, _k in u_keys if tid in held_out_set}
        if leaked_tools:
            raise RetrievalError(f"Unseen-tool holdout leakage detected: {sorted(leaked_tools)}")

        for m in ("bm25", "minilm_dense", "hybrid_linear", "rrf_lexical_semantic"):
            unseen_scores_by_method[m][eval_dev_indices] = dev_sup_mats[m][eval_dev_indices]

        for fam in ("rank_lr", "rank_ridge", "rank_hgb"):
            u_est = build_ranker_estimator(fam, seed=config.ranker.seed + f_idx)
            u_est.fit(ux_tr, uy_tr)
            u_sc = score_queries_with_ranker(
                estimator=u_est,
                queries=[dev_sup_texts[i] for i in eval_dev_indices],
                index=default_index,
                tool_meta=tool_meta,
                bm25_mat=dev_sup_mats["bm25"][eval_dev_indices],
                tfidf_word_mat=dev_sup_mats["tfidf_word"][eval_dev_indices],
                tfidf_char_mat=dev_sup_mats["tfidf_char"][eval_dev_indices],
                minilm_mat=dev_sup_mats["minilm_dense"][eval_dev_indices],
                rrf_mat=dev_sup_mats["rrf_lexical_semantic"][eval_dev_indices],
                candidate_k=None,  # score ALL 30 tools so zero-shot unseen tools are never dropped
                include_clf_features=False,
            )
            unseen_scores_by_method[f"{fam}_desc_only"][eval_dev_indices] = u_sc

        unseen_eval_records.extend((f_idx, i) for i in eval_dev_indices)
        unseen_fold_details.append(
            {
                "fold": f_idx,
                "held_out_tools": held_out_list,
                "n_train_pairs": int(ux_tr.shape[0]),
                "n_dev_eval_queries": len(eval_dev_indices),
                "leaked_held_out_tools": 0,
            }
        )

    unseen_summary: dict[str, Any] = {}
    for m, mat in unseen_scores_by_method.items():
        unseen_summary[m] = compute_retrieval_metrics(
            mat,
            default_index.tool_ids,
            dev_sup_targets,
            domains=dev_sup_domains,
            ks=config.retrieval.top_ks,
        )["overall"]

    # Leave-one-domain-out stress check (description-only RRF vs rank_lr_desc_only)
    lodo_summary: dict[str, Any] = {}
    domains_sorted = sorted(d.domain_id for d in catalog.domains)
    for dom in domains_sorted:
        held_dom_tools = {t.tool_id for t in catalog.tools if t.domain == dom}
        allowed_dom_tools = set(default_index.tool_ids) - held_dom_tools
        eval_idx = [i for i, d in enumerate(dev_sup_domains) if d == dom]
        lx_tr, ly_tr, _lg_tr, l_keys = build_training_pairs(
            queries=train_sup_texts,
            target_tools=train_sup_targets,
            groups=train_sup_groups,
            index=default_index,
            tool_meta=tool_meta,
            bm25_mat=train_sup_mats["bm25"],
            tfidf_word_mat=train_sup_mats["tfidf_word"],
            tfidf_char_mat=train_sup_mats["tfidf_char"],
            minilm_mat=train_sup_mats["minilm_dense"],
            rrf_mat=train_sup_mats["rrf_lexical_semantic"],
            allowed_tool_ids=allowed_dom_tools,
            max_hard_negatives=config.ranker.max_hard_negatives,
            include_clf_features=False,
        )
        if any(tid in held_dom_tools for tid, _k in l_keys):
            raise RetrievalError(f"LODO leakage detected for domain {dom!r}")
        l_est = build_ranker_estimator("rank_lr", seed=config.ranker.seed)
        l_est.fit(lx_tr, ly_tr)
        l_sc = score_queries_with_ranker(
            estimator=l_est,
            queries=[dev_sup_texts[i] for i in eval_idx],
            index=default_index,
            tool_meta=tool_meta,
            bm25_mat=dev_sup_mats["bm25"][eval_idx],
            tfidf_word_mat=dev_sup_mats["tfidf_word"][eval_idx],
            tfidf_char_mat=dev_sup_mats["tfidf_char"][eval_idx],
            minilm_mat=dev_sup_mats["minilm_dense"][eval_idx],
            rrf_mat=dev_sup_mats["rrf_lexical_semantic"][eval_idx],
            candidate_k=None,
            include_clf_features=False,
        )
        lodo_summary[dom] = {
            "n_held_out_tools": len(held_dom_tools),
            "n_eval_queries": len(eval_idx),
            "rrf_lexical_semantic": compute_retrieval_metrics(
                dev_sup_mats["rrf_lexical_semantic"][eval_idx],
                default_index.tool_ids,
                [dev_sup_targets[i] for i in eval_idx],
                ks=(1, 3, 5, 10),
            )["overall"],
            "minilm_dense": compute_retrieval_metrics(
                dev_sup_mats["minilm_dense"][eval_idx],
                default_index.tool_ids,
                [dev_sup_targets[i] for i in eval_idx],
                ks=(1, 3, 5, 10),
            )["overall"],
            "rank_lr_desc_only": compute_retrieval_metrics(
                l_sc,
                default_index.tool_ids,
                [dev_sup_targets[i] for i in eval_idx],
                ks=(1, 3, 5, 10),
            )["overall"],
        }

    # ------------------------------------------------------------------
    # Experiment E: Isolated Dynamic Catalog Overlay Fixture
    # ------------------------------------------------------------------
    dyn_tools, dyn_queries = _build_synthetic_dynamic_fixture()
    registry = DynamicCatalogRegistry(catalog)
    for td in dyn_tools:
        registry.register_tool(td)
    registry.update_tool(
        "finance.search_invoices",
        {
            "description": (
                "Search and filter customer billing invoices by status, customer, "
                "date range, or amount."
            )
        },
    )
    registry.disable_tool("documents.archive_document", reason="experimental_overlay_disable_test")

    updated_index, inc_stats = registry.incremental_update_index(
        default_index,
        encode_fn=lambda docs: _encode_tool_documents(encoder, docs),
    )
    # Parity check against full rebuild
    mat_cat = registry.materialize_catalog()
    _m_tids, m_docs = build_tool_documents(mat_cat, default_strat, active_only=True)
    full_rebuild_embs = _encode_tool_documents(encoder, m_docs)
    max_emb_diff = float(np.max(np.abs(updated_index.tool_embeddings - full_rebuild_embs)))  # type: ignore[operator]

    dyn_q_texts = [dq["query"] for dq in dyn_queries]
    dyn_q_targets = [dq["expected_tool"] for dq in dyn_queries]
    dyn_q_embs = _encode_tool_documents(encoder, dyn_q_texts)
    dyn_rrf = updated_index.score_batch(
        "rrf_lexical_semantic",
        queries=dyn_q_texts,
        query_embeddings=dyn_q_embs,
        rrf_k=config.retrieval.rrf_k,
    )
    dyn_metrics = compute_retrieval_metrics(
        dyn_rrf, updated_index.tool_ids, dyn_q_targets, ks=(1, 3, 5)
    )["overall"]

    overlay_dir = out_dir / "dynamic_overlay_fixture"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    registry.save_overlay(overlay_dir / "overlay.json")
    save_retrieval_index(updated_index, overlay_dir / "index_overlay")

    dynamic_catalog_report = {
        "base_catalog_hash": catalog_hash,
        "base_catalog_mutated": False,
        "added_tools": [t["tool_id"] for t in dyn_tools],
        "updated_tools": ["finance.search_invoices"],
        "disabled_tools": ["documents.archive_document"],
        "disabled_tool_in_active_index": "documents.archive_document" in updated_index.tool_ids,
        "incremental_stats": inc_stats,
        "incremental_vs_full_max_abs_diff": round(max_emb_diff, 8),
        "new_tool_retrieval_rrf": dyn_metrics,
        "execution_authorized": False,
    }

    # ------------------------------------------------------------------
    # Experiment F: Non-Supported Dev Behavior & Frozen Phase 9 Integration
    # ------------------------------------------------------------------
    dev_all_rrf = default_index.score_batch(
        "rrf_lexical_semantic",
        queries=dev_all_texts,
        query_embeddings=dev_all_emb,
        rrf_k=config.retrieval.rrf_k,
    )
    dev_all_dense = default_index.score_batch(
        "minilm_dense",
        queries=dev_all_texts,
        query_embeddings=dev_all_emb,
    )
    y_dev_sup = np.array(
        [1 if r.label_type.value in SUPPORTED_LABEL_TYPES else 0 for r in dev_recs],
        dtype=np.int32,
    )
    top1_dense = np.max(dev_all_dense, axis=1)
    top1_rrf = np.max(dev_all_rrf, axis=1)
    sorted_dense = np.sort(dev_all_dense, axis=1)
    margin_dense = sorted_dense[:, -1] - sorted_dense[:, -2]

    # Load frozen Phase 9 policy (read-only; NEVER retune thresholds!)
    p9_path = Path(config.phase9_policy_dir)
    if p9_path.is_dir():
        p9_path = p9_path / "policy.json"
    p9_meta, p9_thresholds, _p9_bundle, _p9_ref_idx = load_policy_artifact(p9_path)
    p9_decisions: list[str] = []
    agree_flags: list[bool] = []
    p9_routed_correct = 0
    p9_routed_wrong_sup = 0
    p9_routed_nonsup = 0
    p9_abstained_with_recall5_fallback = 0
    p9_abstained_sup = 0
    agree_routed_correct = 0
    agree_routed_total = 0

    for i, rec in enumerate(dev_recs):
        unc_mat, unc_names = compute_classifier_uncertainty_signals(
            raw_scores=dev_all_raw[i : i + 1],
            calibrated_probs=dev_all_cal_probs[i : i + 1],
            score_kind=ScoreKind.DECISION_FUNCTION,
            energy_compatible=True,
        )
        ood_scores = {name: float(unc_mat[0, j]) for j, name in enumerate(unc_names)}
        dec = decide_single(
            calibrated_probs=dev_all_cal_probs[i],
            raw_scores=dev_all_raw[i],
            score_kind=ScoreKind.DECISION_FUNCTION.value,
            classes=clf_classes,
            ood_scores=ood_scores,
            thresholds=p9_thresholds,
            model_version=str(p9_meta.get("candidate_id", "svm_wordchar_c1_hinge")),
            policy_version="phase9_frozen",
        )
        p9_decisions.append(dec.decision_type.value)
        ret_top5 = [
            tid for tid, _sc in _rank_scores(default_index.tool_ids, dev_all_rrf[i], top_k=5)
        ]
        ret_top1 = ret_top5[0]
        clf_top1 = clf_classes[int(np.argmax(dev_all_cal_probs[i]))]
        agrees = clf_top1 == ret_top1
        agree_flags.append(agrees)
        is_sup = rec.label_type.value in SUPPORTED_LABEL_TYPES

        if dec.decision_type.value == "route":
            if is_sup and dec.selected_tool == rec.target_tool:
                p9_routed_correct += 1
            elif is_sup:
                p9_routed_wrong_sup += 1
            else:
                p9_routed_nonsup += 1
            if agrees:
                agree_routed_total += 1
                if is_sup and dec.selected_tool == rec.target_tool:
                    agree_routed_correct += 1
        elif is_sup:
            p9_abstained_sup += 1
            if rec.target_tool in ret_top5:
                p9_abstained_with_recall5_fallback += 1

    label_score_summary: dict[str, dict[str, Any]] = {}
    for ltype in sorted({r.label_type.value for r in dev_recs}):
        idxs = [i for i, r in enumerate(dev_recs) if r.label_type.value == ltype]
        label_score_summary[ltype] = {
            "n": len(idxs),
            "mean_minilm_top1": round(float(np.mean(top1_dense[idxs])), 4),
            "mean_minilm_margin": round(float(np.mean(margin_dense[idxs])), 4),
            "mean_rrf_top1": round(float(np.mean(top1_rrf[idxs])), 4),
            "clf_retriever_top1_agreement": round(
                float(np.mean([agree_flags[i] for i in idxs])), 4
            ),
        }

    n_dev_sup = len(dev_sup)
    n_dev_nonsup = len(dev_nonsup)
    p9_total_routed = p9_routed_correct + p9_routed_wrong_sup + p9_routed_nonsup

    integration_report = {
        "phase9_policy_dir": config.phase9_policy_dir,
        "phase9_thresholds_retuned": False,
        "retrieval_scores_are_probabilities": False,
        "execution_authorized": False,
        "dev_total": len(dev_recs),
        "dev_supported": n_dev_sup,
        "dev_non_supported": n_dev_nonsup,
        "ood_auroc_top1_minilm_sim": round(float(roc_auc_score(y_dev_sup, top1_dense)), 4),
        "ood_auroc_minilm_margin": round(float(roc_auc_score(y_dev_sup, margin_dense)), 4),
        "ood_auroc_top1_rrf": round(float(roc_auc_score(y_dev_sup, top1_rrf)), 4),
        "ood_auroc_clf_retriever_agreement": round(
            float(roc_auc_score(y_dev_sup, np.asarray(agree_flags, dtype=np.float32))), 4
        ),
        "phase9_classifier_only": {
            "routed_total": p9_total_routed,
            "routed_correct_supported": p9_routed_correct,
            "routed_wrong_supported": p9_routed_wrong_sup,
            "routed_non_supported": p9_routed_nonsup,
            "selective_accuracy": round(p9_routed_correct / p9_total_routed, 4)
            if p9_total_routed
            else 0.0,
            "supported_coverage": round((p9_routed_correct + p9_routed_wrong_sup) / n_dev_sup, 4),
            "non_supported_far": round(p9_routed_nonsup / n_dev_nonsup, 4),
            "decision_counts": dict(Counter(p9_decisions)),
        },
        "classifier_first_retrieval_fallback": {
            "abstained_supported_count": p9_abstained_sup,
            "abstained_supported_with_true_tool_in_rrf_top5": p9_abstained_with_recall5_fallback,
            "fallback_top5_recovery_rate": round(
                p9_abstained_with_recall5_fallback / max(p9_abstained_sup, 1), 4
            ),
            "overrides_abstention_to_route": False,
        },
        "agreement_gated_subset_diagnostic": {
            "routed_with_top1_agreement": agree_routed_total,
            "correct_with_top1_agreement": agree_routed_correct,
            "selective_accuracy_when_agreeing": round(
                agree_routed_correct / max(agree_routed_total, 1), 4
            ),
        },
        "score_stats_by_label_type": label_score_summary,
    }

    # Storage / memory summary
    index_bytes = sum(p.stat().st_size for p in index_out_dir.rglob("*") if p.is_file())
    ranker_sizes = {
        rdir.name: sum(p.stat().st_size for p in rdir.rglob("*") if p.is_file())
        for rdir in sorted(rankers_dir.iterdir())
        if rdir.is_dir()
    }

    comparison: dict[str, Any] = {
        "schema_version": PHASE10_COMPARISON_SCHEMA_VERSION,
        "suite_name": config.suite_name,
        "dataset_version": "dataset-v1.3-draft",
        "dataset_hash": dataset_hash,
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog_hash,
        "encoder_model_id": emb_cfg.model_id,
        "encoder_revision": emb_cfg.revision,
        "encoder_spec_hash": spec_hash,
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": round(time.perf_counter() - t_start, 2),
        "rss_mib": round(_rss_mib_value(), 2),
        "sealed_splits_touched": False,
        "splits_used": {
            "train_total": len(train_recs),
            "train_supported": len(train_sup),
            "dev_total": len(dev_recs),
            "dev_supported": len(dev_sup),
            "dev_non_supported": len(dev_nonsup),
        },
        "representation_ablation_dev": ablation_results,
        "retrieval_baselines_dev": retrieval_baselines_dev,
        "retrieval_baselines_train_diag": retrieval_baselines_train,
        "candidate_generation_ceiling_dev": cand_gen_ceiling_dev,
        "learned_rankers": ranker_results,
        "unseen_tool_holdout_5fold": {
            "folds": unseen_fold_details,
            "summary": unseen_summary,
        },
        "leave_one_domain_out": lodo_summary,
        "dynamic_catalog_fixture": dynamic_catalog_report,
        "phase9_integration_dev": integration_report,
        "storage_bytes": {
            "index_v2_full": index_bytes,
            "rankers": ranker_sizes,
        },
        "default_index_manifest_checksum": index_manifest["manifest_checksum"],
        "scores_are_probabilities": False,
        "execution_authorized": False,
    }

    comp_path = out_dir / "phase10_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")
    return comparison


def predict_with_retrieval_pipeline(
    text: str,
    *,
    index_dir: str | Path,
    catalog_path: str | Path = "catalog/tools_v2.json",
    embeddings_config_path: str | Path = "configs/embeddings_minilm_l6_v2.yaml",
    ranker_dir: str | Path | None = None,
    method: str = "rrf_lexical_semantic",
    top_k: int = 5,
    encoder: FrozenMiniLMEncoder | None = None,
    local_files_only: bool = True,
    overlay_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic retrieval + optional learned reranking for a single text query."""
    cleaned = text.strip()
    if not cleaned:
        raise RetrievalError("Input query text must not be empty.")

    base_catalog = load_catalog(catalog_path)
    if overlay_path is not None:
        catalog = DynamicCatalogRegistry.load_overlay(
            base_catalog, overlay_path
        ).materialize_catalog()
    else:
        catalog = base_catalog

    idx = load_retrieval_index(index_dir)
    if idx.catalog_hash != catalog.content_hash():
        raise RetrievalError(
            f"Catalog hash mismatch between {catalog_path} ({catalog.content_hash()}) "
            f"and index {index_dir} ({idx.catalog_hash})."
        )

    need_dense = method in ("minilm_dense", "hybrid_linear", "rrf_lexical_semantic") or (
        ranker_dir is not None
    )
    q_emb: np.ndarray | None = None
    if need_dense:
        if encoder is None:
            emb_cfg = load_embedding_config(embeddings_config_path).model_copy(
                update={"local_files_only": local_files_only}
            )
            encoder = FrozenMiniLMEncoder(emb_cfg)
        enc_res = encoder.encode_texts([cleaned])
        q_emb = np.asarray(enc_res[0], dtype=np.float32)

    if ranker_dir is None:
        candidates = idx.search(
            method,
            query=cleaned,
            query_embedding=q_emb,
            catalog=catalog,
            top_k=top_k,
        )
        return {
            "query": cleaned,
            "pipeline": f"retrieval:{method}",
            "catalog_id": catalog.catalog_id,
            "catalog_hash": catalog.content_hash(),
            "tool_count": len(idx.tool_ids),
            "candidates": candidates,
            "scores_are_probabilities": False,
            "execution_authorized": False,
            "argument_extraction_complete": False,
        }

    ranker, r_meta = load_ranker_artifact(
        ranker_dir,
        expected_encoder_spec_hash=idx.encoder_spec_hash,
        expected_strategy=idx.representation_strategy,
    )
    use_clf = bool(r_meta.get("include_clf_features", False))
    if use_clf:
        raise RetrievalError(
            f"Ranker {r_meta.get('ranker_name')!r} requires closed-set classifier features; "
            "use a description-only ranker (e.g. rank_lr_desc_only) for open/dynamic retrieval."
        )
    bm25_s = idx.score_method("bm25", query=cleaned)
    tw_s = idx.score_method("tfidf_word", query=cleaned)
    tc_s = idx.score_method("tfidf_char", query=cleaned)
    de_s = idx.score_method("minilm_dense", query=cleaned, query_embedding=q_emb)
    rrf_s = idx.score_method("rrf_lexical_semantic", query=cleaned, query_embedding=q_emb)
    tool_meta = precompute_tool_metadata(catalog, idx.tool_ids)

    scores = score_queries_with_ranker(
        estimator=ranker,
        queries=[cleaned],
        index=idx,
        tool_meta=tool_meta,
        bm25_mat=bm25_s[None, :],
        tfidf_word_mat=tw_s[None, :],
        tfidf_char_mat=tc_s[None, :],
        minilm_mat=de_s[None, :],
        rrf_mat=rrf_s[None, :],
        candidate_k=None,
        include_clf_features=False,
    )[0]
    ranked = _rank_scores(idx.tool_ids, scores, top_k=top_k)
    candidates = [
        {
            "rank": r_idx,
            "tool_id": tid,
            "score": round(float(sc), 6),
            "score_kind": f"ranker_{r_meta.get('ranker_name')}",
            "is_probability": False,
            "execution_authorized": False,
        }
        for r_idx, (tid, sc) in enumerate(ranked, start=1)
    ]
    return {
        "query": cleaned,
        "pipeline": f"retrieval+ranker:{r_meta.get('ranker_name')}",
        "catalog_id": catalog.catalog_id,
        "catalog_hash": catalog.content_hash(),
        "tool_count": len(idx.tool_ids),
        "candidates": candidates,
        "scores_are_probabilities": False,
        "execution_authorized": False,
        "argument_extraction_complete": False,
    }


def benchmark_retrieval_pipeline(
    *,
    index_dir: str | Path,
    catalog_path: str | Path = "catalog/tools_v2.json",
    embeddings_config_path: str | Path = "configs/embeddings_minilm_l6_v2.yaml",
    ranker_dir: str | Path | None = None,
    method: str = "rrf_lexical_semantic",
    runs: int = 20,
    warmup: int = 3,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Benchmark warm in-memory retrieval/rerank latency (and cold load time separately)."""
    sample_query = "Show overdue invoices for Acme Corp from last quarter."
    t_cold0 = time.perf_counter()
    catalog = load_catalog(catalog_path)
    idx = load_retrieval_index(index_dir)
    if idx.catalog_hash != catalog.content_hash():
        raise RetrievalError("Catalog hash mismatch in benchmark.")
    emb_cfg = load_embedding_config(embeddings_config_path).model_copy(
        update={"local_files_only": local_files_only}
    )
    encoder = FrozenMiniLMEncoder(emb_cfg)
    ranker = None
    r_meta = None
    tool_meta = None
    if ranker_dir is not None:
        ranker, r_meta = load_ranker_artifact(ranker_dir)
        tool_meta = precompute_tool_metadata(catalog, idx.tool_ids)
    cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0

    # Warmup
    for _ in range(warmup):
        q_emb = np.asarray(encoder.encode_texts([sample_query])[0], dtype=np.float32)
        if ranker is not None and tool_meta is not None:
            bm25_s = idx.score_method("bm25", query=sample_query)
            tw_s = idx.score_method("tfidf_word", query=sample_query)
            tc_s = idx.score_method("tfidf_char", query=sample_query)
            de_s = idx.score_method("minilm_dense", query=sample_query, query_embedding=q_emb)
            rrf_s = idx.score_method(
                "rrf_lexical_semantic", query=sample_query, query_embedding=q_emb
            )
            _ = score_queries_with_ranker(
                estimator=ranker,
                queries=[sample_query],
                index=idx,
                tool_meta=tool_meta,
                bm25_mat=bm25_s[None, :],
                tfidf_word_mat=tw_s[None, :],
                tfidf_char_mat=tc_s[None, :],
                minilm_mat=de_s[None, :],
                rrf_mat=rrf_s[None, :],
                candidate_k=None,
                include_clf_features=False,
            )
        else:
            _ = idx.search(
                method, query=sample_query, query_embedding=q_emb, catalog=catalog, top_k=5
            )

    # Cached-embedding warm retrieval/rerank vs live encoder + retrieval
    retrieval_only_ms: list[float] = []
    live_e2e_ms: list[float] = []
    cached_q_emb = np.asarray(encoder.encode_texts([sample_query])[0], dtype=np.float32)

    for _ in range(runs):
        t0 = time.perf_counter()
        if ranker is not None and tool_meta is not None:
            bm25_s = idx.score_method("bm25", query=sample_query)
            tw_s = idx.score_method("tfidf_word", query=sample_query)
            tc_s = idx.score_method("tfidf_char", query=sample_query)
            de_s = idx.score_method(
                "minilm_dense", query=sample_query, query_embedding=cached_q_emb
            )
            rrf_s = idx.score_method(
                "rrf_lexical_semantic", query=sample_query, query_embedding=cached_q_emb
            )
            _ = score_queries_with_ranker(
                estimator=ranker,
                queries=[sample_query],
                index=idx,
                tool_meta=tool_meta,
                bm25_mat=bm25_s[None, :],
                tfidf_word_mat=tw_s[None, :],
                tfidf_char_mat=tc_s[None, :],
                minilm_mat=de_s[None, :],
                rrf_mat=rrf_s[None, :],
                candidate_k=None,
                include_clf_features=False,
            )
        else:
            _ = idx.search(
                method, query=sample_query, query_embedding=cached_q_emb, catalog=catalog, top_k=5
            )
        retrieval_only_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        q_emb = np.asarray(encoder.encode_texts([sample_query])[0], dtype=np.float32)
        if ranker is not None and tool_meta is not None:
            bm25_s = idx.score_method("bm25", query=sample_query)
            tw_s = idx.score_method("tfidf_word", query=sample_query)
            tc_s = idx.score_method("tfidf_char", query=sample_query)
            de_s = idx.score_method("minilm_dense", query=sample_query, query_embedding=q_emb)
            rrf_s = idx.score_method(
                "rrf_lexical_semantic", query=sample_query, query_embedding=q_emb
            )
            _ = score_queries_with_ranker(
                estimator=ranker,
                queries=[sample_query],
                index=idx,
                tool_meta=tool_meta,
                bm25_mat=bm25_s[None, :],
                tfidf_word_mat=tw_s[None, :],
                tfidf_char_mat=tc_s[None, :],
                minilm_mat=de_s[None, :],
                rrf_mat=rrf_s[None, :],
                candidate_k=None,
                include_clf_features=False,
            )
        else:
            _ = idx.search(
                method, query=sample_query, query_embedding=q_emb, catalog=catalog, top_k=5
            )
        live_e2e_ms.append((time.perf_counter() - t1) * 1000.0)

    idx_bytes = sum(p.stat().st_size for p in Path(index_dir).rglob("*") if p.is_file())
    ranker_bytes = (
        sum(p.stat().st_size for p in Path(ranker_dir).rglob("*") if p.is_file())
        if ranker_dir is not None
        else 0
    )

    return {
        "pipeline": f"retrieval+ranker:{r_meta.get('ranker_name')}"
        if r_meta
        else f"retrieval:{method}",
        "mode": "warm_in_memory",
        "runs": runs,
        "warmup": warmup,
        "cold_load_ms": round(cold_load_ms, 2),
        "retrieval_only_ms": {
            "mean": round(float(np.mean(retrieval_only_ms)), 3),
            "p50": round(float(np.percentile(retrieval_only_ms, 50)), 3),
            "p95": round(float(np.percentile(retrieval_only_ms, 95)), 3),
        },
        "live_e2e_ms": {
            "mean": round(float(np.mean(live_e2e_ms)), 3),
            "p50": round(float(np.percentile(live_e2e_ms, 50)), 3),
            "p95": round(float(np.percentile(live_e2e_ms, 95)), 3),
        },
        "index_bytes": idx_bytes,
        "ranker_bytes": ranker_bytes,
        "rss_mib": round(_rss_mib_value(), 2),
    }
