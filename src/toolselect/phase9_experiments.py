"""Reproducible Phase 9 OOD detection, selective prediction & decision-policy runner.

Safety & anti-leakage protocol:
- ``test`` and ``pilot_test`` are strictly forbidden and never loaded.
- Accessing the ``policy`` split requires explicit ``allow_policy=True`` and a
  non-empty ``authorization_reason``.
- Base classifiers (Phase 5.4 / Phase 7) and Phase 8 calibrators remain frozen;
  calibrators are loaded and verified, never refit.
- To prevent in-sample confidence leakage when fitting learned OOD detectors on
  ``train``, supported ``train`` rows receive **5-fold template-aware group OOF**
  classifier scores and **leave-one-group-out** reference similarities.
- Primary OOD detector selection uses ``dev`` AUROC (never ``policy`` labels).
- ``policy`` is used solely for threshold selection and risk-coverage operating
  points, reported with both **policy-tuned** and **5-fold group cross-fitted**
  metrics.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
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
from sklearn.metrics import accuracy_score, f1_score

from toolselect.calibration import (
    load_calibrator_artifact,
    transform_scores,
)
from toolselect.catalog import load_catalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash, load_and_validate_dataset
from toolselect.dense import DenseSklearnClassifier
from toolselect.embeddings import FrozenMiniLMEncoder, load_embedding_config
from toolselect.evaluation import ScoreKind
from toolselect.experiments import (
    _measure_process_rss_mib,
    load_model_artifact,
    sha256_file,
)
from toolselect.feature_cache import load_cached_embeddings
from toolselect.ood import (
    SUPPORTED_LABEL_TYPES,
    ReferenceSimilarityIndex,
    compute_category_ood_diagnostics,
    compute_classifier_uncertainty_signals,
    compute_ood_metrics,
    fit_ood_bundle,
)
from toolselect.policy import (
    PolicyError,
    RoutingDecision,
    compute_risk_coverage_curve,
    cross_fit_policy_thresholds,
    decide_single,
    load_policy_artifact,
    render_risk_coverage_svg,
    save_policy_artifact,
)
from toolselect.splits import assign_group_kfold, load_split_manifest

PHASE9_COMPARISON_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_PHASE9_CONFIG_PATH: Final[Path] = Path("configs/ood_policy_v1_3.yaml")
FORBIDDEN_PHASE9_SPLITS: Final[frozenset[str]] = frozenset({"test", "pilot_test"})


class Phase9CandidateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(min_length=1)
    base_model_dir: str = Field(min_length=1)
    calibrator_artifact: str = Field(min_length=1)
    model_kind: str = Field(pattern="^(classical_sklearn|dense_sklearn|pytorch_neural)$")
    score_kind: str
    requires_embeddings: bool
    energy_compatible: bool = False
    baseline_config_name: str = ""
    rationale: str = Field(min_length=1)


class Phase9OODConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_oof_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    knn_k: int = Field(default=5, ge=1, le=50)
    include_template_families: bool = True
    use_sparse_tfidf_similarity: bool = True
    use_minilm_similarity: bool = True
    detectors: tuple[str, ...] = (
        "ood_lr_uncertainty",
        "ood_lr_full",
        "ood_rf_full",
        "ood_iforest_minilm",
        "nonsup_subtype_lr",
    )


class Phase9PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_cross_fit_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=42, ge=0)
    target_supported_coverage_levels: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90)
    max_unsupported_far_targets: tuple[float, ...] = (0.05, 0.10, 0.20)
    default_max_unsupported_far: float = Field(default=0.10, gt=0.0, lt=1.0)
    margin_grid: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
    threshold_grid_points: int = Field(default=41, ge=11, le=201)
    n_bootstrap: int = Field(default=500, ge=50, le=5000)
    bootstrap_seed: int = Field(default=42, ge=0)
    conservative_missing_args: bool = True


class Phase9SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    suite_name: str = Field(min_length=1)
    train_split: str = "train"
    dev_split: str = "dev"
    policy_split: str = "policy"
    sealed_splits: tuple[str, ...] = ("test", "pilot_test")
    dataset_file: str
    catalog_file: str
    split_manifest_file: str
    embeddings_config_file: str | None = None
    train_cache_dir: str | None = None
    dev_cache_dir: str | None = None
    policy_cache_dir: str | None = None
    output_dir: str = "artifacts/ood_policy_phase9"
    candidates: tuple[Phase9CandidateConfig, ...]
    ood: Phase9OODConfig = Field(default_factory=Phase9OODConfig)
    policy: Phase9PolicyConfig = Field(default_factory=Phase9PolicyConfig)


def load_phase9_config(path: str | Path) -> Phase9SuiteConfig:
    p = Path(path)
    if not p.is_file():
        raise PolicyError(f"Phase 9 config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PolicyError(f"Phase 9 config must be a YAML mapping: {p}")
    try:
        cfg = Phase9SuiteConfig.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"Invalid Phase 9 config {p}:\n{exc}") from exc
    for split_name in (cfg.train_split, cfg.dev_split, cfg.policy_split):
        if split_name in FORBIDDEN_PHASE9_SPLITS:
            raise PolicyError(f"Split {split_name!r} is strictly sealed and forbidden in Phase 9.")
    return cfg


def _enforce_policy_authorization(
    split_name: str,
    *,
    allow_policy: bool,
    authorization_reason: str | None,
) -> None:
    if split_name in FORBIDDEN_PHASE9_SPLITS:
        raise PolicyError(f"Split {split_name!r} is strictly sealed in Phase 9. Access refused.")
    if not allow_policy or not (authorization_reason and authorization_reason.strip()):
        raise PolicyError(
            f"Accessing split {split_name!r} for Phase 9 requires explicit "
            "allow_policy=True and a non-empty authorization_reason."
        )


def _dependency_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "scikit-learn", "joblib", "torch", "onnxruntime"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _align_split(
    records_by_id: dict[str, DatasetRecord],
    example_ids: Sequence[str],
) -> tuple[list[DatasetRecord], np.ndarray, list[str], list[str | None], list[str]]:
    recs = [records_by_id[i] for i in example_ids]
    label_types = [r.label_type.value for r in recs]
    y_sup = np.array(
        [1 if lt in SUPPORTED_LABEL_TYPES else 0 for lt in label_types], dtype=np.int64
    )
    gold_tools: list[str | None] = [
        r.target_tool if r.label_type.value in SUPPORTED_LABEL_TYPES else None for r in recs
    ]
    groups = [r.template_family_id or r.group_id for r in recs]
    return recs, y_sup, label_types, gold_tools, groups


def _raw_scores_for_sklearn_pipeline(
    pipe: Any,
    inputs: Any,
    score_kind: ScoreKind,
) -> np.ndarray:
    if score_kind == ScoreKind.DECISION_FUNCTION:
        return np.asarray(pipe.decision_function(inputs), dtype=np.float64)
    return np.asarray(pipe.predict_proba(inputs), dtype=np.float64)


def _score_base_model_raw(
    candidate: Phase9CandidateConfig,
    *,
    texts: Sequence[str],
    embeddings: np.ndarray | None,
    expected_labels: Sequence[str],
) -> tuple[np.ndarray, ScoreKind, str]:
    base_dir = Path(candidate.base_model_dir)
    expected_sk = ScoreKind(candidate.score_kind)

    if candidate.model_kind == "classical_sklearn":
        model, _meta = load_model_artifact(base_dir / "model.joblib")
        classes = list(model.classes_)
        if classes != list(expected_labels):
            raise PolicyError(f"Class ordering mismatch for {candidate.id}.")
        raw = _raw_scores_for_sklearn_pipeline(model.pipeline, list(texts), expected_sk)
        sk = model.score_kind() if callable(model.score_kind) else model.score_kind
        return raw, sk, sha256_file(base_dir / "model.joblib")

    if candidate.model_kind == "dense_sklearn":
        if embeddings is None:
            raise PolicyError(f"Dense model {candidate.id} requires embeddings.")
        model = DenseSklearnClassifier.load(base_dir / "model.joblib")
        if list(model.labels) != list(expected_labels):
            raise PolicyError(f"Class ordering mismatch for {candidate.id}.")
        out = model.score_matrix(embeddings)
        raw = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float64)
        sk = model.score_kind() if callable(model.score_kind) else model.score_kind
        return raw, sk, sha256_file(base_dir / "model.joblib")

    from toolselect.neural import NeuralToolClassifier

    if embeddings is None:
        raise PolicyError(f"Neural model {candidate.id} requires embeddings.")
    model = NeuralToolClassifier.load(base_dir / "model")
    if list(model.labels) != list(expected_labels):
        raise PolicyError(f"Class ordering mismatch for {candidate.id}.")
    raw = np.asarray(model.predict_logits(embeddings), dtype=np.float64)
    w_hash = sha256_file(base_dir / "model" / "weights.pt")
    m_hash = sha256_file(base_dir / "model" / "model_meta.json")
    combined = hashlib.sha256(f"{w_hash}:{m_hash}".encode("ascii")).hexdigest()
    return raw, ScoreKind.RAW_LOGIT, combined


def _compute_train_oof_raw_scores(
    candidate: Phase9CandidateConfig,
    *,
    train_records: Sequence[DatasetRecord],
    train_y_sup: np.ndarray,
    train_groups: Sequence[str],
    train_embeddings: np.ndarray | None,
    expected_labels: Sequence[str],
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Compute leak-free 5-fold group OOF raw scores for train supported rows.

    Non-supported rows are never seen by any fold model and are scored by the
    mean across the ``n_folds`` fold models so their score scale matches the
    4/5-sized supported OOF predictions.
    """
    n_total = len(train_records)
    n_classes = len(expected_labels)
    sup_idx = np.where(train_y_sup == 1)[0]
    ns_idx = np.where(train_y_sup == 0)[0]
    label_to_ci = {lbl: i for i, lbl in enumerate(expected_labels)}

    sup_recs = [train_records[int(i)] for i in sup_idx]
    sup_labels = [str(train_records[int(i)].target_tool) for i in sup_idx]
    fold_map = assign_group_kfold(
        sup_recs,
        n_folds=n_folds,
        seed=seed,
        include_template_families=True,
    )
    id_to_fold = {eid: fi for fi, eids in fold_map.items() for eid in eids}
    folds = [id_to_fold[r.example_id] for r in sup_recs]

    raw_out = np.zeros((n_total, n_classes), dtype=np.float64)
    ns_acc = np.zeros((len(ns_idx), n_classes), dtype=np.float64)
    base_dir = Path(candidate.base_model_dir)
    expected_sk = ScoreKind(candidate.score_kind)

    sup_texts = [train_records[int(i)].text for i in sup_idx]
    ns_texts = [train_records[int(i)].text for i in ns_idx]
    sup_embs = train_embeddings[sup_idx] if train_embeddings is not None else None
    ns_embs = train_embeddings[ns_idx] if train_embeddings is not None else None

    if candidate.model_kind == "classical_sklearn":
        base_model, _ = load_model_artifact(base_dir / "model.joblib")
        base_pipe = base_model.pipeline
        sup_y_idx = np.array([label_to_ci[lbl] for lbl in sup_labels], dtype=np.int64)

        for fold_idx in range(n_folds):
            val_local = np.array([f == fold_idx for f in folds], dtype=bool)
            fit_local = ~val_local
            fold_pipe = clone(base_pipe)
            x_fit = [sup_texts[j] for j in np.where(fit_local)[0]]
            x_val = [sup_texts[j] for j in np.where(val_local)[0]]
            fold_pipe.fit(x_fit, sup_y_idx[fit_local])
            val_raw = _raw_scores_for_sklearn_pipeline(fold_pipe, x_val, expected_sk)
            raw_out[sup_idx[val_local]] = val_raw
            ns_acc += _raw_scores_for_sklearn_pipeline(fold_pipe, ns_texts, expected_sk)
        raw_out[ns_idx] = ns_acc / float(n_folds)
        return raw_out

    if candidate.model_kind == "dense_sklearn":
        if sup_embs is None or ns_embs is None:
            raise PolicyError(f"Dense model {candidate.id} requires train embeddings.")
        base_model = DenseSklearnClassifier.load(base_dir / "model.joblib")
        for fold_idx in range(n_folds):
            val_local = np.array([f == fold_idx for f in folds], dtype=bool)
            fit_local = ~val_local
            fit_indices = np.where(fit_local)[0]
            fold_clf = DenseSklearnClassifier(base_model.config, labels=list(expected_labels))
            fold_clf.fit(sup_embs[fit_local], [sup_labels[int(j)] for j in fit_indices])
            val_out = fold_clf.score_matrix(sup_embs[val_local])
            val_raw = np.asarray(
                val_out[0] if isinstance(val_out, tuple) else val_out, dtype=np.float64
            )
            raw_out[sup_idx[val_local]] = val_raw
            ns_out = fold_clf.score_matrix(ns_embs)
            ns_acc += np.asarray(
                ns_out[0] if isinstance(ns_out, tuple) else ns_out, dtype=np.float64
            )
        raw_out[ns_idx] = ns_acc / float(n_folds)
        return raw_out

    # PyTorch neural candidate: retrain cloned NeuralModelConfig on each fold.
    from toolselect.neural import NeuralModelConfig, NeuralToolClassifier

    if sup_embs is None or ns_embs is None:
        raise PolicyError(f"Neural model {candidate.id} requires train embeddings.")

    meta = json.loads((base_dir / "model" / "model_meta.json").read_text(encoding="utf-8"))
    base_cfg_dict = dict(meta["config"])
    for fold_idx in range(n_folds):
        val_local = np.array([f == fold_idx for f in folds], dtype=bool)
        fit_local = ~val_local
        fold_cfg = dict(base_cfg_dict)
        fold_cfg["seed"] = int(base_cfg_dict.get("seed", 42)) + fold_idx
        clf = NeuralToolClassifier(
            NeuralModelConfig.model_validate(fold_cfg),
            labels=list(expected_labels),
        )
        fit_indices = np.where(fit_local)[0]
        inner_fold_map = assign_group_kfold(
            [sup_recs[int(j)] for j in fit_indices],
            n_folds=6,
            seed=int(fold_cfg["seed"]),
            include_template_families=True,
        )
        inner_val_ids = set(inner_fold_map[0])
        inner_val_mask = np.array(
            [sup_recs[int(j)].example_id in inner_val_ids for j in fit_indices],
            dtype=bool,
        )
        inner_tr_idx = fit_indices[~inner_val_mask]
        inner_va_idx = fit_indices[inner_val_mask]
        clf.fit(
            sup_embs[inner_tr_idx],
            [sup_labels[int(j)] for j in inner_tr_idx],
            x_val=sup_embs[inner_va_idx],
            y_val=[sup_labels[int(j)] for j in inner_va_idx],
            inner_split_info={"source": "phase9_oof_inner_group_6fold"},
        )
        raw_out[sup_idx[val_local]] = np.asarray(
            clf.predict_logits(sup_embs[val_local]), dtype=np.float64
        )
        ns_acc += np.asarray(clf.predict_logits(ns_embs), dtype=np.float64)
    raw_out[ns_idx] = ns_acc / float(n_folds)
    return raw_out


def run_phase9_suite(
    config_path: str | Path = DEFAULT_PHASE9_CONFIG_PATH,
    *,
    allow_policy: bool = False,
    authorization_reason: str | None = None,
) -> dict[str, Any]:
    """Execute the full reproducible Phase 9 OOD detection & decision-policy suite."""
    cfg = load_phase9_config(config_path)
    _enforce_policy_authorization(
        cfg.policy_split,
        allow_policy=allow_policy,
        authorization_reason=authorization_reason,
    )

    catalog = load_catalog(cfg.catalog_file)
    expected_labels = sorted(t.tool_id for t in catalog.tools)
    records = load_and_validate_dataset(
        cfg.dataset_file,
        catalog,
        expected_dataset_version="dataset-v1.3-draft",
    )
    dataset_hash = compute_dataset_hash(records)
    split_manifest = load_split_manifest(cfg.split_manifest_file)
    split_manifest_hash = split_manifest.content_hash()
    records_by_id = {r.example_id: r for r in records}
    needs_embeddings = bool(cfg.ood.use_minilm_similarity) or any(
        c.requires_embeddings for c in cfg.candidates
    )
    emb_cfg = None
    train_emb: np.ndarray | None = None
    dev_emb: np.ndarray | None = None
    policy_emb: np.ndarray | None = None
    if needs_embeddings:
        if (
            not cfg.embeddings_config_file
            or not cfg.train_cache_dir
            or not cfg.dev_cache_dir
            or not cfg.policy_cache_dir
        ):
            raise PolicyError(
                "embeddings_config_file and train/dev/policy cache dirs are required when "
                "use_minilm_similarity=true or any candidate requires_embeddings=true."
            )
        emb_cfg = load_embedding_config(cfg.embeddings_config_file)
        train_ids, train_emb, _train_emb_meta = load_cached_embeddings(
            cfg.train_cache_dir,
            expected_dataset_hash=dataset_hash,
            expected_catalog_hash=catalog.content_hash(),
            expected_split_manifest_hash=split_manifest_hash,
            expected_spec_hash=emb_cfg.spec_hash(),
            expected_example_ids=sorted(split_manifest.split_example_ids[cfg.train_split]),
        )
        dev_ids, dev_emb, _ = load_cached_embeddings(
            cfg.dev_cache_dir,
            expected_dataset_hash=dataset_hash,
            expected_catalog_hash=catalog.content_hash(),
            expected_split_manifest_hash=split_manifest_hash,
            expected_spec_hash=emb_cfg.spec_hash(),
            expected_example_ids=sorted(split_manifest.split_example_ids[cfg.dev_split]),
        )
        policy_ids, policy_emb, _ = load_cached_embeddings(
            cfg.policy_cache_dir,
            expected_dataset_hash=dataset_hash,
            expected_catalog_hash=catalog.content_hash(),
            expected_split_manifest_hash=split_manifest_hash,
            expected_spec_hash=emb_cfg.spec_hash(),
            expected_example_ids=sorted(split_manifest.split_example_ids[cfg.policy_split]),
        )
    else:
        train_ids = sorted(split_manifest.split_example_ids[cfg.train_split])
        dev_ids = sorted(split_manifest.split_example_ids[cfg.dev_split])
        policy_ids = sorted(split_manifest.split_example_ids[cfg.policy_split])

    train_recs, y_train_sup, train_lt, _train_gold, train_grp = _align_split(
        records_by_id, train_ids
    )
    dev_recs, y_dev_sup, _dev_lt, _dev_gold, dev_grp = _align_split(records_by_id, dev_ids)
    pol_recs, y_pol_sup, pol_lt, pol_gold, pol_grp = _align_split(records_by_id, policy_ids)

    # Fit shared train-only reference similarity index (sparse TF-IDF + MiniLM + centroids + KNN).
    t_idx_start = time.perf_counter()
    sup_mask_tr = y_train_sup == 1
    sup_tr_idx = np.where(sup_mask_tr)[0]
    ref_index = ReferenceSimilarityIndex.fit(
        texts=[train_recs[int(i)].text for i in sup_tr_idx],
        labels=[str(train_recs[int(i)].target_tool) for i in sup_tr_idx],
        group_ids=[train_grp[int(i)] for i in sup_tr_idx],
        classes=expected_labels,
        minilm_embeddings=(
            train_emb[sup_tr_idx]
            if (cfg.ood.use_minilm_similarity and train_emb is not None)
            else None
        ),
        use_sparse=cfg.ood.use_sparse_tfidf_similarity,
        use_minilm=cfg.ood.use_minilm_similarity,
        knn_k=cfg.ood.knn_k,
    )
    # Leave-one-group-out on train supported rows; standard transform on non-supported/dev/policy.
    train_sim, sim_names = ref_index.transform(
        texts=[r.text for r in train_recs],
        minilm_embeddings=train_emb,
        query_group_ids=train_grp,
        leave_one_group_out=True,
    )
    dev_sim, _ = ref_index.transform(
        texts=[r.text for r in dev_recs],
        minilm_embeddings=dev_emb,
        leave_one_group_out=False,
    )
    pol_sim, _ = ref_index.transform(
        texts=[r.text for r in pol_recs],
        minilm_embeddings=policy_emb,
        leave_one_group_out=False,
    )
    ref_index_fit_ms = (time.perf_counter() - t_idx_start) * 1000.0

    output_root = Path(cfg.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    comparison_entries: list[dict[str, Any]] = []
    rc_curves_for_svg: dict[str, list[dict[str, float]]] = {}

    for cand in cfg.candidates:
        t_cand_start = time.perf_counter()
        calibrator, _cal_labels, _cal_meta = load_calibrator_artifact(
            cand.calibrator_artifact,
            expected_dataset_hash=dataset_hash,
            expected_catalog_hash=catalog.content_hash(),
        )
        cal_sha256 = sha256_file(cand.calibrator_artifact)
        cal_temp = float(calibrator.params.get("temperature", 1.0))

        # 1) Leak-free OOF raw scores on train; frozen base-model raw scores on dev & policy.
        train_raw = _compute_train_oof_raw_scores(
            cand,
            train_records=train_recs,
            train_y_sup=y_train_sup,
            train_groups=train_grp,
            train_embeddings=train_emb,
            expected_labels=expected_labels,
            n_folds=cfg.ood.n_oof_folds,
            seed=cfg.ood.seed,
        )
        dev_raw, actual_sk, base_hash = _score_base_model_raw(
            cand,
            texts=[r.text for r in dev_recs],
            embeddings=dev_emb if cand.requires_embeddings else None,
            expected_labels=expected_labels,
        )
        pol_raw, _, _ = _score_base_model_raw(
            cand,
            texts=[r.text for r in pol_recs],
            embeddings=policy_emb if cand.requires_embeddings else None,
            expected_labels=expected_labels,
        )

        # 2) Verified Phase 8 calibrated probabilities (never refit).
        train_cal_probs = transform_scores(train_raw, calibrator)
        dev_cal_probs = transform_scores(dev_raw, calibrator)
        pol_cal_probs = transform_scores(pol_raw, calibrator)

        pol_preds = [expected_labels[int(i)] for i in np.argmax(pol_cal_probs, axis=1)]

        # 3) Uncertainty + similarity feature matrices.
        tr_unc, unc_names = compute_classifier_uncertainty_signals(
            raw_scores=train_raw,
            calibrated_probs=train_cal_probs,
            score_kind=actual_sk,
            temperature=cal_temp,
            energy_compatible=cand.energy_compatible,
        )
        dv_unc, _ = compute_classifier_uncertainty_signals(
            raw_scores=dev_raw,
            calibrated_probs=dev_cal_probs,
            score_kind=actual_sk,
            temperature=cal_temp,
            energy_compatible=cand.energy_compatible,
        )
        pl_unc, _ = compute_classifier_uncertainty_signals(
            raw_scores=pol_raw,
            calibrated_probs=pol_cal_probs,
            score_kind=actual_sk,
            temperature=cal_temp,
            energy_compatible=cand.energy_compatible,
        )

        tr_feat = np.column_stack([tr_unc, train_sim])
        dv_feat = np.column_stack([dv_unc, dev_sim])
        pl_feat = np.column_stack([pl_unc, pol_sim])
        feat_names = unc_names + sim_names

        # 4) Fit lightweight CPU-friendly OOD detectors strictly on train.
        t_fit_start = time.perf_counter()
        ood_bundle = fit_ood_bundle(
            train_features=tr_feat,
            feature_names=feat_names,
            y_train_supported=y_train_sup,
            train_label_types=train_lt,
            train_minilm_supported=(
                train_emb[sup_tr_idx]
                if (cfg.ood.use_minilm_similarity and train_emb is not None)
                else None
            ),
            seed=cfg.ood.seed,
        )
        detector_fit_ms = (time.perf_counter() - t_fit_start) * 1000.0

        dev_scores_by_sig = ood_bundle.score_all(dv_feat, minilm_embeddings=dev_emb)
        pol_scores_by_sig = ood_bundle.score_all(pl_feat, minilm_embeddings=policy_emb)

        # 5) Evaluate every signal/detector on dev (selection) and policy (threshold/eval).
        dev_ood_results: dict[str, Any] = {}
        pol_ood_results: dict[str, Any] = {}
        for sig_name in sorted(dev_scores_by_sig):
            dev_ood_results[sig_name] = compute_ood_metrics(
                y_dev_sup,
                dev_scores_by_sig[sig_name],
                n_bootstrap=cfg.policy.n_bootstrap,
                bootstrap_seed=cfg.policy.bootstrap_seed,
                group_ids=dev_grp,
            )
            pol_ood_results[sig_name] = compute_ood_metrics(
                y_pol_sup,
                pol_scores_by_sig[sig_name],
                n_bootstrap=cfg.policy.n_bootstrap,
                bootstrap_seed=cfg.policy.bootstrap_seed,
                group_ids=pol_grp,
            )

        # Select primary OOD signal STRICTLY using dev AUROC (not policy!).
        selected_signal = max(
            dev_ood_results.keys(),
            key=lambda k: (dev_ood_results[k]["auroc"], -dev_ood_results[k]["fpr_at_95_tpr"]),
        )

        # 6) Risk-coverage curves on policy (primary signal vs max_calibrated_prob baseline).
        rc_primary = compute_risk_coverage_curve(
            y_supported=y_pol_sup,
            gold_tools=pol_gold,
            pred_tools=pol_preds,
            scores=pol_scores_by_sig[selected_signal],
        )
        rc_conf_baseline = compute_risk_coverage_curve(
            y_supported=y_pol_sup,
            gold_tools=pol_gold,
            pred_tools=pol_preds,
            scores=pol_scores_by_sig["max_calibrated_prob"],
        )

        # 7) Policy threshold selection on policy split (with 5-fold group cross-fit).
        chosen_thresholds, cf_metrics, tuned_metrics = cross_fit_policy_thresholds(
            y_supported=y_pol_sup,
            gold_tools=pol_gold,
            pred_tools=pol_preds,
            cal_probs=pol_cal_probs,
            ood_scores=pol_scores_by_sig[selected_signal],
            primary_ood_signal=selected_signal,
            group_ids=pol_grp,
            label_types=pol_lt,
            max_far=cfg.policy.default_max_unsupported_far,
            min_confidence_threshold=0.0,
            clarify_margin_threshold=0.10,
            conservative_missing_args=cfg.policy.conservative_missing_args,
            n_folds=cfg.policy.n_cross_fit_folds,
            seed=cfg.policy.seed,
        )
        # Also evaluate simple max_calibrated_prob-only baseline at same max_far.
        conf_thresholds, conf_cf, conf_tuned = cross_fit_policy_thresholds(
            y_supported=y_pol_sup,
            gold_tools=pol_gold,
            pred_tools=pol_preds,
            cal_probs=pol_cal_probs,
            ood_scores=pol_scores_by_sig["max_calibrated_prob"],
            primary_ood_signal="max_calibrated_prob",
            group_ids=pol_grp,
            label_types=pol_lt,
            max_far=cfg.policy.default_max_unsupported_far,
            min_confidence_threshold=0.0,
            clarify_margin_threshold=0.10,
            conservative_missing_args=cfg.policy.conservative_missing_args,
            n_folds=cfg.policy.n_cross_fit_folds,
            seed=cfg.policy.seed,
        )

        cat_diag_pol = compute_category_ood_diagnostics(
            pol_lt,
            pol_scores_by_sig[selected_signal],
            chosen_thresholds.ood_threshold,
        )

        # Non-supported subtype separability diagnostic (honest check!).
        ns_pol_idx = np.where(y_pol_sup == 0)[0]
        ns_preds, _ = ood_bundle.predict_nonsup_subtype(pl_feat[ns_pol_idx])
        nonsup_subtype_diag: dict[str, Any] = {"available": False}
        if ns_preds is not None:
            ns_gold = [pol_lt[int(i)] for i in ns_pol_idx]
            nonsup_subtype_diag = {
                "available": True,
                "n_non_supported_policy": len(ns_gold),
                "accuracy": round(float(accuracy_score(ns_gold, ns_preds)), 6),
                "macro_f1": round(
                    float(f1_score(ns_gold, ns_preds, average="macro", zero_division=0)), 6
                ),
            }

        cand_out = output_root / cand.id
        cand_out.mkdir(parents=True, exist_ok=True)
        svg_path = render_risk_coverage_svg(
            title=f"Phase 9 Risk-Coverage (policy) — {cand.id}",
            curves_by_label={
                f"{selected_signal} (AURC={rc_primary['aurc']:.3f})": rc_primary["curve"],
                f"max_calibrated_prob (AURC={rc_conf_baseline['aurc']:.3f})": rc_conf_baseline[
                    "curve"
                ],
            },
            output_path=cand_out / "risk_coverage.svg",
        )
        rc_curves_for_svg[f"{cand.id}:{selected_signal} ({rc_primary['aurc']:.3f})"] = rc_primary[
            "curve"
        ]

        total_ms = (time.perf_counter() - t_cand_start) * 1000.0
        metadata = {
            "candidate_id": cand.id,
            "model_kind": cand.model_kind,
            "base_model_dir": cand.base_model_dir,
            "base_model_hash": base_hash,
            "calibrator_artifact": cand.calibrator_artifact,
            "calibrator_method": calibrator.method.value,
            "calibrator_sha256": cal_sha256,
            "calibrator_internal_checksum": json.loads(
                Path(cand.calibrator_artifact).read_text(encoding="utf-8")
            ).get("artifact_checksum"),
            "score_kind": actual_sk.value,
            "requires_embeddings": cand.requires_embeddings,
            "energy_compatible": cand.energy_compatible,
            "dataset_version": "dataset-v1.3-draft",
            "dataset_hash": dataset_hash,
            "catalog_version": catalog.catalog_version,
            "catalog_hash": catalog.content_hash(),
            "split_manifest_hash": split_manifest_hash,
            "encoder_spec_hash": emb_cfg.spec_hash() if emb_cfg is not None else None,
            "classes": expected_labels,
            "feature_names": list(feat_names),
            "selected_primary_ood_signal": selected_signal,
            "selection_criterion": "dev_auroc_then_neg_fpr95 (policy never used to pick signal)",
            "thresholds": chosen_thresholds.to_dict(),
            "confidence_baseline_thresholds": conf_thresholds.to_dict(),
            "policy_cross_fit_metrics": cf_metrics,
            "policy_tuned_metrics": tuned_metrics,
            "confidence_baseline_cross_fit_metrics": conf_cf,
            "confidence_baseline_tuned_metrics": conf_tuned,
            "risk_coverage_primary": {
                "aurc": rc_primary["aurc"],
                "risk_at_coverage": rc_primary["risk_at_coverage"],
            },
            "risk_coverage_conf_baseline": {
                "aurc": rc_conf_baseline["aurc"],
                "risk_at_coverage": rc_conf_baseline["risk_at_coverage"],
            },
            "dev_ood_results": dev_ood_results,
            "policy_ood_results": pol_ood_results,
            "policy_category_diagnostics": cat_diag_pol,
            "nonsup_subtype_diagnostic": nonsup_subtype_diag,
            "timings_ms": {
                "ref_index_fit_ms": round(ref_index_fit_ms, 2),
                "detector_fit_ms": round(detector_fit_ms, 2),
                "total_candidate_ms": round(total_ms, 2),
            },
            "risk_coverage_svg": str(svg_path),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "authorization_reason": authorization_reason,
            "dependency_versions": _dependency_versions(),
            "sealed_splits_untouched": list(cfg.sealed_splits),
        }
        policy_path = save_policy_artifact(
            output_dir=cand_out,
            metadata=metadata,
            ood_bundle=ood_bundle,
            ref_index=ref_index,
        )

        comparison_entries.append(
            {
                "id": cand.id,
                "model_kind": cand.model_kind,
                "requires_embeddings": cand.requires_embeddings,
                "selected_primary_ood_signal": selected_signal,
                "dev_auroc": dev_ood_results[selected_signal]["auroc"],
                "dev_fpr95": dev_ood_results[selected_signal]["fpr_at_95_tpr"],
                "policy_auroc": pol_ood_results[selected_signal]["auroc"],
                "policy_auroc_ci95": [
                    pol_ood_results[selected_signal]["auroc_ci95_low"],
                    pol_ood_results[selected_signal]["auroc_ci95_high"],
                ],
                "policy_auprc_ood": pol_ood_results[selected_signal]["auprc_ood"],
                "policy_fpr95": pol_ood_results[selected_signal]["fpr_at_95_tpr"],
                "conf_baseline_policy_auroc": pol_ood_results["max_calibrated_prob"]["auroc"],
                "conf_baseline_policy_fpr95": pol_ood_results["max_calibrated_prob"][
                    "fpr_at_95_tpr"
                ],
                "aurc_primary": rc_primary["aurc"],
                "aurc_conf_baseline": rc_conf_baseline["aurc"],
                "ood_threshold": chosen_thresholds.ood_threshold,
                "cross_fit_supported_coverage": cf_metrics["supported_coverage"],
                "cross_fit_selective_accuracy": cf_metrics["selective_accuracy"],
                "cross_fit_far": cf_metrics["unsupported_acceptance_rate_far"],
                "tuned_supported_coverage": tuned_metrics["supported_coverage"],
                "tuned_selective_accuracy": tuned_metrics["selective_accuracy"],
                "tuned_far": tuned_metrics["unsupported_acceptance_rate_far"],
                "nonsup_subtype_macro_f1": nonsup_subtype_diag.get("macro_f1"),
                "detector_fit_ms": round(detector_fit_ms, 2),
                "policy_artifact": str(policy_path),
            }
        )

    render_risk_coverage_svg(
        title="Phase 9 Risk-Coverage Comparison (policy split)",
        curves_by_label=rc_curves_for_svg,
        output_path=output_root / "risk_coverage_comparison.svg",
    )

    summary = {
        "schema_version": PHASE9_COMPARISON_SCHEMA_VERSION,
        "suite_name": cfg.suite_name,
        "dataset_version": "dataset-v1.3-draft",
        "dataset_hash": dataset_hash,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.content_hash(),
        "split_manifest_hash": split_manifest_hash,
        "split_counts": {
            "train": {"total": len(train_recs), "supported": int(np.sum(y_train_sup == 1))},
            "dev": {"total": len(dev_recs), "supported": int(np.sum(y_dev_sup == 1))},
            "policy": {"total": len(pol_recs), "supported": int(np.sum(y_pol_sup == 1))},
            "train_non_supported_counts": dict(sorted(Counter(train_lt).items())),
            "policy_non_supported_counts": dict(sorted(Counter(pol_lt).items())),
        },
        "sealed_splits_untouched": list(cfg.sealed_splits),
        "candidates": comparison_entries,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    comp_path = output_root / "phase9_comparison.json"
    comp_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def predict_with_policy(
    *,
    policy_artifact: str | Path,
    text: str,
    embeddings_config_path: str | Path = "configs/embeddings_minilm_l6_v2.yaml",
    local_files_only: bool = True,
    top_k: int = 3,
    encoder: FrozenMiniLMEncoder | None = None,
) -> RoutingDecision:
    """Run live offline inference from raw text through Phase 8 calibrator + Phase 9 policy."""
    if not text or not text.strip():
        raise PolicyError("Input text must be non-empty.")
    meta, thresholds, ood_bundle, ref_index = load_policy_artifact(policy_artifact)
    calibrator, _cal_labels, _cal_meta = load_calibrator_artifact(
        meta["calibrator_artifact"],
        expected_dataset_hash=meta["dataset_hash"],
        expected_catalog_hash=meta["catalog_hash"],
    )
    classes = list(meta["classes"])
    needs_emb = bool(ref_index.minilm_train_matrix is not None) or bool(meta["requires_embeddings"])
    emb: np.ndarray | None = None
    if needs_emb:
        enc = encoder
        if enc is None:
            emb_cfg = load_embedding_config(embeddings_config_path)
            if local_files_only:
                emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
            enc = FrozenMiniLMEncoder(emb_cfg)
        emb = enc.encode_texts([text])

    cand = Phase9CandidateConfig(
        id=meta["candidate_id"],
        base_model_dir=meta["base_model_dir"],
        calibrator_artifact=meta["calibrator_artifact"],
        model_kind=meta["model_kind"],
        score_kind=meta["score_kind"],
        requires_embeddings=bool(meta["requires_embeddings"]),
        energy_compatible=bool(meta["energy_compatible"]),
        rationale="loaded from policy artifact",
    )
    raw, actual_sk, _ = _score_base_model_raw(
        cand,
        texts=[text],
        embeddings=emb,
        expected_labels=classes,
    )
    cal_probs = transform_scores(raw, calibrator)
    unc, _ = compute_classifier_uncertainty_signals(
        raw_scores=raw,
        calibrated_probs=cal_probs,
        score_kind=actual_sk,
        temperature=float(calibrator.params.get("temperature", 1.0)),
        energy_compatible=bool(meta["energy_compatible"]),
    )
    sim, _ = ref_index.transform(texts=[text], minilm_embeddings=emb, leave_one_group_out=False)
    feat = np.column_stack([unc, sim])
    score_map = ood_bundle.score_all(feat, minilm_embeddings=emb)
    scalar_scores = {k: float(v[0]) for k, v in score_map.items()}
    return decide_single(
        calibrated_probs=cal_probs[0],
        raw_scores=raw[0],
        score_kind=actual_sk.value,
        classes=classes,
        ood_scores=scalar_scores,
        thresholds=thresholds,
        model_version=f"{meta['candidate_id']}+{meta['calibrator_method']}",
        policy_version=f"phase9_v1_{meta['artifact_sha256'][:8]}",
        top_k=top_k,
    )


def benchmark_policy(
    *,
    policy_artifact: str | Path,
    sample_text: str = "Find all overdue invoices for Acme Corp",
    embeddings_config_path: str | Path = "configs/embeddings_minilm_l6_v2.yaml",
    local_files_only: bool = True,
    n_warmup: int = 5,
    n_runs: int = 30,
) -> dict[str, Any]:
    """Measure live end-to-end single-request latency and RSS for a Phase 9 policy artifact."""
    meta, _thresholds, _ood_bundle, ref_index = load_policy_artifact(policy_artifact)
    needs_emb = bool(ref_index.minilm_train_matrix is not None) or bool(meta["requires_embeddings"])
    enc = None
    if needs_emb:
        emb_cfg = load_embedding_config(embeddings_config_path)
        if local_files_only:
            emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
        enc = FrozenMiniLMEncoder(emb_cfg)

    for _ in range(n_warmup):
        predict_with_policy(
            policy_artifact=policy_artifact,
            text=sample_text,
            encoder=enc,
            local_files_only=local_files_only,
        )

    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predict_with_policy(
            policy_artifact=policy_artifact,
            text=sample_text,
            encoder=enc,
            local_files_only=local_files_only,
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    art_dir = Path(policy_artifact).parent
    total_bytes = sum(f.stat().st_size for f in art_dir.iterdir() if f.is_file())
    rss_mib, _peak_mib, _rss_src = _measure_process_rss_mib()
    return {
        "candidate_id": meta["candidate_id"],
        "selected_primary_ood_signal": meta["selected_primary_ood_signal"],
        "uses_minilm_encoder": needs_emb,
        "n_runs": n_runs,
        "latency_mean_ms": round(float(np.mean(times_ms)), 3),
        "latency_p50_ms": round(float(np.percentile(times_ms, 50.0)), 3),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95.0)), 3),
        "artifact_dir_bytes": int(total_bytes),
        "process_rss_mib": round(float(rss_mib), 2),
    }
