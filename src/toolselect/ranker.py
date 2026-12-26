"""Learned query-tool pairwise ranking models and unseen-tool holdout utilities (Phase 10).

Design invariants:
- Description-only features (``DESC_ONLY_FEATURE_NAMES``) contain NO tool identities,
  NO sample-derived prototypes, and NO closed-set classifier outputs — they generalize
  cleanly to held-out unseen tools and newly registered dynamic catalog tools.
- Optional classifier features (``CLF_FEATURE_NAMES``) are strictly restricted to
  known-tool rankers and must come from leak-free out-of-fold predictions on ``train``.
- Ranking scores are NOT calibrated probabilities and must NOT be fed into Phase 9
  probability thresholds directly.
- Every saved ranker records feature names, model family, representation strategy,
  catalog/dataset/encoder hashes, and SHA-256 checksums.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from toolselect.catalog import ToolCatalog, ToolDefinition, ToolOperation
from toolselect.retrieval import (
    RetrievalError,
    RetrievalIndex,
    _minmax_norm,
    _rank_scores,
    canonical_json_sha256,
    sha256_file,
    tokenize_text,
)

RANKER_SCHEMA_VERSION: Final[str] = "1.0.0"
RANKER_MANIFEST_FILENAME: Final[str] = "ranker.json"
RANKER_MODEL_FILENAME: Final[str] = "ranker_model.joblib"

DESC_ONLY_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "bm25_score",
    "tfidf_word_score",
    "tfidf_char_score",
    "minilm_cosine_sim",
    "rrf_score",
    "norm_bm25_score",
    "norm_tfidf_score",
    "norm_minilm_score",
    "gap_bm25_to_top1",
    "gap_tfidf_to_top1",
    "gap_minilm_to_top1",
    "rank_bm25_inv",
    "rank_tfidf_inv",
    "rank_minilm_inv",
    "rank_rrf_inv",
    "tool_id_token_overlap",
    "name_token_overlap",
    "domain_token_overlap",
    "capability_token_overlap",
    "param_name_overlap",
    "enum_value_match",
    "operation_read_hint_match",
    "operation_write_hint_match",
    "limitation_overlap_penalty",
)

CLF_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "clf_prob",
    "clf_rank_inv",
    "clf_is_available",
)

FULL_FEATURE_NAMES: Final[tuple[str, ...]] = DESC_ONLY_FEATURE_NAMES + CLF_FEATURE_NAMES

_READ_HINTS: Final[frozenset[str]] = frozenset(
    {
        "get",
        "show",
        "list",
        "find",
        "search",
        "lookup",
        "check",
        "status",
        "view",
        "fetch",
        "summarize",
        "summary",
        "read",
        "track",
        "inspect",
        "what",
        "which",
        "did",
        "has",
    }
)
_WRITE_HINTS: Final[frozenset[str]] = frozenset(
    {
        "create",
        "send",
        "draft",
        "cancel",
        "refund",
        "update",
        "assign",
        "escalate",
        "archive",
        "delete",
        "remove",
        "flag",
        "submit",
        "schedule",
        "post",
        "add",
        "close",
        "reopen",
        "set",
        "mark",
    }
)
_NEGATED_SEND_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:do not|don't|dont|never|not yet|hold off)\s+\w*\s*"
    r"(?:send|email|cancel|delete|archive)\b",
    re.IGNORECASE,
)


def _rank_inv_map(tool_ids: Sequence[str], scores: np.ndarray) -> dict[str, float]:
    ranked = _rank_scores(tool_ids, scores)
    return {tid: 1.0 / float(rank_idx) for rank_idx, (tid, _sc) in enumerate(ranked, start=1)}


@dataclass(frozen=True)
class ToolLexicalMetadata:
    """Precomputed token sets for fast pairwise schema/capability feature extraction."""

    tool_id: str
    operation: ToolOperation
    id_tokens: frozenset[str]
    name_tokens: frozenset[str]
    domain_tokens: frozenset[str]
    capability_tokens: frozenset[str]
    param_tokens: frozenset[str]
    limitation_tokens: frozenset[str]
    enum_values: tuple[str, ...]
    confused_with: tuple[str, ...]


def precompute_tool_metadata(
    catalog: ToolCatalog,
    tool_ids: Sequence[str],
) -> dict[str, ToolLexicalMetadata]:
    """Build fast lookup metadata aligned to indexed ``tool_ids``."""
    out: dict[str, ToolLexicalMetadata] = {}
    for tid in tool_ids:
        tool: ToolDefinition | None = catalog.find_tool(tid)
        if tool is None:
            continue
        id_toks = frozenset(tokenize_text(tool.tool_id.replace(".", " ").replace("_", " ")))
        name_toks = frozenset(tokenize_text(tool.name))
        domain_toks = frozenset(tokenize_text(tool.domain))
        cap_toks = frozenset(tokenize_text(" ".join(tool.capabilities)))
        param_toks = frozenset(
            tokenize_text(
                " ".join(
                    f"{pname.replace('_', ' ')} {ps.description}"
                    for pname, ps in tool.input_schema.properties.items()
                )
            )
        )
        lim_toks = frozenset(tokenize_text(" ".join(tool.limitations)))
        enums: list[str] = []
        for ps in tool.input_schema.properties.values():
            if ps.enum:
                for val in ps.enum:
                    sval = str(val).strip().lower()
                    if len(sval) >= 2:
                        enums.append(sval)
        out[tid] = ToolLexicalMetadata(
            tool_id=tid,
            operation=tool.operation,
            id_tokens=id_toks,
            name_tokens=name_toks,
            domain_tokens=domain_toks,
            capability_tokens=cap_toks,
            param_tokens=param_toks,
            limitation_tokens=lim_toks,
            enum_values=tuple(enums),
            confused_with=tuple(tool.confused_with),
        )
    return out


def compute_pair_feature_matrix(
    *,
    query: str,
    candidate_tool_ids: Sequence[str],
    index: RetrievalIndex,
    tool_meta: dict[str, ToolLexicalMetadata],
    bm25_scores: np.ndarray,
    tfidf_word_scores: np.ndarray,
    tfidf_char_scores: np.ndarray,
    minilm_scores: np.ndarray | None,
    rrf_scores: np.ndarray,
    include_clf_features: bool = False,
    clf_probs_by_tool: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute pairwise feature matrix ``(C, F)`` for one query and its candidate tools."""
    id_to_idx = {tid: i for i, tid in enumerate(index.tool_ids)}
    tfidf_wc = 0.55 * tfidf_word_scores + 0.45 * tfidf_char_scores
    dense_vec = (
        minilm_scores
        if minilm_scores is not None
        else np.zeros(len(index.tool_ids), dtype=np.float32)
    )

    norm_bm25 = _minmax_norm(bm25_scores)
    norm_tfidf = _minmax_norm(tfidf_wc)
    norm_dense = _minmax_norm(dense_vec)

    top_bm25 = float(np.max(bm25_scores)) if bm25_scores.size else 0.0
    top_tfidf = float(np.max(tfidf_wc)) if tfidf_wc.size else 0.0
    top_dense = float(np.max(dense_vec)) if dense_vec.size else 0.0

    r_bm25 = _rank_inv_map(index.tool_ids, bm25_scores)
    r_tfidf = _rank_inv_map(index.tool_ids, tfidf_wc)
    r_dense = _rank_inv_map(index.tool_ids, dense_vec)
    r_rrf = _rank_inv_map(index.tool_ids, rrf_scores)

    q_toks = set(tokenize_text(query))
    q_denom = max(float(len(q_toks)), 1.0)
    q_lower = query.lower()
    has_read_hint = bool(q_toks & _READ_HINTS)
    has_write_hint = bool(q_toks & _WRITE_HINTS)
    if _NEGATED_SEND_RE.search(q_lower):
        has_write_hint = False

    clf_rank_map: dict[str, float] = {}
    if include_clf_features and clf_probs_by_tool:
        sorted_clf = sorted(clf_probs_by_tool.items(), key=lambda kv: (-kv[1], kv[0]))
        clf_rank_map = {
            tid: 1.0 / float(r_idx) for r_idx, (tid, _p) in enumerate(sorted_clf, start=1)
        }

    n_feats = len(FULL_FEATURE_NAMES) if include_clf_features else len(DESC_ONLY_FEATURE_NAMES)
    mat = np.zeros((len(candidate_tool_ids), n_feats), dtype=np.float32)

    for row_i, tid in enumerate(candidate_tool_ids):
        col = id_to_idx[tid]
        meta = tool_meta.get(tid)
        id_ov = len(q_toks & meta.id_tokens) / max(len(meta.id_tokens), 1) if meta else 0.0
        name_ov = len(q_toks & meta.name_tokens) / max(len(meta.name_tokens), 1) if meta else 0.0
        dom_ov = 1.0 if (meta and (q_toks & meta.domain_tokens)) else 0.0
        cap_ov = len(q_toks & meta.capability_tokens) / q_denom if meta else 0.0
        param_ov = len(q_toks & meta.param_tokens) / q_denom if meta else 0.0
        enum_hit = 1.0 if (meta and any(ev in q_lower for ev in meta.enum_values)) else 0.0
        read_match = (
            1.0 if (meta and has_read_hint and meta.operation is ToolOperation.READ) else 0.0
        )
        write_match = (
            1.0 if (meta and has_write_hint and meta.operation is ToolOperation.WRITE) else 0.0
        )
        lim_ov = len(q_toks & meta.limitation_tokens) / q_denom if meta else 0.0

        b_sc = float(bm25_scores[col])
        tw_sc = float(tfidf_word_scores[col])
        tc_sc = float(tfidf_char_scores[col])
        d_sc = float(dense_vec[col])
        rrf_sc = float(rrf_scores[col])
        twc_sc = float(tfidf_wc[col])

        base_row = [
            b_sc,
            tw_sc,
            tc_sc,
            d_sc,
            rrf_sc,
            float(norm_bm25[col]),
            float(norm_tfidf[col]),
            float(norm_dense[col]),
            b_sc - top_bm25,
            twc_sc - top_tfidf,
            d_sc - top_dense,
            r_bm25[tid],
            r_tfidf[tid],
            r_dense[tid],
            r_rrf[tid],
            id_ov,
            name_ov,
            dom_ov,
            cap_ov,
            param_ov,
            enum_hit,
            read_match,
            write_match,
            lim_ov,
        ]
        if include_clf_features:
            if clf_probs_by_tool is not None and tid in clf_probs_by_tool:
                base_row.extend([float(clf_probs_by_tool[tid]), clf_rank_map.get(tid, 0.0), 1.0])
            else:
                base_row.extend([0.0, 0.0, 0.0])
        mat[row_i] = np.asarray(base_row, dtype=np.float32)

    return mat


def build_training_pairs(
    *,
    queries: Sequence[str],
    target_tools: Sequence[str],
    groups: Sequence[str],
    index: RetrievalIndex,
    tool_meta: dict[str, ToolLexicalMetadata],
    bm25_mat: np.ndarray,
    tfidf_word_mat: np.ndarray,
    tfidf_char_mat: np.ndarray,
    minilm_mat: np.ndarray | None,
    rrf_mat: np.ndarray,
    allowed_tool_ids: set[str] | None = None,
    max_hard_negatives: int = 6,
    include_clf_features: bool = False,
    clf_probs_matrix: np.ndarray | None = None,
    clf_classes: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
    """Generate positive and hard-negative query-tool training pairs.

    Hard negatives combine:
    1. Catalog-declared ``confused_with`` tools (when allowed/indexed).
    2. Top-ranked non-target tools from the RRF candidate retriever.

    Returns ``(X, y, pair_groups, pair_keys)`` where ``pair_keys`` holds
    ``(target_or_cand_tool_id, is_pos)`` strings for leakage auditing.
    """
    allowed = allowed_tool_ids if allowed_tool_ids is not None else set(index.tool_ids)
    indexed_set = set(index.tool_ids)
    pool_tools = sorted(allowed & indexed_set)

    x_chunks: list[np.ndarray] = []
    y_chunks: list[int] = []
    g_chunks: list[str] = []
    pair_keys: list[tuple[str, str]] = []

    for i, (q, target, grp) in enumerate(zip(queries, target_tools, groups, strict=True)):
        if target not in allowed or target not in indexed_set:
            continue

        negatives: list[str] = []
        seen_neg: set[str] = {target}

        meta = tool_meta.get(target)
        if meta is not None:
            for cid in meta.confused_with:
                if cid in allowed and cid in indexed_set and cid not in seen_neg:
                    negatives.append(cid)
                    seen_neg.add(cid)
                    if len(negatives) >= max_hard_negatives:
                        break

        if len(negatives) < max_hard_negatives:
            ranked_rrf = _rank_scores(index.tool_ids, rrf_mat[i])
            for tid, _sc in ranked_rrf:
                if tid in allowed and tid not in seen_neg:
                    negatives.append(tid)
                    seen_neg.add(tid)
                    if len(negatives) >= max_hard_negatives:
                        break

        if not negatives:
            for tid in pool_tools:
                if tid not in seen_neg:
                    negatives.append(tid)
                    break

        candidates = [target, *negatives]
        clf_map: dict[str, float] | None = None
        if include_clf_features and clf_probs_matrix is not None and clf_classes is not None:
            clf_map = {str(cls): float(clf_probs_matrix[i, j]) for j, cls in enumerate(clf_classes)}

        feats = compute_pair_feature_matrix(
            query=q,
            candidate_tool_ids=candidates,
            index=index,
            tool_meta=tool_meta,
            bm25_scores=bm25_mat[i],
            tfidf_word_scores=tfidf_word_mat[i],
            tfidf_char_scores=tfidf_char_mat[i],
            minilm_scores=minilm_mat[i] if minilm_mat is not None else None,
            rrf_scores=rrf_mat[i],
            include_clf_features=include_clf_features,
            clf_probs_by_tool=clf_map,
        )
        x_chunks.append(feats)
        y_chunks.extend([1] + [0] * len(negatives))
        g_chunks.extend([grp] * len(candidates))
        pair_keys.append((target, "pos"))
        for nid in negatives:
            pair_keys.append((nid, "neg"))

    if not x_chunks:
        raise RetrievalError("No valid training pairs could be generated.")
    return (
        np.vstack(x_chunks).astype(np.float32),
        np.asarray(y_chunks, dtype=np.int32),
        np.asarray(g_chunks),
        pair_keys,
    )


def build_ranker_estimator(family: str, *, seed: int = 42) -> Any:
    """Create a lightweight CPU-friendly ranking estimator."""
    fam = family.lower()
    if fam == "rank_lr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if fam == "rank_ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0, random_state=seed)),
            ]
        )
    if fam == "rank_hgb":
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_depth=4,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )
    raise RetrievalError(
        f"Unknown ranker family {family!r}. Supported: 'rank_lr', 'rank_ridge', 'rank_hgb'."
    )


def predict_ranker_scores(estimator: Any, x: np.ndarray) -> np.ndarray:
    """Return uncalibrated continuous ranking scores (higher = more relevant)."""
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(x), dtype=np.float32).ravel()
        return scores
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(x), dtype=np.float32)
        if probs.ndim == 2 and probs.shape[1] == 2:
            return probs[:, 1]
    return np.asarray(estimator.predict(x), dtype=np.float32).ravel()


def score_queries_with_ranker(
    *,
    estimator: Any,
    queries: Sequence[str],
    index: RetrievalIndex,
    tool_meta: dict[str, ToolLexicalMetadata],
    bm25_mat: np.ndarray,
    tfidf_word_mat: np.ndarray,
    tfidf_char_mat: np.ndarray,
    minilm_mat: np.ndarray | None,
    rrf_mat: np.ndarray,
    candidate_k: int | None = None,
    include_clf_features: bool = False,
    clf_probs_matrix: np.ndarray | None = None,
    clf_classes: Sequence[str] | None = None,
) -> np.ndarray:
    """Score every query over top-K RRF candidates (or all indexed tools).

    Tools outside the candidate shortlist receive ``-inf`` so reranking strictly
    reflects the candidate-generation ceiling.
    """
    n_q = len(queries)
    n_t = len(index.tool_ids)
    id_to_col = {tid: j for j, tid in enumerate(index.tool_ids)}
    out = np.full((n_q, n_t), -1e9, dtype=np.float32)

    for i, q in enumerate(queries):
        if candidate_k is not None and candidate_k < n_t:
            cands = [
                tid for tid, _sc in _rank_scores(index.tool_ids, rrf_mat[i], top_k=candidate_k)
            ]
        else:
            cands = list(index.tool_ids)

        clf_map: dict[str, float] | None = None
        if include_clf_features and clf_probs_matrix is not None and clf_classes is not None:
            clf_map = {str(cls): float(clf_probs_matrix[i, j]) for j, cls in enumerate(clf_classes)}

        feats = compute_pair_feature_matrix(
            query=q,
            candidate_tool_ids=cands,
            index=index,
            tool_meta=tool_meta,
            bm25_scores=bm25_mat[i],
            tfidf_word_scores=tfidf_word_mat[i],
            tfidf_char_scores=tfidf_char_mat[i],
            minilm_scores=minilm_mat[i] if minilm_mat is not None else None,
            rrf_scores=rrf_mat[i],
            include_clf_features=include_clf_features,
            clf_probs_by_tool=clf_map,
        )
        scores = predict_ranker_scores(estimator, feats)
        for tid, sc in zip(cands, scores, strict=True):
            out[i, id_to_col[tid]] = float(sc)
    return out


def build_unseen_tool_folds(
    catalog: ToolCatalog,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Build deterministic stratified tool-level holdout folds.

    Each fold holds out approximately one tool per domain (6 unseen tools per fold
    for a 30-tool / 6-domain catalog with ``n_folds=5``).
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2.")
    rng = np.random.default_rng(seed)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    by_domain: dict[str, list[str]] = {}
    for tool in sorted(catalog.tools, key=lambda t: t.tool_id):
        by_domain.setdefault(tool.domain, []).append(tool.tool_id)

    for dom in sorted(by_domain):
        tools = list(by_domain[dom])
        rng.shuffle(tools)
        for idx, tid in enumerate(tools):
            folds[idx % n_folds].append(tid)
    return [sorted(f) for f in folds]


def save_ranker_artifact(
    estimator: Any,
    out_dir: str | Path,
    *,
    ranker_name: str,
    family: str,
    feature_names: Sequence[str],
    include_clf_features: bool,
    representation_strategy: str,
    catalog_hash: str,
    dataset_hash: str,
    encoder_spec_hash: str | None,
    seed: int,
    training_summary: dict[str, Any],
) -> dict[str, Any]:
    """Persist a trained ranker model with SHA-256 checksums and compatibility metadata."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    model_path = target / RANKER_MODEL_FILENAME
    manifest_path = target / RANKER_MANIFEST_FILENAME
    joblib.dump(estimator, model_path, compress=3)

    manifest: dict[str, Any] = {
        "schema_version": RANKER_SCHEMA_VERSION,
        "ranker_name": ranker_name,
        "family": family,
        "feature_names": list(feature_names),
        "include_clf_features": bool(include_clf_features),
        "representation_strategy": representation_strategy,
        "catalog_hash": catalog_hash,
        "dataset_hash": dataset_hash,
        "encoder_spec_hash": encoder_spec_hash,
        "seed": int(seed),
        "training_summary": training_summary,
        "model_filename": RANKER_MODEL_FILENAME,
        "model_sha256": sha256_file(model_path),
        "scores_are_probabilities": False,
        "execution_authorized": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    manifest["manifest_checksum"] = canonical_json_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_checksum"}
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_ranker_artifact(
    ranker_dir: str | Path,
    *,
    expected_catalog_hash: str | None = None,
    expected_encoder_spec_hash: str | None = None,
    expected_strategy: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load and strictly verify a saved ranker artifact."""
    target = Path(ranker_dir)
    manifest_path = target / RANKER_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RetrievalError(f"Ranker manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrievalError(f"Corrupted ranker manifest {manifest_path}: {exc}") from exc

    if manifest.get("schema_version") != RANKER_SCHEMA_VERSION:
        raise RetrievalError(
            f"Unsupported ranker schema_version {manifest.get('schema_version')!r}; "
            f"expected {RANKER_SCHEMA_VERSION!r}."
        )
    saved_ck = manifest.get("manifest_checksum")
    calc_ck = canonical_json_sha256({k: v for k, v in manifest.items() if k != "manifest_checksum"})
    if saved_ck != calc_ck:
        raise RetrievalError(
            f"Ranker manifest checksum mismatch in {manifest_path}: "
            f"expected {saved_ck}, got {calc_ck}."
        )
    if expected_catalog_hash is not None and manifest.get("catalog_hash") != expected_catalog_hash:
        raise RetrievalError(
            f"Catalog hash mismatch in ranker {target}: expected {expected_catalog_hash}, "
            f"got {manifest.get('catalog_hash')}."
        )
    if (
        expected_encoder_spec_hash is not None
        and manifest.get("encoder_spec_hash") != expected_encoder_spec_hash
    ):
        raise RetrievalError(
            f"Encoder spec hash mismatch in ranker {target}: "
            f"expected {expected_encoder_spec_hash}, got {manifest.get('encoder_spec_hash')}."
        )
    if (
        expected_strategy is not None
        and manifest.get("representation_strategy") != expected_strategy
    ):
        raise RetrievalError(
            f"Representation strategy mismatch in ranker {target}: expected {expected_strategy!r}, "
            f"got {manifest.get('representation_strategy')!r}."
        )

    model_path = target / str(manifest["model_filename"])
    if not model_path.is_file():
        raise RetrievalError(f"Missing ranker model file: {model_path}")
    actual_sha = sha256_file(model_path)
    if actual_sha != manifest.get("model_sha256"):
        raise RetrievalError(
            f"Ranker model checksum mismatch for {model_path}: expected "
            f"{manifest.get('model_sha256')}, got {actual_sha}."
        )
    return joblib.load(model_path), manifest
