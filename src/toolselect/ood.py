"""OOD detection, uncertainty signals, reference similarity indices, and evaluation (Phase 9).

Design invariants:
- Positive-class orientation is explicit everywhere:
    * ``y_supported == 1`` denotes a supported (in-distribution) request
      (``single_tool`` or ``missing_arguments``).
    * ``y_supported == 0`` denotes a non-supported / OOD request
      (``unsupported``, ``ambiguous``, ``no_tool``, or ``multi_intent``).
    * Higher OOD/in-distribution scores mean **more likely supported**.
- Energy and raw-score signals are only computed for compatible score families
  (``raw_logit`` or ``decision_function``), never on already-normalized probabilities.
- Training-set similarity features support leave-one-group-out exclusion so a
  supported request cannot match its own paraphrase/template family.
- All learned detectors fit on ``train`` only, never on ``policy`` or ``test``.
- Pure NumPy / SciPy / scikit-learn / stdlib (no PyTorch dependency required).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from scipy.special import logsumexp
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from toolselect.evaluation import ScoreKind

SUPPORTED_LABEL_TYPES: Final[frozenset[str]] = frozenset({"single_tool", "missing_arguments"})
NON_SUPPORTED_CATEGORIES: Final[tuple[str, ...]] = (
    "unsupported",
    "ambiguous",
    "no_tool",
    "multi_intent",
)
EPS: Final[float] = 1e-12


class OODError(RuntimeError):
    """Raised when OOD inputs, score types, or detector states are invalid."""


def _as_2d_float64(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise OODError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise OODError(f"{name} contains NaN or infinite values.")
    return arr


def compute_classifier_uncertainty_signals(
    *,
    raw_scores: np.ndarray,
    calibrated_probs: np.ndarray,
    score_kind: ScoreKind,
    temperature: float = 1.0,
    energy_compatible: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute per-row uncertainty signals from calibrated probabilities and raw scores.

    All returned signals are oriented so that **higher value = more confident /
    more likely in-distribution** (e.g., negative entropy instead of entropy).
    """
    probs = _as_2d_float64(calibrated_probs, name="calibrated_probs")
    raw = _as_2d_float64(raw_scores, name="raw_scores")
    if probs.shape != raw.shape:
        raise OODError(
            f"Shape mismatch between calibrated_probs {probs.shape} and raw_scores {raw.shape}."
        )
    if probs.shape[1] < 3:
        raise OODError(f"Expected at least 3 classes for top-3 signals, got {probs.shape[1]}.")

    sorted_p = np.sort(probs, axis=1)
    top1 = sorted_p[:, -1]
    top2 = sorted_p[:, -2]
    top3_mass = np.sum(sorted_p[:, -3:], axis=1)
    margin = top1 - top2
    clipped_p = np.clip(probs, EPS, 1.0)
    neg_entropy = np.sum(clipped_p * np.log(clipped_p), axis=1)

    cols: list[np.ndarray] = [top1, margin, neg_entropy, top3_mass]
    names: list[str] = [
        "max_calibrated_prob",
        "top1_top2_margin",
        "neg_entropy",
        "top3_prob_mass",
    ]

    if energy_compatible:
        if score_kind not in (ScoreKind.RAW_LOGIT, ScoreKind.DECISION_FUNCTION):
            raise OODError(
                f"Energy/raw-score signals require raw_logit or decision_function, "
                f"got {score_kind.value!r}."
            )
        t = float(temperature)
        if not math.isfinite(t) or t <= 0.0:
            raise OODError(f"temperature must be finite and > 0, got {temperature!r}.")
        energy = t * logsumexp(raw / t, axis=1)
        raw_top1 = np.max(raw, axis=1)
        cols.extend([energy, raw_top1])
        names.extend(["energy_score", "raw_top1_score"])

    matrix = np.column_stack(cols).astype(np.float64, copy=False)
    return matrix, tuple(names)


def _build_sparse_vectorizer() -> FeatureUnion:
    """Create a lightweight word+char TF-IDF union for lexical similarity checks."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


@dataclass
class ReferenceSimilarityIndex:
    """Train-only sparse TF-IDF and dense MiniLM similarity/prototype index."""

    classes: tuple[str, ...]
    knn_k: int
    train_group_ids: tuple[str, ...]
    sparse_vectorizer: FeatureUnion | None = None
    sparse_train_matrix: Any | None = None
    sparse_centroids: np.ndarray | None = None
    minilm_train_matrix: np.ndarray | None = None
    minilm_centroids: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        *,
        texts: Sequence[str],
        labels: Sequence[str],
        group_ids: Sequence[str],
        classes: Sequence[str],
        minilm_embeddings: np.ndarray | None = None,
        use_sparse: bool = True,
        use_minilm: bool = True,
        knn_k: int = 5,
    ) -> ReferenceSimilarityIndex:
        n = len(texts)
        if n == 0 or len(labels) != n or len(group_ids) != n:
            raise OODError("texts, labels, and group_ids must be non-empty and equal length.")
        if knn_k < 1:
            raise OODError(f"knn_k must be >= 1, got {knn_k}.")
        class_tuple = tuple(classes)
        class_to_idx = {c: i for i, c in enumerate(class_tuple)}
        y_idx = np.array([class_to_idx[lbl] for lbl in labels], dtype=np.int64)

        sparse_vec = None
        sparse_mat = None
        sparse_cent = None
        if use_sparse:
            sparse_vec = _build_sparse_vectorizer()
            raw_sp = sparse_vec.fit_transform(list(texts))
            # L2-normalize each row so dot product equals cosine similarity.
            from sklearn.preprocessing import normalize

            sparse_mat = normalize(raw_sp, norm="l2", axis=1).astype(np.float32)
            cent_rows = []
            for ci in range(len(class_tuple)):
                mask = y_idx == ci
                if not np.any(mask):
                    raise OODError(f"Class {class_tuple[ci]!r} has zero train supported rows.")
                mean_vec = np.asarray(sparse_mat[mask].mean(axis=0), dtype=np.float32).reshape(
                    1, -1
                )
                norm = float(np.linalg.norm(mean_vec))
                cent_rows.append(mean_vec / norm if norm > 1e-12 else mean_vec)
            sparse_cent = np.vstack(cent_rows).astype(np.float32)

        dense_mat = None
        dense_cent = None
        if use_minilm:
            if minilm_embeddings is None:
                raise OODError("use_minilm=True requires minilm_embeddings.")
            if minilm_embeddings.shape[0] != n:
                raise OODError(
                    f"minilm_embeddings row count {minilm_embeddings.shape[0]} != texts count {n}."
                )
            dense_mat = _l2_normalize_rows(minilm_embeddings)
            d = dense_mat.shape[1]
            dense_cent = np.zeros((len(class_tuple), d), dtype=np.float32)
            for ci in range(len(class_tuple)):
                mask = y_idx == ci
                if not np.any(mask):
                    raise OODError(f"Class {class_tuple[ci]!r} has zero train supported rows.")
                mean_vec = np.mean(dense_mat[mask], axis=0)
                norm = float(np.linalg.norm(mean_vec))
                dense_cent[ci] = mean_vec / norm if norm > 1e-12 else mean_vec

        return cls(
            classes=class_tuple,
            knn_k=knn_k,
            train_group_ids=tuple(str(g) for g in group_ids),
            sparse_vectorizer=sparse_vec,
            sparse_train_matrix=sparse_mat,
            sparse_centroids=sparse_cent,
            minilm_train_matrix=dense_mat,
            minilm_centroids=dense_cent,
        )

    def transform(
        self,
        *,
        texts: Sequence[str],
        minilm_embeddings: np.ndarray | None = None,
        query_group_ids: Sequence[str] | None = None,
        leave_one_group_out: bool = False,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        """Compute similarity features oriented so higher = more similar to supported train."""
        n = len(texts)
        if n == 0:
            raise OODError("Cannot transform empty texts sequence.")
        if leave_one_group_out and (query_group_ids is None or len(query_group_ids) != n):
            raise OODError("leave_one_group_out=True requires query_group_ids matching texts.")

        cols: list[np.ndarray] = []
        names: list[str] = []
        train_groups = np.asarray(self.train_group_ids, dtype=object)

        if self.sparse_vectorizer is not None and self.sparse_train_matrix is not None:
            from sklearn.preprocessing import normalize

            q_sp = normalize(self.sparse_vectorizer.transform(list(texts)), norm="l2", axis=1)
            sim_mat = (q_sp @ self.sparse_train_matrix.T).toarray().astype(np.float64)
            if leave_one_group_out and query_group_ids is not None:
                for i, gid in enumerate(query_group_ids):
                    sim_mat[i, train_groups == str(gid)] = -1.0
            max_sim = np.max(sim_mat, axis=1)
            cent_sim = (q_sp @ self.sparse_centroids.T).astype(np.float64)
            cent_max = np.max(cent_sim, axis=1)
            cols.extend([max_sim, cent_max])
            names.extend(["sparse_tfidf_max_sim", "sparse_centroid_max_sim"])

        if self.minilm_train_matrix is not None and self.minilm_centroids is not None:
            if minilm_embeddings is None:
                raise OODError("MiniLM index is active; minilm_embeddings must be provided.")
            q_emb = _l2_normalize_rows(minilm_embeddings)
            if q_emb.shape[0] != n:
                raise OODError(f"minilm_embeddings row count {q_emb.shape[0]} != texts count {n}.")
            sim_mat = (q_emb @ self.minilm_train_matrix.T).astype(np.float64)
            if leave_one_group_out and query_group_ids is not None:
                for i, gid in enumerate(query_group_ids):
                    sim_mat[i, train_groups == str(gid)] = -1.0
            max_sim = np.max(sim_mat, axis=1)
            k = min(self.knn_k, max(1, sim_mat.shape[1]))
            # Partial sort is faster than full sort for top-k mean similarity.
            top_k_part = np.partition(sim_mat, -k, axis=1)[:, -k:]
            knn_mean = np.mean(np.where(top_k_part > -0.99, top_k_part, np.nan), axis=1)
            knn_mean = np.nan_to_num(knn_mean, nan=0.0)
            cent_sim = (q_emb @ self.minilm_centroids.T).astype(np.float64)
            cent_sorted = np.sort(cent_sim, axis=1)
            cent_max = cent_sorted[:, -1]
            cent_margin = cent_sorted[:, -1] - cent_sorted[:, -2]
            cols.extend([max_sim, knn_mean, cent_max, cent_margin])
            names.extend(
                [
                    "minilm_max_sim",
                    f"minilm_knn_mean_sim_k{self.knn_k}",
                    "minilm_centroid_max_sim",
                    "minilm_centroid_margin",
                ]
            )

        if not cols:
            raise OODError("ReferenceSimilarityIndex has neither sparse nor MiniLM index enabled.")
        return np.column_stack(cols).astype(np.float64, copy=False), tuple(names)


@dataclass
class LearnedOODBundle:
    """Trained CPU-friendly OOD detectors and standardization parameters."""

    feature_names: tuple[str, ...]
    uncertainty_indices: tuple[int, ...]
    hybrid_indices: tuple[int, ...]
    hybrid_mean: np.ndarray
    hybrid_std: np.ndarray
    lr_uncertainty: Pipeline
    lr_full: Pipeline
    rf_full: RandomForestClassifier
    iforest_minilm: IsolationForest | None = None
    nonsup_subtype_lr: Pipeline | None = None
    nonsup_subtype_classes: tuple[str, ...] = ()

    def score_all(
        self,
        features: np.ndarray,
        *,
        minilm_embeddings: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return dict mapping detector/signal name -> score (higher = more supported)."""
        x = _as_2d_float64(features, name="features")
        if x.shape[1] != len(self.feature_names):
            raise OODError(f"Expected {len(self.feature_names)} OOD features, got {x.shape[1]}.")
        scores: dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.feature_names):
            scores[name] = x[:, idx].copy()

        # Unsupervised z-score average of key confidence + similarity signals.
        hyb_x = x[:, list(self.hybrid_indices)]
        hyb_z = (hyb_x - self.hybrid_mean) / self.hybrid_std
        scores["hybrid_zscore_conf_sim"] = np.mean(hyb_z, axis=1)

        # Supervised lightweight detectors trained on train only.
        x_unc = x[:, list(self.uncertainty_indices)]
        scores["ood_lr_uncertainty"] = self.lr_uncertainty.predict_proba(x_unc)[:, 1]
        scores["ood_lr_full"] = self.lr_full.predict_proba(x)[:, 1]
        scores["ood_rf_full"] = self.rf_full.predict_proba(x)[:, 1]

        if self.iforest_minilm is not None and minilm_embeddings is not None:
            q_emb = _l2_normalize_rows(minilm_embeddings)
            # IsolationForest.decision_function: higher = more normal (inlier).
            scores["ood_iforest_minilm"] = self.iforest_minilm.decision_function(q_emb)

        return scores

    def predict_nonsup_subtype(
        self, features: np.ndarray
    ) -> tuple[list[str], np.ndarray] | tuple[None, None]:
        if self.nonsup_subtype_lr is None or not self.nonsup_subtype_classes:
            return None, None
        x = _as_2d_float64(features, name="features")
        probs = self.nonsup_subtype_lr.predict_proba(x)
        pred_idx = np.argmax(probs, axis=1)
        preds = [self.nonsup_subtype_classes[int(i)] for i in pred_idx]
        return preds, probs


def fit_ood_bundle(
    *,
    train_features: np.ndarray,
    feature_names: Sequence[str],
    y_train_supported: np.ndarray,
    train_label_types: Sequence[str],
    train_minilm_supported: np.ndarray | None = None,
    seed: int = 42,
) -> LearnedOODBundle:
    """Fit lightweight CPU-friendly OOD detectors strictly on the train split."""
    x = _as_2d_float64(train_features, name="train_features")
    y = np.asarray(y_train_supported, dtype=np.int64)
    if y.shape != (x.shape[0],):
        raise OODError(f"y_train_supported shape {y.shape} does not match rows {x.shape[0]}.")
    if len(set(y.tolist())) < 2:
        raise OODError("y_train_supported must contain both supported (1) and non-supported (0).")

    names = tuple(feature_names)
    unc_set = {
        "max_calibrated_prob",
        "top1_top2_margin",
        "neg_entropy",
        "top3_prob_mass",
        "energy_score",
        "raw_top1_score",
    }
    unc_idx = tuple(i for i, n in enumerate(names) if n in unc_set)
    if not unc_idx:
        raise OODError("At least one uncertainty feature is required.")

    hyb_names = ["max_calibrated_prob", "top1_top2_margin"]
    if "minilm_max_sim" in names:
        hyb_names.append("minilm_max_sim")
    elif "sparse_tfidf_max_sim" in names:
        hyb_names.append("sparse_tfidf_max_sim")
    hyb_idx = tuple(names.index(n) for n in hyb_names if n in names)

    sup_mask = y == 1
    hyb_sup = x[sup_mask][:, list(hyb_idx)]
    hyb_mean = np.mean(hyb_sup, axis=0)
    hyb_std = np.std(hyb_sup, axis=0)
    hyb_std = np.where(hyb_std > 1e-8, hyb_std, 1.0)

    lr_unc = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1000, random_state=seed
                ),
            ),
        ]
    )
    lr_unc.fit(x[:, list(unc_idx)], y)

    lr_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1000, random_state=seed
                ),
            ),
        ]
    )
    lr_full.fit(x, y)

    rf_full = RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    rf_full.fit(x, y)

    iforest = None
    if train_minilm_supported is not None and train_minilm_supported.shape[0] >= 50:
        emb_sup = _l2_normalize_rows(train_minilm_supported)
        iforest = IsolationForest(
            n_estimators=150,
            max_samples=min(256, emb_sup.shape[0]),
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        iforest.fit(emb_sup)

    # Optional non-supported subtype classifier (diagnostic/routing helper).
    nonsup_mask = ~sup_mask
    nonsup_lr = None
    nonsup_classes: tuple[str, ...] = ()
    if np.sum(nonsup_mask) >= 20:
        ns_labels = [train_label_types[i] for i in np.where(nonsup_mask)[0]]
        uniq = sorted(set(ns_labels))
        if len(uniq) >= 2:
            nonsup_lr = Pipeline(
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
            nonsup_lr.fit(x[nonsup_mask], ns_labels)
            nonsup_classes = tuple(nonsup_lr.named_steps["clf"].classes_.tolist())

    return LearnedOODBundle(
        feature_names=names,
        uncertainty_indices=unc_idx,
        hybrid_indices=hyb_idx,
        hybrid_mean=hyb_mean,
        hybrid_std=hyb_std,
        lr_uncertainty=lr_unc,
        lr_full=lr_full,
        rf_full=rf_full,
        iforest_minilm=iforest,
        nonsup_subtype_lr=nonsup_lr,
        nonsup_subtype_classes=nonsup_classes,
    )


def _fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
    idxs = np.where(tpr >= target_tpr)[0]
    if len(idxs) == 0:
        return 1.0
    return float(fpr[idxs[0]])


def compute_ood_metrics(
    y_supported: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 500,
    bootstrap_seed: int = 42,
    group_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute OOD detection metrics (positive class: supported=1, higher score=supported)."""
    y = np.asarray(y_supported, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise OODError("y_supported and scores must be 1D arrays of equal length.")
    if not np.all(np.isfinite(s)):
        raise OODError("OOD scores contain NaN or infinite values.")
    n_sup = int(np.sum(y == 1))
    n_ood = int(np.sum(y == 0))
    if n_sup == 0 or n_ood == 0:
        raise OODError("OOD metrics require both supported (1) and non-supported (0) samples.")

    auroc = float(roc_auc_score(y, s))
    auprc_sup = float(average_precision_score(y, s))
    # Also report AUPRC with OOD as positive class (lower score -> higher OOD score).
    auprc_ood = float(average_precision_score(1 - y, -s))
    fpr95 = _fpr_at_tpr(y, s, 0.95)
    fpr90 = _fpr_at_tpr(y, s, 0.90)

    # Group-aware bootstrap 95% CI on AUROC when groups are provided.
    ci_low: float | None = None
    ci_high: float | None = None
    if n_bootstrap >= 50:
        rng = np.random.default_rng(bootstrap_seed)
        boot_vals: list[float] = []
        if group_ids is not None and len(group_ids) == len(y):
            unique_groups = sorted(set(str(g) for g in group_ids))
            grp_to_idx: dict[str, np.ndarray] = {}
            arr_g = np.asarray(group_ids, dtype=object)
            for g in unique_groups:
                grp_to_idx[g] = np.where(arr_g == g)[0]
            n_g = len(unique_groups)
            for _ in range(n_bootstrap):
                sampled = rng.integers(0, n_g, size=n_g)
                idx = np.concatenate([grp_to_idx[unique_groups[j]] for j in sampled])
                yb = y[idx]
                if np.any(yb == 1) and np.any(yb == 0):
                    boot_vals.append(float(roc_auc_score(yb, s[idx])))
        else:
            n = len(y)
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                yb = y[idx]
                if np.any(yb == 1) and np.any(yb == 0):
                    boot_vals.append(float(roc_auc_score(yb, s[idx])))
        if boot_vals:
            ci_low = float(np.percentile(boot_vals, 2.5))
            ci_high = float(np.percentile(boot_vals, 97.5))

    return {
        "positive_class_orientation": "supported=1 (higher score = more likely supported)",
        "n_supported": n_sup,
        "n_non_supported": n_ood,
        "auroc": round(auroc, 6),
        "auroc_ci95_low": round(ci_low, 6) if ci_low is not None else None,
        "auroc_ci95_high": round(ci_high, 6) if ci_high is not None else None,
        "auprc_supported": round(auprc_sup, 6),
        "auprc_ood": round(auprc_ood, 6),
        "fpr_at_95_tpr": round(fpr95, 6),
        "fpr_at_90_tpr": round(fpr90, 6),
        "score_mean_supported": round(float(np.mean(s[y == 1])), 6),
        "score_std_supported": round(float(np.std(s[y == 1])), 6),
        "score_mean_non_supported": round(float(np.mean(s[y == 0])), 6),
        "score_std_non_supported": round(float(np.std(s[y == 0])), 6),
    }


def compute_category_ood_diagnostics(
    label_types: Sequence[str],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Summarize acceptance/rejection rates per label_type at a given OOD threshold."""
    s = np.asarray(scores, dtype=np.float64)
    if len(label_types) != len(s):
        raise OODError("label_types and scores must have equal length.")
    out: dict[str, dict[str, Any]] = {}
    for lt in sorted(set(label_types)):
        idxs = [i for i, x in enumerate(label_types) if x == lt]
        vals = s[idxs]
        accepted = int(np.sum(vals >= threshold))
        rejected = len(idxs) - accepted
        out[lt] = {
            "count": len(idxs),
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate": round(accepted / len(idxs), 6),
            "rejection_rate": round(rejected / len(idxs), 6),
            "mean_score": round(float(np.mean(vals)), 6),
            "median_score": round(float(np.median(vals)), 6),
        }
    return out
