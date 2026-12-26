"""Dense-feature classical classifiers and verified embedding-cache loader (Phase 7).

Design principles:
- Reuses frozen float32 MiniLM embedding caches produced in Phase 6.
- Strictly validates cache integrity, dataset/catalog/split/encoder hashes,
  dtype, dimensions, L2 normalization, example-ID order, and label alignment.
- Refuses sealed splits (``calibration``, ``policy``, ``test``, ``pilot_test``)
  by default.
- Preserves explicit score semantics (``raw_logit``/``probability_uncalibrated``/
  ``decision_function``) and never conflates scores with calibrated probabilities.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash
from toolselect.embeddings import EmbeddingConfig
from toolselect.evaluation import ScoreKind, ToolPrediction, rank_scores
from toolselect.experiments import SUPPORTED_LABEL_TYPES
from toolselect.feature_cache import (
    EMBEDDINGS_FILENAME,
    EXAMPLE_IDS_FILENAME,
    MANIFEST_FILENAME,
    FeatureCacheError,
    enforce_split_policy,
    validate_feature_cache,
)
from toolselect.splits import SplitManifest, guard_split_access

DenseModelFamily = Literal[
    "logistic_regression",
    "linear_svc",
    "nearest_centroid",
    "knn",
]

DENSE_SCHEMA_VERSION: Final[str] = "1.0.0"


class DenseModelConfig(BaseModel):
    """Validated hyperparameter specification for a dense-feature classical model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    model_family: DenseModelFamily
    c: float = Field(default=1.0, gt=0.0)
    class_weight: Literal["balanced"] | None = None
    loss: Literal["hinge", "squared_hinge"] = "squared_hinge"
    max_iter: int = Field(default=2000, ge=100)
    solver: Literal["lbfgs", "saga", "liblinear"] = "lbfgs"
    metric: Literal["cosine", "euclidean"] = "cosine"
    n_neighbors: int = Field(default=5, ge=1, le=50)
    weights: Literal["uniform", "distance"] = "distance"
    shrink_threshold: float | None = Field(default=None, ge=0.0)
    standardize: bool = False
    random_state: int = Field(default=42, ge=0)


@dataclass(frozen=True)
class LoadedSplitFeatures:
    """Verified dense embedding matrix aligned 1-to-1 with dataset records."""

    split_name: str
    cache_dir: Path
    matrix: Any  # numpy.ndarray float32 (N, D)
    example_ids: tuple[str, ...]
    records: tuple[DatasetRecord, ...]
    manifest: dict[str, Any]
    encoder_spec_hash: str
    embedding_dim: int
    normalize_embeddings: bool

    def subset(self, selected_records: Sequence[DatasetRecord]) -> tuple[Any, list[DatasetRecord]]:
        """Slice embedding rows in the exact order of ``selected_records``."""
        import numpy as np

        id_to_idx = {eid: idx for idx, eid in enumerate(self.example_ids)}
        indices: list[int] = []
        ordered: list[DatasetRecord] = []
        for rec in selected_records:
            if rec.example_id not in id_to_idx:
                raise FeatureCacheError(
                    f"Example ID {rec.example_id!r} not found in cached split {self.split_name!r}."
                )
            indices.append(id_to_idx[rec.example_id])
            ordered.append(rec)
        return np.ascontiguousarray(self.matrix[indices], dtype=np.float32), ordered

    def supported_and_non_supported(
        self,
    ) -> tuple[tuple[Any, list[DatasetRecord]], tuple[Any, list[DatasetRecord]]]:
        """Partition this split into supported and non-supported subsets."""
        sup_recs = [r for r in self.records if r.label_type in SUPPORTED_LABEL_TYPES]
        non_recs = [r for r in self.records if r.label_type not in SUPPORTED_LABEL_TYPES]
        return self.subset(sup_recs), self.subset(non_recs)


def load_verified_split_features(
    cache_dir: str | Path,
    *,
    split_name: str,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    embedding_config: EmbeddingConfig | None = None,
    operation: str = "fit_model",
    allow_pilot_cv: bool = True,
) -> LoadedSplitFeatures:
    """Load and exhaustively verify a cached embedding split before training/eval."""
    import numpy as np

    # Strict split-role enforcement first.
    enforce_split_policy(
        split_name,
        allow_sealed_splits=False,
        authorization_reason=None,
    )
    if split_name == "dev" and operation == "fit_model":
        guard_split_access(
            [split_name], "model_selection", manifest_hash=split_manifest.content_hash()
        )
    else:
        guard_split_access(
            [split_name],
            operation,
            manifest_hash=split_manifest.content_hash(),
            allow_pilot_cv=allow_pilot_cv,
        )

    cdir = Path(cache_dir)
    if split_name not in split_manifest.split_example_ids:
        raise FeatureCacheError(
            f"Split {split_name!r} not found in split manifest. "
            f"Available: {sorted(split_manifest.split_example_ids)}."
        )

    ds_hash = compute_dataset_hash(list(records))
    versions = sorted({r.dataset_version for r in records})
    if len(versions) != 1:
        raise FeatureCacheError(f"Expected single dataset_version, got {versions}.")
    ds_version = versions[0]

    target_ids = set(split_manifest.split_example_ids[split_name])
    by_id = {r.example_id: r for r in records if r.example_id in target_ids}
    missing = sorted(target_ids - set(by_id))
    if missing:
        raise FeatureCacheError(
            f"Split {split_name!r} references {len(missing)} missing dataset records "
            f"(first 5: {missing[:5]})."
        )
    expected_records = [by_id[eid] for eid in sorted(target_ids)]
    expected_ids = [r.example_id for r in expected_records]

    cache_manifest = validate_feature_cache(
        cdir,
        expected_dataset_hash=ds_hash,
        expected_dataset_version=ds_version,
        expected_catalog_hash=catalog.content_hash(),
        expected_split_manifest_hash=split_manifest.content_hash(),
        expected_split_name=split_name,
        expected_spec_hash=embedding_config.spec_hash() if embedding_config else None,
        expected_example_ids=expected_ids,
    )

    matrix = np.load(cdir / EMBEDDINGS_FILENAME, allow_pickle=False)
    example_ids = json.loads((cdir / EXAMPLE_IDS_FILENAME).read_text(encoding="utf-8"))
    raw_manifest = json.loads((cdir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    enc = cache_manifest.get("encoder") or {}

    if embedding_config is not None:
        if matrix.shape[1] != embedding_config.embedding_dim:
            raise FeatureCacheError(
                f"Embedding dim mismatch: cache={matrix.shape[1]}, "
                f"config={embedding_config.embedding_dim}."
            )
        if enc.get("revision") != embedding_config.revision:
            raise FeatureCacheError(
                f"Encoder revision mismatch: cache={enc.get('revision')}, "
                f"config={embedding_config.revision}."
            )

    if matrix.dtype != np.float32:
        raise FeatureCacheError(f"Expected float32 embeddings, got {matrix.dtype}.")

    return LoadedSplitFeatures(
        split_name=split_name,
        cache_dir=cdir,
        matrix=np.ascontiguousarray(matrix, dtype=np.float32),
        example_ids=tuple(example_ids),
        records=tuple(expected_records),
        manifest=raw_manifest,
        encoder_spec_hash=str(enc.get("spec_hash", "")),
        embedding_dim=int(matrix.shape[1]),
        normalize_embeddings=bool(enc.get("normalize_embeddings", False)),
    )


def _softmax_rows(logits: Any) -> Any:
    """Numerically stable row-wise softmax returning float64 probabilities."""
    import numpy as np

    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _build_sklearn_estimator(config: DenseModelConfig) -> Any:
    """Construct the configured scikit-learn estimator."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.svm import LinearSVC

    if config.model_family == "logistic_regression":
        return LogisticRegression(
            C=config.c,
            class_weight=config.class_weight,
            solver=config.solver,
            max_iter=config.max_iter,
            random_state=config.random_state,
        )
    if config.model_family == "linear_svc":
        return LinearSVC(
            C=config.c,
            class_weight=config.class_weight,
            loss=config.loss,
            max_iter=config.max_iter,
            random_state=config.random_state,
        )
    if config.model_family == "nearest_centroid":
        return NearestCentroid(
            metric="euclidean",
            shrink_threshold=config.shrink_threshold,
        )
    if config.model_family == "knn":
        return KNeighborsClassifier(
            n_neighbors=config.n_neighbors,
            weights=config.weights,
            metric=config.metric,
        )
    raise ValueError(f"Unsupported dense model_family: {config.model_family!r}.")


class DenseSklearnClassifier:
    """Scikit-learn classifier over frozen dense embeddings with fixed class mapping."""

    def __init__(self, config: DenseModelConfig, labels: Sequence[str]) -> None:
        self.config = config
        self.labels: tuple[str, ...] = tuple(sorted(set(labels)))
        if not self.labels:
            raise ValueError("labels must be non-empty.")
        self._label_to_idx: dict[str, int] = {lbl: idx for idx, lbl in enumerate(self.labels)}
        self._scaler: Any = None
        self._estimator: Any = None
        self.fit_duration_s: float = 0.0
        self.fit_warnings: list[str] = []

    def fit(self, features: Any, y_labels: Sequence[str]) -> DenseSklearnClassifier:
        """Fit optional training-only scaler and estimator using canonical class indices."""
        import warnings

        import numpy as np
        from sklearn.preprocessing import StandardScaler

        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {x.shape}.")
        if x.shape[0] != len(y_labels):
            raise ValueError(f"Feature rows ({x.shape[0]}) != labels length ({len(y_labels)}).")
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite values detected in training features.")

        unknown = sorted(set(y_labels) - set(self._label_to_idx))
        if unknown:
            raise ValueError(f"Unknown training label(s) not in catalog mapping: {unknown}.")

        y = np.asarray([self._label_to_idx[lbl] for lbl in y_labels], dtype=np.int64)
        missing_classes = sorted(set(range(len(self.labels))) - set(y.tolist()))
        if missing_classes:
            missing_names = [self.labels[i] for i in missing_classes]
            raise ValueError(
                f"Training split is missing {len(missing_names)} canonical class(es): "
                f"{missing_names[:5]}"
            )

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if self.config.standardize:
                self._scaler = StandardScaler()
                x_fit = self._scaler.fit_transform(x)
            else:
                self._scaler = None
                x_fit = x

            estimator = _build_sklearn_estimator(self.config)
            estimator.fit(x_fit, y)
            self._estimator = estimator

        self.fit_duration_s = round(time.perf_counter() - t0, 6)
        self.fit_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]
        return self

    def _transform(self, features: Any) -> Any:
        import numpy as np

        if self._estimator is None:
            raise RuntimeError("DenseSklearnClassifier must be fit() before prediction.")
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {x.shape}.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite values detected in input features.")
        if self._scaler is not None:
            return self._scaler.transform(x)
        return x

    def score_kind(self) -> ScoreKind:
        if self.config.model_family in ("linear_svc", "nearest_centroid"):
            return ScoreKind.DECISION_FUNCTION
        return ScoreKind.PROBABILITY_UNCALIBRATED

    def score_matrix(self, features: Any) -> tuple[Any, ScoreKind, dict[str, Any]]:
        """Return ``(scores, score_kind, aux_scores)`` preserving raw margins/logits."""
        import numpy as np

        x = self._transform(features)
        est = self._estimator
        aux: dict[str, Any] = {}

        if self.config.model_family == "logistic_regression":
            probs = est.predict_proba(x)
            if hasattr(est, "decision_function"):
                raw_logits = est.decision_function(x)
                aux["raw_logits"] = np.asarray(raw_logits, dtype=np.float32)
            return np.asarray(probs, dtype=np.float32), ScoreKind.PROBABILITY_UNCALIBRATED, aux

        if self.config.model_family == "linear_svc":
            margins = np.asarray(est.decision_function(x), dtype=np.float32)
            aux["svm_margins"] = margins
            return margins, ScoreKind.DECISION_FUNCTION, aux

        if self.config.model_family == "nearest_centroid":
            centroids = np.asarray(est.centroids_, dtype=np.float32)
            # Negative Euclidean distance so higher = closer centroid.
            dists = np.linalg.norm(x[:, None, :] - centroids[None, :, :], axis=2)
            neg_dists = (-dists).astype(np.float32)
            aux["centroid_distances"] = dists.astype(np.float32)
            return neg_dists, ScoreKind.DECISION_FUNCTION, aux

        if self.config.model_family == "knn":
            probs = np.asarray(est.predict_proba(x), dtype=np.float32)
            return probs, ScoreKind.PROBABILITY_UNCALIBRATED, aux

        raise RuntimeError(f"Unexpected model_family: {self.config.model_family!r}.")

    def predict_features(
        self,
        features: Any,
        example_ids: Sequence[str],
        *,
        top_k: int = 5,
    ) -> list[ToolPrediction]:
        """Predict unified ranked ``ToolPrediction`` records from dense vectors."""
        scores, skind, _ = self.score_matrix(features)
        if scores.shape[0] != len(example_ids):
            raise ValueError(
                f"Prediction rows ({scores.shape[0]}) != example_ids ({len(example_ids)})."
            )
        preds: list[ToolPrediction] = []
        for idx, eid in enumerate(example_ids):
            ranked = rank_scores(self.labels, scores[idx].tolist(), top_k=top_k)
            preds.append(
                ToolPrediction(
                    example_id=eid,
                    predicted_tool=ranked[0].tool_id if ranked else None,
                    score_kind=skind,
                    candidates=ranked,
                    no_match=not bool(ranked),
                )
            )
        return preds

    def parameter_count(self) -> int:
        """Exact learned scalar parameter count for parametric linear models."""
        import numpy as np

        if self._estimator is None:
            return 0
        est = self._estimator
        if self.config.model_family in ("logistic_regression", "linear_svc"):
            total = int(np.asarray(est.coef_).size)
            if hasattr(est, "intercept_") and est.intercept_ is not None:
                total += int(np.asarray(est.intercept_).size)
            return total
        if self.config.model_family == "nearest_centroid":
            return int(np.asarray(est.centroids_).size)
        if self.config.model_family == "knn":
            # Non-parametric: stores all training vectors and labels.
            return 0
        return 0

    def save(self, path: str | Path) -> Path:
        """Persist fitted classifier via joblib (local trusted artifacts only)."""
        import joblib

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": DENSE_SCHEMA_VERSION,
            "config": self.config.model_dump(mode="json"),
            "labels": list(self.labels),
            "scaler": self._scaler,
            "estimator": self._estimator,
            "fit_duration_s": self.fit_duration_s,
            "fit_warnings": self.fit_warnings,
        }
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> DenseSklearnClassifier:
        """Load a locally saved trusted ``DenseSklearnClassifier`` artifact."""
        import joblib

        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or payload.get("schema_version") != DENSE_SCHEMA_VERSION:
            raise ValueError(f"Incompatible dense model artifact: {path}")
        cfg = DenseModelConfig.model_validate(payload["config"])
        inst = cls(cfg, payload["labels"])
        inst._scaler = payload["scaler"]
        inst._estimator = payload["estimator"]
        inst.fit_duration_s = float(payload.get("fit_duration_s", 0.0))
        inst.fit_warnings = list(payload.get("fit_warnings", []))
        return inst
