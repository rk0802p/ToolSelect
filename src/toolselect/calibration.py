"""Reusable confidence calibration primitives, metrics, and versioned artifacts (Phase 8).

Design invariants:
- Closed-set calibration estimates P(Y = k | x, supported) for supported-tool
  requests. It does NOT estimate P(supported | x) and is NOT routing authorization.
- Strict ScoreKind enforcement: callers cannot silently apply logit temperature
  scaling to probabilities or treat raw SVM margins as native probabilities.
- Zero silent fallback: loading a missing, corrupted, checksum-mismatched, or
  hash-incompatible calibrator raises CalibrationError loudly.
- Pure NumPy + SciPy + stdlib (no PyTorch dependency required for calibration).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from toolselect.evaluation import ScoreKind

CALIBRATION_ARTIFACT_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_EPS: Final[float] = 1e-12
MIN_TEMPERATURE: Final[float] = 0.05
MAX_TEMPERATURE: Final[float] = 50.0


class CalibrationError(RuntimeError):
    """Raised when calibration inputs, score kinds, or saved artifacts are invalid."""


class CalibratorType(StrEnum):
    """Supported closed-set post-hoc calibration transformations."""

    IDENTITY_PROBABILITY = "identity_probability"
    SOFTMAX_REFERENCE = "softmax_reference"
    TEMPERATURE_SCALING = "temperature_scaling"
    TEMPERATURE_SCALING_LOGP = "temperature_scaling_logp"
    SHRINKAGE_BLEND = "shrinkage_blend"
    PLATT_SIGMOID_SHARED = "platt_sigmoid_shared"


ALLOWED_METHODS_BY_SCORE_KIND: Final[dict[ScoreKind, frozenset[CalibratorType]]] = {
    ScoreKind.RAW_LOGIT: frozenset(
        {
            CalibratorType.SOFTMAX_REFERENCE,
            CalibratorType.TEMPERATURE_SCALING,
        }
    ),
    ScoreKind.DECISION_FUNCTION: frozenset(
        {
            CalibratorType.SOFTMAX_REFERENCE,
            CalibratorType.TEMPERATURE_SCALING,
            CalibratorType.PLATT_SIGMOID_SHARED,
        }
    ),
    ScoreKind.PROBABILITY_UNCALIBRATED: frozenset(
        {
            CalibratorType.IDENTITY_PROBABILITY,
            CalibratorType.TEMPERATURE_SCALING_LOGP,
            CalibratorType.SHRINKAGE_BLEND,
        }
    ),
}


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable mapping."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _as_2d_float64(scores: Any, *, name: str = "scores") -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise CalibrationError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{name} contains NaN or infinite values.")
    return arr


def _as_1d_int(y_true_idx: Any, *, expected_n: int, n_classes: int) -> np.ndarray:
    arr = np.asarray(y_true_idx, dtype=np.int64)
    if arr.ndim != 1 or arr.shape[0] != expected_n:
        raise CalibrationError(
            f"y_true_idx must be 1D with length {expected_n}, got shape {arr.shape}."
        )
    if np.any(arr < 0) or np.any(arr >= n_classes):
        raise CalibrationError(
            f"y_true_idx values must lie in [0, {n_classes - 1}], "
            f"got min={int(arr.min())}, max={int(arr.max())}."
        )
    return arr


def stable_softmax(scores: Any, *, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable shift-invariant softmax with strict temperature validation."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise CalibrationError(f"temperature must be finite and > 0, got {temperature!r}.")
    arr = _as_2d_float64(scores, name="logits")
    scaled = arr / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    # Guard against underflow/overflow after division by very small temperature.
    shifted = np.clip(shifted, -745.0, 0.0)
    exp_vals = np.exp(shifted)
    row_sums = np.sum(exp_vals, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        raise CalibrationError("Softmax normalization produced invalid row sums.")
    probs = exp_vals / row_sums
    return probs


def _stable_sigmoid(values: np.ndarray) -> np.ndarray:
    """Elementwise numerically stable logistic sigmoid."""
    out = np.empty_like(values, dtype=np.float64)
    pos = values >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
    exp_x = np.exp(values[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def safe_normalize_probabilities(probs: Any, *, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Clip tiny/zero values and renormalize rows to sum strictly to 1.0."""
    arr = _as_2d_float64(probs, name="probabilities")
    if np.any(arr < -1e-6):
        raise CalibrationError(f"Probability array contains negative values (min={arr.min()}).")
    clipped = np.clip(arr, eps, None)
    row_sums = np.sum(clipped, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        raise CalibrationError("Probability renormalization produced invalid row sums.")
    return clipped / row_sums


def validate_probabilities(probs: Any, *, atol: float = 1e-6) -> np.ndarray:
    """Verify probabilities are finite, in [0, 1], and sum to 1.0 per row."""
    arr = _as_2d_float64(probs, name="probabilities")
    if np.any(arr < -atol) or np.any(arr > 1.0 + atol):
        raise CalibrationError(
            f"Probabilities out of [0, 1] bounds: min={arr.min():.8f}, max={arr.max():.8f}."
        )
    row_sums = np.sum(arr, axis=1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    if max_dev > atol:
        raise CalibrationError(
            f"Probability rows do not sum to 1.0 within atol={atol} (max_dev={max_dev:.8e})."
        )
    return arr


@dataclass(frozen=True)
class FittedCalibrator:
    """Immutable fitted calibrator parameters with strict score-kind binding."""

    method: CalibratorType
    score_kind: ScoreKind
    n_classes: int
    params: dict[str, float]
    fit_n_samples: int
    fit_nll: float | None = None
    converged: bool = True

    def __post_init__(self) -> None:
        allowed = ALLOWED_METHODS_BY_SCORE_KIND.get(self.score_kind)
        if allowed is None or self.method not in allowed:
            raise CalibrationError(
                f"Calibrator method {self.method.value!r} is incompatible with score_kind "
                f"{self.score_kind.value!r}."
            )
        if self.n_classes < 2:
            raise CalibrationError(f"n_classes must be >= 2, got {self.n_classes}.")
        if self.method in (
            CalibratorType.TEMPERATURE_SCALING,
            CalibratorType.TEMPERATURE_SCALING_LOGP,
        ):
            t = float(self.params.get("temperature", -1.0))
            if not math.isfinite(t) or t <= 0.0:
                raise CalibrationError(f"Temperature must be finite and > 0, got {t!r}.")
        elif self.method == CalibratorType.SHRINKAGE_BLEND:
            alpha = float(self.params.get("alpha", -1.0))
            if not math.isfinite(alpha) or not (0.0 <= alpha < 1.0):
                raise CalibrationError(f"Shrinkage alpha must be in [0, 1), got {alpha!r}.")
        elif self.method == CalibratorType.PLATT_SIGMOID_SHARED:
            a = float(self.params.get("a", -1.0))
            b = float(self.params.get("b", float("nan")))
            if not math.isfinite(a) or a <= 0.0:
                raise CalibrationError(
                    f"Platt scale parameter 'a' must be finite and > 0, got {a!r}."
                )
            if not math.isfinite(b):
                raise CalibrationError(f"Platt bias parameter 'b' must be finite, got {b!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "score_kind": self.score_kind.value,
            "n_classes": self.n_classes,
            "params": {k: float(v) for k, v in sorted(self.params.items())},
            "fit_n_samples": int(self.fit_n_samples),
            "fit_nll": None if self.fit_nll is None else round(float(self.fit_nll), 8),
            "converged": bool(self.converged),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FittedCalibrator:
        try:
            return cls(
                method=CalibratorType(data["method"]),
                score_kind=ScoreKind(data["score_kind"]),
                n_classes=int(data["n_classes"]),
                params={k: float(v) for k, v in (data.get("params") or {}).items()},
                fit_n_samples=int(data.get("fit_n_samples", 0)),
                fit_nll=None if data.get("fit_nll") is None else float(data["fit_nll"]),
                converged=bool(data.get("converged", True)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError(f"Invalid serialized calibrator payload: {exc}") from exc


def compute_nll(probs: Any, y_true_idx: Any, *, eps: float = DEFAULT_EPS) -> float:
    """Mean multiclass negative log-likelihood (cross-entropy loss)."""
    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=arr.shape[1])
    p_true = np.clip(arr[np.arange(arr.shape[0]), y], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier_score(probs: Any, y_true_idx: Any) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2 (range [0, 2])."""
    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=arr.shape[1])
    one_hot = np.zeros_like(arr, dtype=np.float64)
    one_hot[np.arange(arr.shape[0]), y] = 1.0
    return float(np.mean(np.sum((arr - one_hot) ** 2, axis=1)))


def compute_reliability_bins(
    probs: Any,
    y_true_idx: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> list[dict[str, Any]]:
    """Compute top-1 confidence reliability bin statistics.

    Strategies:
    - ``"uniform"``: equal-width bins spanning ``[0, 1]`` (last bin includes 1.0).
    - ``"adaptive"``: equal-mass (quantile) bins with nearly identical counts.
    """
    if n_bins < 2:
        raise CalibrationError(f"n_bins must be >= 2, got {n_bins}.")
    if strategy not in ("uniform", "adaptive"):
        raise CalibrationError(
            f"Unknown binning strategy {strategy!r}; use 'uniform' or 'adaptive'."
        )

    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=arr.shape[1])
    n = arr.shape[0]
    confidences = np.max(arr, axis=1)
    preds = np.argmax(arr, axis=1)
    correct = (preds == y).astype(np.float64)

    bins: list[dict[str, Any]] = []
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for i in range(n_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            if i == n_bins - 1:
                mask = (confidences >= lo) & (confidences <= hi)
            else:
                mask = (confidences >= lo) & (confidences < hi)
            count = int(np.sum(mask))
            if count > 0:
                mean_conf = float(np.mean(confidences[mask]))
                acc = float(np.mean(correct[mask]))
                gap = abs(acc - mean_conf)
            else:
                mean_conf = None
                acc = None
                gap = 0.0
            bins.append(
                {
                    "bin_index": i,
                    "lower": round(lo, 6),
                    "upper": round(hi, 6),
                    "count": count,
                    "fraction": round(count / n, 6),
                    "mean_confidence": None if mean_conf is None else round(mean_conf, 6),
                    "accuracy": None if acc is None else round(acc, 6),
                    "signed_gap_acc_minus_conf": (
                        None if (acc is None or mean_conf is None) else round(acc - mean_conf, 6)
                    ),
                    "abs_gap": round(gap, 6),
                }
            )
    else:
        order = np.argsort(confidences, kind="mergesort")
        chunks = np.array_split(order, min(n_bins, n))
        for i, idx in enumerate(chunks):
            count = len(idx)
            lo = float(confidences[idx[0]])
            hi = float(confidences[idx[-1]])
            mean_conf = float(np.mean(confidences[idx]))
            acc = float(np.mean(correct[idx]))
            gap = abs(acc - mean_conf)
            bins.append(
                {
                    "bin_index": i,
                    "lower": round(lo, 6),
                    "upper": round(hi, 6),
                    "count": count,
                    "fraction": round(count / n, 6),
                    "mean_confidence": round(mean_conf, 6),
                    "accuracy": round(acc, 6),
                    "signed_gap_acc_minus_conf": round(acc - mean_conf, 6),
                    "abs_gap": round(gap, 6),
                }
            )
    return bins


def compute_ece_summary(
    probs: Any,
    y_true_idx: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, Any]:
    """Compute ECE, MCE, RMSCE, and the underlying reliability bin table."""
    bins = compute_reliability_bins(probs, y_true_idx, n_bins=n_bins, strategy=strategy)
    ece = sum(b["fraction"] * b["abs_gap"] for b in bins if b["count"] > 0)
    non_empty_gaps = [b["abs_gap"] for b in bins if b["count"] > 0]
    mce = max(non_empty_gaps) if non_empty_gaps else 0.0
    rmsce = math.sqrt(sum(b["fraction"] * (b["abs_gap"] ** 2) for b in bins if b["count"] > 0))
    return {
        "strategy": strategy,
        "n_bins": n_bins,
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "rmsce": round(float(rmsce), 6),
        "bins": bins,
    }


def compute_confidence_distribution(probs: Any) -> dict[str, float]:
    """Summarize top-1 predicted probability distribution."""
    arr = _as_2d_float64(probs, name="probabilities")
    conf = np.max(arr, axis=1)
    return {
        "mean": round(float(np.mean(conf)), 6),
        "std": round(float(np.std(conf)), 6),
        "min": round(float(np.min(conf)), 6),
        "p10": round(float(np.percentile(conf, 10)), 6),
        "p25": round(float(np.percentile(conf, 25)), 6),
        "p50": round(float(np.percentile(conf, 50)), 6),
        "p75": round(float(np.percentile(conf, 75)), 6),
        "p90": round(float(np.percentile(conf, 90)), 6),
        "max": round(float(np.max(conf)), 6),
    }


def compute_per_class_calibration(
    probs: Any,
    y_true_idx: Any,
    labels: Sequence[str],
    *,
    min_support: int = 10,
) -> dict[str, Any]:
    """Compute per-tool confidence vs. accuracy summaries for tools with enough support."""
    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=arr.shape[1])
    if len(labels) != arr.shape[1]:
        raise CalibrationError(f"labels length ({len(labels)}) != n_classes ({arr.shape[1]}).")

    preds = np.argmax(arr, axis=1)
    confs = np.max(arr, axis=1)
    reported: dict[str, dict[str, Any]] = {}
    skipped_low_support: dict[str, int] = {}

    for cls_idx, tool_id in enumerate(labels):
        mask = y == cls_idx
        sup = int(np.sum(mask))
        if sup < min_support:
            skipped_low_support[tool_id] = sup
            continue
        p_true = np.clip(arr[mask, cls_idx], DEFAULT_EPS, 1.0)
        mean_true_prob = float(np.mean(p_true))
        mean_top1_conf = float(np.mean(confs[mask]))
        acc = float(np.mean(preds[mask] == cls_idx))
        nll_cls = float(-np.mean(np.log(p_true)))
        reported[tool_id] = {
            "support": sup,
            "accuracy": round(acc, 6),
            "mean_top1_confidence": round(mean_top1_conf, 6),
            "mean_true_class_prob": round(mean_true_prob, 6),
            "top1_gap_acc_minus_conf": round(acc - mean_top1_conf, 6),
            "nll": round(nll_cls, 6),
        }

    return {
        "min_support": min_support,
        "reported_tool_count": len(reported),
        "skipped_low_support": skipped_low_support,
        "per_tool": reported,
    }


def compute_macro_f1_and_topk(
    probs: Any,
    y_true_idx: Any,
    *,
    n_classes: int,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute top-1 accuracy, macro F1 (all classes), and top-K recall."""
    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=n_classes)
    order = np.argsort(-arr, axis=1, kind="mergesort")
    preds = order[:, 0]
    acc = float(np.mean(preds == y))

    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(np.sum((y == c) & (preds == c)))
        fp = int(np.sum((y != c) & (preds == c)))
        fn = int(np.sum((y == c) & (preds != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    topk_recall: dict[str, float] = {}
    for k in k_values:
        k_eff = min(k, n_classes)
        hits = np.any(order[:, :k_eff] == y[:, None], axis=1)
        topk_recall[f"recall_at_{k}"] = round(float(np.mean(hits)), 6)

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(sum(f1s) / n_classes, 6),
        "top_k_recall": topk_recall,
    }


def verify_ranking_preservation(
    scores_before: Any,
    probs_after: Any,
    *,
    top_k: int = 5,
    tie_atol: float = 1e-12,
) -> dict[str, Any]:
    """Verify monotonic calibration preserves top-1 and top-K class rankings.

    Exact ties in ``scores_before`` are tolerated gracefully.
    """
    raw = _as_2d_float64(scores_before, name="scores_before")
    cal = _as_2d_float64(probs_after, name="probs_after")
    if raw.shape != cal.shape:
        raise CalibrationError(f"Shape mismatch: before={raw.shape}, after={cal.shape}.")

    n, k_total = raw.shape
    k_eff = min(top_k, k_total)
    raw_order = np.argsort(-raw, axis=1, kind="mergesort")
    cal_order = np.argsort(-cal, axis=1, kind="mergesort")

    top1_exact = 0
    topk_exact = 0
    top1_tie_safe = 0
    for i in range(n):
        if raw_order[i, 0] == cal_order[i, 0]:
            top1_exact += 1
            top1_tie_safe += 1
        else:
            raw_max = raw[i, raw_order[i, 0]]
            if abs(raw[i, cal_order[i, 0]] - raw_max) <= tie_atol:
                top1_tie_safe += 1
        if np.array_equal(raw_order[i, :k_eff], cal_order[i, :k_eff]):
            topk_exact += 1

    return {
        "n_samples": n,
        "top1_exact_match": top1_exact,
        "top1_tie_safe_match": top1_tie_safe,
        "top1_preserved": top1_tie_safe == n,
        "top_k": k_eff,
        "topk_exact_match": topk_exact,
        "topk_exact_rate": round(topk_exact / n, 6),
    }


def bootstrap_calibration_ci(
    probs: Any,
    y_true_idx: Any,
    *,
    n_bins: int = 10,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Deterministic percentile 95% bootstrap CIs for NLL, Brier, and uniform ECE."""
    arr = _as_2d_float64(probs, name="probabilities")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=arr.shape[1])
    n = arr.shape[0]
    rng = np.random.default_rng(seed)

    nlls = np.empty(n_bootstrap, dtype=np.float64)
    briers = np.empty(n_bootstrap, dtype=np.float64)
    eces = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        pb = arr[idx]
        yb = y[idx]
        nlls[b] = compute_nll(pb, yb)
        briers[b] = compute_brier_score(pb, yb)
        eces[b] = compute_ece_summary(pb, yb, n_bins=n_bins, strategy="uniform")["ece"]

    def _summarize(vals: np.ndarray) -> dict[str, float]:
        return {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1)), 6),
            "ci95_low": round(float(np.percentile(vals, 2.5)), 6),
            "ci95_high": round(float(np.percentile(vals, 97.5)), 6),
        }

    return {
        "nll": _summarize(nlls),
        "brier_score": _summarize(briers),
        "ece_uniform": _summarize(eces),
        "n_bootstrap": {"value": float(n_bootstrap)},
    }


def summarize_non_supported_confidence(
    probs: Any,
    label_types: Sequence[str],
) -> dict[str, Any]:
    """Descriptive ONLY confidence summary on non-supported calibration rows.

    Does NOT choose thresholds, train an OOD detector, or optimize abstention.
    """
    arr = _as_2d_float64(probs, name="probabilities")
    if len(label_types) != arr.shape[0]:
        raise CalibrationError(
            f"label_types length ({len(label_types)}) != n_samples ({arr.shape[0]})."
        )
    max_probs = np.max(arr, axis=1)
    by_type: dict[str, list[float]] = {}
    for mp, lt in zip(max_probs, label_types, strict=True):
        by_type.setdefault(str(lt), []).append(float(mp))

    summary: dict[str, Any] = {
        "n_total": int(arr.shape[0]),
        "overall": {
            "mean_max_prob": round(float(np.mean(max_probs)), 6),
            "std_max_prob": round(float(np.std(max_probs)), 6),
            "median_max_prob": round(float(np.median(max_probs)), 6),
            "p90_max_prob": round(float(np.percentile(max_probs, 90)), 6),
        },
        "by_label_type": {},
    }
    for lt in sorted(by_type):
        vals = np.asarray(by_type[lt], dtype=np.float64)
        summary["by_label_type"][lt] = {
            "count": len(vals),
            "mean_max_prob": round(float(np.mean(vals)), 6),
            "std_max_prob": round(float(np.std(vals)), 6),
            "median_max_prob": round(float(np.median(vals)), 6),
            "p90_max_prob": round(float(np.percentile(vals, 90)), 6),
        }
    return summary


def fit_calibrator(
    scores: Any,
    y_true_idx: Any,
    *,
    score_kind: ScoreKind,
    method: CalibratorType | str,
    n_classes: int | None = None,
) -> FittedCalibrator:
    """Fit a closed-set calibrator strictly on provided score/label arrays."""
    cal_method = CalibratorType(method) if not isinstance(method, CalibratorType) else method
    allowed = ALLOWED_METHODS_BY_SCORE_KIND.get(score_kind)
    if allowed is None or cal_method not in allowed:
        raise CalibrationError(
            f"Method {cal_method.value!r} is not valid for score_kind {score_kind.value!r}. "
            f"Allowed: {sorted(m.value for m in (allowed or ()))}"
        )

    arr = _as_2d_float64(scores, name="scores")
    k = arr.shape[1] if n_classes is None else int(n_classes)
    if k != arr.shape[1]:
        raise CalibrationError(f"Expected {k} score columns, got {arr.shape[1]}.")
    y = _as_1d_int(y_true_idx, expected_n=arr.shape[0], n_classes=k)
    n = arr.shape[0]

    if cal_method == CalibratorType.IDENTITY_PROBABILITY:
        probs = safe_normalize_probabilities(arr)
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={},
            fit_n_samples=n,
            fit_nll=compute_nll(probs, y),
            converged=True,
        )

    if cal_method == CalibratorType.SOFTMAX_REFERENCE:
        probs = stable_softmax(arr, temperature=1.0)
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={"temperature": 1.0},
            fit_n_samples=n,
            fit_nll=compute_nll(probs, y),
            converged=True,
        )

    if cal_method == CalibratorType.TEMPERATURE_SCALING:

        def _obj_temp(log_t: float) -> float:
            t = math.exp(log_t)
            return compute_nll(stable_softmax(arr, temperature=t), y)

        res = minimize_scalar(
            _obj_temp,
            bounds=(math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE)),
            method="bounded",
            options={"xatol": 1e-6},
        )
        t_opt = float(math.exp(res.x))
        probs = stable_softmax(arr, temperature=t_opt)
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={"temperature": t_opt},
            fit_n_samples=n,
            fit_nll=compute_nll(probs, y),
            converged=bool(res.success),
        )

    if cal_method == CalibratorType.TEMPERATURE_SCALING_LOGP:
        norm_p = safe_normalize_probabilities(arr)
        log_p = np.log(norm_p)

        def _obj_logp_temp(log_t: float) -> float:
            t = math.exp(log_t)
            return compute_nll(stable_softmax(log_p, temperature=t), y)

        res = minimize_scalar(
            _obj_logp_temp,
            bounds=(math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE)),
            method="bounded",
            options={"xatol": 1e-6},
        )
        t_opt = float(math.exp(res.x))
        probs = stable_softmax(log_p, temperature=t_opt)
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={"temperature": t_opt},
            fit_n_samples=n,
            fit_nll=compute_nll(probs, y),
            converged=bool(res.success),
        )

    if cal_method == CalibratorType.SHRINKAGE_BLEND:
        norm_p = safe_normalize_probabilities(arr)
        uniform = 1.0 / k

        def _obj_alpha(alpha: float) -> float:
            blended = (1.0 - alpha) * norm_p + alpha * uniform
            return compute_nll(blended, y)

        res = minimize_scalar(
            _obj_alpha,
            bounds=(0.0, 0.99),
            method="bounded",
            options={"xatol": 1e-6},
        )
        alpha_opt = float(res.x)
        blended = (1.0 - alpha_opt) * norm_p + alpha_opt * uniform
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={"alpha": alpha_opt},
            fit_n_samples=n,
            fit_nll=compute_nll(blended, y),
            converged=bool(res.success),
        )

    if cal_method == CalibratorType.PLATT_SIGMOID_SHARED:
        # Shared 2-parameter Platt scaling over one-vs-rest SVM decision margins:
        # P(k | x) proportional to sigmoid(a * s_k + b), with a > 0.
        flat_s = arr.reshape(-1)
        targets = np.zeros_like(arr, dtype=np.float64)
        targets[np.arange(n), y] = 1.0
        flat_t = targets.reshape(-1)

        def _ovr_bce(theta: np.ndarray) -> float:
            log_a, b = float(theta[0]), float(theta[1])
            a = math.exp(np.clip(log_a, math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE)))
            logits = a * flat_s + b
            # Numerically stable binary cross-entropy: max(z,0) - z*t + log(1 + exp(-|z|))
            bce = np.mean(
                np.maximum(logits, 0.0) - logits * flat_t + np.log1p(np.exp(-np.abs(logits)))
            )
            reg = 1e-4 * (log_a * log_a + b * b)
            return float(bce + reg)

        res = minimize(
            _ovr_bce,
            x0=np.array([0.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE)), (-10.0, 10.0)],
        )
        a_opt = float(math.exp(res.x[0]))
        b_opt = float(res.x[1])
        sig = _stable_sigmoid(a_opt * arr + b_opt)
        probs = safe_normalize_probabilities(sig)
        return FittedCalibrator(
            method=cal_method,
            score_kind=score_kind,
            n_classes=k,
            params={"a": a_opt, "b": b_opt},
            fit_n_samples=n,
            fit_nll=compute_nll(probs, y),
            converged=bool(res.success),
        )

    raise CalibrationError(f"Unsupported calibration method: {cal_method!r}.")


def transform_scores(scores: Any, calibrator: FittedCalibrator) -> np.ndarray:
    """Deterministically transform compatible model scores into calibrated probabilities."""
    arr = _as_2d_float64(scores, name="scores")
    if arr.shape[1] != calibrator.n_classes:
        raise CalibrationError(
            f"Score dimension mismatch: calibrator expects {calibrator.n_classes} classes, "
            f"got {arr.shape[1]}."
        )

    m = calibrator.method
    if m == CalibratorType.IDENTITY_PROBABILITY:
        probs = safe_normalize_probabilities(arr)
    elif m == CalibratorType.SOFTMAX_REFERENCE:
        probs = stable_softmax(arr, temperature=1.0)
    elif m == CalibratorType.TEMPERATURE_SCALING:
        probs = stable_softmax(arr, temperature=float(calibrator.params["temperature"]))
    elif m == CalibratorType.TEMPERATURE_SCALING_LOGP:
        log_p = np.log(safe_normalize_probabilities(arr))
        probs = stable_softmax(log_p, temperature=float(calibrator.params["temperature"]))
    elif m == CalibratorType.SHRINKAGE_BLEND:
        alpha = float(calibrator.params["alpha"])
        norm_p = safe_normalize_probabilities(arr)
        probs = (1.0 - alpha) * norm_p + alpha * (1.0 / calibrator.n_classes)
    elif m == CalibratorType.PLATT_SIGMOID_SHARED:
        a = float(calibrator.params["a"])
        b = float(calibrator.params["b"])
        sig = _stable_sigmoid(a * arr + b)
        probs = safe_normalize_probabilities(sig)
    else:
        raise CalibrationError(f"Unsupported calibrator method: {m!r}.")

    return validate_probabilities(probs, atol=1e-6)


def save_calibrator_artifact(
    output_path: str | Path,
    *,
    calibrator: FittedCalibrator,
    labels: Sequence[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Save a versioned, checksum-protected calibration artifact JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(labels) != calibrator.n_classes:
        raise CalibrationError(
            f"labels length ({len(labels)}) must match calibrator.n_classes "
            f"({calibrator.n_classes})."
        )
    payload: dict[str, Any] = {
        "schema_version": CALIBRATION_ARTIFACT_SCHEMA_VERSION,
        "labels": list(labels),
        "calibrator": calibrator.to_dict(),
        "metadata": metadata,
    }
    payload["artifact_checksum"] = canonical_json_sha256(payload)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def load_calibrator_artifact(
    artifact_path: str | Path,
    *,
    expected_dataset_hash: str | None = None,
    expected_catalog_hash: str | None = None,
    expected_split_manifest_hash: str | None = None,
    expected_base_model_artifact_hash: str | None = None,
    expected_score_kind: ScoreKind | None = None,
    expected_labels: Sequence[str] | None = None,
) -> tuple[FittedCalibrator, list[str], dict[str, Any]]:
    """Load and strictly validate a calibration artifact. Never falls back silently."""
    path = Path(artifact_path)
    if not path.is_file():
        raise CalibrationError(f"Calibration artifact not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Corrupted calibration artifact {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise CalibrationError(f"Calibration artifact {path} must be a JSON object.")
    if raw.get("schema_version") != CALIBRATION_ARTIFACT_SCHEMA_VERSION:
        raise CalibrationError(
            f"Unsupported calibration schema_version {raw.get('schema_version')!r}; "
            f"expected {CALIBRATION_ARTIFACT_SCHEMA_VERSION!r}."
        )

    recorded_checksum = raw.get("artifact_checksum")
    if not isinstance(recorded_checksum, str) or not recorded_checksum:
        raise CalibrationError(f"Missing artifact_checksum in {path}.")
    verify_payload = {k: v for k, v in raw.items() if k != "artifact_checksum"}
    actual_checksum = canonical_json_sha256(verify_payload)
    if actual_checksum != recorded_checksum:
        raise CalibrationError(
            f"Calibration artifact checksum mismatch for {path}: "
            f"expected={recorded_checksum}, actual={actual_checksum}."
        )

    calibrator = FittedCalibrator.from_dict(raw["calibrator"])
    labels = list(raw.get("labels") or [])
    if len(labels) != calibrator.n_classes:
        raise CalibrationError(
            f"Artifact labels count ({len(labels)}) != calibrator n_classes "
            f"({calibrator.n_classes})."
        )
    metadata = dict(raw.get("metadata") or {})

    if expected_score_kind is not None and calibrator.score_kind != expected_score_kind:
        raise CalibrationError(
            f"ScoreKind mismatch: artifact={calibrator.score_kind.value!r}, "
            f"expected={expected_score_kind.value!r}."
        )
    if expected_labels is not None and labels != list(expected_labels):
        raise CalibrationError(
            "Class ordering mismatch between calibration artifact and expected labels."
        )
    if expected_dataset_hash and metadata.get("dataset_hash") != expected_dataset_hash:
        raise CalibrationError(
            f"Stale dataset_hash in calibrator: artifact={metadata.get('dataset_hash')}, "
            f"expected={expected_dataset_hash}."
        )
    if expected_catalog_hash and metadata.get("catalog_hash") != expected_catalog_hash:
        raise CalibrationError(
            f"Stale catalog_hash in calibrator: artifact={metadata.get('catalog_hash')}, "
            f"expected={expected_catalog_hash}."
        )
    if (
        expected_split_manifest_hash
        and metadata.get("split_manifest_hash") != expected_split_manifest_hash
    ):
        raise CalibrationError(
            f"Stale split_manifest_hash in calibrator: "
            f"artifact={metadata.get('split_manifest_hash')}, "
            f"expected={expected_split_manifest_hash}."
        )
    if (
        expected_base_model_artifact_hash
        and metadata.get("base_model_artifact_hash") != expected_base_model_artifact_hash
    ):
        raise CalibrationError(
            f"Base model hash mismatch in calibrator: "
            f"artifact={metadata.get('base_model_artifact_hash')}, "
            f"expected={expected_base_model_artifact_hash}."
        )

    return calibrator, labels, metadata


def render_reliability_diagram_svg(
    title: str,
    before_bins: Sequence[dict[str, Any]],
    after_bins: Sequence[dict[str, Any]],
    *,
    before_label: str,
    after_label: str,
    before_ece: float,
    after_ece: float,
    before_nll: float,
    after_nll: float,
) -> str:
    """Render a crisp, dependency-free SVG reliability diagram comparing before/after."""
    width, height = 760, 360
    pad_l, pad_t, plot_w, plot_h = 58, 56, 300, 230
    gap_between = 72

    def _panel(
        x0: int,
        panel_title: str,
        bins: Sequence[dict[str, Any]],
        ece: float,
        nll: float,
        bar_color: str,
    ) -> list[str]:
        parts: list[str] = [
            f'<rect x="{x0}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
            f'fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>',
            f'<text x="{x0 + plot_w / 2:.1f}" y="{pad_t - 12}" text-anchor="middle" '
            f'font-size="13" font-weight="600" fill="#111827">{panel_title}</text>',
            f'<text x="{x0 + plot_w / 2:.1f}" y="{pad_t + plot_h + 44}" text-anchor="middle" '
            f'font-size="11" fill="#374151">ECE={ece:.4f} | NLL={nll:.4f}</text>',
        ]
        # Grid lines
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = x0 + t * plot_w
            gy = pad_t + (1.0 - t) * plot_h
            parts.append(
                f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + plot_w}" y2="{gy:.1f}" '
                f'stroke="#e5e7eb" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" '
                f'fill="#6b7280">{t:.2f}</text>'
            )
            parts.append(
                f'<text x="{gx:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" '
                f'font-size="10" fill="#6b7280">{t:.2f}</text>'
            )

        # Diagonal perfect calibration line
        parts.append(
            f'<line x1="{x0}" y1="{pad_t + plot_h}" x2="{x0 + plot_w}" y2="{pad_t}" '
            f'stroke="#374151" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )

        # Bars
        for b in bins:
            if b["count"] == 0 or b["accuracy"] is None:
                continue
            lo = float(b["lower"])
            hi = float(b["upper"])
            bx = x0 + lo * plot_w + 1.5
            bw = max((hi - lo) * plot_w - 3.0, 2.0)
            bh = float(b["accuracy"]) * plot_h
            by = pad_t + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'fill="{bar_color}" fill-opacity="0.82" stroke="#1f2937" stroke-width="0.6"/>'
            )
            # Sample count inside/above bar
            label_y = max(pad_t + 11, by - 4)
            parts.append(
                f'<text x="{bx + bw / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-size="8.5" fill="#111827">{b["count"]}</text>'
            )

        parts.append(
            f'<text x="{x0 + plot_w / 2:.1f}" y="{pad_t + plot_h + 29}" text-anchor="middle" '
            f'font-size="10.5" fill="#374151">Mean Confidence</text>'
        )
        return parts

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="15" '
        f'font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="11" '
        f'fill="#374151" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">'
        f"Empirical Accuracy</text>",
    ]
    svg_lines.extend(
        _panel(pad_l, f"Before: {before_label}", before_bins, before_ece, before_nll, "#9ca3af")
    )
    svg_lines.extend(
        _panel(
            pad_l + plot_w + gap_between,
            f"After: {after_label}",
            after_bins,
            after_ece,
            after_nll,
            "#2563eb",
        )
    )
    svg_lines.append("</svg>")
    return "\n".join(svg_lines) + "\n"
