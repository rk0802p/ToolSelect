"""Lightweight distribution-drift monitoring for ToolSelect (Phase 17).

Implements:
- Population Stability Index (PSI) for numeric score shifts (confidence, OOD scores).
- Jensen-Shannon divergence (normalized to [0, 1]) for categorical tool distributions.
- Absolute rate-shift checks for abstention and clarification rates.

Statistical discipline:
- Requires a configurable minimum sample size (default 30) before raising warnings/alerts.
- Uses authorized historical dev/policy statistics as reference distributions.
- Never fabricates production drift readings.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_psi(
    expected_probs: np.ndarray,
    actual_probs: np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index between two aligned probability histograms."""
    p = np.asarray(expected_probs, dtype=np.float64)
    q = np.asarray(actual_probs, dtype=np.float64)
    if p.shape != q.shape or p.size == 0:
        raise ValueError("expected_probs and actual_probs must have identical non-empty shape.")
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def compute_js_divergence(
    expected_probs: np.ndarray,
    actual_probs: np.ndarray,
    *,
    eps: float = 1e-12,
) -> float:
    """Compute symmetric Jensen-Shannon divergence in [0, 1] using log base 2."""
    p = np.asarray(expected_probs, dtype=np.float64)
    q = np.asarray(actual_probs, dtype=np.float64)
    if p.shape != q.shape or p.size == 0:
        raise ValueError("expected_probs and actual_probs must have identical non-empty shape.")
    p_sum = p.sum()
    q_sum = q.sum()
    if p_sum <= 0 or q_sum <= 0:
        return 0.0
    p = np.clip(p / p_sum, eps, None)
    q = np.clip(q / q_sum, eps, None)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def evaluate_numeric_drift(
    *,
    name: str,
    reference_mean: float,
    reference_std: float,
    current_values: list[float],
    bins: int = 8,
    min_samples: int = 30,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict[str, Any]:
    """Compare live numeric scores against a Gaussian-approximated reference histogram."""
    n = len(current_values)
    if n < min_samples:
        return {
            "metric": name,
            "method": "psi",
            "status": "insufficient_data",
            "n_current": n,
            "min_samples": min_samples,
            "score": None,
            "warn_threshold": psi_warn,
            "alert_threshold": psi_alert,
            "reference_mean": round(reference_mean, 6),
            "current_mean": round(float(np.mean(current_values)), 6) if n else None,
            "detail": f"Requires at least {min_samples} samples before evaluating drift.",
        }

    std = max(float(reference_std), 1e-4)
    # Build deterministic quantile-like bin edges around reference mean +/- 3 sigma
    edges = np.linspace(reference_mean - 3.0 * std, reference_mean + 3.0 * std, bins + 1)
    full_edges = np.concatenate(([-np.inf], edges, [np.inf]))

    # Expected probabilities under reference Normal(mean, std)
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf((x - reference_mean) / (std * math.sqrt(2.0))))

    exp_probs = np.array(
        [
            (_norm_cdf(float(full_edges[i + 1])) if np.isfinite(full_edges[i + 1]) else 1.0)
            - (_norm_cdf(float(full_edges[i])) if np.isfinite(full_edges[i]) else 0.0)
            for i in range(len(full_edges) - 1)
        ],
        dtype=np.float64,
    )
    arr = np.asarray(current_values, dtype=np.float64)
    counts, _ = np.histogram(arr, bins=full_edges)
    act_probs = counts.astype(np.float64) / max(1, counts.sum())

    psi = compute_psi(exp_probs, act_probs)
    status = "alert" if psi >= psi_alert else ("warn" if psi >= psi_warn else "ok")
    return {
        "metric": name,
        "method": "psi",
        "status": status,
        "n_current": n,
        "min_samples": min_samples,
        "score": round(psi, 6),
        "warn_threshold": psi_warn,
        "alert_threshold": psi_alert,
        "reference_mean": round(reference_mean, 6),
        "reference_std": round(std, 6),
        "current_mean": round(float(np.mean(arr)), 6),
        "current_std": round(float(np.std(arr)), 6),
        "detail": (f"PSI={psi:.4f} (warn>={psi_warn}, alert>={psi_alert})."),
    }


def evaluate_categorical_drift(
    *,
    name: str,
    reference_counts: dict[str, int],
    current_counts: dict[str, int],
    min_samples: int = 30,
    js_warn: float = 0.10,
    js_alert: float = 0.25,
) -> dict[str, Any]:
    """Compare live categorical counts (e.g. predicted tools) using JS divergence."""
    n_current = sum(current_counts.values())
    if n_current < min_samples:
        return {
            "metric": name,
            "method": "jensen_shannon_divergence",
            "status": "insufficient_data",
            "n_current": n_current,
            "min_samples": min_samples,
            "score": None,
            "warn_threshold": js_warn,
            "alert_threshold": js_alert,
            "detail": f"Requires at least {min_samples} predictions before evaluating drift.",
        }

    categories = sorted(set(reference_counts.keys()) | set(current_counts.keys()))
    p = np.array([reference_counts.get(c, 0) for c in categories], dtype=np.float64)
    q = np.array([current_counts.get(c, 0) for c in categories], dtype=np.float64)
    js = compute_js_divergence(p, q)
    status = "alert" if js >= js_alert else ("warn" if js >= js_warn else "ok")
    return {
        "metric": name,
        "method": "jensen_shannon_divergence",
        "status": status,
        "n_current": n_current,
        "min_samples": min_samples,
        "score": round(js, 6),
        "warn_threshold": js_warn,
        "alert_threshold": js_alert,
        "n_categories": len(categories),
        "detail": f"JS divergence={js:.4f} (warn>={js_warn}, alert>={js_alert}).",
    }


def evaluate_rate_drift(
    *,
    name: str,
    reference_rate: float,
    current_hits: int,
    current_total: int,
    min_samples: int = 30,
    abs_warn: float = 0.12,
    abs_alert: float = 0.25,
) -> dict[str, Any]:
    """Compare live abstention/clarification rate against historical policy reference."""
    if current_total < min_samples:
        return {
            "metric": name,
            "method": "absolute_rate_shift",
            "status": "insufficient_data",
            "n_current": current_total,
            "min_samples": min_samples,
            "score": None,
            "warn_threshold": abs_warn,
            "alert_threshold": abs_alert,
            "reference_rate": round(reference_rate, 6),
            "current_rate": (round(current_hits / current_total, 6) if current_total else None),
            "detail": f"Requires at least {min_samples} inferences before evaluating rate shift.",
        }

    current_rate = current_hits / current_total
    delta = abs(current_rate - reference_rate)
    status = "alert" if delta >= abs_alert else ("warn" if delta >= abs_warn else "ok")
    return {
        "metric": name,
        "method": "absolute_rate_shift",
        "status": status,
        "n_current": current_total,
        "min_samples": min_samples,
        "score": round(delta, 6),
        "warn_threshold": abs_warn,
        "alert_threshold": abs_alert,
        "reference_rate": round(reference_rate, 6),
        "current_rate": round(current_rate, 6),
        "delta_signed": round(current_rate - reference_rate, 6),
        "detail": (
            f"Rate={current_rate:.3f} vs ref={reference_rate:.3f} "
            f"(|delta|={delta:.3f}, warn>={abs_warn}, alert>={abs_alert})."
        ),
    }


def extract_reference_stats_from_policy(
    policy_meta: dict[str, Any] | None,
    tool_ids: list[str],
) -> dict[str, Any]:
    """Derive authorized reference distributions from Phase 9 policy/dev metadata."""
    default_tools = {tid: 1 for tid in sorted(tool_ids)}
    if not policy_meta:
        return {
            "source": "uniform_catalog_fallback",
            "confidence_mean": 0.85,
            "confidence_std": 0.18,
            "ood_signal": "neg_entropy",
            "ood_mean": -0.35,
            "ood_std": 0.50,
            "abstention_rate": 0.58,
            "clarification_rate": 0.05,
            "tool_counts": default_tools,
        }

    policy_ood = policy_meta.get("policy_ood_results") or {}
    conf_stats = policy_ood.get("max_calibrated_prob") or {}
    thresholds = policy_meta.get("selected_thresholds") or {}
    signal = str(thresholds.get("primary_ood_signal", "neg_entropy"))
    ood_stats = policy_ood.get(signal) or {}
    tuned = policy_meta.get("policy_tuned_metrics") or {}

    return {
        "source": f"policy_split_reference:{policy_meta.get('candidate_id', 'unknown')}",
        "confidence_mean": float(conf_stats.get("score_mean_supported", 0.90)),
        "confidence_std": float(conf_stats.get("score_std_supported", 0.16)),
        "ood_signal": signal,
        "ood_mean": float(ood_stats.get("score_mean_supported", -0.25)),
        "ood_std": float(ood_stats.get("score_std_supported", 0.45)),
        "abstention_rate": float(tuned.get("supported_abstention_rate", 0.58)),
        "clarification_rate": float(tuned.get("supported_clarify_rate", 0.0)),
        "tool_counts": default_tools,
    }


def evaluate_all_drift_checks(
    *,
    observations: dict[str, Any],
    reference: dict[str, Any],
    min_samples: int = 30,
) -> dict[str, Any]:
    """Run the complete suite of lightweight drift checks against live telemetry."""
    checks = [
        evaluate_numeric_drift(
            name="max_calibrated_prob",
            reference_mean=float(reference["confidence_mean"]),
            reference_std=float(reference["confidence_std"]),
            current_values=observations.get("confidence_scores", []),
            min_samples=min_samples,
        ),
        evaluate_numeric_drift(
            name=f"ood_score:{reference.get('ood_signal', 'primary')}",
            reference_mean=float(reference["ood_mean"]),
            reference_std=float(reference["ood_std"]),
            current_values=observations.get("ood_scores", []),
            min_samples=min_samples,
        ),
        evaluate_categorical_drift(
            name="predicted_tool_distribution",
            reference_counts=reference.get("tool_counts", {}),
            current_counts=observations.get("predicted_tool_counts", {}),
            min_samples=min_samples,
        ),
        evaluate_rate_drift(
            name="abstention_rate",
            reference_rate=float(reference["abstention_rate"]),
            current_hits=int(observations.get("n_abstain", 0)),
            current_total=int(observations.get("n_outcomes", 0)),
            min_samples=min_samples,
        ),
        evaluate_rate_drift(
            name="clarification_rate",
            reference_rate=float(reference["clarification_rate"]),
            current_hits=int(observations.get("n_clarify", 0)),
            current_total=int(observations.get("n_outcomes", 0)),
            min_samples=min_samples,
        ),
    ]

    statuses = {c["status"] for c in checks}
    if "alert" in statuses:
        overall = "alert"
    elif "warn" in statuses:
        overall = "warn"
    elif statuses == {"insufficient_data"}:
        overall = "insufficient_data"
    else:
        overall = "ok"

    return {
        "overall_status": overall,
        "reference_source": reference.get("source", "unknown"),
        "min_samples": min_samples,
        "checks": checks,
        "note": (
            "Reference distributions come from authorized historical policy/dev metadata "
            "(never sealed test data). Low sample counts report 'insufficient_data' "
            "instead of raising false alerts."
        ),
    }
