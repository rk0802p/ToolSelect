"""Selective prediction, abstention thresholds, typed routing decisions & artifacts (Phase 9).

Design invariants:
- A RoutingDecision NEVER grants execution authorization (``execution_authorized=False``).
- Model predictions are untrusted recommendations; Phase 11 handles full structured
  argument extraction and ``needs_arguments`` gating, and Phase 12 handles permissions.
- Threshold selection distinguishes **policy-tuned** metrics from **5-fold group
  cross-fitted** metrics on the ``policy`` split.
- Strict artifact checksum and hash compatibility checks; zero silent fallback.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import f1_score

from toolselect.calibration import canonical_json_sha256
from toolselect.ood import LearnedOODBundle, ReferenceSimilarityIndex

POLICY_ARTIFACT_SCHEMA_VERSION: Final[str] = "1.0.0"
POLICY_JSON_FILENAME: Final[str] = "policy.json"
DETECTOR_BUNDLE_FILENAME: Final[str] = "ood_bundle.joblib"
REF_INDEX_FILENAME: Final[str] = "ref_index.joblib"

PURE_UNCERTAINTY_OOD_SIGNALS: Final[frozenset[str]] = frozenset(
    {
        "max_calibrated_prob",
        "top1_top2_margin",
        "neg_entropy",
        "top3_prob_mass",
        "energy_score",
        "raw_top1_score",
    }
)


@dataclass(frozen=True)
class OodFeatureDependencies:
    """Exact runtime feature dependencies required by a Phase 9 policy artifact."""

    primary_ood_signal: str
    needs_embeddings: bool
    needs_ref_index: bool
    needs_ref_index_embeddings: bool
    needs_learned_bundle: bool
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_ood_signal": self.primary_ood_signal,
            "needs_embeddings": self.needs_embeddings,
            "needs_ref_index": self.needs_ref_index,
            "needs_ref_index_embeddings": self.needs_ref_index_embeddings,
            "needs_learned_bundle": self.needs_learned_bundle,
            "mode": self.mode,
        }


def resolve_ood_dependencies(
    *,
    primary_ood_signal: str,
    requires_embeddings: bool,
    has_ref_index_embeddings: bool,
    learned_bundle_feature_names: Sequence[str] | None = None,
) -> OodFeatureDependencies:
    """Determine the minimal feature set needed without changing policy decisions.

    - Pure uncertainty signals (e.g. ``neg_entropy``, ``max_calibrated_prob``) only need
      classifier logits/probabilities, never ``ReferenceSimilarityIndex`` or MiniLM.
    - ``ood_lr_uncertainty`` only needs the uncertainty columns (no ref-index / MiniLM).
    - Hybrid or unknown signals conservatively keep all available dependencies enabled.
    """
    if primary_ood_signal in PURE_UNCERTAINTY_OOD_SIGNALS:
        return OodFeatureDependencies(
            primary_ood_signal=primary_ood_signal,
            needs_embeddings=bool(requires_embeddings),
            needs_ref_index=False,
            needs_ref_index_embeddings=False,
            needs_learned_bundle=False,
            mode=(
                "classifier_embeddings_only" if requires_embeddings else "uncertainty_only_sparse"
            ),
        )

    if primary_ood_signal == "ood_lr_uncertainty":
        # Verify no similarity features sneak in if feature names are supplied.
        sim_needed = False
        if learned_bundle_feature_names:
            sim_needed = any(
                name not in PURE_UNCERTAINTY_OOD_SIGNALS for name in learned_bundle_feature_names
            )
        if not sim_needed:
            return OodFeatureDependencies(
                primary_ood_signal=primary_ood_signal,
                needs_embeddings=bool(requires_embeddings),
                needs_ref_index=False,
                needs_ref_index_embeddings=False,
                needs_learned_bundle=True,
                mode=(
                    "classifier_embeddings_only"
                    if requires_embeddings
                    else "uncertainty_bundle_sparse"
                ),
            )

    # Conservative default for similarity-based, hybrid, or unknown detectors
    ref_needs_emb = bool(has_ref_index_embeddings)
    return OodFeatureDependencies(
        primary_ood_signal=primary_ood_signal,
        needs_embeddings=bool(requires_embeddings or ref_needs_emb),
        needs_ref_index=True,
        needs_ref_index_embeddings=ref_needs_emb,
        needs_learned_bundle=True,
        mode="hybrid_with_ref_index",
    )


class PolicyError(RuntimeError):
    """Raised when policy configuration, thresholds, or saved artifacts are invalid."""


class DecisionType(StrEnum):
    """Explicit routing decision types emitted by the Phase 9 policy layer."""

    ROUTE = "route"
    NEEDS_ARGUMENTS = "needs_arguments"
    CLARIFY = "clarify"
    MULTI_INTENT = "multi_intent"
    NO_TOOL = "no_tool"
    UNSUPPORTED = "unsupported"
    ABSTAIN = "abstain"


class RoutingDecision(BaseModel):
    """Structured, typed output from the calibrated OOD + abstention policy layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_type: DecisionType
    selected_tool: str | None = None
    candidate_tools: list[dict[str, Any]] = Field(default_factory=list)
    calibrated_confidence: float
    raw_score_kind: str
    top1_raw_score: float
    top1_top2_margin: float
    uncertainty_scores: dict[str, float] = Field(default_factory=dict)
    reason_code: str
    reason_detail: str
    threshold_info: dict[str, Any] = Field(default_factory=dict)
    model_version: str
    policy_version: str
    execution_authorized: bool = False
    argument_extraction_complete: bool = False


@dataclass(frozen=True)
class PolicyThresholds:
    """Immutable decision-policy threshold parameters."""

    primary_ood_signal: str
    ood_threshold: float
    min_confidence_threshold: float
    clarify_margin_threshold: float
    conservative_missing_args: bool = True
    operating_point_name: str = "balanced_far10"
    policy_objective: str = "max_correct_accept_subject_to_far_le_0.10"

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_ood_signal": self.primary_ood_signal,
            "ood_threshold": round(float(self.ood_threshold), 6),
            "min_confidence_threshold": round(float(self.min_confidence_threshold), 6),
            "clarify_margin_threshold": round(float(self.clarify_margin_threshold), 6),
            "conservative_missing_args": bool(self.conservative_missing_args),
            "operating_point_name": self.operating_point_name,
            "policy_objective": self.policy_objective,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyThresholds:
        try:
            return cls(
                primary_ood_signal=str(data["primary_ood_signal"]),
                ood_threshold=float(data["ood_threshold"]),
                min_confidence_threshold=float(data["min_confidence_threshold"]),
                clarify_margin_threshold=float(data["clarify_margin_threshold"]),
                conservative_missing_args=bool(data.get("conservative_missing_args", True)),
                operating_point_name=str(data.get("operating_point_name", "custom")),
                policy_objective=str(data.get("policy_objective", "custom")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyError(f"Invalid PolicyThresholds payload: {exc}") from exc


def decide_single(
    *,
    calibrated_probs: np.ndarray,
    raw_scores: np.ndarray,
    score_kind: str,
    classes: Sequence[str],
    ood_scores: dict[str, float],
    thresholds: PolicyThresholds,
    model_version: str,
    policy_version: str,
    top_k: int = 3,
    is_missing_arguments_hint: bool = False,
) -> RoutingDecision:
    """Apply the Phase 9 decision policy to one request's calibrated & OOD scores."""
    if thresholds.primary_ood_signal not in ood_scores:
        raise PolicyError(
            f"Primary OOD signal {thresholds.primary_ood_signal!r} missing from ood_scores. "
            f"Available: {sorted(ood_scores)}."
        )
    probs = np.asarray(calibrated_probs, dtype=np.float64).reshape(-1)
    raw = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if probs.shape != raw.shape or probs.shape[0] != len(classes):
        raise PolicyError("calibrated_probs, raw_scores, and classes must align in length.")

    order = np.argsort(-probs, kind="stable")
    k = min(max(1, top_k), len(classes))
    candidates = [
        {
            "rank": rank + 1,
            "tool_id": str(classes[int(idx)]),
            "calibrated_prob": round(float(probs[int(idx)]), 6),
            "raw_score": round(float(raw[int(idx)]), 6),
        }
        for rank, idx in enumerate(order[:k])
    ]
    top1_idx = int(order[0])
    top1_tool = str(classes[top1_idx])
    top1_prob = float(probs[top1_idx])
    top2_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = top1_prob - top2_prob
    top1_raw = float(raw[top1_idx])
    primary_ood = float(ood_scores[thresholds.primary_ood_signal])
    clean_ood = {name: round(float(val), 6) for name, val in sorted(ood_scores.items())}
    t_info = thresholds.to_dict()

    if primary_ood < thresholds.ood_threshold:
        return RoutingDecision(
            decision_type=DecisionType.ABSTAIN,
            selected_tool=None,
            candidate_tools=candidates,
            calibrated_confidence=round(top1_prob, 6),
            raw_score_kind=score_kind,
            top1_raw_score=round(top1_raw, 6),
            top1_top2_margin=round(margin, 6),
            uncertainty_scores=clean_ood,
            reason_code="ood_score_below_threshold",
            reason_detail=(
                f"{thresholds.primary_ood_signal}={primary_ood:.4f} < "
                f"threshold={thresholds.ood_threshold:.4f}; abstaining conservatively."
            ),
            threshold_info=t_info,
            model_version=model_version,
            policy_version=policy_version,
            execution_authorized=False,
            argument_extraction_complete=False,
        )

    if top1_prob < thresholds.min_confidence_threshold:
        return RoutingDecision(
            decision_type=DecisionType.ABSTAIN,
            selected_tool=None,
            candidate_tools=candidates,
            calibrated_confidence=round(top1_prob, 6),
            raw_score_kind=score_kind,
            top1_raw_score=round(top1_raw, 6),
            top1_top2_margin=round(margin, 6),
            uncertainty_scores=clean_ood,
            reason_code="low_calibrated_confidence",
            reason_detail=(
                f"max_calibrated_prob={top1_prob:.4f} < "
                f"min_confidence_threshold={thresholds.min_confidence_threshold:.4f}."
            ),
            threshold_info=t_info,
            model_version=model_version,
            policy_version=policy_version,
            execution_authorized=False,
            argument_extraction_complete=False,
        )

    if margin < thresholds.clarify_margin_threshold:
        return RoutingDecision(
            decision_type=DecisionType.CLARIFY,
            selected_tool=None,
            candidate_tools=candidates,
            calibrated_confidence=round(top1_prob, 6),
            raw_score_kind=score_kind,
            top1_raw_score=round(top1_raw, 6),
            top1_top2_margin=round(margin, 6),
            uncertainty_scores=clean_ood,
            reason_code="low_top1_top2_margin",
            reason_detail=(
                f"top1_top2_margin={margin:.4f} < "
                f"clarify_margin_threshold={thresholds.clarify_margin_threshold:.4f}; "
                "requesting clarification between top candidates."
            ),
            threshold_info=t_info,
            model_version=model_version,
            policy_version=policy_version,
            execution_authorized=False,
            argument_extraction_complete=False,
        )

    if is_missing_arguments_hint and thresholds.conservative_missing_args:
        return RoutingDecision(
            decision_type=DecisionType.NEEDS_ARGUMENTS,
            selected_tool=top1_tool,
            candidate_tools=candidates,
            calibrated_confidence=round(top1_prob, 6),
            raw_score_kind=score_kind,
            top1_raw_score=round(top1_raw, 6),
            top1_top2_margin=round(margin, 6),
            uncertainty_scores=clean_ood,
            reason_code="missing_required_arguments",
            reason_detail=(
                f"Tool {top1_tool!r} selected but required arguments are missing "
                "(full extraction deferred to Phase 11)."
            ),
            threshold_info=t_info,
            model_version=model_version,
            policy_version=policy_version,
            execution_authorized=False,
            argument_extraction_complete=False,
        )

    return RoutingDecision(
        decision_type=DecisionType.ROUTE,
        selected_tool=top1_tool,
        candidate_tools=candidates,
        calibrated_confidence=round(top1_prob, 6),
        raw_score_kind=score_kind,
        top1_raw_score=round(top1_raw, 6),
        top1_top2_margin=round(margin, 6),
        uncertainty_scores=clean_ood,
        reason_code="confident_single_tool",
        reason_detail=(
            f"Passed OOD ({primary_ood:.4f} >= {thresholds.ood_threshold:.4f}), "
            f"confidence ({top1_prob:.4f} >= {thresholds.min_confidence_threshold:.4f}), "
            f"and margin ({margin:.4f} >= {thresholds.clarify_margin_threshold:.4f})."
        ),
        threshold_info=t_info,
        model_version=model_version,
        policy_version=policy_version,
        execution_authorized=False,
        argument_extraction_complete=False,
    )


def compute_selective_metrics(
    *,
    y_supported: np.ndarray,
    gold_tools: Sequence[str | None],
    pred_tools: Sequence[str],
    cal_probs: np.ndarray,
    ood_scores: np.ndarray,
    thresholds: PolicyThresholds,
    label_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate selective routing, abstention, and clarification metrics at thresholds."""
    y_sup = np.asarray(y_supported, dtype=np.int64)
    n_total = len(y_sup)
    n_sup = int(np.sum(y_sup == 1))
    n_ood = int(np.sum(y_sup == 0))
    if n_total == 0 or n_sup == 0 or n_ood == 0:
        raise PolicyError("Selective metrics require non-empty supported and non-supported sets.")

    sorted_p = np.sort(cal_probs, axis=1)
    max_p = sorted_p[:, -1]
    margin = max_p - sorted_p[:, -2]

    accepted_mask = (
        (ood_scores >= thresholds.ood_threshold)
        & (max_p >= thresholds.min_confidence_threshold)
        & (margin >= thresholds.clarify_margin_threshold)
    )
    clarify_mask = (
        (ood_scores >= thresholds.ood_threshold)
        & (max_p >= thresholds.min_confidence_threshold)
        & (margin < thresholds.clarify_margin_threshold)
    )
    abstain_mask = ~(accepted_mask | clarify_mask)

    sup_mask = y_sup == 1
    ood_mask = y_sup == 0
    correct_mask = np.array(
        [
            bool(y_sup[i] == 1 and gold_tools[i] is not None and pred_tools[i] == gold_tools[i])
            for i in range(n_total)
        ],
        dtype=bool,
    )

    n_acc = int(np.sum(accepted_mask))
    n_acc_sup = int(np.sum(accepted_mask & sup_mask))
    n_acc_ood = int(np.sum(accepted_mask & ood_mask))
    n_acc_correct = int(np.sum(accepted_mask & correct_mask))
    n_acc_wrong_sup = n_acc_sup - n_acc_correct

    overall_cov = n_acc / n_total
    sup_cov = n_acc_sup / n_sup
    sel_acc = (n_acc_correct / n_acc) if n_acc > 0 else 0.0
    sel_risk = (1.0 - sel_acc) if n_acc > 0 else 0.0
    correct_accept_rate = n_acc_correct / n_sup
    incorrect_sup_accept_rate = n_acc_wrong_sup / n_sup
    ood_accept_rate = n_acc_ood / n_ood  # FAR on non-supported
    sup_abstain_rate = int(np.sum(abstain_mask & sup_mask)) / n_sup
    sup_clarify_rate = int(np.sum(clarify_mask & sup_mask)) / n_sup
    ood_clarify_rate = int(np.sum(clarify_mask & ood_mask)) / n_ood
    ood_reject_rate = 1.0 - ood_accept_rate

    acc_macro_f1 = 0.0
    if n_acc_sup > 0:
        sup_acc_idx = np.where(accepted_mask & sup_mask)[0]
        y_true_acc = [str(gold_tools[int(i)]) for i in sup_acc_idx]
        y_pred_acc = [str(pred_tools[int(i)]) for i in sup_acc_idx]
        acc_macro_f1 = float(f1_score(y_true_acc, y_pred_acc, average="macro", zero_division=0))

    per_category: dict[str, dict[str, Any]] = {}
    if label_types is not None:
        for lt in sorted(set(label_types)):
            idxs = np.array([i for i, x in enumerate(label_types) if x == lt], dtype=np.int64)
            per_category[lt] = {
                "count": len(idxs),
                "route_accepted": int(np.sum(accepted_mask[idxs])),
                "clarify": int(np.sum(clarify_mask[idxs])),
                "abstain": int(np.sum(abstain_mask[idxs])),
                "route_accept_rate": round(float(np.mean(accepted_mask[idxs])), 6),
                "clarify_rate": round(float(np.mean(clarify_mask[idxs])), 6),
                "abstain_rate": round(float(np.mean(abstain_mask[idxs])), 6),
            }

    return {
        "n_total": n_total,
        "n_supported": n_sup,
        "n_non_supported": n_ood,
        "n_accepted": n_acc,
        "n_accepted_supported": n_acc_sup,
        "n_accepted_correct": n_acc_correct,
        "n_accepted_wrong_supported": n_acc_wrong_sup,
        "n_accepted_non_supported": n_acc_ood,
        "overall_coverage": round(overall_cov, 6),
        "supported_coverage": round(sup_cov, 6),
        "selective_accuracy": round(sel_acc, 6),
        "selective_risk": round(sel_risk, 6),
        "accepted_supported_macro_f1": round(acc_macro_f1, 6),
        "correct_tool_acceptance_rate": round(correct_accept_rate, 6),
        "incorrect_tool_acceptance_rate": round(incorrect_sup_accept_rate, 6),
        "unsupported_acceptance_rate_far": round(ood_accept_rate, 6),
        "unsupported_rejection_rate": round(ood_reject_rate, 6),
        "supported_abstention_rate": round(sup_abstain_rate, 6),
        "supported_clarify_rate": round(sup_clarify_rate, 6),
        "non_supported_clarify_rate": round(ood_clarify_rate, 6),
        "per_category": per_category,
    }


def compute_risk_coverage_curve(
    *,
    y_supported: np.ndarray,
    gold_tools: Sequence[str | None],
    pred_tools: Sequence[str],
    scores: np.ndarray,
    n_points: int = 51,
) -> dict[str, Any]:
    """Compute risk-coverage curve and AURC over all requests (non-supported count as risk)."""
    y_sup = np.asarray(y_supported, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y_sup)
    correct = np.array(
        [
            bool(y_sup[i] == 1 and gold_tools[i] is not None and pred_tools[i] == gold_tools[i])
            for i in range(n)
        ],
        dtype=np.float64,
    )
    order = np.argsort(-s, kind="stable")
    sorted_corr = correct[order]
    cum_corr = np.cumsum(sorted_corr)
    counts = np.arange(1, n + 1, dtype=np.float64)
    coverages = counts / float(n)
    risks = 1.0 - (cum_corr / counts)
    aurc = float(np.trapezoid(risks, coverages))

    # Downsample for compact JSON storage.
    idxs = np.unique(np.linspace(0, n - 1, num=min(n_points, n), dtype=int))
    curve = [
        {
            "coverage": round(float(coverages[i]), 5),
            "selective_risk": round(float(risks[i]), 5),
            "selective_accuracy": round(float(1.0 - risks[i]), 5),
            "threshold": round(float(s[order[i]]), 6),
        }
        for i in idxs
    ]
    # Also report risk at key coverage targets.
    risk_at_cov: dict[str, float] = {}
    for target in (0.50, 0.70, 0.80, 0.90):
        pos = int(np.searchsorted(coverages, target))
        pos = min(pos, n - 1)
        risk_at_cov[f"{target:.2f}"] = round(float(risks[pos]), 6)

    return {
        "aurc": round(aurc, 6),
        "risk_at_coverage": risk_at_cov,
        "curve": curve,
    }


def select_ood_threshold_for_max_far(
    *,
    y_supported: np.ndarray,
    gold_tools: Sequence[str | None],
    pred_tools: Sequence[str],
    scores: np.ndarray,
    max_far: float = 0.10,
    n_grid: int = 101,
) -> float:
    """Select the lowest score threshold achieving non-supported FAR <= max_far."""
    y_sup = np.asarray(y_supported, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    ood_scores = s[y_sup == 0]
    if len(ood_scores) == 0:
        raise PolicyError("Cannot select OOD threshold without non-supported samples.")
    # Exact quantile candidate guarantees FAR <= max_far on the tuning set.
    candidates = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_grid)))
    candidates = np.sort(np.concatenate([candidates, np.array([float(np.max(ood_scores)) + 1e-6])]))

    best_thresh = float(candidates[-1])
    best_correct_rate = -1.0
    sup_mask = y_sup == 1
    n_sup = max(1, int(np.sum(sup_mask)))
    correct = np.array(
        [
            bool(y_sup[i] == 1 and gold_tools[i] is not None and pred_tools[i] == gold_tools[i])
            for i in range(len(y_sup))
        ],
        dtype=bool,
    )
    for t in candidates:
        far = float(np.mean(ood_scores >= t))
        if far <= max_far + 1e-12:
            cr = float(np.sum(correct & (s >= t))) / n_sup
            if cr > best_correct_rate:
                best_correct_rate = cr
                best_thresh = float(t)
    return best_thresh


def _assign_simple_group_folds(
    group_ids: Sequence[str],
    y_binary: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic stratified group-aware k-fold assignment without splitting any group."""
    groups_sup: list[str] = []
    groups_ood: list[str] = []
    seen: dict[str, int] = {}
    for g, yb in zip(group_ids, y_binary, strict=True):
        key = str(g)
        if key not in seen:
            seen[key] = int(yb)
            if int(yb) == 1:
                groups_sup.append(key)
            else:
                groups_ood.append(key)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups_sup)
    rng.shuffle(groups_ood)
    grp_to_fold: dict[str, int] = {}
    for idx, g in enumerate(groups_sup):
        grp_to_fold[g] = idx % n_folds
    for idx, g in enumerate(groups_ood):
        grp_to_fold[g] = idx % n_folds
    return np.array([grp_to_fold[str(g)] for g in group_ids], dtype=np.int64)


def cross_fit_policy_thresholds(
    *,
    y_supported: np.ndarray,
    gold_tools: Sequence[str | None],
    pred_tools: Sequence[str],
    cal_probs: np.ndarray,
    ood_scores: np.ndarray,
    primary_ood_signal: str,
    group_ids: Sequence[str],
    label_types: Sequence[str],
    max_far: float = 0.10,
    min_confidence_threshold: float = 0.0,
    clarify_margin_threshold: float = 0.10,
    conservative_missing_args: bool = True,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[PolicyThresholds, dict[str, Any], dict[str, Any]]:
    """Select policy threshold on full policy split AND evaluate via 5-fold group cross-fit."""
    n = len(y_supported)
    folds = _assign_simple_group_folds(
        group_ids,
        np.asarray(y_supported, dtype=np.int64),
        n_folds=n_folds,
        seed=seed,
    )

    oof_accepted = np.zeros(n, dtype=bool)
    oof_clarify = np.zeros(n, dtype=bool)
    fold_thresholds: list[float] = []

    sorted_p = np.sort(cal_probs, axis=1)
    max_p = sorted_p[:, -1]
    margin = max_p - sorted_p[:, -2]

    for fold_idx in range(n_folds):
        val_mask = np.array([f == fold_idx for f in folds], dtype=bool)
        fit_mask = ~val_mask
        t_fold = select_ood_threshold_for_max_far(
            y_supported=y_supported[fit_mask],
            gold_tools=[gold_tools[i] for i in np.where(fit_mask)[0]],
            pred_tools=[pred_tools[i] for i in np.where(fit_mask)[0]],
            scores=ood_scores[fit_mask],
            max_far=max_far,
        )
        fold_thresholds.append(round(t_fold, 6))
        pass_ood = ood_scores[val_mask] >= t_fold
        pass_conf = max_p[val_mask] >= min_confidence_threshold
        pass_margin = margin[val_mask] >= clarify_margin_threshold
        oof_accepted[val_mask] = pass_ood & pass_conf & pass_margin
        oof_clarify[val_mask] = pass_ood & pass_conf & (~pass_margin)

    # Summarize cross-fitted out-of-fold policy metrics.
    y_sup = np.asarray(y_supported, dtype=np.int64)
    sup_mask = y_sup == 1
    ood_mask = y_sup == 0
    correct_mask = np.array(
        [
            bool(y_sup[i] == 1 and gold_tools[i] is not None and pred_tools[i] == gold_tools[i])
            for i in range(n)
        ],
        dtype=bool,
    )
    n_sup = int(np.sum(sup_mask))
    n_ood = int(np.sum(ood_mask))
    n_acc = int(np.sum(oof_accepted))
    n_acc_corr = int(np.sum(oof_accepted & correct_mask))
    n_acc_sup = int(np.sum(oof_accepted & sup_mask))
    n_acc_ood = int(np.sum(oof_accepted & ood_mask))
    n_clar_sup = int(np.sum(oof_clarify & sup_mask))
    n_abst_sup = n_sup - n_acc_sup - n_clar_sup

    cf_metrics = {
        "evaluation_role": "policy_5fold_group_cross_fit",
        "fold_thresholds": fold_thresholds,
        "fold_threshold_mean": round(float(np.mean(fold_thresholds)), 6),
        "fold_threshold_std": round(float(np.std(fold_thresholds)), 6),
        "n_total": n,
        "n_supported": n_sup,
        "n_non_supported": n_ood,
        "n_accepted": n_acc,
        "n_accepted_supported": n_acc_sup,
        "n_accepted_correct": n_acc_corr,
        "n_accepted_wrong_supported": n_acc_sup - n_acc_corr,
        "n_accepted_non_supported": n_acc_ood,
        "n_rejected_non_supported": n_ood - n_acc_ood,
        "n_abstained_supported": n_abst_sup,
        "n_clarify_supported": n_clar_sup,
        "overall_coverage": round(n_acc / n, 6),
        "supported_coverage": round(n_acc_sup / n_sup, 6),
        "selective_accuracy": round((n_acc_corr / n_acc) if n_acc > 0 else 0.0, 6),
        "selective_risk": round((1.0 - n_acc_corr / n_acc) if n_acc > 0 else 0.0, 6),
        "correct_tool_acceptance_rate": round(n_acc_corr / n_sup, 6),
        "incorrect_tool_acceptance_rate": round((n_acc_sup - n_acc_corr) / n_sup, 6),
        "unsupported_acceptance_rate_far": round(n_acc_ood / n_ood, 6),
        "unsupported_rejection_rate": round(1.0 - (n_acc_ood / n_ood), 6),
        "supported_abstention_rate": round(n_abst_sup / n_sup, 6),
        "supported_clarify_rate": round(n_clar_sup / n_sup, 6),
    }

    full_t = select_ood_threshold_for_max_far(
        y_supported=y_sup,
        gold_tools=gold_tools,
        pred_tools=pred_tools,
        scores=ood_scores,
        max_far=max_far,
    )
    thresholds = PolicyThresholds(
        primary_ood_signal=primary_ood_signal,
        ood_threshold=full_t,
        min_confidence_threshold=min_confidence_threshold,
        clarify_margin_threshold=clarify_margin_threshold,
        conservative_missing_args=conservative_missing_args,
        operating_point_name=f"balanced_far{round(max_far * 100)}",
        policy_objective=f"max_correct_accept_subject_to_far_le_{max_far:.2f}",
    )
    tuned_metrics = compute_selective_metrics(
        y_supported=y_sup,
        gold_tools=gold_tools,
        pred_tools=pred_tools,
        cal_probs=cal_probs,
        ood_scores=ood_scores,
        thresholds=thresholds,
        label_types=label_types,
    )
    tuned_metrics["evaluation_role"] = "policy_tuned_full_split"
    return thresholds, cf_metrics, tuned_metrics


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_policy_artifact(
    *,
    output_dir: str | Path,
    metadata: dict[str, Any],
    ood_bundle: LearnedOODBundle,
    ref_index: ReferenceSimilarityIndex,
) -> Path:
    """Persist policy JSON, OOD detector bundle, and reference index with SHA-256 checksums."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle_path = out / DETECTOR_BUNDLE_FILENAME
    index_path = out / REF_INDEX_FILENAME
    policy_path = out / POLICY_JSON_FILENAME

    joblib.dump(ood_bundle, bundle_path, compress=3)
    joblib.dump(ref_index, index_path, compress=3)

    payload = dict(metadata)
    payload["schema_version"] = POLICY_ARTIFACT_SCHEMA_VERSION
    payload["file_checksums"] = {
        DETECTOR_BUNDLE_FILENAME: _sha256_file(bundle_path),
        REF_INDEX_FILENAME: _sha256_file(index_path),
    }
    payload["artifact_sha256"] = canonical_json_sha256(payload)
    policy_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return policy_path


def load_policy_artifact(
    policy_json_path: str | Path,
    *,
    expected_dataset_hash: str | None = None,
    expected_catalog_hash: str | None = None,
) -> tuple[dict[str, Any], PolicyThresholds, LearnedOODBundle, ReferenceSimilarityIndex]:
    """Load and strictly verify checksums and hashes of a saved Phase 9 policy artifact."""
    p = Path(policy_json_path)
    if not p.is_file():
        raise PolicyError(f"Policy artifact not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"Corrupted policy artifact JSON {p}: {exc}") from exc

    if raw.get("schema_version") != POLICY_ARTIFACT_SCHEMA_VERSION:
        raise PolicyError(
            f"Unsupported policy schema_version {raw.get('schema_version')!r}; "
            f"expected {POLICY_ARTIFACT_SCHEMA_VERSION!r}."
        )
    recorded_sha = raw.pop("artifact_sha256", None)
    actual_sha = canonical_json_sha256(raw)
    if recorded_sha != actual_sha:
        raise PolicyError(
            f"Policy artifact checksum mismatch for {p}: expected {recorded_sha}, got {actual_sha}."
        )
    raw["artifact_sha256"] = recorded_sha

    if expected_dataset_hash and raw.get("dataset_hash") != expected_dataset_hash:
        raise PolicyError(
            f"Dataset hash mismatch: policy={raw.get('dataset_hash')}, "
            f"expected={expected_dataset_hash}."
        )
    if expected_catalog_hash and raw.get("catalog_hash") != expected_catalog_hash:
        raise PolicyError(
            f"Catalog hash mismatch: policy={raw.get('catalog_hash')}, "
            f"expected={expected_catalog_hash}."
        )

    checksums = raw.get("file_checksums") or {}
    bundle_path = p.parent / DETECTOR_BUNDLE_FILENAME
    index_path = p.parent / REF_INDEX_FILENAME
    for fp, name in ((bundle_path, DETECTOR_BUNDLE_FILENAME), (index_path, REF_INDEX_FILENAME)):
        if not fp.is_file():
            raise PolicyError(f"Missing companion policy artifact file: {fp}")
        actual_f = _sha256_file(fp)
        if checksums.get(name) != actual_f:
            raise PolicyError(
                f"Checksum mismatch for {fp}: expected {checksums.get(name)}, got {actual_f}."
            )

    thresholds = PolicyThresholds.from_dict(raw["thresholds"])
    ood_bundle = joblib.load(bundle_path)
    ref_index = joblib.load(index_path)
    return raw, thresholds, ood_bundle, ref_index


def render_risk_coverage_svg(
    *,
    title: str,
    curves_by_label: dict[str, list[dict[str, float]]],
    output_path: str | Path,
) -> Path:
    """Render a compact standalone SVG risk-coverage curve without matplotlib."""
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]
    w, h = 680, 420
    pad_l, pad_r, pad_t, pad_b = 64, 30, 48, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w / 2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" '
        f'font-size="14" font-weight="bold" fill="#111827">{title}</text>',
    ]
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x = pad_l + tick * pw
        y = pad_t + (1.0 - tick) * ph
        lines.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#4b5563">{tick:.1f}</text>'
        )
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 3:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="10" fill="#4b5563">{tick:.1f}</text>'
        )

    lines.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
        'fill="none" stroke="#374151" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" '
        'font-family="sans-serif" font-size="11" fill="#111827">Coverage (Fraction Accepted)</text>'
    )
    lines.append(
        f'<text x="18" y="{pad_t + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {pad_t + ph / 2:.1f})" '
        'font-family="sans-serif" font-size="11" fill="#111827">Selective Risk (Error Rate)</text>'
    )

    for idx, (label, pts) in enumerate(curves_by_label.items()):
        color = colors[idx % len(colors)]
        d_parts = []
        for p in pts:
            x = pad_l + p["coverage"] * pw
            y = pad_t + (1.0 - p["selective_risk"]) * ph
            d_parts.append(f"{x:.1f},{y:.1f}")
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'points="{" ".join(d_parts)}"/>'
        )
        ly = pad_t + 16 + idx * 18
        lines.append(f'<rect x="{pad_l + 14}" y="{ly - 8}" width="12" height="3" fill="{color}"/>')
        lines.append(
            f'<text x="{pad_l + 32}" y="{ly - 3}" font-family="sans-serif" '
            f'font-size="10" fill="#111827">{label}</text>'
        )

    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
