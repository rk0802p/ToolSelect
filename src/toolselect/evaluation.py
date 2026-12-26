"""Reusable prediction contracts and classification/ranking evaluation metrics.

Design principles:
- Pure Python stdlib (no NumPy/scikit-learn required for metric evaluation).
- Explicit score semantics: keyword heuristic scores, uncalibrated probabilities,
  uncalibrated log probabilities, and decision-function margins are never
  conflated with calibrated probabilities.
- Explicit metric contracts: fixed class ordering, ``zero_division=0.0``,
  no-match predictions counted as incorrect (never dropped), and explicit
  reporting of absent classes and slice sample counts.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from toolselect.dataset import DatasetRecord


class ScoreKind(StrEnum):
    """Explicit semantic meaning of a model's candidate score."""

    KEYWORD_HEURISTIC = "keyword_heuristic"
    PROBABILITY_UNCALIBRATED = "probability_uncalibrated"
    LOG_PROBABILITY_UNCALIBRATED = "log_probability_uncalibrated"
    DECISION_FUNCTION = "decision_function"
    RAW_LOGIT = "raw_logit"
    CALIBRATED_PROBABILITY = "calibrated_probability"


@dataclass(frozen=True)
class RankedCandidate:
    """One ranked tool prediction candidate with explicit 1-based rank."""

    tool_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class ToolPrediction:
    """Unified prediction record shared across keyword, classical, and neural models."""

    example_id: str
    predicted_tool: str | None
    score_kind: ScoreKind
    candidates: tuple[RankedCandidate, ...]
    no_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "predicted_tool": self.predicted_tool,
            "score_kind": self.score_kind.value,
            "no_match": self.no_match,
            "candidates": [asdict(c) for c in self.candidates],
        }


def rank_scores(
    labels: Sequence[str],
    scores: Sequence[float],
    *,
    top_k: int = 5,
) -> tuple[RankedCandidate, ...]:
    """Deterministically rank (label, score) pairs descending by score, then tool_id."""
    if len(labels) != len(scores):
        raise ValueError(f"labels length ({len(labels)}) must match scores length ({len(scores)}).")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    paired = sorted(
        ((str(lbl), float(sc)) for lbl, sc in zip(labels, scores, strict=True)),
        key=lambda item: (-item[1], item[0]),
    )
    limit = min(top_k, len(paired))
    return tuple(
        RankedCandidate(tool_id=lbl, score=sc, rank=idx + 1)
        for idx, (lbl, sc) in enumerate(paired[:limit])
    )


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def compute_classification_metrics(
    y_true: Sequence[str],
    predictions: Sequence[ToolPrediction],
    *,
    labels: Sequence[str],
    k_values: Sequence[int] = (1, 3, 5),
    macro_over_present_only: bool = False,
) -> dict[str, Any]:
    """Compute exact closed-set classification and top-K ranking metrics.

    Conventions:
    - ``labels`` defines the canonical class ordering for per-class output and
      the confusion matrix (row = true label, col = predicted label).
    - ``zero_division = 0.0`` for precision, recall, and F1 when denominator is 0.
    - When ``predicted_tool`` is ``None`` (keyword no-match), it counts as an
      error against ``y_true`` and increments ``no_match_count`` (it adds a FN
      for the true class and no FP for any tool class).
    - ``macro_over_present_only=False`` averages over all ``labels`` (treating
      absent classes strictly as 0.0); ``present_macro_*`` is always reported
      alongside so fold-level absences are never hidden.
    """
    n = len(y_true)
    if n != len(predictions):
        raise ValueError(f"y_true length ({n}) must match predictions length ({len(predictions)}).")
    label_list = list(labels)
    if not label_list:
        raise ValueError("labels must be non-empty.")
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_list)}

    cm = [[0 for _ in label_list] for _ in label_list]
    tp: dict[str, int] = dict.fromkeys(label_list, 0)
    fp: dict[str, int] = dict.fromkeys(label_list, 0)
    fn: dict[str, int] = dict.fromkeys(label_list, 0)
    support: dict[str, int] = dict.fromkeys(label_list, 0)

    correct = 0
    no_match_count = 0
    unknown_pred_count = 0
    reciprocal_ranks: list[float] = []
    topk_hits: dict[int, int] = dict.fromkeys(k_values, 0)

    for gold, pred in zip(y_true, predictions, strict=True):
        if gold not in label_to_idx:
            raise ValueError(f"Unknown gold label {gold!r} not in canonical labels.")
        support[gold] += 1
        g_idx = label_to_idx[gold]

        if pred.predicted_tool is None:
            no_match_count += 1
            fn[gold] += 1
        elif pred.predicted_tool == gold:
            correct += 1
            tp[gold] += 1
            cm[g_idx][g_idx] += 1
        else:
            fn[gold] += 1
            if pred.predicted_tool in label_to_idx:
                fp[pred.predicted_tool] += 1
                cm[g_idx][label_to_idx[pred.predicted_tool]] += 1
            else:
                unknown_pred_count += 1

        # Top-K recall and MRR (rank 1..len(candidates); 0.0 if absent)
        gold_rank: int | None = None
        for cand in pred.candidates:
            if cand.tool_id == gold:
                gold_rank = cand.rank
                break
        if gold_rank is not None:
            reciprocal_ranks.append(1.0 / gold_rank)
            for k in k_values:
                if gold_rank <= k:
                    topk_hits[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    per_class: dict[str, dict[str, Any]] = {}
    present_labels: list[str] = []
    for lbl in label_list:
        p = _safe_div(tp[lbl], tp[lbl] + fp[lbl])
        r = _safe_div(tp[lbl], tp[lbl] + fn[lbl])
        f1 = _safe_div(2.0 * p * r, p + r)
        sup = support[lbl]
        if sup > 0:
            present_labels.append(lbl)
        per_class[lbl] = {
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(f1, 6),
            "support": sup,
            "tp": tp[lbl],
            "fp": fp[lbl],
            "fn": fn[lbl],
        }

    def _macro_for(subset_labels: Sequence[str]) -> tuple[float, float, float]:
        if not subset_labels:
            return 0.0, 0.0, 0.0
        mp = sum(per_class[lbl]["precision"] for lbl in subset_labels) / len(subset_labels)
        mr = sum(per_class[lbl]["recall"] for lbl in subset_labels) / len(subset_labels)
        mf1 = sum(per_class[lbl]["f1"] for lbl in subset_labels) / len(subset_labels)
        return mp, mr, mf1

    absent_labels = [lbl for lbl in label_list if support[lbl] == 0]
    active_for_macro = present_labels if macro_over_present_only else label_list
    macro_p, macro_r, macro_f1 = _macro_for(active_for_macro)
    pm_p, pm_r, pm_f1 = _macro_for(present_labels)
    weighted_f1 = (
        sum(per_class[lbl]["f1"] * support[lbl] for lbl in label_list) / n if n > 0 else 0.0
    )

    return {
        "n_samples": n,
        "accuracy": round(_safe_div(correct, n), 6),
        "no_match_count": no_match_count,
        "unknown_prediction_count": unknown_pred_count,
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "present_macro_precision": round(pm_p, 6),
        "present_macro_recall": round(pm_r, 6),
        "present_macro_f1": round(pm_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top_k_recall": {f"recall_at_{k}": round(_safe_div(topk_hits[k], n), 6) for k in k_values},
        "mrr": round(_safe_div(sum(reciprocal_ranks), n), 6),
        "present_label_count": len(present_labels),
        "absent_labels": absent_labels,
        "zero_division": 0.0,
        "labels": label_list,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def analyze_top_confusions(
    confusion_matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    *,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Extract highest-frequency off-diagonal (true -> predicted) confusions."""
    entries: list[dict[str, Any]] = []
    for i, gold in enumerate(labels):
        for j, pred in enumerate(labels):
            if i == j:
                continue
            count = confusion_matrix[i][j]
            if count > 0:
                entries.append(
                    {
                        "true_tool": gold,
                        "predicted_tool": pred,
                        "count": count,
                    }
                )
    entries.sort(key=lambda item: (-item["count"], item["true_tool"], item["predicted_tool"]))
    return entries[:limit]


def summarize_fold_metrics(fold_metrics: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean, sample std, min, and max for scalar metrics across CV folds."""
    if not fold_metrics:
        raise ValueError("fold_metrics must be non-empty.")

    def _stats(values: Sequence[float]) -> dict[str, float]:
        mean = sum(values) / len(values)
        if len(values) > 1:
            var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            std = math.sqrt(var)
        else:
            std = 0.0
        return {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "min": round(min(values), 6),
            "max": round(max(values), 6),
        }

    scalar_keys = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "mrr",
    )
    summary: dict[str, Any] = {
        "n_folds": len(fold_metrics),
        "metrics": {key: _stats([float(m[key]) for m in fold_metrics]) for key in scalar_keys},
    }
    topk_keys = sorted(fold_metrics[0]["top_k_recall"])
    summary["top_k_recall"] = {
        k: _stats([float(m["top_k_recall"][k]) for m in fold_metrics]) for k in topk_keys
    }
    return summary


def compute_slice_metrics(
    records: Sequence[DatasetRecord],
    predictions: Sequence[ToolPrediction],
    *,
    labels: Sequence[str],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, dict[str, Any]]:
    """Evaluate predictions over key slices, always reporting exact sample counts."""
    if len(records) != len(predictions):
        raise ValueError("records and predictions must have identical lengths.")

    groups: dict[str, dict[str, list[tuple[DatasetRecord, ToolPrediction]]]] = {
        "label_type": defaultdict(list),
        "difficulty": defaultdict(list),
        "domain": defaultdict(list),
        "slice_tag": defaultdict(list),
        "confusion_pair": defaultdict(list),
    }
    for rec, pred in zip(records, predictions, strict=True):
        groups["label_type"][rec.label_type.value].append((rec, pred))
        groups["difficulty"][rec.difficulty.value].append((rec, pred))
        groups["domain"][rec.domain].append((rec, pred))
        for tag in rec.slice_tags:
            groups["slice_tag"][tag].append((rec, pred))
        if rec.confusion_pair is not None:
            key = f"{rec.confusion_pair[0]} <-> {rec.confusion_pair[1]}"
            groups["confusion_pair"][key].append((rec, pred))

    result: dict[str, dict[str, Any]] = {}
    for axis, buckets in groups.items():
        axis_out: dict[str, Any] = {}
        for slice_name in sorted(buckets):
            pairs = buckets[slice_name]
            ys = [r.target_tool for r, _ in pairs if r.target_tool is not None]
            ps = [p for r, p in pairs if r.target_tool is not None]
            if not ys:
                continue
            m = compute_classification_metrics(
                ys,
                ps,
                labels=labels,
                k_values=k_values,
                macro_over_present_only=True,
            )
            axis_out[slice_name] = {
                "n_samples": m["n_samples"],
                "accuracy": m["accuracy"],
                "no_match_count": m["no_match_count"],
                "present_label_count": m["present_label_count"],
                "present_macro_f1": m["present_macro_f1"],
                "top_k_recall": m["top_k_recall"],
                "mrr": m["mrr"],
            }
        result[axis] = axis_out
    return result


def summarize_non_supported_behavior(
    records: Sequence[DatasetRecord],
    predictions: Sequence[ToolPrediction],
) -> dict[str, Any]:
    """Diagnostic ONLY: inspect what a closed-set model outputs on non-supported rows.

    Explicitly NOT OOD detection or routing-policy evaluation — a closed-set
    classifier has no abstention class and is expected to force unsupported,
    ambiguous, no-tool, and multi-intent rows onto known tools.
    """
    if len(records) != len(predictions):
        raise ValueError("records and predictions must have identical lengths.")
    by_label: dict[str, list[tuple[DatasetRecord, ToolPrediction]]] = defaultdict(list)
    for rec, pred in zip(records, predictions, strict=True):
        by_label[rec.label_type.value].append((rec, pred))

    summary: dict[str, Any] = {}
    for lbl in sorted(by_label):
        pairs = by_label[lbl]
        scores = [
            p.candidates[0].score if p.candidates else 0.0
            for _, p in pairs
            if p.predicted_tool is not None
        ]
        pred_tools = Counter(p.predicted_tool or "<no_match>" for _, p in pairs)
        no_match = sum(1 for _, p in pairs if p.predicted_tool is None)
        mean_score = sum(scores) / len(scores) if scores else 0.0
        sorted_scores = sorted(scores)
        p50 = sorted_scores[len(sorted_scores) // 2] if sorted_scores else 0.0
        summary[lbl] = {
            "n_samples": len(pairs),
            "forced_to_supported_tool_count": len(pairs) - no_match,
            "no_match_count": no_match,
            "mean_top1_score": round(mean_score, 6),
            "median_top1_score": round(p50, 6),
            "max_top1_score": round(max(scores), 6) if scores else 0.0,
            "top_predicted_tools": [
                {"tool_id": tid, "count": cnt} for tid, cnt in pred_tools.most_common(5)
            ],
        }
    return summary
