"""Reproducible Phase 11 argument extraction & validation evaluation suite.

Split & safety protocol:
- Loads ``train`` and ``dev`` splits of frozen ``dataset-v1.3-draft`` ONLY.
- ``test``, ``pilot_test``, and the AI-authored challenge set remain strictly sealed.
- Compares:
  1. Deterministic schema-aware extractor (``deterministic_schema_v1``)
  2. Weakly-supervised CPU-only BIO slot tagger (``weak_bio_logreg``)
- Evaluates two distinct settings:
  - **Oracle-tool:** ground-truth ``target_tool`` passed to extractor.
  - **End-to-end:** frozen Phase 9 policy (``svm_wordchar_c1_hinge``) routes first;
    extraction runs ONLY when Phase 9 selects a tool (abstention strictly preserved).
- Separates schema validation success from semantic extraction exact match.
- ``execution_authorized`` is always ``False``.
"""

from __future__ import annotations

import json
import platform
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from toolselect.catalog import ToolCatalog, ToolDefinition, load_catalog
from toolselect.dataset import DatasetRecord, compute_dataset_hash, load_and_validate_dataset
from toolselect.experiments import _measure_process_rss_mib
from toolselect.extraction import ArgumentStatus, ExtractionResult, extract_and_normalize_arguments
from toolselect.pipeline import build_proposal_from_routing
from toolselect.slot_tagger import WeakSlotTagger
from toolselect.splits import load_split_manifest
from toolselect.validation import schema_to_dict

PHASE11_SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_PHASE11_OUT_DIR: Final[Path] = Path("artifacts/extraction_phase11")
DEFAULT_PHASE9_POLICY_PATH: Final[Path] = Path(
    "artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json"
)


def _rss_mib() -> float:
    raw = _measure_process_rss_mib()
    return float(raw[0]) if isinstance(raw, tuple) else float(raw)


def _norm_cmp(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return abs(float(a) - float(b)) < 1e-6
    return bool(a == b)


def _evaluate_oracle_records(
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    extract_fn: Any,
) -> dict[str, Any]:
    tool_map = {t.tool_id: t for t in catalog.tools}

    # Counters for records WITH non-empty expected_arguments (excluding null markers)
    tp = fp = fn = 0
    complete_em_num = complete_em_den = 0
    req_rec_num = req_rec_den = 0
    val_valid_count = 0
    total_eval_with_args = 0
    unsupported_field_count = 0
    norm_match_num = norm_match_den = 0

    # Counters for missing_arguments detection across supported (single_tool + missing_arguments)
    miss_tp = miss_fp = miss_fn = miss_tn = 0
    incorrectly_accepted = 0
    clarify_needed = clarify_generated = 0

    per_tool: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "n": 0, "em": 0}
    )
    per_type: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for rec in records:
        if rec.label_type.value not in {"single_tool", "missing_arguments"}:
            continue
        if not rec.target_tool or rec.target_tool not in tool_map:
            continue
        tool = tool_map[rec.target_tool]
        schema_dict = schema_to_dict(tool)
        props = schema_dict.get("properties", {})
        req_fields = set(schema_dict.get("required", []))
        res: ExtractionResult = extract_fn(rec.text, tool)

        is_true_missing = rec.label_type.value == "missing_arguments"
        pred_is_missing = res.status in {
            ArgumentStatus.MISSING_ARGUMENTS,
            ArgumentStatus.AMBIGUOUS_ARGUMENTS,
            ArgumentStatus.CONFLICTING_ARGUMENTS,
            ArgumentStatus.INVALID_ARGUMENTS,
        }
        if is_true_missing:
            if pred_is_missing:
                miss_tp += 1
            else:
                miss_fn += 1
                incorrectly_accepted += 1
            clarify_needed += 1
            if res.clarification_questions:
                clarify_generated += 1
        elif pred_is_missing:
            miss_fp += 1
        else:
            miss_tn += 1

        if not rec.expected_arguments:
            continue

        gold = {k: v for k, v in rec.expected_arguments.items() if v is not None}
        if not gold:
            continue

        pred = res.normalized_arguments
        total_eval_with_args += 1
        if res.validation.is_valid:
            val_valid_count += 1

        for pk in pred:
            if pk not in props:
                unsupported_field_count += 1

        all_exact = True
        per_tool[tool.tool_id]["n"] += 1
        for k, gv in gold.items():
            ptype = props.get(k, {}).get("type", "unknown")
            if k in req_fields:
                req_rec_den += 1
            if k in pred and _norm_cmp(pred[k], gv):
                tp += 1
                per_tool[tool.tool_id]["tp"] += 1
                per_type[ptype]["tp"] += 1
                if k in req_fields:
                    req_rec_num += 1
                if (
                    ptype in {"integer", "number", "boolean"}
                    or props.get(k, {}).get("format")
                    in {
                        "date",
                        "date-time",
                    }
                    or "enum" in props.get(k, {})
                ):
                    norm_match_num += 1
                    norm_match_den += 1
            else:
                fn += 1
                per_tool[tool.tool_id]["fn"] += 1
                per_type[ptype]["fn"] += 1
                all_exact = False
                if k in pred and (
                    ptype in {"integer", "number", "boolean"}
                    or props.get(k, {}).get("format") in {"date", "date-time"}
                    or "enum" in props.get(k, {})
                ):
                    norm_match_den += 1

        for pk in pred:
            if pk not in gold:
                fp += 1
                ptype = props.get(pk, {}).get("type", "unknown")
                per_tool[tool.tool_id]["fp"] += 1
                per_type[ptype]["fp"] += 1
                # Extra extracted fields count as non-exact only when strict
                all_exact = False

        complete_em_den += 1
        if all_exact:
            complete_em_num += 1
            per_tool[tool.tool_id]["em"] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_s = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) else 0.0
    miss_total = miss_tp + miss_fp + miss_fn + miss_tn
    miss_acc = (miss_tp + miss_tn) / miss_total if miss_total else 0.0

    per_tool_out = {}
    for tid, st in sorted(per_tool.items()):
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 0.0
        r = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 0.0
        tf1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        per_tool_out[tid] = {
            "n": st["n"],
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(tf1, 4),
            "exact_match_rate": round(st["em"] / st["n"], 4) if st["n"] else 0.0,
        }

    per_type_out = {}
    for ptype, st in sorted(per_type.items()):
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 0.0
        r = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 0.0
        tf1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        per_type_out[ptype] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(tf1, 4),
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
        }

    return {
        "n_records_with_expected_args": total_eval_with_args,
        "n_supported_for_missing_eval": miss_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec_s, 4),
        "f1": round(f1, 4),
        "field_exact_match": round(rec_s, 4),
        "complete_arg_set_exact_match": round(complete_em_num / complete_em_den, 4)
        if complete_em_den
        else 0.0,
        "required_arg_recovery_rate": round(req_rec_num / req_rec_den, 4) if req_rec_den else 0.0,
        "normalization_accuracy_on_extracted_typed": round(norm_match_num / norm_match_den, 4)
        if norm_match_den
        else 0.0,
        "schema_validation_success_rate": round(val_valid_count / total_eval_with_args, 4)
        if total_eval_with_args
        else 0.0,
        "unsupported_or_fabricated_arg_count": unsupported_field_count,
        "unsupported_or_fabricated_arg_rate": round(unsupported_field_count / max(1, tp + fp), 4),
        "missing_arg_detection_accuracy": round(miss_acc, 4),
        "missing_arg_confusion": {"tp": miss_tp, "fp": miss_fp, "fn": miss_fn, "tn": miss_tn},
        "incorrectly_accepted_missing_arg_sets": incorrectly_accepted,
        "clarification_accuracy": round(clarify_generated / clarify_needed, 4)
        if clarify_needed
        else 0.0,
        "per_tool": per_tool_out,
        "per_arg_type": per_type_out,
    }


def _evaluate_end_to_end_dev(
    dev_records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    dev_routings: Sequence[Any],
    slot_tagger: WeakSlotTagger | None = None,
) -> dict[str, Any]:
    """Evaluate unified Phase 9 -> Phase 11 pipeline on dev with abstention preservation."""
    decision_counts: Counter[str] = Counter()
    abstention_preserved = 0
    non_supported_total = 0
    non_supported_extracted = 0
    supported_total = 0
    supported_routed_correct_tool = 0
    supported_routed_wrong_tool = 0
    e2e_arg_tp = e2e_arg_fp = e2e_arg_fn = 0
    e2e_with_args = 0
    e2e_complete_em = 0

    for rec, routing in zip(dev_records, dev_routings, strict=True):
        proposal = build_proposal_from_routing(
            rec.text,
            routing,
            catalog,
            slot_tagger=slot_tagger,
        )
        decision_counts[proposal.decision_type.value] += 1

        is_supported = rec.label_type.value in {"single_tool", "missing_arguments"}
        if not is_supported:
            non_supported_total += 1
            if not proposal.extraction_performed:
                abstention_preserved += 1
            else:
                non_supported_extracted += 1
            continue

        supported_total += 1
        if not proposal.extraction_performed or proposal.extraction is None:
            continue

        if proposal.selected_tool == rec.target_tool:
            supported_routed_correct_tool += 1
        else:
            supported_routed_wrong_tool += 1

        if rec.expected_arguments:
            gold = {k: v for k, v in rec.expected_arguments.items() if v is not None}
            if gold:
                e2e_with_args += 1
                if proposal.selected_tool == rec.target_tool:
                    pred = proposal.extraction.normalized_arguments
                    exact = True
                    for k, gv in gold.items():
                        if k in pred and _norm_cmp(pred[k], gv):
                            e2e_arg_tp += 1
                        else:
                            e2e_arg_fn += 1
                            exact = False
                    for pk in pred:
                        if pk not in gold:
                            e2e_arg_fp += 1
                            exact = False
                    if exact:
                        e2e_complete_em += 1
                else:
                    # Wrong tool selected -> all gold args missed, all pred args wrong
                    e2e_arg_fn += len(gold)
                    e2e_arg_fp += len(proposal.extraction.normalized_arguments)

    prec = e2e_arg_tp / (e2e_arg_tp + e2e_arg_fp) if (e2e_arg_tp + e2e_arg_fp) else 0.0
    rec_s = e2e_arg_tp / (e2e_arg_tp + e2e_arg_fn) if (e2e_arg_tp + e2e_arg_fn) else 0.0
    f1 = (2 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) else 0.0

    return {
        "dev_total": len(dev_records),
        "decision_counts": dict(decision_counts),
        "non_supported_total": non_supported_total,
        "non_supported_abstention_preserved": abstention_preserved,
        "non_supported_extraction_leaked_via_routing_far": non_supported_extracted,
        "abstention_preservation_rate": round(abstention_preserved / non_supported_total, 4)
        if non_supported_total
        else 0.0,
        "supported_total": supported_total,
        "supported_routed_correct_tool": supported_routed_correct_tool,
        "supported_routed_wrong_tool": supported_routed_wrong_tool,
        "e2e_routed_with_expected_args": e2e_with_args,
        "e2e_arg_precision": round(prec, 4),
        "e2e_arg_recall": round(rec_s, 4),
        "e2e_arg_f1": round(f1, 4),
        "e2e_complete_em_on_routed": round(e2e_complete_em / e2e_with_args, 4)
        if e2e_with_args
        else 0.0,
        "execution_authorized": False,
        "note": (
            "End-to-end metrics are conditioned on Phase 9 routing; abstention on "
            "rejected/OOD requests intentionally skips argument extraction."
        ),
    }


def benchmark_extractors(
    catalog: ToolCatalog,
    slot_tagger: WeakSlotTagger | None = None,
    *,
    runs: int = 100,
) -> dict[str, Any]:
    samples: list[tuple[str, ToolDefinition]] = [
        (
            "Find overdue invoices for Acme Corp in USD",
            catalog.get_tool("finance.search_invoices"),
        ),
        (
            "Request a $49.99 refund on order ORD-4821 because the item arrived damaged.",
            catalog.get_tool("commerce.request_refund"),
        ),
        (
            "Create a draft invoice for cust_204 due 2027-01-15 with 2 hours "
            "of consulting at $150 each in USD.",
            catalog.get_tool("finance.create_invoice"),
        ),
    ]
    det_ms: list[float] = []
    for i in range(runs):
        txt, tool = samples[i % len(samples)]
        t0 = time.perf_counter()
        _ = extract_and_normalize_arguments(txt, tool)
        det_ms.append((time.perf_counter() - t0) * 1000.0)

    out: dict[str, Any] = {
        "runs": runs,
        "deterministic_ms": {
            "mean": round(float(np.mean(det_ms)), 4),
            "p50": round(float(np.percentile(det_ms, 50)), 4),
            "p95": round(float(np.percentile(det_ms, 95)), 4),
        },
        "rss_mib": round(_rss_mib(), 2),
    }
    if slot_tagger is not None:
        lr_ms: list[float] = []
        for i in range(runs):
            txt, tool = samples[i % len(samples)]
            t0 = time.perf_counter()
            _ = slot_tagger.extract(txt, tool)
            lr_ms.append((time.perf_counter() - t0) * 1000.0)
        out["weak_bio_logreg_ms"] = {
            "mean": round(float(np.mean(lr_ms)), 4),
            "p50": round(float(np.percentile(lr_ms, 50)), 4),
            "p95": round(float(np.percentile(lr_ms, 95)), 4),
        }
    return out


def run_phase11_suite(
    *,
    dataset_path: str | Path = "data/v1_3_draft/dataset_v1_3_draft.jsonl",
    catalog_path: str | Path = "catalog/tools_v2.json",
    split_manifest_path: str | Path = "data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json",
    policy_path: str | Path = DEFAULT_PHASE9_POLICY_PATH,
    out_dir: str | Path = DEFAULT_PHASE11_OUT_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    catalog = load_catalog(catalog_path)
    manifest = load_split_manifest(split_manifest_path)
    all_records = load_and_validate_dataset(dataset_path, catalog)
    by_id = {r.example_id: r for r in all_records}

    train_records = [by_id[i] for i in manifest.split_example_ids["train"]]
    dev_records = [by_id[i] for i in manifest.split_example_ids["dev"]]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tagger_dir = out_path / "slot_tagger"

    tagger = WeakSlotTagger.fit(train_records, c=2.0, n_cv_folds=5, seed=42)
    tagger_meta = tagger.save(tagger_dir)

    det_oracle = _evaluate_oracle_records(dev_records, catalog, extract_and_normalize_arguments)
    lr_oracle = _evaluate_oracle_records(dev_records, catalog, tagger.extract)

    p_path = Path(policy_path)
    e2e_det: dict[str, Any] | None = None
    e2e_lr: dict[str, Any] | None = None
    if p_path.is_file():
        from toolselect.calibration import load_calibrator_artifact, transform_scores
        from toolselect.evaluation import ScoreKind
        from toolselect.feature_cache import load_cached_embeddings
        from toolselect.ood import compute_classifier_uncertainty_signals
        from toolselect.phase9_experiments import Phase9CandidateConfig, _score_base_model_raw
        from toolselect.policy import decide_single, load_policy_artifact

        p_meta, p_thresh, p_bundle, p_ref = load_policy_artifact(p_path)
        cal, _cal_labels, _cal_meta = load_calibrator_artifact(
            p_meta["calibrator_artifact"],
            expected_dataset_hash=p_meta["dataset_hash"],
            expected_catalog_hash=p_meta["catalog_hash"],
        )
        cand = Phase9CandidateConfig(
            id=p_meta["candidate_id"],
            base_model_dir=p_meta["base_model_dir"],
            calibrator_artifact=p_meta["calibrator_artifact"],
            model_kind=p_meta["model_kind"],
            score_kind=p_meta["score_kind"],
            requires_embeddings=bool(p_meta["requires_embeddings"]),
            energy_compatible=bool(p_meta["energy_compatible"]),
            rationale="loaded from policy artifact",
        )
        dev_emb = None
        dev_cache_dir = Path("artifacts/embeddings/minilm_l6_v2__dataset_v1_3_draft__dev")
        if p_ref.minilm_train_matrix is not None and dev_cache_dir.is_dir():
            dev_ids, dev_emb_all, _emb_meta = load_cached_embeddings(dev_cache_dir)
            idx_map = {eid: pos for pos, eid in enumerate(dev_ids)}
            dev_emb = dev_emb_all[[idx_map[r.example_id] for r in dev_records]]

        classes = list(p_meta["classes"])
        dev_texts = [r.text for r in dev_records]
        raw_mat, actual_sk, _ = _score_base_model_raw(
            cand,
            texts=dev_texts,
            embeddings=dev_emb,
            expected_labels=classes,
        )
        probs_mat = transform_scores(raw_mat, cal)
        unc, _ = compute_classifier_uncertainty_signals(
            raw_scores=raw_mat,
            calibrated_probs=probs_mat,
            score_kind=actual_sk,
            temperature=float(cal.params.get("temperature", 1.0)),
            energy_compatible=bool(p_meta["energy_compatible"]),
        )
        sim, _ = p_ref.transform(
            texts=dev_texts,
            minilm_embeddings=dev_emb,
            leave_one_group_out=False,
        )
        feat = np.column_stack([unc, sim])
        score_map = p_bundle.score_all(feat, minilm_embeddings=dev_emb)
        _ = ScoreKind

        dev_routings = [
            decide_single(
                calibrated_probs=probs_mat[i],
                raw_scores=raw_mat[i],
                score_kind=actual_sk.value,
                classes=classes,
                ood_scores={k: float(v[i]) for k, v in score_map.items()},
                thresholds=p_thresh,
                model_version=f"{p_meta['candidate_id']}+{p_meta['calibrator_method']}",
                policy_version=f"phase9_v1_{p_meta['artifact_sha256'][:8]}",
                top_k=3,
            )
            for i in range(len(dev_records))
        ]
        e2e_det = _evaluate_end_to_end_dev(dev_records, catalog, dev_routings, slot_tagger=None)
        e2e_lr = _evaluate_end_to_end_dev(dev_records, catalog, dev_routings, slot_tagger=tagger)

    bench = benchmark_extractors(catalog, tagger, runs=100)

    comparison = {
        "schema_version": PHASE11_SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_version": "dataset-v1.3-draft",
        "dataset_hash": compute_dataset_hash(all_records),
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.content_hash(),
        "splits_used": ["train", "dev"],
        "sealed_splits_touched": False,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "duration_seconds": round(time.perf_counter() - t0, 2),
        "rss_mib": round(_rss_mib(), 2),
        "slot_tagger_training": tagger_meta,
        "oracle_tool_dev": {
            "deterministic_schema_v1": det_oracle,
            "weak_bio_logreg": lr_oracle,
        },
        "end_to_end_dev_phase9_policy": {
            "deterministic_schema_v1": e2e_det,
            "weak_bio_logreg": e2e_lr,
        },
        "benchmarks": bench,
        "execution_authorized": False,
    }
    comp_path = out_path / "phase11_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")
    return comparison
