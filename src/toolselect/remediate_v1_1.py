"""Phase 5.1 deterministic dataset quality, leakage, and annotation remediation.

Reads the preserved Phase 5 draft (``data/v1_draft/dataset_v1_0_draft.jsonl``),
the preserved Phase 3 pilot (``data/pilot/pilot_v0_1.jsonl``), the Phase 4
pilot split/review manifests, and the versioned v2 catalog
(``catalog/tools_v2.json``) to produce ``dataset-v1.1-draft`` under
``data/v1_1_draft/`` without modifying any historical artifact.

Honesty invariants:
- Automated findings are recorded with ``reviewer_kind="automated_audit"`` and
  ``human_verified=False``. Zero human-accepted/approved/corrected verdicts are
  ever written by this script.
- Missing parameter values are never invented.
- Original and corrected labels are both preserved in ``correction_log.jsonl``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Final

from toolselect.catalog import ToolCatalog, load_catalog
from toolselect.dataset import (
    LABEL_TO_DECISION,
    AnnotationCompleteness,
    DatasetRecord,
    LabelType,
    ReviewStatus,
    compute_dataset_hash,
    compute_dataset_stats,
    compute_readiness_summary,
    load_dataset_jsonl,
    validate_dataset_records,
    write_dataset_jsonl,
)
from toolselect.dedup import (
    audit_catalog_overlap,
    audit_dataset_overlap,
    audit_duplicates,
    template_skeleton,
)
from toolselect.review import export_review_batch
from toolselect.splits import (
    DEFAULT_FIVE_WAY_RATIOS,
    create_five_way_splits,
    is_historically_exposed,
    load_split_manifest,
    propagate_historical_exposure,
    save_split_manifest,
    verify_split_manifest,
)

V1_1_DATASET_VERSION: Final[str] = "dataset-v1.1-draft"
V1_1_RUN_ID: Final[str] = "remediate_v1_1_draft_seed42"
DEFAULT_OUTPUT_DIR: Final[Path] = Path("data/v1_1_draft")

_SCHEDULE_MISSING_BY_FAMILY: Final[dict[str, tuple[str, ...]]] = {
    "tpl:communication.schedule_notification:0": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:1": ("channel", "send_at"),
    "tpl:communication.schedule_notification:2": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:3": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:4": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:5": ("channel", "send_at"),
    "tpl:communication.schedule_notification:6": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:7": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:8": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:9": ("channel", "recipient", "send_at"),
    "tpl:communication.schedule_notification:10": ("channel", "send_at"),
    "tpl:communication.schedule_notification:11": ("channel", "message", "recipient", "send_at"),
}

_ARCHIVE_MISSING_REASON_FAMILIES: Final[frozenset[str]] = frozenset(
    {
        "tpl:documents.archive_document:1",
        "tpl:documents.archive_document:4",
        "tpl:documents.archive_document:10",
    }
)

_ARCHIVE_WEAK_REASON_FAMILIES: Final[frozenset[str]] = frozenset(
    {
        "tpl:documents.archive_document:3",
        "tpl:documents.archive_document:7",
        "tpl:documents.archive_document:8",
    }
)

_INVOICE_HAS_QTY_AND_UNIT_PRICE: Final[frozenset[str]] = frozenset(
    {
        "tpl:finance.create_invoice:0",
        "tpl:finance.create_invoice:3",
    }
)

_ISO_TZ_RE: Final[re.Pattern[str]] = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})"
    r"|\b(?:UTC|GMT|IST|EST|EDT|PST|PDT|CST|CDT|MST|MDT)\b"
)


def _detect_currencies(text: str) -> list[str]:
    found: set[str] = set()
    if "$" in text or re.search(r"\bUSD\b", text, re.IGNORECASE):
        found.add("USD")
    if "€" in text or re.search(r"\bEUR\b", text, re.IGNORECASE):
        found.add("EUR")
    if "£" in text or re.search(r"\bGBP\b", text, re.IGNORECASE):
        found.add("GBP")
    if "₹" in text or re.search(r"\bINR\b", text, re.IGNORECASE):
        found.add("INR")
    if re.search(r"\bCAD\b", text, re.IGNORECASE):
        found.add("CAD")
    return sorted(found)


def _label_snapshot(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "label_type": rec.label_type.value,
        "routing_decision": rec.routing_decision.value,
        "target_tool": rec.target_tool,
        "candidate_tools": list(rec.candidate_tools),
        "missing_arguments": list(rec.missing_arguments),
        "domain": rec.domain,
    }


def _build_pilot_exposure_map(
    pilot_records: list[DatasetRecord],
    pilot_split_path: str | Path,
    pilot_review_sample_path: str | Path,
) -> dict[str, list[str]]:
    """Build complete Phase 3/4 historical exposure tags for every pilot record."""
    ps = load_split_manifest(pilot_split_path)
    id_to_split = {eid: sp for sp, eids in ps.split_example_ids.items() for eid in eids}
    rev_path = Path(pilot_review_sample_path)
    review_ids: set[str] = set()
    if rev_path.is_file():
        rev_data = json.loads(rev_path.read_text(encoding="utf-8"))
        review_ids = {item["example_id"] for item in rev_data.get("items", [])}

    exposure_map: dict[str, list[str]] = {}
    for rec in pilot_records:
        tags: set[str] = set()
        sp = id_to_split.get(rec.example_id)
        if sp is not None:
            tags.add(f"pilot_v0_1:{sp}")
        if rec.example_id in review_ids:
            tags.add("pilot_v0_1:review_sample")
        if sp in ("train", "dev"):
            if rec.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS):
                tags.add("phase4:cv_train_dev")
            else:
                tags.add("phase4:diagnostic_eval")
        exposure_map[rec.example_id] = sorted(tags)
    return exposure_map


def _audit_semantic_issues(
    rec: DatasetRecord,
) -> tuple[dict[str, Any] | None, str | None, str | None, str | None]:
    """Inspect one record for confirmed Phase 5.1C semantic label defects.

    Returns ``(label_updates, uncertainty_note, issue_code, reason)``.
    Never fabricates missing parameter values or silently alters request text.
    """
    fam = rec.template_family_id or ""
    updates: dict[str, Any] = {}
    uncertainty: str | None = None
    issue_code: str | None = None
    reasons: list[str] = []

    # A & B: miss:projects.update_task_status:1 & miss:support.update_ticket_status:1
    if fam == "miss:projects.update_task_status:1" and "status" in rec.missing_arguments:
        new_miss = tuple(sorted(set(rec.missing_arguments) - {"status"}))
        updates = {"missing_arguments": new_miss}
        issue_code = "5.1C_A_status_explicitly_stated"
        reasons.append(
            "Valid workflow status is explicitly stated in the request; only task_id is missing."
        )
    elif fam == "miss:support.update_ticket_status:1" and "status" in rec.missing_arguments:
        new_miss = tuple(sorted(set(rec.missing_arguments) - {"status"}))
        updates = {"missing_arguments": new_miss}
        issue_code = "5.1C_B_status_explicitly_stated"
        reasons.append(
            "Valid ticket status is explicitly stated in the request; only ticket_id is missing."
        )

    # C: communication.schedule_notification missing explicit timezone/channel/recipient
    elif (
        rec.target_tool == "communication.schedule_notification"
        and rec.label_type is LabelType.SINGLE_TOOL
        and rec.parent_example_id is None
        and not _ISO_TZ_RE.search(rec.text)
    ):
        miss = _SCHEDULE_MISSING_BY_FAMILY.get(fam, ("send_at",))
        updates = {
            "label_type": LabelType.MISSING_ARGUMENTS,
            "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
            "missing_arguments": tuple(sorted(miss)),
            "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
        }
        issue_code = "5.1C_C_schedule_missing_tz_or_fields"
        reasons.append(
            "Contract requires explicit ISO 8601 timestamp with timezone, channel, recipient, "
            f"and message; missing={sorted(miss)}."
        )

    # Also fix miss:communication.schedule_notification:0 missing send_at (date only, no tz/time)
    elif (
        fam == "miss:communication.schedule_notification:0"
        and "send_at" not in rec.missing_arguments
    ):
        new_miss = tuple(sorted(set(rec.missing_arguments) | {"send_at"}))
        updates = {"missing_arguments": new_miss}
        issue_code = "5.1C_C_schedule_date_only_missing_tz"
        reasons.append("Date-only reminder lacks time and timezone offset required by send_at.")

    # D: tpl:support.add_ticket_note:2 omits actual note content
    elif fam == "tpl:support.add_ticket_note:2" and rec.label_type is LabelType.SINGLE_TOOL:
        updates = {
            "label_type": LabelType.MISSING_ARGUMENTS,
            "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
            "missing_arguments": ("note",),
            "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
        }
        issue_code = "5.1C_D_ticket_note_missing_content"
        reasons.append(
            "Request gives ticket_id and negation clauses only without actual note content."
        )
    elif fam == "tpl:support.add_ticket_note:8" and rec.label_type is LabelType.SINGLE_TOOL:
        uncertainty = "Note content references external '<date> findings' without inline note body."
        issue_code = "5.1C_D_ticket_note_vague_reference"
        reasons.append(uncertainty)

    # E: mi:7 create_task + assign_task collapsible into single projects.create_task(assignee_id)
    elif fam == "mi:7" and rec.label_type is LabelType.MULTI_INTENT:
        updates = {
            "label_type": LabelType.SINGLE_TOOL,
            "routing_decision": LABEL_TO_DECISION[LabelType.SINGLE_TOOL],
            "target_tool": "projects.create_task",
            "candidate_tools": (),
            "domain": "projects",
            "annotation_completeness": AnnotationCompleteness.UNANNOTATED_ARGS,
            "slice_tags": tuple(
                sorted((set(rec.slice_tags) - {"multi_step"}) | {"collapsed_single_tool"})
            ),
        }
        issue_code = "5.1C_E_create_task_supports_assignee"
        reasons.append(
            "projects.create_task schema already accepts optional initial assignee_id, so one "
            "tool call satisfies the complete request."
        )

    # F: finance.create_invoice conflicting currencies and missing structured line_items
    elif (
        rec.target_tool == "finance.create_invoice"
        and rec.label_type is LabelType.SINGLE_TOOL
        and rec.parent_example_id is None
    ):
        currencies = _detect_currencies(rec.text)
        has_currency_conflict = len(currencies) > 1
        has_line_items = fam in _INVOICE_HAS_QTY_AND_UNIT_PRICE
        if not has_line_items:
            updates = {
                "label_type": LabelType.MISSING_ARGUMENTS,
                "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
                "missing_arguments": ("line_items",),
                "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
            }
            issue_code = "5.1C_F_invoice_missing_line_items"
            reasons.append(
                "Total amount alone does not supply required line_items (description, quantity, "
                "unit_price)."
            )
        if has_currency_conflict:
            note = (
                f"Conflicting currency expressions detected in request text: {currencies}. "
                "Flagged for human review without inventing currency."
            )
            uncertainty = note
            if issue_code is None:
                issue_code = "5.1C_F_invoice_currency_conflict"
            else:
                issue_code = "5.1C_F_invoice_line_items_and_currency_conflict"
            reasons.append(note)

    # G: Other tool audits
    elif (
        fam in ("tpl:communication.draft_email:6", "tpl:communication.draft_email:9")
        and rec.label_type is LabelType.SINGLE_TOOL
    ):
        updates = {
            "label_type": LabelType.MISSING_ARGUMENTS,
            "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
            "missing_arguments": ("body",),
            "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
        }
        issue_code = "5.1C_G_draft_email_missing_body"
        reasons.append("Draft email request provides recipient and subject but omits message body.")

    elif fam == "tpl:projects.get_sprint_summary:4" and rec.label_type is LabelType.SINGLE_TOOL:
        updates = {
            "label_type": LabelType.MISSING_ARGUMENTS,
            "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
            "missing_arguments": ("project_id",),
            "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
        }
        issue_code = "5.1C_G_sprint_summary_missing_project_id"
        reasons.append(
            "Sprint summary requires project_id; request names sprint ID only without project_id."
        )

    elif fam in _ARCHIVE_MISSING_REASON_FAMILIES and rec.label_type is LabelType.SINGLE_TOOL:
        updates = {
            "label_type": LabelType.MISSING_ARGUMENTS,
            "routing_decision": LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
            "missing_arguments": ("reason",),
            "slice_tags": tuple(sorted(set(rec.slice_tags) | {"missing_required_arg"})),
        }
        issue_code = "5.1C_G_archive_missing_reason"
        reasons.append("Document archive requires explicit audit reason; request omits reason.")

    elif fam in _ARCHIVE_WEAK_REASON_FAMILIES and rec.label_type is LabelType.SINGLE_TOOL:
        uncertainty = (
            "Archive rationale is generic ('deprecated'/'obsolete'); verify whether sufficient."
        )
        issue_code = "5.1C_G_archive_weak_reason"
        reasons.append(uncertainty)

    # Check unsupported escalation destination literal 'on_call'
    if (
        rec.target_tool == "support.escalate_ticket"
        or "support.escalate_ticket" in rec.candidate_tools
    ) and "on_call" in rec.text.lower():
        msg = (
            "Request specifies target 'on_call', which is not in target_tier enum "
            "['tier_2', 'tier_3', 'security', 'billing_specialist']. Do not invent a queue."
        )
        uncertainty = f"{uncertainty} | {msg}" if uncertainty else msg
        issue_code = issue_code or "5.1C_G_escalate_unsupported_queue"
        reasons.append(msg)

    if not updates and uncertainty is None:
        return None, None, None, None
    return (updates or None), uncertainty, issue_code, " ".join(reasons)


def _inspect_pilot_review_sample(
    review_sample_path: str | Path,
    pilot_records: list[DatasetRecord],
    pilot_split_path: str | Path,
    v2_catalog: ToolCatalog,
    out_dir: Path,
) -> dict[str, Any]:
    """Produce automated inspection of the 100-item pilot review sample.

    Keeps the 15 ``pilot_test`` items strictly isolated from dev decisions.
    Records zero human verdicts.
    """
    sample = json.loads(Path(review_sample_path).read_text(encoding="utf-8"))
    pilot_by_id = {r.example_id: r for r in pilot_records}
    ps = load_split_manifest(pilot_split_path)
    id_to_split = {eid: sp for sp, eids in ps.split_example_ids.items() for eid in eids}

    cat_exact_norms: set[str] = set()
    for tool in v2_catalog.tools:
        for ex in tool.positive_examples:
            cat_exact_norms.add(" ".join(ex.casefold().split()).strip(".,!?"))
        for nex in tool.negative_examples:
            cat_exact_norms.add(" ".join(nex.text.casefold().split()).strip(".,!?"))

    dev_items: list[dict[str, Any]] = []
    isolated_test_items: list[dict[str, Any]] = []
    disposition_counts: Counter[str] = Counter()

    for item in sample["items"]:
        eid = item["example_id"]
        sp = id_to_split.get(eid, item.get("split", "unknown"))
        rec = pilot_by_id.get(eid)
        norm = " ".join(item["text"].casefold().split()).strip(".,!?")
        notes: list[str] = []
        proposed = "queue_for_human_review"

        if item.get("priority_reason") == "exact_catalog_example_overlap":
            proposed = "exclude_exact_catalog_overlap"
            notes.append("Matches catalog usage example verbatim (excluded from v1.x datasets).")
        elif rec is not None and rec.target_tool == "support.escalate_ticket":
            if "on-call" in rec.text.lower() or "on_call" in rec.text.lower():
                proposed = "flag_schema_queue_ambiguity"
                notes.append("Mentions on-call without exact target_tier enum mapping.")
        elif rec is not None and rec.target_tool == "commerce.request_refund":
            if "full refund" in rec.text.lower() and not re.search(
                r"[$€£₹]|\b(USD|EUR|GBP|INR|CAD)\b", rec.text
            ):
                proposed = "flag_missing_amount_contract_check"
                notes.append("Full refund lacks explicit numeric amount under v2 contract.")
        elif norm in cat_exact_norms:
            proposed = "exclude_exact_catalog_overlap"
            notes.append("Exact match against v2 catalog example.")
        else:
            notes.append("No automated contract defect found; awaits genuine human verdict.")

        entry = {
            "example_id": eid,
            "pilot_split": sp,
            "priority_reason": item.get("priority_reason"),
            "label_type": item.get("label_type"),
            "target_tool": item.get("target_tool"),
            "proposed_disposition": proposed,
            "automated_notes": " ".join(notes),
            "human_owner_verdict": "pending",
            "human_verified": False,
        }
        disposition_counts[proposed] += 1
        if sp == "pilot_test":
            isolated_test_items.append(entry)
        else:
            dev_items.append(entry)

    report = {
        "source_review_sample": str(review_sample_path),
        "total_items": len(sample["items"]),
        "dev_train_item_count": len(dev_items),
        "isolated_pilot_test_item_count": len(isolated_test_items),
        "human_verdicts_completed": 0,
        "proposed_disposition_counts": dict(sorted(disposition_counts.items())),
        "isolation_notice": (
            "The 15 pilot_test items are reported in a separate sealed section and were NOT used "
            "to tune development labels, templates, or splitting decisions."
        ),
        "dev_train_items": dev_items,
        "isolated_pilot_test_items": isolated_test_items,
    }
    json_path = out_dir / "pilot_review_inspection.json"
    md_path = out_dir / "pilot_review_inspection.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Automated Inspection of 100-Item Pilot Review Sample (Phase 5.1F)",
        "",
        "> **Automated audit only — ZERO human verdicts completed.** "
        "All `owner_verdict` values in `data/pilot/review_sample_seed42.json` remain `pending`.",
        "",
        f"- **Total items:** {report['total_items']}",
        f"- **Train/Dev items:** {report['dev_train_item_count']}",
        f"- **Isolated `pilot_test` items:** {report['isolated_pilot_test_item_count']}",
        f"- **Proposed dispositions:** `{report['proposed_disposition_counts']}`",
        "",
        "## Train / Dev Items (Development Inspection)",
        "",
        "| ID | Split | Priority | Label | Proposed Disposition | Automated Note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for it in dev_items:
        lbl = it["target_tool"] or it["label_type"]
        lines.append(
            f"| `{it['example_id']}` | `{it['pilot_split']}` | `{it['priority_reason']}` | "
            f"`{lbl}` | `{it['proposed_disposition']}` | {it['automated_notes']} |"
        )
    lines.extend(
        [
            "",
            "## Isolated `pilot_test` Items (Sealed — Excluded From Dev Decisions)",
            "",
            "| ID | Split | Priority | Label | Proposed Disposition | Automated Note |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for it in isolated_test_items:
        lbl = it["target_tool"] or it["label_type"]
        lines.append(
            f"| `{it['example_id']}` | `{it['pilot_split']}` | `{it['priority_reason']}` | "
            f"`{lbl}` | `{it['proposed_disposition']}` | {it['automated_notes']} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_phase5_1_remediation(
    *,
    v1_dataset_path: str | Path = "data/v1_draft/dataset_v1_0_draft.jsonl",
    v1_split_path: str | Path = "data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json",
    pilot_dataset_path: str | Path = "data/pilot/pilot_v0_1.jsonl",
    pilot_split_path: str | Path = "data/pilot/splits/pilot_v0_1_seed42.json",
    pilot_review_sample_path: str | Path = "data/pilot/review_sample_seed42.json",
    v2_catalog_path: str | Path = "catalog/tools_v2.json",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    near_dup_threshold: float = 0.78,
) -> dict[str, Any]:
    """Execute full Phase 5.1 remediation and write versioned v1.1 draft artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v2_catalog = load_catalog(v2_catalog_path)
    v2_cat_hash = v2_catalog.content_hash()

    v1_records = load_dataset_jsonl(v1_dataset_path)
    v1_split = load_split_manifest(v1_split_path)
    v1_id_to_split = {eid: sp for sp, eids in v1_split.split_example_ids.items() for eid in eids}
    pilot_records = load_dataset_jsonl(pilot_dataset_path)
    pilot_exposure_map = _build_pilot_exposure_map(
        pilot_records, pilot_split_path, pilot_review_sample_path
    )

    # Phase 5.1A + 5.1C: Re-version against tools_v2.json, fix exposure, apply audited corrections
    remediated: list[DatasetRecord] = []
    correction_log: list[dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()

    for rec in sorted(v1_records, key=lambda r: r.example_id):
        updates, uncertainty, issue_code, reason = _audit_semantic_issues(rec)
        base_updates: dict[str, Any] = {
            "dataset_version": V1_1_DATASET_VERSION,
            "catalog_id": v2_catalog.catalog_id,
            "catalog_version": v2_catalog.catalog_version,
            "catalog_hash": v2_cat_hash,
            "generation_run_id": V1_1_RUN_ID,
            "revision": rec.revision + 1,
        }
        orig_snap = _label_snapshot(rec)
        if updates:
            base_updates.update(updates)
        if uncertainty is not None:
            existing_unc = rec.annotation_uncertainty
            base_updates["annotation_uncertainty"] = (
                f"{existing_unc} | {uncertainty}" if existing_unc else uncertainty
            )
            base_updates["review_status"] = ReviewStatus.NEEDS_REVIEW
        new_rec = rec.model_copy(update=base_updates)
        remediated.append(new_rec)

        if issue_code is not None:
            issue_counts[issue_code] += 1
            correction_log.append(
                {
                    "example_id": rec.example_id,
                    "template_family_id": rec.template_family_id,
                    "issue_code": issue_code,
                    "action": "label_corrected" if updates else "flagged_needs_review",
                    "original_label": orig_snap,
                    "corrected_label": _label_snapshot(new_rec) if updates else None,
                    "reason": reason,
                    "reviewer_kind": "automated_audit",
                    "human_verified": False,
                }
            )

    # Propagate historical exposure through parent_example_id lineage
    remediated = propagate_historical_exposure(
        remediated, external_parent_exposures=pilot_exposure_map
    )

    # Validate every record strictly against tools_v2.json (incl. Phase 5.1E arg schema check)
    val_errors = validate_dataset_records(
        remediated,
        v2_catalog,
        expected_dataset_version=V1_1_DATASET_VERSION,
        require_all_tools_covered=True,
    )
    if val_errors:
        raise ValueError(
            f"dataset-v1.1-draft validation failed ({len(val_errors)}):\n"
            + "\n".join(val_errors[:25])
        )

    # Phase 5.1B: Near-duplicate audit on remediated records to link high-confidence leaks
    dup_before_split = audit_duplicates(
        remediated, ngram_size=4, near_dup_threshold=near_dup_threshold, high_sim_threshold=0.90
    )
    by_id = {r.example_id: r for r in remediated}
    extra_links: list[tuple[str, str]] = []
    pair_dispositions_pre: list[dict[str, Any]] = []

    for pair in dup_before_split.review_cross_group_same_label:
        ra = by_id[pair.example_id_a]
        rb = by_id[pair.example_id_b]
        same_tf = (
            ra.template_family_id is not None and ra.template_family_id == rb.template_family_id
        )
        same_skel = template_skeleton(ra.text) == template_skeleton(rb.text)
        is_pilot_pair = (ra.parent_example_id is not None) != (rb.parent_example_id is not None)

        if same_tf:
            disp = "confirmed_same_template_family"
            linked = True
        elif same_skel or is_pilot_pair or pair.char_jaccard >= 0.80:
            disp = "confirmed_template_or_paraphrase_leakage_linked"
            linked = True
            extra_links.append((pair.example_id_a, pair.example_id_b))
        else:
            disp = "incidental_linguistic_similarity"
            linked = False

        pair_dispositions_pre.append(
            {
                "example_id_a": pair.example_id_a,
                "example_id_b": pair.example_id_b,
                "group_id_a": pair.group_id_a,
                "group_id_b": pair.group_id_b,
                "template_family_a": ra.template_family_id,
                "template_family_b": rb.template_family_id,
                "label": pair.label_a,
                "char_jaccard": pair.char_jaccard,
                "token_jaccard": pair.token_jaccard,
                "same_template_family": same_tf,
                "same_skeleton": same_skel,
                "is_pilot_to_new": is_pilot_pair,
                "old_split_a": v1_id_to_split.get(pair.example_id_a),
                "old_split_b": v1_id_to_split.get(pair.example_id_b),
                "disposition": disp,
                "linked_in_component_split": linked,
            }
        )

    # Rebuild 5-way split isolating groups, contrast, lineage, template families, and links
    split_manifest = create_five_way_splits(
        remediated,
        v2_catalog,
        target_ratios=dict(DEFAULT_FIVE_WAY_RATIOS),
        seed=seed,
        exclude_exposed_from_test=True,
        include_template_families=True,
        extra_pair_links=extra_links,
    )
    split_errors = verify_split_manifest(
        split_manifest,
        remediated,
        v2_catalog,
        require_no_missing_labels=True,
        require_no_missing_tools=True,
        check_contrastive_isolation=True,
        check_exposure_isolation=True,
        check_template_family_isolation=True,
    )
    if split_errors:
        raise ValueError("Phase 5.1 5-way split verification failed:\n" + "\n".join(split_errors))

    new_id_to_split = {
        eid: sp for sp, eids in split_manifest.split_example_ids.items() for eid in eids
    }
    for row in pair_dispositions_pre:
        row["new_split_a"] = new_id_to_split[row["example_id_a"]]
        row["new_split_b"] = new_id_to_split[row["example_id_b"]]
        row["spans_new_splits"] = row["new_split_a"] != row["new_split_b"]

    cross_split_after = [r for r in pair_dispositions_pre if r["spans_new_splits"]]
    train_test_after = [
        r for r in cross_split_after if {r["new_split_a"], r["new_split_b"]} == {"train", "test"}
    ]
    test_any_after = [
        r for r in cross_split_after if "test" in {r["new_split_a"], r["new_split_b"]}
    ]
    near_dup_audit = {
        "threshold": near_dup_threshold,
        "ngram_size": 4,
        "total_cross_group_same_label_pairs": len(pair_dispositions_pre),
        "disposition_counts": dict(
            sorted(Counter(r["disposition"] for r in pair_dispositions_pre).items())
        ),
        "extra_pair_links_added": len(extra_links),
        "cross_split_after_count": len(cross_split_after),
        "train_test_after_count": len(train_test_after),
        "test_other_after_count": len(test_any_after),
        "confirmed_leakage_spanning_splits": sum(
            1 for r in cross_split_after if r["linked_in_component_split"]
        ),
        "pairs": pair_dispositions_pre,
    }

    # Write dataset, correction log, near-duplicate audit, and split manifest
    dataset_out = out_dir / "dataset_v1_1_draft.jsonl"
    corr_out = out_dir / "correction_log.jsonl"
    ndup_out = out_dir / "near_duplicate_audit.json"
    split_out = out_dir / "splits" / "dataset_v1_1_draft_5way_seed42.json"

    write_dataset_jsonl(dataset_out, remediated)
    corr_out.write_text(
        "\n".join(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in correction_log) + "\n",
        encoding="utf-8",
    )
    ndup_out.write_text(
        json.dumps(near_dup_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    save_split_manifest(split_manifest, split_out)

    # Phase 5.1F: Pilot 100-item inspection + new 120-item dev review batch
    pilot_inspection = _inspect_pilot_review_sample(
        pilot_review_sample_path, pilot_records, pilot_split_path, v2_catalog, out_dir
    )
    cat_overlap = audit_catalog_overlap(remediated, v2_catalog, id_to_split=new_id_to_split)
    suspicious_ids: set[str] = {
        m["example_id"]
        for m in cat_overlap.get("near_matches_sample", [])
        if isinstance(m, dict) and "example_id" in m
    }
    for row in pair_dispositions_pre:
        if row["spans_new_splits"] or not row["same_template_family"]:
            suspicious_ids.add(row["example_id_a"])
            suspicious_ids.add(row["example_id_b"])

    review_batch = export_review_batch(
        remediated,
        v2_catalog,
        split_manifest,
        batch_name="v1_1_dev_batch_01",
        batch_size=120,
        seed=seed,
        exclude_splits=("test", "pilot_test"),
        suspected_duplicate_ids=suspicious_ids,
        output_dir=out_dir / "review_batches",
    )

    # Overlap & readiness audits
    new_only = [r for r in remediated if r.parent_example_id is None]
    pilot_vs_new = audit_dataset_overlap(pilot_records, new_only, near_dup_threshold=0.78)
    stats = compute_dataset_stats(remediated, v2_catalog)
    readiness = compute_readiness_summary(remediated, v2_catalog)

    # Check historical test exposure independently
    test_ids = set(split_manifest.split_example_ids["test"])
    test_with_parent = sum(
        1 for r in remediated if r.example_id in test_ids and r.parent_example_id is not None
    )
    test_exposed = sum(
        1
        for r in remediated
        if r.example_id in test_ids and is_historically_exposed(r.evaluation_exposure)
    )

    manifest = {
        "dataset_version": V1_1_DATASET_VERSION,
        "schema_version": "1.1.0",
        "status": "provisional_draft_automated_audit_human_review_pending",
        "parent_dataset_version": "dataset-v1.0-draft",
        "dataset_file": str(dataset_out).replace("\\", "/"),
        "dataset_bytes": dataset_out.stat().st_size,
        "dataset_hash": compute_dataset_hash(remediated),
        "split_manifest_file": str(split_out).replace("\\", "/"),
        "split_manifest_hash": split_manifest.content_hash(),
        "correction_log_file": str(corr_out).replace("\\", "/"),
        "near_duplicate_audit_file": str(ndup_out).replace("\\", "/"),
        "catalog_id": v2_catalog.catalog_id,
        "catalog_version": v2_catalog.catalog_version,
        "catalog_hash": v2_cat_hash,
        "generation_run_id": V1_1_RUN_ID,
        "seed": seed,
        "correction_summary": {
            "total_entries": len(correction_log),
            "labels_corrected": sum(1 for c in correction_log if c["action"] == "label_corrected"),
            "flagged_needs_review": sum(
                1 for c in correction_log if c["action"] == "flagged_needs_review"
            ),
            "by_issue_code": dict(sorted(issue_counts.items())),
            "human_verified_count": 0,
        },
        "leakage_checks": {
            "test_records_with_pilot_parent": test_with_parent,
            "test_historically_exposed_records": test_exposed,
            "contrast_groups_spanning_splits": split_manifest.summary[
                "contrast_groups_spanning_splits"
            ],
            "template_families_spanning_splits": split_manifest.summary[
                "template_families_spanning_splits"
            ],
            "near_dup_cross_split_after": near_dup_audit["cross_split_after_count"],
            "near_dup_train_test_after": near_dup_audit["train_test_after_count"],
            "near_dup_test_other_after": near_dup_audit["test_other_after_count"],
            "confirmed_leakage_spanning_splits": near_dup_audit[
                "confirmed_leakage_spanning_splits"
            ],
            "exact_duplicates": len(dup_before_split.exact_duplicates),
            "normalized_duplicates": len(dup_before_split.normalized_duplicates),
        },
        "catalog_overlap_audit": {
            "catalog_example_count": cat_overlap["catalog_example_count"],
            "exact_match_count": cat_overlap["exact_match_count"],
            "near_match_count": cat_overlap["near_match_count"],
            "exact_by_split": cat_overlap["exact_by_split"],
            "near_by_split": cat_overlap["near_by_split"],
        },
        "pilot_to_new_overlap_audit": {
            "exact_match_count": pilot_vs_new["exact_match_count"],
            "normalized_match_count": pilot_vs_new["normalized_match_count"],
            "near_duplicate_count": pilot_vs_new["near_duplicate_count"],
        },
        "review_artifacts": {
            "pilot_inspection_dev_count": pilot_inspection["dev_train_item_count"],
            "pilot_inspection_isolated_test_count": pilot_inspection[
                "isolated_pilot_test_item_count"
            ],
            "dev_batch_name": review_batch["batch_name"],
            "dev_batch_item_count": review_batch["item_count"],
            "dev_batch_tools_covered": len(
                {
                    it["original_label"]["target_tool"]
                    for it in review_batch["items"]
                    if it["original_label"]["target_tool"]
                }
            ),
            "human_verdicts_completed": 0,
            "cohens_kappa": None,
        },
        "readiness": readiness,
        "stats": stats,
        "split_summary": split_manifest.summary,
        "known_limitations": [
            "PROVISIONAL DRAFT: 0 records are human-authored or human-verified.",
            (
                "Corrections in correction_log.jsonl were produced by automated_audit "
                "and require owner review."
            ),
            (
                "Conflicting-currency finance.create_invoice records and 'on_call' escalation "
                "records were flagged needs_review without altering text or fabricating values."
            ),
            (
                "Unannotated single_tool arguments (unannotated_args) remain distinct "
                "from missing_arguments."
            ),
            (
                "Independent human-authored challenge set remains pending_human_contributions "
                "(0 records)."
            ),
            "Single-turn routing only (context=null).",
        ],
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
