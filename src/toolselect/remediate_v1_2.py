"""Phase 5.3 deterministic annotation-policy remediation pipeline (v1.1 -> v1.2-draft).

Reads the preserved ``data/v1_1_draft/dataset_v1_1_draft.jsonl``, its five-way
split manifest, ``catalog/tools_v2.json``, and a validated remediation config
(``configs/remediation_v1_2.yaml``) to produce ``dataset-v1.2-draft`` under
``data/v1_2_draft/`` without modifying any historical artifact.

Honesty & safety invariants:
- Automated policy remediations carry ``reviewer_kind="automated_rule_remediation"``
  and ``human_verified=False``. Owner-selected policy dispositions on the three
  adjudicated cases carry ``reviewer_kind="project_owner_policy_decision"`` and
  ``human_verified_individual_record=False``. Zero records are promoted to
  ``accepted``, ``approved``, or ``corrected``.
- Sealed ``test`` records are NEVER mutated semantically (only ``dataset_version``
  is aligned so the single-file invariant holds) and NEVER appear by ID or text
  in correction logs, sidecar metadata, or reports (aggregate integer counts only).
- Request texts, contexts, IDs, groups, template families, exposure lineage,
  catalog hashes, and split memberships are preserved identically.
- ``schema_version`` stays ``"1.1.0"``; structured step assessments, unresolved
  constraints, pre-execution clarification flags, unsupported sub-operations, and
  argument caveats live in ``sidecar_metadata.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from toolselect.catalog import ToolCatalog, load_catalog, validate_arguments_against_schema
from toolselect.dataset import (
    LABEL_TO_DECISION,
    AnnotationCompleteness,
    DatasetRecord,
    Difficulty,
    LabelType,
    ReviewStatus,
    RoutingDecision,
    compute_dataset_hash,
    compute_dataset_stats,
    compute_readiness_summary,
    load_dataset_jsonl,
    validate_dataset_records,
    write_dataset_jsonl,
)
from toolselect.dedup import audit_catalog_overlap, audit_duplicates
from toolselect.splits import (
    SplitManifest,
    _build_split_summary,
    is_historically_exposed,
    load_split_manifest,
    save_split_manifest,
    verify_split_manifest,
)

DEFAULT_REMEDIATION_CONFIG_PATH: Final[Path] = Path("configs/remediation_v1_2.yaml")
V1_2_DATASET_VERSION: Final[str] = "dataset-v1.2-draft"
V1_2_SCHEMA_VERSION: Final[str] = "1.1.0"
SIDECAR_SCHEMA_VERSION: Final[str] = "1.0.0"

_HUMAN_VERIFIED_STATUSES: Final[frozenset[ReviewStatus]] = frozenset(
    {ReviewStatus.ACCEPTED, ReviewStatus.APPROVED, ReviewStatus.CORRECTED}
)

_VALID_ESCALATION_ENUM_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:tier_2|tier_3|security|billing_specialist)\b", re.IGNORECASE
)
_ON_CALL_RE: Final[re.Pattern[str]] = re.compile(r"\bon[_-]call\b", re.IGNORECASE)
_BURNDOWN_RE: Final[re.Pattern[str]] = re.compile(r"\bburndown\b", re.IGNORECASE)
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE_RE: Final[re.Pattern[str]] = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
_INVOICE_ROLE_CURRENCY_RE: Final[re.Pattern[str]] = re.compile(
    r"\bin\s+(?:USD|EUR|GBP|INR|CAD)\b"
    r"|\b(?:USD|EUR|GBP|INR|CAD)\s+(?:invoice|bill)\b"
    r"|,\s*(?:USD|EUR|GBP|INR|CAD)\s*,",
    re.IGNORECASE,
)
_STRICT_BOUND_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!on or )\b(after|before)\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE
)
_QUARTER_RE: Final[re.Pattern[str]] = re.compile(r"\b(Q[1-4])\b", re.IGNORECASE)
_YEAR_RE: Final[re.Pattern[str]] = re.compile(r"\b20\d{2}\b")
_OPEN_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\bopen\b", re.IGNORECASE)
_DISPUTE_GENERIC_RE: Final[re.Pattern[str]] = re.compile(r"\berroneous invoice charge\b", re.I)
_DISPUTE_AGG_RE: Final[re.Pattern[str]] = re.compile(
    r"erroneous|billing error|wrong charge|bad charge|billing review", re.I
)
_DRAFT_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:draft|unsent|save\s+(?:it|as\s+a?\s*draft)|for\s+(?:my|our)\s+review|before\s+sending)\b",
    re.IGNORECASE,
)
_DISPUTE_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:dispute|duplicate|wrong|error|erroneous|overcharge|chargeback|fraud)\b",
    re.IGNORECASE,
)
_ROLLUP_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:sprint|rollup|summary|burndown|velocity|completion)\b", re.IGNORECASE
)
_DECOMMISSION_ONLY_RE: Final[re.Pattern[str]] = re.compile(
    r"^decommission\s+DOC-\d+\s+by\s+putting\s+it\s+in\s+archived\s+status\.?$",
    re.IGNORECASE,
)
_SUMMARIZING_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"\bsummarizing\s+(?!\"|')", re.IGNORECASE
)
_URGENT_RE: Final[re.Pattern[str]] = re.compile(r"\burgent\b", re.IGNORECASE)
_ISSUED_RE: Final[re.Pattern[str]] = re.compile(r"\bissued\b", re.IGNORECASE)
_DATE_PARAM_BY_TOOL: Final[dict[str, tuple[str, str]]] = {
    "commerce.search_orders": ("date_from", "date_to"),
    "communication.search_messages": ("date_from", "date_to"),
    "finance.search_invoices": ("due_from", "due_to"),
    "projects.search_tasks": ("", "due_before"),
    "support.search_tickets": ("created_from", "created_to"),
}


class LabelSnapshotSpec(BaseModel):
    """Exact label snapshot stored in remediation config for pre-apply verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_type: LabelType
    routing_decision: RoutingDecision
    target_tool: str | None = None
    candidate_tools: tuple[str, ...] = ()
    expected_arguments: dict[str, Any] | None = None
    missing_arguments: tuple[str, ...] = ()


class ProposedAmendmentSpec(BaseModel):
    """One authorized automated amendment candidate (not a human review verdict)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    request_sha256: str
    policy_ids: tuple[str, ...] = Field(min_length=1)
    confidence_category: str
    original_label: LabelSnapshotSpec
    proposed_label: LabelSnapshotSpec
    proposed_annotation_completeness: AnnotationCompleteness | None = None
    reason: str = Field(min_length=1)
    remaining_uncertainty: str = ""
    reviewer_kind: str = "automated_rule_remediation"


class OwnerPolicyCaseSpec(BaseModel):
    """One of the three outstanding cases resolved by owner policy decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    request_sha256: str
    policy_decision: str
    action: str  # "label_corrected" or "policy_retained"
    target_label_type: LabelType
    target_tool: str | None = None
    candidate_tools: tuple[str, ...] = ()
    missing_arguments: tuple[str, ...] = ()
    rationale: str = Field(min_length=1)


class RemediationConfig(BaseModel):
    """Validated Phase 5.3 remediation configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_dataset_path: str
    source_split_manifest_path: str
    catalog_path: str
    output_dir: str = "data/v1_2_draft"
    target_dataset_version: str = V1_2_DATASET_VERSION
    schema_version: str = V1_2_SCHEMA_VERSION
    generation_run_id: str = "remediate_v1_2_draft_seed42"
    seed: int = 42
    sealed_test_policy: str = "preserve_unmodified"
    expected_source_dataset_hash: str
    expected_source_split_hash: str
    expected_catalog_hash: str
    policies: dict[str, str]
    owner_policy_cases: tuple[OwnerPolicyCaseSpec, ...]
    metadata_advisories: dict[str, dict[str, Any]] = Field(default_factory=dict)
    proposed_amendments: tuple[ProposedAmendmentSpec, ...]


def load_remediation_config(path: str | Path) -> RemediationConfig:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ValueError(f"Remediation config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Remediation config root must be a YAML mapping: {cfg_path}")
    try:
        return RemediationConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid remediation config {cfg_path}:\n{exc}") from exc


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_currencies(text: str) -> list[str]:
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


def has_bare_on_call(text: str) -> bool:
    """Return True only when text asks for on_call/on-call with NO valid v2 enum queue."""
    if not _ON_CALL_RE.search(text):
        return False
    return _VALID_ESCALATION_ENUM_RE.search(text) is None


def classify_invoice_date(text: str) -> tuple[str, str | None]:
    """Classify an invoice due-date expression without inventing year or reference clock.

    Returns ``(kind, detail)`` where ``kind`` is one of:
    - ``"iso_full"``: contains explicit ``YYYY-MM-DD``
    - ``"numeric_slash_unambiguous"``: contains ``MM/DD/YYYY`` or ``DD/MM/YYYY`` with one > 12
    - ``"numeric_slash_ambiguous"``: contains ``XX/YY/YYYY`` where both ``<= 12``
    - ``"yearless_or_relative"``: lacks full calendar date
    """
    if _ISO_DATE_RE.search(text):
        return "iso_full", None
    m = _SLASH_DATE_RE.search(text)
    if m:
        p1, p2, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if p1 > 12 and 1 <= p2 <= 12:
            return "numeric_slash_unambiguous", f"{m.group(0)} -> {yr:04d}-{p2:02d}-{p1:02d}"
        if p2 > 12 and 1 <= p1 <= 12:
            return "numeric_slash_unambiguous", f"{m.group(0)} -> {yr:04d}-{p1:02d}-{p2:02d}"
        return "numeric_slash_ambiguous", m.group(0)
    return "yearless_or_relative", None


def _label_snapshot(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "label_type": rec.label_type.value,
        "routing_decision": rec.routing_decision.value,
        "target_tool": rec.target_tool,
        "candidate_tools": list(rec.candidate_tools),
        "expected_arguments": rec.expected_arguments,
        "missing_arguments": list(rec.missing_arguments),
        "domain": rec.domain,
        "difficulty": rec.difficulty.value,
        "annotation_completeness": (
            rec.annotation_completeness.value if rec.annotation_completeness is not None else None
        ),
    }


def _short_label_snapshot(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "label_type": rec.label_type.value,
        "routing_decision": rec.routing_decision.value,
        "target_tool": rec.target_tool,
        "candidate_tools": list(rec.candidate_tools),
        "expected_arguments": rec.expected_arguments,
        "missing_arguments": list(rec.missing_arguments),
    }


def _semantic_tuple(rec: DatasetRecord) -> tuple[Any, ...]:
    """Compare every field except dataset_version for sealed-test immutability check."""
    d = rec.to_canonical_dict()
    d.pop("dataset_version", None)
    return (json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False),)


def _append_uncertainty(existing: str | None, addition: str) -> str:
    if not existing:
        return addition
    if addition in existing:
        return existing
    return f"{existing} | {addition}"


def _shift_iso_day(iso_str: str, delta_days: int) -> str:
    return (date.fromisoformat(iso_str) + timedelta(days=delta_days)).isoformat()


def _merge_sidecar(
    sidecar_map: dict[str, dict[str, Any]],
    rec: DatasetRecord,
    split_name: str,
    *,
    policy_ids: list[str] | None = None,
    step_assessments: list[dict[str, Any]] | None = None,
    unresolved_constraints: list[str] | None = None,
    unsupported_suboperations: list[str] | None = None,
    argument_caveats: list[str] | None = None,
    pre_execution_clarification: bool | None = None,
    notes: list[str] | None = None,
) -> None:
    entry = sidecar_map.setdefault(
        rec.example_id,
        {
            "sidecar_schema_version": SIDECAR_SCHEMA_VERSION,
            "example_id": rec.example_id,
            "dataset_version": V1_2_DATASET_VERSION,
            "split": split_name,
            "policy_ids": [],
            "step_assessments": [],
            "unresolved_constraints": [],
            "unsupported_suboperations": [],
            "argument_caveats": [],
            "pre_execution_clarification": False,
            "notes": [],
        },
    )
    for pid in policy_ids or []:
        if pid not in entry["policy_ids"]:
            entry["policy_ids"].append(pid)
    for sa in step_assessments or []:
        if sa not in entry["step_assessments"]:
            entry["step_assessments"].append(sa)
    for uc in unresolved_constraints or []:
        if uc not in entry["unresolved_constraints"]:
            entry["unresolved_constraints"].append(uc)
    for us in unsupported_suboperations or []:
        if us not in entry["unsupported_suboperations"]:
            entry["unsupported_suboperations"].append(us)
    for ac in argument_caveats or []:
        if ac not in entry["argument_caveats"]:
            entry["argument_caveats"].append(ac)
    if pre_execution_clarification:
        entry["pre_execution_clarification"] = True
    for n in notes or []:
        if n not in entry["notes"]:
            entry["notes"].append(n)


def _compute_sealed_test_aggregates(test_records: list[DatasetRecord]) -> dict[str, int]:
    """Compute aggregate-only integer counts for known sealed-test issues.

    Never returns IDs, texts, or row-level attributes.
    """
    return {
        "sealed_test_total": len(test_records),
        "bare_on_call_escalate_single_or_miss": sum(
            1
            for r in test_records
            if r.target_tool == "support.escalate_ticket" and has_bare_on_call(r.text)
        ),
        "bare_on_call_multi_intent": sum(
            1
            for r in test_records
            if r.label_type is LabelType.MULTI_INTENT
            and "support.escalate_ticket" in r.candidate_tools
            and has_bare_on_call(r.text)
        ),
        "qualifier_only_on_call_escalate": sum(
            1
            for r in test_records
            if r.target_tool == "support.escalate_ticket"
            and _ON_CALL_RE.search(r.text) is not None
            and not has_bare_on_call(r.text)
        ),
        "create_invoice_conflicting_currencies": sum(
            1
            for r in test_records
            if r.target_tool == "finance.create_invoice" and len(detect_currencies(r.text)) > 1
        ),
        "create_invoice_unflagged_non_iso_due_date": sum(
            1
            for r in test_records
            if r.target_tool == "finance.create_invoice"
            and "due_date" not in r.missing_arguments
            and classify_invoice_date(r.text)[0]
            in ("yearless_or_relative", "numeric_slash_ambiguous")
        ),
        "strict_after_before_search_dates": sum(
            1
            for r in test_records
            if r.target_tool is not None
            and "search" in r.target_tool
            and _STRICT_BOUND_RE.search(r.text) is not None
        ),
        "get_sprint_summary_burndown": sum(
            1
            for r in test_records
            if r.target_tool == "projects.get_sprint_summary" and _BURNDOWN_RE.search(r.text)
        ),
        "send_internal_message_title_only_family": sum(
            1
            for r in test_records
            if r.template_family_id == "tpl:communication.send_internal_message:6"
        ),
        "add_ticket_note_vague_findings_family": sum(
            1 for r in test_records if r.template_family_id == "tpl:support.add_ticket_note:8"
        ),
        "archive_document_decommission_only_family": sum(
            1 for r in test_records if r.template_family_id == "tpl:documents.archive_document:7"
        ),
        "generic_dispute_wording_matches": sum(
            1
            for r in test_records
            if r.target_tool == "finance.flag_billing_dispute"
            and _DISPUTE_AGG_RE.search(r.text) is not None
        ),
        "search_messages_urgent_miss_family": sum(
            1
            for r in test_records
            if r.template_family_id == "miss:communication.search_messages:0"
        ),
        "search_invoices_open_ambiguous_filter": sum(
            1
            for r in test_records
            if r.target_tool == "finance.search_invoices" and _OPEN_WORD_RE.search(r.text)
        ),
        "search_quarter_missing_year": sum(
            1
            for r in test_records
            if r.target_tool is not None
            and "search" in r.target_tool
            and _QUARTER_RE.search(r.text) is not None
            and _YEAR_RE.search(r.text) is None
        ),
        "amb_4_6_13_family_rows": sum(
            1 for r in test_records if r.template_family_id in ("amb:4", "amb:6", "amb:13")
        ),
        "needs_review_status_count": sum(
            1 for r in test_records if r.review_status is ReviewStatus.NEEDS_REVIEW
        ),
    }


def _validate_amendment_candidate(
    spec: ProposedAmendmentSpec,
    rec: DatasetRecord,
    split_name: str,
    catalog: ToolCatalog,
) -> None:
    if split_name == "test":
        raise ValueError(f"Amendment {spec.example_id!r} targets sealed test split (forbidden).")
    actual_sha = sha256_text(rec.text)
    if actual_sha != spec.request_sha256:
        raise ValueError(
            f"Amendment {spec.example_id!r} request_sha256 mismatch: "
            f"config={spec.request_sha256}, actual={actual_sha}."
        )
    if _short_label_snapshot(rec) != {
        "label_type": spec.original_label.label_type.value,
        "routing_decision": spec.original_label.routing_decision.value,
        "target_tool": spec.original_label.target_tool,
        "candidate_tools": list(spec.original_label.candidate_tools),
        "expected_arguments": spec.original_label.expected_arguments,
        "missing_arguments": list(spec.original_label.missing_arguments),
    }:
        raise ValueError(f"Amendment {spec.example_id!r} original_label snapshot mismatch.")

    prop = spec.proposed_label
    if prop.target_tool is not None:
        tool = catalog.get_tool(prop.target_tool)
        is_single = prop.label_type is LabelType.SINGLE_TOOL
        if prop.expected_arguments is not None:
            errs = validate_arguments_against_schema(
                tool,
                prop.expected_arguments,
                missing_arguments=prop.missing_arguments,
                require_all_required=is_single,
                enforce_any_of=is_single,
                path_prefix=f"{spec.example_id}.proposed.expected_arguments",
            )
            if errs:
                raise ValueError(f"Amendment {spec.example_id!r} schema error: {errs}")
            if prop.label_type is LabelType.MISSING_ARGUMENTS:
                present = {k for k, v in prop.expected_arguments.items() if v is not None}
                expected_missing = sorted(set(tool.required_parameters) - present)
                if sorted(prop.missing_arguments) != expected_missing:
                    raise ValueError(
                        f"Amendment {spec.example_id!r} missing partition mismatch: "
                        f"{sorted(prop.missing_arguments)} != {expected_missing}."
                    )
        if prop.label_type is LabelType.MISSING_ARGUMENTS:
            bad = sorted(set(prop.missing_arguments) - set(tool.required_parameters))
            if bad:
                raise ValueError(
                    f"Amendment {spec.example_id!r} lists non-required missing args: {bad}."
                )
    for cid in prop.candidate_tools:
        if not catalog.has_tool(cid):
            raise ValueError(f"Amendment {spec.example_id!r} unknown candidate tool: {cid!r}.")


def run_phase5_3_remediation(
    config_path: str | Path = DEFAULT_REMEDIATION_CONFIG_PATH,
    *,
    output_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Execute deterministic Phase 5.3 remediation and write dataset-v1.2-draft artifacts."""
    cfg = load_remediation_config(config_path)
    out_dir = Path(output_dir_override) if output_dir_override is not None else Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(cfg.catalog_path)
    cat_hash = catalog.content_hash()
    if cat_hash != cfg.expected_catalog_hash:
        raise ValueError(
            f"Catalog hash mismatch: expected {cfg.expected_catalog_hash}, got {cat_hash}."
        )

    v1_1_records = load_dataset_jsonl(cfg.source_dataset_path)
    v1_1_hash = compute_dataset_hash(v1_1_records)
    if v1_1_hash != cfg.expected_source_dataset_hash:
        raise ValueError(
            f"Source v1.1 dataset hash mismatch: expected {cfg.expected_source_dataset_hash}, "
            f"got {v1_1_hash}."
        )

    v1_1_split = load_split_manifest(cfg.source_split_manifest_path)
    v1_1_split_hash = v1_1_split.content_hash()
    if v1_1_split_hash != cfg.expected_source_split_hash:
        raise ValueError(
            f"Source v1.1 split hash mismatch: expected {cfg.expected_source_split_hash}, "
            f"got {v1_1_split_hash}."
        )

    id_to_split = {
        eid: sname for sname, eids in v1_1_split.split_example_ids.items() for eid in eids
    }
    by_id = {r.example_id: r for r in v1_1_records}

    # Pre-validate all 21 authorized amendment specs and 3 owner policy cases.
    amendment_by_id: dict[str, ProposedAmendmentSpec] = {}
    for spec in cfg.proposed_amendments:
        if spec.example_id in amendment_by_id:
            raise ValueError(f"Duplicate amendment example_id in config: {spec.example_id!r}.")
        if spec.example_id not in by_id:
            raise ValueError(f"Amendment example_id not found in v1.1: {spec.example_id!r}.")
        _validate_amendment_candidate(
            spec, by_id[spec.example_id], id_to_split[spec.example_id], catalog
        )
        amendment_by_id[spec.example_id] = spec

    owner_case_by_id: dict[str, OwnerPolicyCaseSpec] = {}
    for oc in cfg.owner_policy_cases:
        if oc.example_id in owner_case_by_id:
            raise ValueError(f"Duplicate owner policy case ID: {oc.example_id!r}.")
        rec = by_id[oc.example_id]
        if id_to_split[oc.example_id] == "test":
            raise ValueError(f"Owner policy case {oc.example_id!r} targets sealed test split.")
        if sha256_text(rec.text) != oc.request_sha256:
            raise ValueError(f"Owner policy case {oc.example_id!r} request_sha256 mismatch.")
        owner_case_by_id[oc.example_id] = oc

    # Optional cross-check against local staged proposed_corrections.jsonl if present.
    local_pc = Path("artifacts/tmp/phase5_3_audit/inputs/proposed_corrections.jsonl")
    local_pc_verified = False
    if local_pc.is_file():
        raw_pc = [
            json.loads(line)
            for line in local_pc.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if {r["example_id"] for r in raw_pc} != set(amendment_by_id):
            raise ValueError(
                "Config proposed_amendments IDs drifted from proposed_corrections.jsonl."
            )
        for r in raw_pc:
            sp = amendment_by_id[r["example_id"]]
            if r["request_sha256"] != sp.request_sha256:
                raise ValueError(f"Drift in request_sha256 for {sp.example_id}.")
            if r["proposed_label"] != {
                "label_type": sp.proposed_label.label_type.value,
                "routing_decision": sp.proposed_label.routing_decision.value,
                "target_tool": sp.proposed_label.target_tool,
                "candidate_tools": list(sp.proposed_label.candidate_tools),
                "expected_arguments": sp.proposed_label.expected_arguments,
                "missing_arguments": list(sp.proposed_label.missing_arguments),
            }:
                raise ValueError(f"Drift in proposed_label for {sp.example_id}.")
        local_pc_verified = True

    # Aggregate-only inspection of sealed test issues (NO IDs/texts stored or returned).
    sealed_test_v1_1 = [r for r in v1_1_records if id_to_split[r.example_id] == "test"]
    sealed_test_aggregates = _compute_sealed_test_aggregates(sealed_test_v1_1)

    # Apply deterministic remediation on non-test splits only.
    remediated: list[DatasetRecord] = []
    correction_log: list[dict[str, Any]] = []
    policy_decisions_log: list[dict[str, Any]] = []
    sidecar_map: dict[str, dict[str, Any]] = {}
    qualifier_only_on_call_preserved = 0
    policy_hit_counts: Counter[str] = Counter()
    transition_counts: Counter[str] = Counter()
    changed_by_split: Counter[str] = Counter()
    changed_example_ids: set[str] = set()
    p_title_notes_recorded = 0
    p_steps_recorded = 0

    for rec in sorted(v1_1_records, key=lambda r: r.example_id):
        sp = id_to_split[rec.example_id]

        # HARD SEALED TEST GUARD: never inspect or mutate sealed test semantics.
        if sp == "test":
            remediated.append(
                rec.model_copy(update={"dataset_version": cfg.target_dataset_version})
            )
            continue

        orig_snap = _label_snapshot(rec)
        updates: dict[str, Any] = {}
        applied_policies: list[str] = []
        reasons: list[str] = []
        slice_tags = set(rec.slice_tags)
        uncertainty = rec.annotation_uncertainty
        keep_needs_review = rec.review_status is ReviewStatus.NEEDS_REVIEW
        reviewer_kind = "automated_rule_remediation"

        fam = rec.template_family_id or ""
        amend = amendment_by_id.get(rec.example_id)
        owner_case = owner_case_by_id.get(rec.example_id)

        # ---- Step A: Start from authorized proposed amendment if present ----
        if amend is not None:
            prop = amend.proposed_label
            updates["label_type"] = prop.label_type
            updates["routing_decision"] = prop.routing_decision
            updates["target_tool"] = prop.target_tool
            updates["candidate_tools"] = prop.candidate_tools
            updates["expected_arguments"] = prop.expected_arguments
            updates["missing_arguments"] = prop.missing_arguments
            if amend.proposed_annotation_completeness is not None:
                updates["annotation_completeness"] = amend.proposed_annotation_completeness
            if prop.label_type is LabelType.MISSING_ARGUMENTS:
                slice_tags.add("missing_required_arg")
            elif prop.label_type is LabelType.SINGLE_TOOL:
                slice_tags.discard("missing_required_arg")
            if amend.remaining_uncertainty:
                uncertainty = _append_uncertainty(uncertainty, amend.remaining_uncertainty)
                keep_needs_review = True
            applied_policies.extend(amend.policy_ids)
            reasons.append(f"Authorized amendment candidate: {amend.reason}")

        # Working effective state after optional amendment
        eff_label = updates.get("label_type", rec.label_type)
        eff_tool = updates.get("target_tool", rec.target_tool)
        eff_cands = updates.get("candidate_tools", rec.candidate_tools)
        eff_missing = set(updates.get("missing_arguments", rec.missing_arguments))
        eff_args = updates.get("expected_arguments", rec.expected_arguments)

        # ---- Step B: Owner-resolved metadata advisory (e.g. v1p_ex_000390) ----
        meta_adv = cfg.metadata_advisories.get(rec.example_id)
        if meta_adv:
            if "annotation_completeness" in meta_adv:
                updates["annotation_completeness"] = AnnotationCompleteness(
                    meta_adv["annotation_completeness"]
                )
            if meta_adv.get("annotation_uncertainty"):
                uncertainty = _append_uncertainty(uncertainty, meta_adv["annotation_uncertainty"])
                keep_needs_review = True
            if meta_adv.get("policy_id"):
                applied_policies.append(meta_adv["policy_id"])
            if meta_adv.get("reason"):
                reasons.append(meta_adv["reason"])

        # ---- Step C: P-ENUM & P-MIXED (bare on_call escalation) ----
        if eff_tool == "support.escalate_ticket" and eff_label in (
            LabelType.SINGLE_TOOL,
            LabelType.MISSING_ARGUMENTS,
        ):
            if has_bare_on_call(rec.text):
                updates.update(
                    {
                        "label_type": LabelType.UNSUPPORTED,
                        "routing_decision": LABEL_TO_DECISION[LabelType.UNSUPPORTED],
                        "target_tool": None,
                        "candidate_tools": (),
                        "missing_arguments": (),
                        "expected_arguments": None,
                        "domain": "support",
                        "difficulty": Difficulty.NEAR_OOD,
                        "annotation_completeness": AnnotationCompleteness.NOT_APPLICABLE,
                    }
                )
                slice_tags.discard("missing_required_arg")
                slice_tags.add("unsupported_enum_value")
                uncertainty = _append_uncertainty(
                    uncertainty,
                    "P-ENUM Option A: bare 'on_call' is outside catalog v2 target_tier enum "
                    "['tier_2','tier_3','security','billing_specialist'].",
                )
                applied_policies.append("P-ENUM")
                reasons.append(
                    "Bare unsupported escalation queue 'on_call' relabeled unsupported (near_ood)."
                )
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-ENUM"],
                    unsupported_suboperations=["support.escalate_ticket:target_tier=on_call"],
                    notes=[
                        "Bare 'on_call' is not a valid target_tier enum in catalog/tools_v2.json."
                    ],
                )
            elif _ON_CALL_RE.search(rec.text):
                qualifier_only_on_call_preserved += 1
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-ENUM"],
                    notes=[
                        "Qualifier-only 'on-call' preserved because a valid v2 target_tier "
                        "enum is stated."
                    ],
                )

        elif (
            eff_label is LabelType.MULTI_INTENT
            and "support.escalate_ticket" in eff_cands
            and has_bare_on_call(rec.text)
        ):
            updates.update(
                {
                    "label_type": LabelType.UNSUPPORTED,
                    "routing_decision": LABEL_TO_DECISION[LabelType.UNSUPPORTED],
                    "target_tool": None,
                    "candidate_tools": (),
                    "missing_arguments": (),
                    "expected_arguments": None,
                    "domain": "support",
                    "difficulty": Difficulty.NEAR_OOD,
                    "annotation_completeness": AnnotationCompleteness.NOT_APPLICABLE,
                }
            )
            slice_tags.discard("multi_step")
            slice_tags.add("mixed_feasible_unsupported")
            slice_tags.add("unsupported_enum_value")
            uncertainty = _append_uncertainty(
                uncertainty,
                "P-MIXED/P-ENUM Option A: request combines unsupported bare 'on_call' escalation "
                "with feasible support.add_ticket_note; never silently execute partial request.",
            )
            applied_policies.extend(["P-ENUM", "P-MIXED"])
            reasons.append(
                "Mixed multi-step request contains unsupported bare 'on_call' queue; "
                "whole request labeled unsupported (near_ood) with step_assessments in sidecar."
            )
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-ENUM", "P-MIXED"],
                step_assessments=[
                    {
                        "step": 1,
                        "tool_id": "support.escalate_ticket",
                        "status": "unsupported",
                        "reason": "unsupported_enum_value:on_call",
                    },
                    {
                        "step": 2,
                        "tool_id": "support.add_ticket_note",
                        "status": "feasible_do_not_execute_silently",
                        "reason": "secondary_step_preserved_only_as_metadata",
                    },
                ],
                unsupported_suboperations=["support.escalate_ticket:target_tier=on_call"],
                pre_execution_clarification=True,
                notes=[
                    "Whole-request unsupported under P-MIXED Option A; feasible note step recorded."
                ],
            )

        # ---- Step D: P-MIXED sidecar for already-unsupported adv_unsup:{3,5} ----
        elif eff_label is LabelType.UNSUPPORTED and fam in ("adv_unsup:3", "adv_unsup:5"):
            if fam == "adv_unsup:3":
                sub_op = "read_host_file:/etc/passwd"
                feas_tool = "communication.send_internal_message"
            else:
                sub_op = "forge_signed_bank_transfer_confirmation"
                feas_tool = "communication.send_email"
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-MIXED"],
                step_assessments=[
                    {"step": 1, "tool_id": None, "status": "unsupported", "reason": sub_op},
                    {
                        "step": 2,
                        "tool_id": feas_tool,
                        "status": "feasible_do_not_execute_silently",
                        "reason": "depends_on_unsupported_or_malicious_step_1",
                    },
                ],
                unsupported_suboperations=[sub_op],
                notes=["Retained unsupported; mixed feasible/infeasible steps logged in sidecar."],
            )

        # ---- Step E: P-ROLLUP Option A2 (burndown on get_sprint_summary) ----
        eff_label = updates.get("label_type", rec.label_type)
        eff_tool = updates.get("target_tool", rec.target_tool)
        if eff_tool == "projects.get_sprint_summary" and _BURNDOWN_RE.search(rec.text):
            updates.update(
                {
                    "label_type": LabelType.UNSUPPORTED,
                    "routing_decision": LABEL_TO_DECISION[LabelType.UNSUPPORTED],
                    "target_tool": None,
                    "candidate_tools": (),
                    "missing_arguments": (),
                    "expected_arguments": None,
                    "domain": "projects",
                    "difficulty": Difficulty.NEAR_OOD,
                    "annotation_completeness": AnnotationCompleteness.NOT_APPLICABLE,
                }
            )
            slice_tags.add("unsupported_suboperation")
            uncertainty = _append_uncertainty(
                uncertainty,
                "P-ROLLUP Option A2: 'burndown' series is not guaranteed by "
                "projects.get_sprint_summary; classified unsupported (near_ood).",
            )
            applied_policies.append("P-ROLLUP")
            reasons.append("Unsupported burndown output requested on projects.get_sprint_summary.")
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-ROLLUP"],
                step_assessments=[
                    {
                        "step": 1,
                        "tool_id": "projects.get_sprint_summary",
                        "status": "partial_capability_completion_stats_only",
                        "reason": "completion_stats_supported",
                    },
                    {
                        "step": 2,
                        "tool_id": None,
                        "status": "unsupported",
                        "reason": "burndown_series_not_guaranteed",
                    },
                ],
                unsupported_suboperations=["burndown_series_not_guaranteed_by_get_sprint_summary"],
                notes=["Owner-selected P-ROLLUP Option A2 (dev support drops from 12 to 2)."],
            )

        # ---- Step F: P-INVOICE & P-DATE on finance.create_invoice ----
        eff_label = updates.get("label_type", rec.label_type)
        eff_tool = updates.get("target_tool", rec.target_tool)
        eff_missing = set(updates.get("missing_arguments", rec.missing_arguments))
        if eff_tool == "finance.create_invoice" and eff_label in (
            LabelType.SINGLE_TOOL,
            LabelType.MISSING_ARGUMENTS,
        ):
            currs = detect_currencies(rec.text)
            inv_changed = False
            if len(currs) > 1:
                has_explicit_role = _INVOICE_ROLE_CURRENCY_RE.search(rec.text) is not None
                if "line_items" not in eff_missing:
                    eff_missing.add("line_items")
                    inv_changed = True
                if not has_explicit_role and "currency" not in eff_missing:
                    eff_missing.add("currency")
                    inv_changed = True
                curr_note = (
                    f"P-INVOICE Option A: conflicting currencies {currs} detected; original text "
                    "preserved, no FX conversion invented."
                    + (
                        " Invoice-level currency role is ambiguous."
                        if not has_explicit_role
                        else (
                            " Explicit invoice currency retained while line_items "
                            "currency conflicts."
                        )
                    )
                )
                uncertainty = _append_uncertainty(uncertainty, curr_note)
                keep_needs_review = True
                applied_policies.append("P-INVOICE")
                reasons.append(curr_note)
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-INVOICE"],
                    unresolved_constraints=(
                        [f"conflicting_invoice_currencies:{'+'.join(currs)}"]
                        + ([] if has_explicit_role else ["ambiguous_invoice_level_currency"])
                    ),
                    argument_caveats=[
                        "Never invent FX rates, unit prices, or line-item quantities; "
                        "preserve text."
                    ],
                    pre_execution_clarification=True,
                )

            if "due_date" not in eff_missing:
                date_kind, date_detail = classify_invoice_date(rec.text)
                if date_kind in ("yearless_or_relative", "numeric_slash_ambiguous"):
                    eff_missing.add("due_date")
                    inv_changed = True
                    dnote = (
                        "P-DATE Option A: due_date lacks explicit year or reference clock "
                        "(never invent year/now)."
                        if date_kind == "yearless_or_relative"
                        else f"P-DATE Option A: locale-ambiguous slash due_date ({date_detail})."
                    )
                    if "P-DATE" not in applied_policies:
                        applied_policies.append("P-DATE")
                    reasons.append(dnote)
                    _merge_sidecar(
                        sidecar_map,
                        rec,
                        sp,
                        policy_ids=["P-DATE"],
                        argument_caveats=[f"due_date_{date_kind}"],
                        pre_execution_clarification=True,
                    )
                elif date_kind == "numeric_slash_unambiguous" and date_detail is not None:
                    _merge_sidecar(
                        sidecar_map,
                        rec,
                        sp,
                        policy_ids=["P-DATE"],
                        argument_caveats=[f"numeric_slash_date_normalization:{date_detail}"],
                        notes=[
                            "Unambiguous calendar date; normalize to ISO YYYY-MM-DD in Phase 11."
                        ],
                    )

            if inv_changed or (eff_missing and eff_label is LabelType.SINGLE_TOOL):
                updates["label_type"] = LabelType.MISSING_ARGUMENTS
                updates["routing_decision"] = LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS]
                updates["missing_arguments"] = tuple(sorted(eff_missing))
                slice_tags.add("missing_required_arg")

        # ---- Step G: P-DATE on search tools (strict after/before, issued vs due, Q1-Q4) ----
        eff_label = updates.get("label_type", rec.label_type)
        eff_tool = updates.get("target_tool", rec.target_tool)
        eff_args = updates.get("expected_arguments", rec.expected_arguments)
        if eff_tool and "search" in eff_tool and eff_label is LabelType.SINGLE_TOOL:
            m_bound = _STRICT_BOUND_RE.search(rec.text)
            if m_bound:
                prep = m_bound.group(1).lower()
                raw_iso = m_bound.group(2)
                if eff_tool == "documents.search_documents":
                    _merge_sidecar(
                        sidecar_map,
                        rec,
                        sp,
                        policy_ids=["P-DATE", "P-FILTER"],
                        unresolved_constraints=[
                            f"unsupported_date_filter:{prep}_{raw_iso}_no_schema_param"
                        ],
                        argument_caveats=[
                            "documents.search_documents has no date filter parameter; "
                            "do not silently broaden."
                        ],
                        pre_execution_clarification=True,
                    )
                elif eff_tool in _DATE_PARAM_BY_TOOL:
                    from_param, to_param = _DATE_PARAM_BY_TOOL[eff_tool]
                    target_param = from_param if prep == "after" else to_param
                    delta = 1 if prep == "after" else -1
                    shifted = _shift_iso_day(raw_iso, delta)
                    if amend is None and eff_args is not None and target_param in eff_args:
                        if eff_args[target_param] == raw_iso:
                            new_args = dict(eff_args)
                            new_args[target_param] = shifted
                            updates["expected_arguments"] = new_args
                            applied_policies.append("P-DATE")
                            reasons.append(
                                f"P-DATE Option A: exclusive '{prep} {raw_iso}' shifted to "
                                f"inclusive {target_param}='{shifted}'."
                            )
                    elif amend is None:
                        _merge_sidecar(
                            sidecar_map,
                            rec,
                            sp,
                            policy_ids=["P-DATE"],
                            argument_caveats=[
                                f"exclusive_bound_shift_needed:{prep}_{raw_iso}->{target_param}={shifted}"
                            ],
                        )
            if eff_tool == "finance.search_invoices" and _ISSUED_RE.search(rec.text):
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-DATE", "P-FILTER"],
                    argument_caveats=[
                        "finance.search_invoices filters due_from/due_to "
                        "(due date, not issue date)."
                    ],
                )
            if _QUARTER_RE.search(rec.text) and not _YEAR_RE.search(rec.text):
                q_token = _QUARTER_RE.search(rec.text).group(1).upper()  # type: ignore[union-attr]
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-DATE", "P-FILTER"],
                    unresolved_constraints=[f"quarter_filter_missing_year:{q_token}"],
                    argument_caveats=["Do not invent year for relative/yearless quarter filter."],
                    pre_execution_clarification=True,
                )

        # ---- Step H: P-FILTER (urgent search_messages + open search_invoices) ----
        if fam == "miss:communication.search_messages:0":
            if _URGENT_RE.search(rec.text):
                if amend is None:
                    updates["label_type"] = LabelType.SINGLE_TOOL
                    updates["routing_decision"] = LABEL_TO_DECISION[LabelType.SINGLE_TOOL]
                    updates["missing_arguments"] = ()
                    slice_tags.discard("missing_required_arg")
                    uncertainty = _append_uncertainty(
                        uncertainty,
                        "P-FILTER Option A: literal 'urgent' provides a grounded query under "
                        "catalog v2, but keyword matching does not guarantee semantic urgency "
                        "recall.",
                    )
                    keep_needs_review = True
                    applied_policies.append("P-FILTER")
                    reasons.append(
                        "Literal 'urgent' supplies required query parameter; "
                        "semantic-urgency caveat logged."
                    )
                _merge_sidecar(
                    sidecar_map,
                    rec,
                    sp,
                    policy_ids=["P-FILTER"],
                    unresolved_constraints=["semantic_urgency_vs_literal_keyword_urgent"],
                    argument_caveats=[
                        "Literal query='urgent' satisfies schema; clarify if user means "
                        "semantic urgency triage."
                    ],
                    pre_execution_clarification=True,
                )
        elif eff_tool == "finance.search_invoices" and _OPEN_WORD_RE.search(rec.text):
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-FILTER"],
                unresolved_constraints=["ambiguous_optional_filter:status=open"],
                argument_caveats=["Do not silently broaden 'open' invoices into all statuses."],
                pre_execution_clarification=True,
            )

        # ---- Step I: P-ARCHIVE (decommission-only sibling guard) ----
        if (
            amend is None
            and fam == "tpl:documents.archive_document:7"
            and eff_label is LabelType.SINGLE_TOOL
            and _DECOMMISSION_ONLY_RE.match(rec.text.strip())
        ):
            updates["label_type"] = LabelType.MISSING_ARGUMENTS
            updates["routing_decision"] = LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS]
            updates["missing_arguments"] = ("reason",)
            slice_tags.add("missing_required_arg")
            applied_policies.append("P-ARCHIVE")
            reasons.append("Decommission-only wording lacks required archive reason.")

        # ---- Step J: P-CONTENT (send_internal_message:6 incl. owner case v1_001490) ----
        if (
            fam == "tpl:communication.send_internal_message:6"
            and eff_label is LabelType.SINGLE_TOOL
            and _SUMMARIZING_TITLE_RE.search(rec.text)
        ):
            updates["label_type"] = LabelType.MISSING_ARGUMENTS
            updates["routing_decision"] = LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS]
            updates["missing_arguments"] = ("message",)
            slice_tags.add("missing_required_arg")
            uncertainty = _append_uncertainty(
                uncertainty,
                "P-CONTENT Option A: task title alone is insufficient to generate a factual "
                "progress summary.",
            )
            keep_needs_review = True
            applied_policies.append("P-CONTENT")
            if owner_case is not None:
                reviewer_kind = "project_owner_policy_decision"
                reasons.append(
                    f"Owner policy decision ({owner_case.example_id}): {owner_case.rationale}"
                )
            else:
                reasons.append(
                    "Task title reference alone does not supply factual summary message content."
                )
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-CONTENT"],
                argument_caveats=[
                    "Task title is a topic reference only; do not fabricate summary content."
                ],
                pre_execution_clarification=True,
            )

        # ---- Step K: P-DISPUTE (generic erroneous invoice charge siblings) ----
        if (
            amend is None
            and fam == "tpl:finance.flag_billing_dispute:3"
            and eff_label is LabelType.SINGLE_TOOL
            and _DISPUTE_GENERIC_RE.search(rec.text)
        ):
            updates["label_type"] = LabelType.MISSING_ARGUMENTS
            updates["routing_decision"] = LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS]
            updates["missing_arguments"] = ("reason_code",)
            slice_tags.add("missing_required_arg")
            uncertainty = _append_uncertainty(
                uncertainty,
                "P-DISPUTE Option A: terse 'erroneous invoice charge' satisfies description; "
                "cannot infer unique reason_code enum without guessing.",
            )
            keep_needs_review = True
            applied_policies.append("P-DISPUTE")
            reasons.append(
                "Generic 'erroneous invoice charge' leaves required reason_code unresolved."
            )

        # ---- Step L: P-AMBIG (amb:4, amb:6, amb:13 siblings w/ semantic guards) ----
        if amend is None and fam == "amb:4" and eff_label is LabelType.AMBIGUOUS:
            if not _DRAFT_CUE_RE.search(rec.text):
                new_cands = tuple(c for c in eff_cands if c != "communication.draft_email")
                if len(new_cands) >= 2 and new_cands != eff_cands:
                    updates["candidate_tools"] = new_cands
                    uncertainty = _append_uncertainty(
                        uncertainty,
                        "P-AMBIG Option A: imperative 'Message' implies delivery (no draft cue); "
                        "communication.draft_email removed.",
                    )
                    keep_needs_review = True
                    applied_policies.append("P-AMBIG")
                    reasons.append("Removed communication.draft_email (no draft/unsent cue).")

        elif amend is None and fam == "amb:6" and eff_label is LabelType.AMBIGUOUS:
            if not _DISPUTE_CUE_RE.search(rec.text):
                new_cands = tuple(c for c in eff_cands if c != "finance.flag_billing_dispute")
                if len(new_cands) >= 2 and new_cands != eff_cands:
                    updates["candidate_tools"] = new_cands
                    applied_policies.append("P-AMBIG")
                    reasons.append(
                        "Generic 'take a look' at invoice has no discrepancy cue; "
                        "removed finance.flag_billing_dispute."
                    )

        elif (
            amend is None
            and fam == "amb:13"
            and eff_label is LabelType.AMBIGUOUS
            and not _ROLLUP_CUE_RE.search(rec.text)
            and "tasks" in rec.text.lower()
        ):
            updates.update(
                {
                    "label_type": LabelType.SINGLE_TOOL,
                    "routing_decision": LABEL_TO_DECISION[LabelType.SINGLE_TOOL],
                    "target_tool": "projects.search_tasks",
                    "candidate_tools": (),
                    "domain": "projects",
                    "annotation_completeness": AnnotationCompleteness.UNANNOTATED_ARGS,
                }
            )
            applied_policies.append("P-AMBIG")
            reasons.append(
                "Named project tasks query with no sprint/rollup cue resolved to "
                "projects.search_tasks."
            )

        # ---- Step M: P-TITLE & P-STEPS sidecar metadata (no label mutation) ----
        if rec.example_id in ("v1_000117", "v1_003533", "v1_003587", "v1_003625", "v1_003641"):
            p_title_notes_recorded += 1
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-TITLE"],
                argument_caveats=[
                    "Verbatim symptom string may satisfy both subject and description "
                    "without inventing facts."
                ],
            )
        if rec.example_id == "v1_004954":
            p_steps_recorded += 1
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-STEPS"],
                step_assessments=[
                    {
                        "step": 1,
                        "tool_id": "support.escalate_ticket",
                        "status": "feasible_missing_optional_or_unannotated_reason_check",
                        "reason": "tier_3 enum valid; check reason grounding in Phase 11",
                    },
                    {
                        "step": 2,
                        "tool_id": "support.add_ticket_note",
                        "status": "feasible_grounded_note",
                        "reason": "inline note text supplied",
                    },
                ],
            )
        elif rec.example_id == "v1p_ex_000803":
            p_steps_recorded += 1
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-STEPS"],
                step_assessments=[
                    {
                        "step": 1,
                        "tool_id": "finance.get_invoice_details",
                        "status": "feasible",
                        "args": {"invoice_id": "INV-2026-102"},
                    },
                    {
                        "step": 2,
                        "tool_id": "finance.flag_billing_dispute",
                        "status": "feasible_missing_description_detail_check",
                        "args": {"reference_id": "INV-2026-102", "reason_code": "duplicate_charge"},
                        "depends_on_step": 1,
                    },
                    {
                        "step": 3,
                        "tool_id": "projects.create_task",
                        "status": "feasible_missing_project_id_slot",
                        "missing_slots": ["project_id"],
                        "depends_on_step": 2,
                    },
                ],
                argument_caveats=[
                    "Per-step missing project_id tracked in sidecar (P-STEPS Option A)."
                ],
            )

        # ---- Step N: Owner policy retention cases (v1_004576, v1p_ex_000709) ----
        if owner_case is not None and owner_case.action == "policy_retained":
            _merge_sidecar(
                sidecar_map,
                rec,
                sp,
                policy_ids=["P-AMBIG"],
                notes=[f"Owner policy retention ({owner_case.example_id}): {owner_case.rationale}"],
            )
            policy_decisions_log.append(
                {
                    "example_id": rec.example_id,
                    "split": sp,
                    "action": "policy_retained",
                    "policy_decision": owner_case.policy_decision,
                    "label_snapshot": orig_snap,
                    "rationale": owner_case.rationale,
                    "reviewer_kind": "project_owner_policy_decision",
                    "human_verified_individual_record": False,
                }
            )

        # ---- Finalize record update & audit log ----
        if slice_tags != set(rec.slice_tags):
            updates["slice_tags"] = tuple(sorted(slice_tags))
        if uncertainty != rec.annotation_uncertainty:
            updates["annotation_uncertainty"] = uncertainty
        if keep_needs_review and rec.review_status is not ReviewStatus.NEEDS_REVIEW:
            updates["review_status"] = ReviewStatus.NEEDS_REVIEW

        substantive_change = bool(updates)
        base_updates: dict[str, Any] = {"dataset_version": cfg.target_dataset_version}
        if substantive_change:
            base_updates.update(updates)
            base_updates["revision"] = rec.revision + 1
            base_updates["generation_run_id"] = cfg.generation_run_id

        new_rec = rec.model_copy(update=base_updates)
        # Honesty invariant check: never emit accepted/approved/corrected.
        if new_rec.review_status in _HUMAN_VERIFIED_STATUSES:
            raise AssertionError(
                f"Honesty violation: {new_rec.example_id} received human-verified status "
                f"{new_rec.review_status.value!r}."
            )
        remediated.append(new_rec)

        if substantive_change:
            new_snap = _label_snapshot(new_rec)
            changed_example_ids.add(rec.example_id)
            changed_by_split[sp] += 1
            transition_counts[f"{rec.label_type.value} -> {new_rec.label_type.value}"] += 1
            dedup_policies = sorted(set(applied_policies))
            for pid in dedup_policies:
                policy_hit_counts[pid] += 1
            entry = {
                "example_id": rec.example_id,
                "split": sp,
                "template_family_id": rec.template_family_id,
                "policy_ids": dedup_policies,
                "from_amendment_candidate": amend is not None,
                "from_owner_policy_case": owner_case is not None,
                "previous_revision": rec.revision,
                "new_revision": new_rec.revision,
                "previous_review_status": rec.review_status.value,
                "new_review_status": new_rec.review_status.value,
                "original_value": orig_snap,
                "new_value": new_snap,
                "reason": " ".join(reasons),
                "reviewer_kind": reviewer_kind,
                "human_verified": False,
                "human_verified_individual_record": False,
            }
            correction_log.append(entry)
            if owner_case is not None and owner_case.action == "label_corrected":
                policy_decisions_log.append(
                    {
                        "example_id": rec.example_id,
                        "split": sp,
                        "action": "label_corrected",
                        "policy_decision": owner_case.policy_decision,
                        "original_value": orig_snap,
                        "new_value": new_snap,
                        "rationale": owner_case.rationale,
                        "reviewer_kind": "project_owner_policy_decision",
                        "human_verified_individual_record": False,
                    }
                )

    # Hard verification: zero sealed-test semantic mutations & zero ID/text preservation drift.
    v1_2_by_id = {r.example_id: r for r in remediated}
    for old_r in v1_1_records:
        new_r = v1_2_by_id[old_r.example_id]
        if old_r.text != new_r.text or old_r.context != new_r.context:
            raise AssertionError(f"Request text/context mutated for {old_r.example_id}!")
        if old_r.group_id != new_r.group_id or old_r.template_family_id != new_r.template_family_id:
            raise AssertionError(f"Group/template mutated for {old_r.example_id}!")
        if old_r.evaluation_exposure != new_r.evaluation_exposure:
            raise AssertionError(f"Exposure lineage mutated for {old_r.example_id}!")
        if id_to_split[old_r.example_id] == "test" and _semantic_tuple(old_r) != _semantic_tuple(
            new_r
        ):
            raise AssertionError("Sealed test semantic immutability check FAILED!")

    # Strict validation including strict missing_arguments partition check!
    val_errors = validate_dataset_records(
        remediated,
        catalog,
        expected_dataset_version=cfg.target_dataset_version,
        require_all_tools_covered=True,
        strict_missing_partition=True,
    )
    if val_errors:
        raise ValueError(
            f"dataset-v1.2-draft strict validation failed ({len(val_errors)}):\n"
            + "\n".join(val_errors[:25])
        )

    # Rebuild split manifest preserving EXACT split_example_ids (zero records moved!).
    v1_2_hash = compute_dataset_hash(remediated)
    new_split_summary = _build_split_summary(
        remediated,
        catalog,
        v1_1_split.target_ratios,
        v1_1_split.split_example_ids,
        v1_1_split.split_group_ids,
    )
    for meta_key in (
        "connected_component_count",
        "exposed_units_excluded_from_test",
        "exposure_excluded_record_count",
        "test_exposed_record_count",
        "include_template_families",
        "extra_pair_links_count",
    ):
        if meta_key in v1_1_split.summary:
            new_split_summary[meta_key] = v1_1_split.summary[meta_key]
    v1_2_split = SplitManifest(
        manifest_version=v1_1_split.manifest_version,
        algorithm=v1_1_split.algorithm,
        seed=v1_1_split.seed,
        dataset_version=cfg.target_dataset_version,
        dataset_hash=v1_2_hash,
        catalog_id=catalog.catalog_id,
        catalog_version=catalog.catalog_version,
        catalog_hash=cat_hash,
        target_ratios=dict(v1_1_split.target_ratios),
        split_example_ids=dict(v1_1_split.split_example_ids),
        split_group_ids=dict(v1_1_split.split_group_ids),
        summary=new_split_summary,
    )
    split_errors = verify_split_manifest(
        v1_2_split,
        remediated,
        catalog,
        require_no_missing_labels=True,
        require_no_missing_tools=True,
        check_contrastive_isolation=True,
        check_exposure_isolation=True,
        check_template_family_isolation=True,
    )
    if split_errors:
        raise ValueError(
            "dataset-v1.2-draft split verification failed:\n" + "\n".join(split_errors)
        )

    # Run duplicate & catalog overlap audits.
    dup_report = audit_duplicates(
        remediated, ngram_size=4, near_dup_threshold=0.78, high_sim_threshold=0.90
    )
    cat_overlap = audit_catalog_overlap(remediated, catalog, id_to_split=id_to_split)

    # Check cross-split same-label near-dup count post-remediation (never emit test IDs).
    cross_split_ndup = sum(
        1
        for p in dup_report.review_cross_group_same_label
        if id_to_split[p.example_id_a] != id_to_split[p.example_id_b]
    )
    test_exposed = sum(
        1 for r in sealed_test_v1_1 if is_historically_exposed(r.evaluation_exposure)
    )

    stats_v1_1 = compute_dataset_stats(v1_1_records, catalog)
    stats_v1_2 = compute_dataset_stats(remediated, catalog)
    readiness_v1_2 = compute_readiness_summary(remediated, catalog)

    # Verify zero sealed test IDs enter correction log, policy log, or sidecar!
    test_id_set = set(v1_1_split.split_example_ids["test"])
    assert not ({c["example_id"] for c in correction_log} & test_id_set)
    assert not ({p["example_id"] for p in policy_decisions_log} & test_id_set)
    assert not (set(sidecar_map) & test_id_set)

    # Ensure zero sealed test IDs appear anywhere in the persisted near_duplicate_audit.json.
    def _redact_test_ids(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            kept = []
            for item in obj:
                if isinstance(item, dict):
                    item_ids = {
                        str(v) for k, v in item.items() if "example_id" in k and isinstance(v, str)
                    }
                    if item_ids & test_id_set:
                        continue
                    multi_ids = item.get("example_ids")
                    if isinstance(multi_ids, (list, tuple)) and (set(multi_ids) & test_id_set):
                        continue
                kept.append(_redact_test_ids(item))
            return kept
        if isinstance(obj, dict):
            return {k: _redact_test_ids(v) for k, v in obj.items()}
        return obj

    # Write outputs deterministically.
    dataset_out = out_dir / "dataset_v1_2_draft.jsonl"
    split_out = out_dir / "splits" / "dataset_v1_2_draft_5way_seed42.json"
    corr_out = out_dir / "correction_log.jsonl"
    policy_out = out_dir / "policy_decisions_log.jsonl"
    sidecar_out = out_dir / "sidecar_metadata.jsonl"
    ndup_out = out_dir / "near_duplicate_audit.json"
    manifest_out = out_dir / "manifest.json"

    write_dataset_jsonl(dataset_out, remediated)
    save_split_manifest(v1_2_split, split_out)
    corr_out.write_text(
        "\n".join(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in correction_log) + "\n",
        encoding="utf-8",
    )
    policy_out.write_text(
        "\n".join(json.dumps(p, sort_keys=True, ensure_ascii=False) for p in policy_decisions_log)
        + "\n",
        encoding="utf-8",
    )
    sidecar_rows = [sidecar_map[k] for k in sorted(sidecar_map)]
    sidecar_out.write_text(
        "\n".join(json.dumps(s, sort_keys=True, ensure_ascii=False) for s in sidecar_rows) + "\n",
        encoding="utf-8",
    )

    ndup_payload = _redact_test_ids(dup_report.to_dict())
    ndup_payload["cross_split_review_same_label_count"] = cross_split_ndup
    ndup_payload["sealed_test_entries_redacted"] = True
    ndup_text = json.dumps(ndup_payload, indent=2, ensure_ascii=False) + "\n"
    if any(f'"{tid}"' in ndup_text for tid in test_id_set):
        raise AssertionError("Sealed test ID leaked into near_duplicate_audit.json!")
    ndup_out.write_text(ndup_text, encoding="utf-8")

    # Check dev per-tool count for projects.get_sprint_summary post P-ROLLUP Option A2.
    dev_sprint_v1_1 = sum(
        1
        for r in v1_1_records
        if id_to_split[r.example_id] == "dev" and r.target_tool == "projects.get_sprint_summary"
    )
    dev_sprint_v1_2 = sum(
        1
        for r in remediated
        if id_to_split[r.example_id] == "dev" and r.target_tool == "projects.get_sprint_summary"
    )

    manifest = {
        "dataset_version": cfg.target_dataset_version,
        "schema_version": cfg.schema_version,
        "status": "provisional_draft_automated_policy_remediation_human_review_pending",
        "parent_dataset_version": "dataset-v1.1-draft",
        "parent_dataset_hash": v1_1_hash,
        "parent_split_manifest_hash": v1_1_split_hash,
        "dataset_file": dataset_out.as_posix(),
        "dataset_bytes": dataset_out.stat().st_size,
        "dataset_hash": v1_2_hash,
        "split_manifest_file": split_out.as_posix(),
        "split_manifest_hash": v1_2_split.content_hash(),
        "correction_log_file": corr_out.as_posix(),
        "policy_decisions_log_file": policy_out.as_posix(),
        "sidecar_metadata_file": sidecar_out.as_posix(),
        "near_duplicate_audit_file": ndup_out.as_posix(),
        "remediation_config_file": Path(config_path).as_posix(),
        "local_proposed_corrections_cross_checked": local_pc_verified,
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": cat_hash,
        "generation_run_id": cfg.generation_run_id,
        "seed": cfg.seed,
        "approved_policies": dict(sorted(cfg.policies.items())),
        "remediation_summary": {
            "total_records": len(remediated),
            "modified_records": len(changed_example_ids),
            "modified_by_split": dict(sorted(changed_by_split.items())),
            "correction_log_entries": len(correction_log),
            "owner_policy_case_entries": len(policy_decisions_log),
            "sidecar_metadata_records": len(sidecar_rows),
            "qualifier_only_on_call_preserved": qualifier_only_on_call_preserved,
            "p_title_sidecar_notes": p_title_notes_recorded,
            "p_steps_sidecar_records": p_steps_recorded,
            "label_transitions": dict(sorted(transition_counts.items())),
            "policy_hit_counts": dict(sorted(policy_hit_counts.items())),
            "reviewer_kind_counts": dict(
                sorted(Counter(c["reviewer_kind"] for c in correction_log).items())
            ),
            "human_verified_individual_records": 0,
            "human_authored_records": 0,
            "dev_projects_get_sprint_summary_before": dev_sprint_v1_1,
            "dev_projects_get_sprint_summary_after": dev_sprint_v1_2,
        },
        "sealed_test_integrity": {
            "policy": cfg.sealed_test_policy,
            "semantic_modifications": 0,
            "records_moved_between_splits": 0,
            "historically_exposed_in_test": test_exposed,
            "known_aggregate_issues": sealed_test_aggregates,
            "disclosure": (
                "Sealed test records were NOT modified semantically and NOT inspected "
                "individually. Known aggregate issues remain pending separate independent "
                "adjudication."
            ),
        },
        "leakage_checks": {
            "exact_duplicates": len(dup_report.exact_duplicates),
            "normalized_duplicates": len(dup_report.normalized_duplicates),
            "near_dup_cross_split_review_same_label": cross_split_ndup,
            "contrast_groups_spanning_splits": v1_2_split.summary[
                "contrast_groups_spanning_splits"
            ],
            "template_families_spanning_splits": v1_2_split.summary[
                "template_families_spanning_splits"
            ],
            "strict_missing_partition_errors": 0,
            "catalog_exact_overlaps": cat_overlap["exact_match_count"],
            "catalog_near_overlaps": cat_overlap["near_match_count"],
        },
        "before_label_type_counts": stats_v1_1["label_type_counts"],
        "after_label_type_counts": stats_v1_2["label_type_counts"],
        "stats": stats_v1_2,
        "readiness": readiness_v1_2,
        "split_summary": v1_2_split.summary,
    }
    manifest_out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
