"""Genuine human-review workflow, append-only ledger, and agreement helpers.

Design guarantees:
- Never fabricates human reviewers, approvals, or inter-annotator agreement scores.
- Preserves original labels alongside corrected labels in an immutable append-only
  JSONL review ledger (never silently overwriting historical annotations).
- Keeps development-oriented review queues separate from sealed evaluation splits
  by default (``exclude_splits=("test", "pilot_test")``).
- Explicitly rejects automated/agent reviewer kinds from marking examples as
  human-accepted or human-approved.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from toolselect.catalog import ToolCatalog
from toolselect.dataset import (
    LABEL_TO_DECISION,
    DatasetRecord,
    Difficulty,
    LabelType,
    ReviewStatus,
    RoutingDecision,
    compute_dataset_hash,
)
from toolselect.splits import SplitManifest

_REVIEWER_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{2,47}$")
_REVIEW_ID_RE: Final[re.Pattern[str]] = re.compile(r"^rev_[a-z0-9_-]{4,64}$")
_BOT_REVIEWER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:ai|llm|bot|agent|automated|auto|gpt|claude|gemini|codex|copilot|assistant)(?:$|[_-].*)"
)

HUMAN_REVIEWER_KINDS: Final[frozenset[str]] = frozenset(
    {"project_owner", "independent_human", "adjudicator"}
)

ALLOWED_REVIEW_TRANSITIONS: Final[dict[ReviewStatus, frozenset[ReviewStatus]]] = {
    ReviewStatus.UNREVIEWED: frozenset(
        {
            ReviewStatus.PENDING_REVIEW,
            ReviewStatus.NEEDS_REVIEW,
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
            ReviewStatus.REJECTED,
            ReviewStatus.REQUIRES_ADJUDICATION,
        }
    ),
    ReviewStatus.NEEDS_REVIEW: frozenset(
        {
            ReviewStatus.PENDING_REVIEW,
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
            ReviewStatus.REJECTED,
            ReviewStatus.REQUIRES_ADJUDICATION,
        }
    ),
    ReviewStatus.PENDING_REVIEW: frozenset(
        {
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
            ReviewStatus.REJECTED,
            ReviewStatus.REQUIRES_ADJUDICATION,
        }
    ),
    ReviewStatus.REQUIRES_ADJUDICATION: frozenset(
        {
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
            ReviewStatus.REJECTED,
            ReviewStatus.PENDING_REVIEW,
        }
    ),
    ReviewStatus.ACCEPTED: frozenset(
        {ReviewStatus.CORRECTED, ReviewStatus.REJECTED, ReviewStatus.REQUIRES_ADJUDICATION}
    ),
    ReviewStatus.APPROVED: frozenset(
        {ReviewStatus.CORRECTED, ReviewStatus.REJECTED, ReviewStatus.REQUIRES_ADJUDICATION}
    ),
    ReviewStatus.CORRECTED: frozenset(
        {
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
            ReviewStatus.REJECTED,
            ReviewStatus.REQUIRES_ADJUDICATION,
        }
    ),
    ReviewStatus.REJECTED: frozenset({ReviewStatus.REQUIRES_ADJUDICATION}),
}


class ReviewError(ValueError):
    """Raised when review batch export, validation, import, or application fails."""


class ReviewerKind(StrEnum):
    """Who performed the review (opaque category, no personal data stored)."""

    PROJECT_OWNER = "project_owner"
    INDEPENDENT_HUMAN = "independent_human"
    ADJUDICATOR = "adjudicator"
    AUTOMATED_AUDIT = "automated_audit"


class ReviewLabelSnapshot(BaseModel):
    """Immutable snapshot of label fields for original vs corrected audit trail."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_type: LabelType
    routing_decision: RoutingDecision
    target_tool: str | None = None
    candidate_tools: tuple[str, ...] = ()
    expected_arguments: dict[str, Any] | None = None
    missing_arguments: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_decision_match(self) -> ReviewLabelSnapshot:
        expected = LABEL_TO_DECISION[self.label_type]
        if self.routing_decision is not expected:
            raise ValueError(
                f"label_type={self.label_type.value!r} requires "
                f"routing_decision={expected.value!r}, got {self.routing_decision.value!r}."
            )
        return self

    @classmethod
    def from_record(cls, record: DatasetRecord) -> ReviewLabelSnapshot:
        return cls(
            label_type=record.label_type,
            routing_decision=record.routing_decision,
            target_tool=record.target_tool,
            candidate_tools=record.candidate_tools,
            expected_arguments=record.expected_arguments,
            missing_arguments=record.missing_arguments,
        )


class ReviewEntry(BaseModel):
    """Single immutable append-only review verdict recorded by a reviewer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str
    example_id: str
    dataset_version: str
    dataset_hash: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    reviewer_id: str
    reviewer_kind: ReviewerKind
    round_name: str = Field(min_length=1, max_length=64)
    previous_status: ReviewStatus
    new_status: ReviewStatus
    original_label: ReviewLabelSnapshot
    corrected_label: ReviewLabelSnapshot | None = None
    scenario_realism: int | None = Field(default=None, ge=1, le=5)
    ambiguity_assessment: str | None = None
    difficulty_override: Difficulty | None = None
    duplicate_or_paraphrase_note: str | None = None
    rationale: str | None = None
    is_sealed_eval: bool = False

    @field_validator("review_id")
    @classmethod
    def _check_review_id(cls, value: str) -> str:
        if not _REVIEW_ID_RE.match(value):
            raise ValueError(f"Invalid review_id {value!r}; expected 'rev_...'.")
        return value

    @field_validator("reviewer_id")
    @classmethod
    def _check_reviewer_id(cls, value: str) -> str:
        if not _REVIEWER_ID_RE.match(value):
            raise ValueError(
                f"Invalid pseudonymous reviewer_id {value!r}; use lowercase slug (no email/PII)."
            )
        return value

    @model_validator(mode="after")
    def _check_transition_and_provenance(self) -> ReviewEntry:
        allowed = ALLOWED_REVIEW_TRANSITIONS.get(self.previous_status, frozenset())
        if self.new_status not in allowed:
            raise ValueError(
                f"Invalid review status transition: {self.previous_status.value} -> "
                f"{self.new_status.value}."
            )
        if self.reviewer_kind is ReviewerKind.AUTOMATED_AUDIT and self.new_status in (
            ReviewStatus.ACCEPTED,
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
        ):
            raise ValueError(
                "automated_audit reviewer cannot mark examples as accepted, approved, "
                "or corrected. Only human reviewers may record human-verified verdicts."
            )
        if self.reviewer_kind.value in HUMAN_REVIEWER_KINDS and _BOT_REVIEWER_RE.match(
            self.reviewer_id
        ):
            raise ValueError(
                f"reviewer_id {self.reviewer_id!r} looks automated/AI-generated, which is "
                f"disallowed for human reviewer_kind={self.reviewer_kind.value!r}."
            )
        if self.new_status is ReviewStatus.CORRECTED and self.corrected_label is None:
            raise ValueError("new_status='corrected' requires corrected_label to be populated.")
        if self.new_status is not ReviewStatus.CORRECTED and self.corrected_label is not None:
            raise ValueError("corrected_label may only be set when new_status='corrected'.")
        return self


def export_review_batch(
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    *,
    batch_name: str,
    batch_size: int = 120,
    seed: int = 42,
    exclude_splits: Sequence[str] = ("test", "pilot_test"),
    suspected_duplicate_ids: set[str] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Export a stratified, risk-prioritized review queue (JSONL + Markdown).

    Separates development review queues from sealed evaluation splits by default.
    Never modifies the dataset or marks any record as reviewed.
    """
    if batch_size < 1:
        raise ReviewError("batch_size must be >= 1.")

    id_to_split = {
        eid: sname for sname, eids in split_manifest.split_example_ids.items() for eid in eids
    }
    excluded = set(exclude_splits)
    eligible = [
        r
        for r in sorted(records, key=lambda x: x.example_id)
        if id_to_split.get(r.example_id) not in excluded
    ]
    if not eligible:
        raise ReviewError("No eligible records remain after excluding sealed splits.")

    tool_counts = Counter(r.target_tool for r in eligible if r.target_tool is not None)
    rare_threshold = sorted(tool_counts.values())[len(tool_counts) // 4] if tool_counts else 0
    rare_tools = {tid for tid, cnt in tool_counts.items() if cnt <= rare_threshold}

    rng = random.Random(seed)
    selected: dict[str, str] = {}

    def _pick(pool: list[DatasetRecord], limit: int, reason: str) -> None:
        if len(selected) >= batch_size:
            return
        candidates = [r for r in pool if r.example_id not in selected]
        rng.shuffle(candidates)
        for r in candidates[: min(limit, batch_size - len(selected))]:
            selected[r.example_id] = reason

    # 1. Suspected duplicates first
    if suspected_duplicate_ids:
        _pick(
            [r for r in eligible if r.example_id in suspected_duplicate_ids],
            max(1, batch_size // 10),
            "suspected_duplicate",
        )

    # 2. Ensure every catalog tool gets at least 1 item when batch_size allows
    for tid in catalog.tool_ids:
        _pick([r for r in eligible if r.target_tool == tid], 1, "tool_coverage")

    # 3. High-risk & informative slices
    _pick(
        [r for r in eligible if r.target_tool in rare_tools], max(2, batch_size // 12), "rare_tool"
    )
    _pick(
        [r for r in eligible if r.confusion_pair is not None],
        max(2, batch_size // 8),
        "confusing_pair",
    )
    _pick(
        [r for r in eligible if r.difficulty is Difficulty.NEAR_OOD],
        max(2, batch_size // 10),
        "near_ood",
    )
    _pick(
        [r for r in eligible if r.label_type is LabelType.AMBIGUOUS],
        max(2, batch_size // 10),
        "ambiguous",
    )
    _pick(
        [r for r in eligible if r.difficulty is Difficulty.ADVERSARIAL],
        max(1, batch_size // 15),
        "adversarial",
    )
    _pick(
        [r for r in eligible if r.label_type is LabelType.MISSING_ARGUMENTS],
        max(2, batch_size // 12),
        "missing_arguments",
    )
    _pick(
        [r for r in eligible if r.label_type is LabelType.MULTI_INTENT],
        max(1, batch_size // 15),
        "multi_intent",
    )
    _pick(
        [r for r in eligible if r.label_type is LabelType.NO_TOOL],
        max(1, batch_size // 15),
        "no_tool",
    )
    _pick(
        [r for r in eligible if r.contrast_group_id is not None],
        max(1, batch_size // 15),
        "contrastive_pair",
    )
    _pick(eligible, batch_size - len(selected), "random_ordinary")

    by_id = {r.example_id: r for r in eligible}
    dataset_versions = sorted({r.dataset_version for r in records})
    dataset_hash = compute_dataset_hash(records)
    items = [
        {
            "example_id": eid,
            "split": id_to_split.get(eid),
            "priority_reason": selected[eid],
            "text": by_id[eid].text,
            "context": by_id[eid].context,
            "domain": by_id[eid].domain,
            "difficulty": by_id[eid].difficulty.value,
            "slice_tags": list(by_id[eid].slice_tags),
            "confusion_pair": list(by_id[eid].confusion_pair)
            if by_id[eid].confusion_pair
            else None,
            "contrast_group_id": by_id[eid].contrast_group_id,
            "group_id": by_id[eid].group_id,
            "current_review_status": by_id[eid].review_status.value,
            "original_label": ReviewLabelSnapshot.from_record(by_id[eid]).model_dump(mode="json"),
            "verdict": "pending",
            "corrected_label": None,
            "reviewer_id": "",
            "reviewer_kind": "",
            "scenario_realism": None,
            "ambiguity_assessment": "",
            "duplicate_or_paraphrase_note": "",
            "rationale": "",
        }
        for eid in sorted(selected)
    ]

    batch = {
        "batch_format_version": "1.0.0",
        "batch_name": batch_name,
        "dataset_version": dataset_versions[0],
        "dataset_hash": dataset_hash,
        "catalog_hash": catalog.content_hash(),
        "split_manifest_hash": split_manifest.content_hash(),
        "seed": seed,
        "excluded_splits": list(exclude_splits),
        "item_count": len(items),
        "reason_counts": dict(sorted(Counter(selected.values()).items())),
        "split_counts": dict(sorted(Counter(item["split"] for item in items).items())),
        "notice": (
            "Pending independent human review. Do not record automated inspections as "
            "human-approved verdicts."
        ),
        "items": items,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / f"{batch_name}.json"
        md_path = out_path / f"{batch_name}.md"
        json_path.write_text(
            json.dumps(batch, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        md_path.write_text(render_review_batch_markdown(batch), encoding="utf-8")

    return batch


def render_review_batch_markdown(batch: dict[str, Any]) -> str:
    """Render a reviewer-friendly Markdown checklist for one exported batch."""
    lines = [
        f"# Human Review Batch: `{batch['batch_name']}`",
        "",
        f"- **Dataset:** `{batch['dataset_version']}` (`{batch['dataset_hash'][:12]}...`)",
        f"- **Items:** {batch['item_count']} (excluded splits: `{batch['excluded_splits']}`)",
        f"- **Reasons:** `{batch['reason_counts']}`",
        f"- **Splits:** `{batch['split_counts']}`",
        "- **Status:** PENDING HUMAN REVIEW (no automated approvals permitted)",
        "",
        "| ID | Split | Reason | Current Label | Text | "
        "Verdict (`accept`/`correct`/`reject`/`adjudicate`) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in batch["items"]:
        lbl = item["original_label"]
        lbl_str = lbl["target_tool"] or lbl["label_type"]
        safe_text = item["text"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{item['example_id']}` | `{item['split']}` | `{item['priority_reason']}` | "
            f"`{lbl_str}` | {safe_text} | pending |"
        )
    lines.append("")
    return "\n".join(lines)


def append_review_ledger(ledger_path: str | Path, entries: Sequence[ReviewEntry]) -> None:
    """Append validated immutable review entries to a JSONL audit ledger."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(
                json.dumps(entry.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
            )


def load_review_ledger(ledger_path: str | Path) -> list[ReviewEntry]:
    """Load and validate all entries from an append-only JSONL review ledger."""
    path = Path(ledger_path)
    if not path.is_file():
        return []
    entries: list[ReviewEntry] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            entries.append(ReviewEntry.model_validate(json.loads(stripped)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ReviewError(f"Invalid review ledger line {line_no} in {path}: {exc}") from exc
    return entries


def _entry_idempotency_key(entry: ReviewEntry) -> tuple[Any, ...]:
    corr_key = (
        json.dumps(entry.corrected_label.model_dump(mode="json"), sort_keys=True)
        if entry.corrected_label is not None
        else None
    )
    return (
        entry.example_id,
        entry.reviewer_id,
        entry.round_name,
        entry.new_status.value,
        corr_key,
    )


def _validate_corrected_record_schema(
    record: DatasetRecord,
    corr_snap: ReviewLabelSnapshot,
    catalog: ToolCatalog,
) -> list[str]:
    """Validate corrected label fields + expected_arguments JSON Schema via DatasetRecord."""
    from toolselect.dataset import AnnotationCompleteness, validate_dataset_records

    updates: dict[str, Any] = {
        "label_type": corr_snap.label_type,
        "routing_decision": corr_snap.routing_decision,
        "target_tool": corr_snap.target_tool,
        "candidate_tools": corr_snap.candidate_tools,
        "expected_arguments": corr_snap.expected_arguments,
        "missing_arguments": corr_snap.missing_arguments,
    }
    if corr_snap.expected_arguments is not None:
        tool = catalog.find_tool(corr_snap.target_tool) if corr_snap.target_tool else None
        if tool is not None:
            req_set = set(tool.required_parameters)
            if req_set.issubset(corr_snap.expected_arguments.keys()):
                updates["annotation_completeness"] = AnnotationCompleteness.COMPLETE
            else:
                updates["annotation_completeness"] = AnnotationCompleteness.PARTIAL_ARGS
    try:
        candidate = DatasetRecord.model_validate({**record.model_dump(), **updates})
    except ValidationError as exc:
        return [exc.errors()[0]["msg"]]
    return validate_dataset_records([candidate], catalog)


def import_review_batch_with_report(
    batch_path: str | Path,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    *,
    ledger_path: str | Path | None = None,
    sealed_ids: set[str] | None = None,
    split_manifest: SplitManifest | None = None,
    allow_sealed_import: bool = False,
    skip_existing_identical: bool = True,
) -> tuple[list[ReviewEntry], int, list[str]]:
    """Validate completed verdicts with duplicate/idempotency & schema checks.

    Returns ``(new_entries_appended, skipped_identical_count, errors)``.
    """
    path = Path(batch_path)
    if not path.is_file():
        raise ReviewError(f"Review batch file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewError(f"Failed to read review batch {path}: {exc}") from exc

    expected_versions = sorted({r.dataset_version for r in records})
    if len(expected_versions) != 1:
        raise ReviewError(f"Loaded dataset contains multiple versions: {expected_versions}.")
    expected_version = expected_versions[0]
    batch_version = payload.get("dataset_version")
    if batch_version is not None and batch_version != expected_version:
        raise ReviewError(
            "Review batch dataset_version does not match loaded dataset "
            f"({batch_version!r} != {expected_version!r})."
        )

    expected_hash = compute_dataset_hash(records)
    if payload.get("dataset_hash") != expected_hash:
        raise ReviewError(
            "Review batch dataset_hash does not match loaded dataset "
            f"({str(payload.get('dataset_hash'))[:12]}... != {expected_hash[:12]}...)."
        )
    if payload.get("catalog_hash") != catalog.content_hash():
        raise ReviewError("Review batch catalog_hash does not match loaded catalog.")
    if (
        split_manifest is not None
        and payload.get("split_manifest_hash") is not None
        and payload.get("split_manifest_hash") != split_manifest.content_hash()
    ):
        raise ReviewError("Review batch split_manifest_hash does not match loaded split manifest.")

    existing_entries = load_review_ledger(ledger_path) if ledger_path is not None else []
    existing_keys = {_entry_idempotency_key(e) for e in existing_entries}
    existing_by_slot: dict[tuple[str, str, str], tuple[Any, ...]] = {
        (e.example_id, e.reviewer_id, e.round_name): _entry_idempotency_key(e)
        for e in existing_entries
    }

    by_id = {r.example_id: r for r in records}
    verdict_map = {
        "accept": ReviewStatus.ACCEPTED,
        "accepted": ReviewStatus.ACCEPTED,
        "approve": ReviewStatus.APPROVED,
        "approved": ReviewStatus.APPROVED,
        "correct": ReviewStatus.CORRECTED,
        "corrected": ReviewStatus.CORRECTED,
        "reject": ReviewStatus.REJECTED,
        "rejected": ReviewStatus.REJECTED,
        "adjudicate": ReviewStatus.REQUIRES_ADJUDICATION,
        "requires_adjudication": ReviewStatus.REQUIRES_ADJUDICATION,
    }

    entries: list[ReviewEntry] = []
    skipped_identical = 0
    errors: list[str] = []
    seen_batch_slots: dict[tuple[str, str, str], tuple[Any, ...]] = {}
    sealed = sealed_ids or set()
    batch_name = str(payload.get("batch_name", "unnamed_batch"))

    for idx, item in enumerate(payload.get("items", [])):
        verdict = str(item.get("verdict", "pending")).strip().lower()
        if verdict == "pending":
            continue
        eid = item.get("example_id")
        if eid not in by_id:
            errors.append(f"item {idx}: unknown example_id {eid!r}.")
            continue
        if eid in sealed and not allow_sealed_import:
            errors.append(
                f"{eid}: record belongs to a sealed evaluation split; import blocked "
                "without explicit allow_sealed_import=True."
            )
            continue
        if verdict not in verdict_map:
            errors.append(f"{eid}: unsupported verdict {verdict!r}.")
            continue
        reviewer_id = str(item.get("reviewer_id", "")).strip()
        reviewer_kind_raw = str(item.get("reviewer_kind", "")).strip()
        if not reviewer_id or not reviewer_kind_raw:
            errors.append(f"{eid}: non-pending verdict requires reviewer_id and reviewer_kind.")
            continue

        rec = by_id[eid]
        new_status = verdict_map[verdict]
        orig_snap = ReviewLabelSnapshot.from_record(rec)
        corr_snap: ReviewLabelSnapshot | None = None
        if new_status is ReviewStatus.CORRECTED:
            raw_corr = item.get("corrected_label")
            if not isinstance(raw_corr, dict):
                errors.append(f"{eid}: verdict 'corrected' requires corrected_label object.")
                continue
            try:
                corr_snap = ReviewLabelSnapshot.model_validate(raw_corr)
            except ValidationError as exc:
                errors.append(f"{eid}: invalid corrected_label: {exc.errors()[0]['msg']}")
                continue
            schema_errs = _validate_corrected_record_schema(rec, corr_snap, catalog)
            if schema_errs:
                errors.append(f"{eid}: corrected_label schema error: {schema_errs[0]}")
                continue

        review_id = f"rev_{batch_name}_{eid}_{idx}".lower().replace(".", "_")
        review_id = re.sub(r"[^a-z0-9_-]", "_", review_id)[:68]
        try:
            entry = ReviewEntry(
                review_id=review_id,
                example_id=eid,
                dataset_version=rec.dataset_version,
                dataset_hash=expected_hash,
                reviewer_id=reviewer_id,
                reviewer_kind=ReviewerKind(reviewer_kind_raw),
                round_name=batch_name,
                previous_status=rec.review_status,
                new_status=new_status,
                original_label=orig_snap,
                corrected_label=corr_snap,
                scenario_realism=item.get("scenario_realism"),
                ambiguity_assessment=item.get("ambiguity_assessment") or None,
                duplicate_or_paraphrase_note=item.get("duplicate_or_paraphrase_note") or None,
                rationale=item.get("rationale") or None,
                is_sealed_eval=eid in sealed,
            )
        except (ValidationError, ValueError) as exc:
            errors.append(f"{eid}: {exc}")
            continue

        slot = (entry.example_id, entry.reviewer_id, entry.round_name)
        ikey = _entry_idempotency_key(entry)

        if slot in seen_batch_slots:
            if seen_batch_slots[slot] == ikey:
                errors.append(
                    f"{eid}: duplicate verdict for reviewer {reviewer_id!r} in same batch."
                )
            else:
                errors.append(
                    f"{eid}: conflicting verdicts for reviewer {reviewer_id!r} in same batch."
                )
            continue
        seen_batch_slots[slot] = ikey

        if slot in existing_by_slot:
            if existing_by_slot[slot] == ikey and skip_existing_identical:
                skipped_identical += 1
                continue
            if existing_by_slot[slot] == ikey and not skip_existing_identical:
                errors.append(f"{eid}: duplicate entry already present in ledger for {slot}.")
                continue
            errors.append(
                f"{eid}: conflicting verdict already in ledger for reviewer "
                f"{reviewer_id!r} in round {batch_name!r}."
            )
            continue

        if ikey in existing_keys and skip_existing_identical:
            skipped_identical += 1
            continue

        entries.append(entry)

    if not errors and ledger_path is not None and entries:
        append_review_ledger(ledger_path, entries)
    return entries, skipped_identical, errors


def import_review_batch(
    batch_path: str | Path,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    *,
    ledger_path: str | Path | None = None,
    sealed_ids: set[str] | None = None,
    split_manifest: SplitManifest | None = None,
    allow_sealed_import: bool = False,
    skip_existing_identical: bool = True,
) -> tuple[list[ReviewEntry], list[str]]:
    """Validate completed verdicts from a review batch JSON and return ledger entries.

    Skips items still marked ``verdict == 'pending'`` and identical already-imported
    entries (idempotent re-import). Records original and corrected labels without
    mutating the source dataset file.
    """
    entries, _, errors = import_review_batch_with_report(
        batch_path,
        records,
        catalog,
        ledger_path=ledger_path,
        sealed_ids=sealed_ids,
        split_manifest=split_manifest,
        allow_sealed_import=allow_sealed_import,
        skip_existing_identical=skip_existing_identical,
    )
    return entries, errors


def apply_review_entries(
    records: Sequence[DatasetRecord],
    entries: Sequence[ReviewEntry],
) -> list[DatasetRecord]:
    """Return a new list of records reflecting ledger entries without mutating inputs."""
    by_id: dict[str, DatasetRecord] = {r.example_id: r for r in records}
    history_counts: Counter[str] = Counter()

    for entry in entries:
        if entry.example_id not in by_id:
            raise ReviewError(f"Review entry references unknown example_id {entry.example_id!r}.")
        cur = by_id[entry.example_id]
        updates: dict[str, Any] = {
            "review_status": entry.new_status,
            "revision": cur.revision + 1,
            "review_history_count": cur.review_history_count + 1,
        }
        if entry.difficulty_override is not None:
            updates["difficulty"] = entry.difficulty_override
        if entry.new_status is ReviewStatus.CORRECTED and entry.corrected_label is not None:
            updates.update(
                {
                    "label_type": entry.corrected_label.label_type,
                    "routing_decision": entry.corrected_label.routing_decision,
                    "target_tool": entry.corrected_label.target_tool,
                    "candidate_tools": entry.corrected_label.candidate_tools,
                    "expected_arguments": entry.corrected_label.expected_arguments,
                    "missing_arguments": entry.corrected_label.missing_arguments,
                }
            )
        by_id[entry.example_id] = cur.model_copy(update=updates)
        history_counts[entry.example_id] += 1

    return [by_id[r.example_id] for r in sorted(records, key=lambda x: x.example_id)]


def compute_cohens_kappa(
    entries: Sequence[ReviewEntry],
    *,
    label_extractor: Any | None = None,
) -> dict[str, Any]:
    """Compute exact Cohen's kappa ONLY when >=2 independent human reviewers overlap.

    Never fabricates agreement scores when independent double-annotations are absent.
    """
    human_entries = [e for e in entries if e.reviewer_kind.value in HUMAN_REVIEWER_KINDS]
    by_example: dict[str, dict[str, str]] = {}
    for e in human_entries:
        snap = e.corrected_label if e.corrected_label is not None else e.original_label
        lbl = (
            label_extractor(snap)
            if label_extractor is not None
            else (snap.target_tool or snap.label_type.value)
        )
        by_example.setdefault(e.example_id, {})[e.reviewer_id] = lbl

    paired_by_pair: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for _eid, ratings in sorted(by_example.items()):
        reviewers = sorted(ratings)
        if len(reviewers) < 2:
            continue
        r1, r2 = reviewers[0], reviewers[1]
        paired_by_pair.setdefault((r1, r2), []).append((ratings[r1], ratings[r2]))

    if not paired_by_pair:
        return {
            "status": "insufficient_independent_annotators",
            "kappa": None,
            "observed_agreement": None,
            "expected_agreement": None,
            "n_overlapping_items": 0,
            "message": (
                "Fewer than two independent human reviewers have annotated the same items. "
                "Cohen's kappa is intentionally not computed or fabricated."
            ),
        }

    # Aggregate over all overlapping items using the first pair with largest overlap
    best_pair, pairs = max(paired_by_pair.items(), key=lambda kv: len(kv[1]))
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    cnt_a = Counter(a for a, _ in pairs)
    cnt_b = Counter(b for _, b in pairs)
    pe = sum((cnt_a[lbl] / n) * (cnt_b[lbl] / n) for lbl in set(cnt_a) | set(cnt_b))
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    return {
        "status": "computed",
        "reviewer_pair": list(best_pair),
        "n_overlapping_items": n,
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def _relevant_tools_summary(record: DatasetRecord, catalog: ToolCatalog) -> tuple[str, str]:
    """Return neutral candidate/domain tool descriptions WITHOUT revealing gold target."""
    valid_domains = {d.domain_id for d in catalog.domains}
    tools = catalog.filter_tools(domain=record.domain) if record.domain in valid_domains else []
    if not tools:
        return "domain: " + record.domain, (
            "If unsupported/chitchat/multi-domain, pick label_type "
            "(unsupported, no_tool, ambiguous, or multi_intent)."
        )
    ids = ", ".join(t.tool_id for t in tools)
    parts = []
    for t in tools:
        req = ", ".join(t.required_parameters) if t.required_parameters else "none"
        parts.append(f"{t.tool_id} [req: {req}]: {t.description}")
    return ids, " | ".join(parts)


def _assert_dataset_split_catalog_match(
    records: Sequence[DatasetRecord],
    split_manifest: SplitManifest,
    catalog: ToolCatalog,
) -> tuple[str, str]:
    dataset_versions = sorted({r.dataset_version for r in records})
    if len(dataset_versions) != 1:
        raise ReviewError(
            f"Expected single dataset_version across records, got {dataset_versions}."
        )
    dataset_version = dataset_versions[0]
    dataset_hash = compute_dataset_hash(records)
    if split_manifest.dataset_version != dataset_version:
        raise ReviewError(
            f"Split manifest dataset_version mismatch: split={split_manifest.dataset_version!r}, "
            f"dataset={dataset_version!r}. Refusing to mix versions."
        )
    if split_manifest.dataset_hash != dataset_hash:
        raise ReviewError(
            f"Split manifest dataset_hash mismatch: split={split_manifest.dataset_hash}, "
            f"dataset={dataset_hash}. Refusing to mix artifacts."
        )
    if (
        split_manifest.catalog_id != catalog.catalog_id
        or split_manifest.catalog_version != catalog.catalog_version
        or split_manifest.catalog_hash != catalog.content_hash()
    ):
        raise ReviewError(
            f"Split manifest catalog mismatch: split={split_manifest.catalog_id} "
            f"v{split_manifest.catalog_version} ({split_manifest.catalog_hash[:12]}...), "
            f"catalog={catalog.catalog_id} v{catalog.catalog_version} "
            f"({catalog.content_hash()[:12]}...)."
        )
    return dataset_version, dataset_hash


def export_human_review_pack(
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    *,
    existing_batch_path: str | Path | None = None,
    automated_decisions_path: str | Path | None = None,
    output_dir: str | Path,
    exclude_splits: Sequence[str] = ("test", "pilot_test"),
) -> dict[str, Any]:
    """Export a practical CSV + Markdown review pack separating blind pass & adjudication.

    Hard invariants:
    - Sealed evaluation splits (``test``, ``pilot_test``) are NEVER exported.
    - ``first_pass_blind_queue.csv`` omits proposed labels and AI suggestions to
      prevent anchoring bias.
    - ``adjudication_sheet.csv`` keeps AI outputs strictly labeled as
      ``automated_audit`` references for second-pass human adjudication only.
    - Aggregate counts for any sealed ``needs_review`` rows are reported WITHOUT
      exposing their text, IDs, or labels.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {r.example_id: r for r in records}
    id_to_split = {
        eid: sname for sname, eids in split_manifest.split_example_ids.items() for eid in eids
    }
    dataset_version, dataset_hash = _assert_dataset_split_catalog_match(
        records, split_manifest, catalog
    )
    excluded = set(exclude_splits)

    batch_ids: list[str] = []
    if existing_batch_path is not None:
        batch_payload = json.loads(Path(existing_batch_path).read_text(encoding="utf-8"))
        if batch_payload.get("dataset_version") != dataset_version:
            raise ReviewError(
                f"Review batch dataset_version mismatch: "
                f"batch={batch_payload.get('dataset_version')!r}, dataset={dataset_version!r}. "
                "Refusing to mix review batches across dataset versions."
            )
        if batch_payload.get("dataset_hash") != dataset_hash:
            raise ReviewError(
                f"Review batch dataset_hash mismatch: batch={batch_payload.get('dataset_hash')}, "
                f"dataset={dataset_hash}."
            )
        if batch_payload.get("catalog_hash") != catalog.content_hash():
            raise ReviewError(
                f"Review batch catalog_hash mismatch: batch={batch_payload.get('catalog_hash')}, "
                f"catalog={catalog.content_hash()}."
            )
        if (
            batch_payload.get("split_manifest_hash") is not None
            and batch_payload.get("split_manifest_hash") != split_manifest.content_hash()
        ):
            raise ReviewError(
                "Review batch split_manifest_hash mismatch: "
                f"batch={batch_payload.get('split_manifest_hash')}, "
                f"split={split_manifest.content_hash()}."
            )
        batch_ids = [
            item["example_id"]
            for item in batch_payload.get("items", [])
            if id_to_split.get(item["example_id"]) not in excluded
        ]
    batch_id_set = set(batch_ids)

    flagged_all = [r for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW]
    sealed_flagged = [r for r in flagged_all if id_to_split.get(r.example_id) in excluded]
    non_test_flagged_ids = {
        r.example_id for r in flagged_all if id_to_split.get(r.example_id) not in excluded
    }

    overlap_ids = sorted(batch_id_set & non_test_flagged_ids)
    extra_flagged_ids = sorted(non_test_flagged_ids - batch_id_set)
    combined_ids = sorted(batch_id_set | non_test_flagged_ids)

    ai_by_id: dict[str, dict[str, Any]] = {}
    if automated_decisions_path is not None and Path(automated_decisions_path).is_file():
        dec_payload = json.loads(Path(automated_decisions_path).read_text(encoding="utf-8"))
        for item in dec_payload.get("items", []):
            ai_by_id[item["example_id"]] = item

    # 1. Blind first-pass CSV (NO current labels, NO AI suggestions, NO anchoring hints)
    blind_csv = out / "first_pass_blind_queue.csv"
    blind_fields = [
        "example_id",
        "split",
        "queue_source",
        "domain",
        "request",
        "context",
        "domain_tool_ids",
        "domain_tool_schemas",
        "labeling_rules_ref",
        "blind_label_type",
        "blind_target_tool",
        "blind_candidate_tools",
        "blind_missing_arguments",
        "blind_expected_arguments_json",
        "blind_notes",
        "reviewer_id",
        "reviewer_kind",
    ]
    with blind_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=blind_fields)
        writer.writeheader()
        for eid in combined_ids:
            rec = by_id[eid]
            in_b = eid in batch_id_set
            in_f = eid in non_test_flagged_ids
            source = (
                "batch01+needs_review"
                if (in_b and in_f)
                else ("batch01" if in_b else "needs_review_flag")
            )
            tids, tschemas = _relevant_tools_summary(rec, catalog)
            writer.writerow(
                {
                    "example_id": eid,
                    "split": id_to_split.get(eid, ""),
                    "queue_source": source,
                    "domain": rec.domain,
                    "request": rec.text,
                    "context": rec.context or "",
                    "domain_tool_ids": tids,
                    "domain_tool_schemas": tschemas,
                    "labeling_rules_ref": (
                        "docs/annotation_guidelines.md (single_tool, missing_arguments, "
                        "ambiguous, multi_intent, no_tool, unsupported)"
                    ),
                    "blind_label_type": "",
                    "blind_target_tool": "",
                    "blind_candidate_tools": "",
                    "blind_missing_arguments": "",
                    "blind_expected_arguments_json": "",
                    "blind_notes": "",
                    "reviewer_id": "",
                    "reviewer_kind": "",
                }
            )

    # 2. Second-pass adjudication CSV (includes current label + AI audit suggestion)
    adj_csv = out / "adjudication_sheet.csv"
    adj_fields = [
        "example_id",
        "split",
        "queue_source",
        "request",
        "current_review_status",
        "current_label_type",
        "current_target_tool",
        "current_candidate_tools",
        "current_missing_arguments",
        "current_expected_arguments_json",
        "annotation_uncertainty",
        "ai_audit_decision",
        "ai_audit_suggested_label_json",
        "ai_audit_rationale",
        "verdict",
        "corrected_label_type",
        "corrected_target_tool",
        "corrected_candidate_tools",
        "corrected_missing_arguments",
        "corrected_expected_arguments_json",
        "scenario_realism",
        "rationale",
        "reviewer_id",
        "reviewer_kind",
    ]
    amend_ids: list[str] = []
    with adj_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=adj_fields)
        writer.writeheader()
        for eid in combined_ids:
            rec = by_id[eid]
            in_b = eid in batch_id_set
            in_f = eid in non_test_flagged_ids
            source = (
                "batch01+needs_review"
                if (in_b and in_f)
                else ("batch01" if in_b else "needs_review_flag")
            )
            ai_item = ai_by_id.get(eid)
            ai_dec = str(ai_item.get("decision", "")) if ai_item else ""
            if ai_dec == "amend":
                amend_ids.append(eid)
            writer.writerow(
                {
                    "example_id": eid,
                    "split": id_to_split.get(eid, ""),
                    "queue_source": source,
                    "request": rec.text,
                    "current_review_status": rec.review_status.value,
                    "current_label_type": rec.label_type.value,
                    "current_target_tool": rec.target_tool or "",
                    "current_candidate_tools": ",".join(rec.candidate_tools),
                    "current_missing_arguments": ",".join(rec.missing_arguments),
                    "current_expected_arguments_json": (
                        json.dumps(rec.expected_arguments, sort_keys=True)
                        if rec.expected_arguments is not None
                        else ""
                    ),
                    "annotation_uncertainty": rec.annotation_uncertainty or "",
                    "ai_audit_decision": (f"AUTOMATED_AUDIT:{ai_dec}" if ai_dec else ""),
                    "ai_audit_suggested_label_json": (
                        json.dumps(ai_item.get("final_label"), sort_keys=True)
                        if ai_item and ai_dec == "amend"
                        else ""
                    ),
                    "ai_audit_rationale": str(ai_item.get("rationale", "")) if ai_item else "",
                    "verdict": "pending",
                    "corrected_label_type": "",
                    "corrected_target_tool": "",
                    "corrected_candidate_tools": "",
                    "corrected_missing_arguments": "",
                    "corrected_expected_arguments_json": "",
                    "scenario_realism": "",
                    "rationale": "",
                    "reviewer_id": "",
                    "reviewer_kind": "",
                }
            )

    sealed_by_label = dict(sorted(Counter(r.label_type.value for r in sealed_flagged).items()))
    sealed_by_tool = dict(
        sorted(Counter(r.target_tool or "<none>" for r in sealed_flagged).items())
    )
    flagged_non_test_by_split = dict(
        sorted(Counter(id_to_split[eid] for eid in non_test_flagged_ids).items())
    )

    dataset_versions = sorted({r.dataset_version for r in records})
    dataset_hash = compute_dataset_hash(records)
    summary: dict[str, Any] = {
        "dataset_version": dataset_versions[0],
        "dataset_hash": dataset_hash,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.content_hash(),
        "split_manifest_hash": split_manifest.content_hash(),
        "excluded_splits": list(exclude_splits),
        "batch_01_non_test_count": len(batch_ids),
        "needs_review_total": len(flagged_all),
        "needs_review_non_test_count": len(non_test_flagged_ids),
        "needs_review_non_test_by_split": flagged_non_test_by_split,
        "overlap_batch_and_needs_review": overlap_ids,
        "extra_needs_review_added": len(extra_flagged_ids),
        "combined_non_test_review_count": len(combined_ids),
        "automated_amendment_references": len(amend_ids),
        "sealed_needs_review_count": len(sealed_flagged),
        "sealed_needs_review_by_label": sealed_by_label,
        "sealed_needs_review_by_tool": sealed_by_tool,
        "human_verdicts_recorded": 0,
        "files": {
            "first_pass_blind_csv": str(blind_csv),
            "adjudication_csv": str(adj_csv),
            "adjudication_guide_md": str(out / "adjudication_guide.md"),
        },
    }

    guide_ds_slug = (
        "v1_2_draft"
        if dataset_version == "dataset-v1.2-draft"
        else ("v1_1_draft" if dataset_version == "dataset-v1.1-draft" else dataset_version)
    )
    guide_batch_name = f"{guide_ds_slug.replace('_draft', '')}_owner_review_pass"
    guide_lines = [
        f"# ToolSelect Human Review & Adjudication Pack (`{summary['dataset_version']}`)",
        "",
        "> **Integrity Notice:** Zero human verdicts are pre-filled. All AI outputs in "
        "`adjudication_sheet.csv` are clearly prefixed `AUTOMATED_AUDIT:` and are **not** "
        "human-verified labels. Complete **`first_pass_blind_queue.csv` first** before "
        "opening `adjudication_sheet.csv` to reduce anchoring bias.",
        "",
        "## Queue Composition (Sealed Splits Strictly Excluded)",
        "",
        f"- **Dataset:** `{summary['dataset_version']}` (`{dataset_hash[:12]}...`)",
        f"- **Catalog:** `{catalog.catalog_id}` v`{catalog.catalog_version}` "
        f"(`{catalog.content_hash()[:12]}...`)",
        f"- **Excluded splits:** `{summary['excluded_splits']}`",
        f"- **Existing review batch items included:** {summary['batch_01_non_test_count']}",
        f"- **Non-test `needs_review` items:** {summary['needs_review_non_test_count']} "
        f"(`{flagged_non_test_by_split}`)",
        f"- **Overlap (`batch_01 ∩ needs_review`):** {len(overlap_ids)} (`{overlap_ids}`)",
        f"- **Extra non-test `needs_review` added:** {summary['extra_needs_review_added']}",
        f"- **Combined non-test review items:** **{summary['combined_non_test_review_count']}**",
        f"- **Automated amendment references (for 2nd-pass adjudication):** {len(amend_ids)}",
        "",
        "## Sealed `test` Split `needs_review` Notice (Contents Withheld)",
        "",
        f"**{len(sealed_flagged)}** records flagged `needs_review` belong to the excluded sealed "
        f"split(s) `{summary['excluded_splits']}`.",
        "- Aggregate counts only (NO request text, IDs, or labels exposed to the model developer):",
        f"  - By `label_type`: `{sealed_by_label}`",
        f"  - By `target_tool`: `{sealed_by_tool}`",
        "- **Recommended protocol:** Have an independent reviewer who is NOT tuning models "
        f"adjudicate these {len(sealed_flagged)} records blind against `catalog/tools_v2.json` and "
        "`docs/annotation_guidelines.md`, OR quarantine them from the primary final test metric "
        "and report both full-test and clean-test aggregates at Phase 15 frozen evaluation.",
        "",
        "## Two-Step Human Review Instructions",
        "",
        "1. **Blind First Pass (`first_pass_blind_queue.csv`):** Open in Excel, LibreOffice Calc, "
        "or VS Code. For each row you inspect, fill `blind_label_type`, `blind_target_tool` "
        "(if `single_tool`/`missing_arguments`), `blind_candidate_tools` (comma-separated, if "
        "`ambiguous`/`multi_intent`), `blind_missing_arguments` (comma-separated), optional "
        "`blind_expected_arguments_json`, `blind_notes`, pseudonymous `reviewer_id` "
        "(e.g. `owner_p1`, NOT email/name), and `reviewer_kind` (`project_owner` or "
        "`independent_human`).",
        "2. **Second-Pass Adjudication (`adjudication_sheet.csv`):** Compare your blind judgment "
        "against the current dataset label, `annotation_uncertainty`, and (when provided) "
        "any `AUTOMATED_AUDIT` suggestions. Fill `verdict` "
        "(`accept` / `correct` / `reject` / `adjudicate` — leave unreviewed rows `pending`), "
        "plus `corrected_*` columns whenever `verdict=correct`, `scenario_realism` (1-5), "
        "`rationale`, `reviewer_id`, and `reviewer_kind`.",
        "3. **Convert & Import (validated, idempotent, append-only):**",
        "",
        "```powershell",
        "uv run --no-sync toolselect convert-review-csv `",
        f"  --csv {adj_csv.as_posix()} `",
        f"  --batch-name {guide_batch_name} `",
        f"  --output artifacts/tmp/{guide_batch_name}.json",
        "",
        "uv run --no-sync toolselect import-review-batch `",
        f"  --batch artifacts/tmp/{guide_batch_name}.json `",
        f"  --dataset data/{guide_ds_slug}/dataset_{guide_ds_slug}.jsonl `",
        f"  --splits data/{guide_ds_slug}/splits/dataset_{guide_ds_slug}_5way_seed42.json `",
        "  --catalog catalog/tools_v2.json `",
        f"  --ledger data/{guide_ds_slug}/review_ledger.jsonl",
        "```",
        "",
        "## Policy Questions to Resolve During Adjudication",
        "",
        "1. **`finance.create_invoice` multi-currency rows:** Decide whether to keep flagged as "
        "needs_review, reject, or clarify policy when two currencies appear in one request.",
        "2. **`support.escalate_ticket` `on_call` target:** Catalog v2 allows only "
        "`tier_2`, `tier_3`, `security`, `billing_specialist`. Decide whether `on_call` requests "
        "are `unsupported` (near-OOD) or `missing_arguments` (`target_tier`).",
        "3. **`documents.archive_document` weak reasons:** Confirm whether terse/generic reasons "
        "satisfy the required `reason` field.",
        "4. **`support.create_ticket` verbatim title convention (in 20 AI amendments):** Decide "
        "whether reusing symptom text for `subject` and `description` is acceptable gold data.",
        "5. **Partial dates (`Jan 12`, `Q4`) missing year:** Confirm whether they count as "
        "`missing_arguments` or valid single-tool calls normalized against reference time.",
        "",
    ]
    (out / "adjudication_guide.md").write_text("\n".join(guide_lines), encoding="utf-8")
    (out / "pack_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def convert_review_csv_to_batch(
    csv_path: str | Path,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    split_manifest: SplitManifest,
    *,
    batch_name: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Convert a human-completed adjudication CSV into a validated review batch JSON."""
    cpath = Path(csv_path)
    if not cpath.is_file():
        raise ReviewError(f"Review CSV not found: {cpath}")
    _assert_dataset_split_catalog_match(records, split_manifest, catalog)
    by_id = {r.example_id: r for r in records}
    id_to_split = {
        eid: sname for sname, eids in split_manifest.split_example_ids.items() for eid in eids
    }
    items: list[dict[str, Any]] = []
    with cpath.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader, start=2):
            eid = (row.get("example_id") or "").strip()
            if not eid:
                continue
            if eid not in by_id:
                raise ReviewError(f"CSV line {row_idx}: unknown example_id {eid!r}.")
            rec = by_id[eid]
            verdict = (row.get("verdict") or "pending").strip().lower() or "pending"
            corrected_label: dict[str, Any] | None = None
            if verdict in ("correct", "corrected"):
                lbl_raw = (row.get("corrected_label_type") or "").strip()
                if not lbl_raw:
                    raise ReviewError(
                        f"CSV line {row_idx} ({eid}): verdict=correct needs corrected_label_type."
                    )
                lt = LabelType(lbl_raw)
                cand_raw = (row.get("corrected_candidate_tools") or "").strip()
                miss_raw = (row.get("corrected_missing_arguments") or "").strip()
                exp_raw = (row.get("corrected_expected_arguments_json") or "").strip()
                expected_args = json.loads(exp_raw) if exp_raw else None
                corrected_label = {
                    "label_type": lt.value,
                    "routing_decision": LABEL_TO_DECISION[lt].value,
                    "target_tool": (row.get("corrected_target_tool") or "").strip() or None,
                    "candidate_tools": [c.strip() for c in cand_raw.split(",") if c.strip()],
                    "missing_arguments": [m.strip() for m in miss_raw.split(",") if m.strip()],
                    "expected_arguments": expected_args,
                }
            realism_raw = (row.get("scenario_realism") or "").strip()
            realism = int(realism_raw) if realism_raw else None
            items.append(
                {
                    "example_id": eid,
                    "split": id_to_split.get(eid),
                    "priority_reason": (row.get("queue_source") or "csv_review").strip(),
                    "text": rec.text,
                    "context": rec.context,
                    "domain": rec.domain,
                    "difficulty": rec.difficulty.value,
                    "slice_tags": list(rec.slice_tags),
                    "confusion_pair": list(rec.confusion_pair) if rec.confusion_pair else None,
                    "contrast_group_id": rec.contrast_group_id,
                    "group_id": rec.group_id,
                    "current_review_status": rec.review_status.value,
                    "original_label": ReviewLabelSnapshot.from_record(rec).model_dump(mode="json"),
                    "verdict": verdict,
                    "corrected_label": corrected_label,
                    "reviewer_id": (row.get("reviewer_id") or "").strip(),
                    "reviewer_kind": (row.get("reviewer_kind") or "").strip(),
                    "scenario_realism": realism,
                    "ambiguity_assessment": "",
                    "duplicate_or_paraphrase_note": "",
                    "rationale": (row.get("rationale") or "").strip(),
                }
            )

    dataset_versions = sorted({r.dataset_version for r in records})
    batch = {
        "batch_format_version": "1.0.0",
        "batch_name": batch_name,
        "dataset_version": dataset_versions[0],
        "dataset_hash": compute_dataset_hash(records),
        "catalog_hash": catalog.content_hash(),
        "split_manifest_hash": split_manifest.content_hash(),
        "seed": 42,
        "excluded_splits": ["test", "pilot_test"],
        "item_count": len(items),
        "reason_counts": dict(sorted(Counter(it["priority_reason"] for it in items).items())),
        "split_counts": dict(sorted(Counter(it["split"] for it in items).items())),
        "notice": (
            "Converted from human-reviewed CSV. Pending rows are skipped on import. "
            "Automated audit entries are never converted into human verdicts."
        ),
        "items": items,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(batch, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return batch
