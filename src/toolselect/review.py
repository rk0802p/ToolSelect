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


def import_review_batch(
    batch_path: str | Path,
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    *,
    ledger_path: str | Path | None = None,
    sealed_ids: set[str] | None = None,
) -> tuple[list[ReviewEntry], list[str]]:
    """Validate completed verdicts from a review batch JSON and return ledger entries.

    Skips items still marked ``verdict == 'pending'``. Records original and
    corrected labels without mutating the source dataset file.
    """
    path = Path(batch_path)
    if not path.is_file():
        raise ReviewError(f"Review batch file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewError(f"Failed to read review batch {path}: {exc}") from exc

    expected_hash = compute_dataset_hash(records)
    if payload.get("dataset_hash") != expected_hash:
        raise ReviewError(
            "Review batch dataset_hash does not match loaded dataset "
            f"({str(payload.get('dataset_hash'))[:12]}... != {expected_hash[:12]}...)."
        )
    if payload.get("catalog_hash") != catalog.content_hash():
        raise ReviewError("Review batch catalog_hash does not match loaded catalog.")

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
    errors: list[str] = []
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
            if corr_snap.target_tool is not None and not catalog.has_tool(corr_snap.target_tool):
                errors.append(
                    f"{eid}: corrected target_tool {corr_snap.target_tool!r} not in catalog."
                )
                continue
            unknown_cands = [t for t in corr_snap.candidate_tools if not catalog.has_tool(t)]
            if unknown_cands:
                errors.append(f"{eid}: corrected candidate_tools unknown: {unknown_cands}.")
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
            entries.append(entry)
        except (ValidationError, ValueError) as exc:
            errors.append(f"{eid}: {exc}")

    if not errors and ledger_path is not None and entries:
        append_review_ledger(ledger_path, entries)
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
