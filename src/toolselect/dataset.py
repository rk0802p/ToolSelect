"""Versioned pilot dataset schema, catalog-aware validation, hashing, and stats.

Design summary:
- Storage format: UTF-8 JSONL (one self-contained JSON object per line).
- Runtime validation: frozen Pydantic v2 models with ``extra="forbid"``.
- Explicit feature hygiene: ``MODEL_INPUT_FIELDS``, ``LABEL_FIELDS``, and
  ``METADATA_FIELDS`` partition every field on ``DatasetRecord`` so target
  labels, decisions, provenance, and evaluation tags cannot accidentally enter
  model inputs.
- Authoritative taxonomy: strictly mirrors ``docs/annotation_guidelines.md`` and
  ``PROJECT_SPEC.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from toolselect.catalog import (
    AvailabilityStatus,
    ToolCatalog,
    ToolDefinition,
    validate_arguments_against_schema,
)

SUPPORTED_DATASET_SCHEMA_VERSIONS: Final[tuple[str, ...]] = ("1.0.0", "1.1.0")

_EXAMPLE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{2,63}$")
_GROUP_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{2,80}$")
_LINEAGE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9._:-]{2,95}$")
_TOOL_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_DATASET_VER_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9._-]{1,47}$")
_SEMVER_RE: Final[re.Pattern[str]] = re.compile(r"^\d+\.\d+\.\d+$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

SPECIAL_DOMAINS: Final[frozenset[str]] = frozenset({"none", "out_of_domain", "multi_domain"})

# Explicit contract separating inference inputs, supervised targets, and metadata.
MODEL_INPUT_FIELDS: Final[tuple[str, ...]] = ("text", "context")
LABEL_FIELDS: Final[tuple[str, ...]] = (
    "label_type",
    "routing_decision",
    "target_tool",
    "candidate_tools",
    "expected_arguments",
    "missing_arguments",
)
METADATA_FIELDS: Final[tuple[str, ...]] = (
    "example_id",
    "schema_version",
    "dataset_version",
    "catalog_id",
    "catalog_version",
    "catalog_hash",
    "domain",
    "difficulty",
    "slice_tags",
    "confusion_pair",
    "contrast_group_id",
    "group_id",
    "source",
    "review_status",
    "annotator_confidence",
    "notes",
    # Schema v1.1.0 optional metadata / lineage fields (excluded from v1.0.0 canonical JSON)
    "annotation_completeness",
    "annotation_uncertainty",
    "human_authored",
    "parent_example_id",
    "template_family_id",
    "generation_run_id",
    "contrast_relation",
    "evaluation_exposure",
    "revision",
    "review_history_count",
)


class DatasetError(ValueError):
    """Raised when a dataset file cannot be read or fails validation."""


class LabelType(StrEnum):
    """Authoritative dataset intent label types from annotation guidelines."""

    SINGLE_TOOL = "single_tool"
    MISSING_ARGUMENTS = "missing_arguments"
    AMBIGUOUS = "ambiguous"
    NO_TOOL = "no_tool"
    UNSUPPORTED = "unsupported"
    MULTI_INTENT = "multi_intent"


class RoutingDecision(StrEnum):
    """Dataset-level expected routing policy decision (excludes runtime outcomes)."""

    ROUTE = "route"
    NEEDS_ARGUMENTS = "needs_arguments"
    CLARIFY = "clarify"
    NO_TOOL = "no_tool"
    UNSUPPORTED = "unsupported"
    MULTI_INTENT = "multi_intent"


LABEL_TO_DECISION: Final[dict[LabelType, RoutingDecision]] = {
    LabelType.SINGLE_TOOL: RoutingDecision.ROUTE,
    LabelType.MISSING_ARGUMENTS: RoutingDecision.NEEDS_ARGUMENTS,
    LabelType.AMBIGUOUS: RoutingDecision.CLARIFY,
    LabelType.NO_TOOL: RoutingDecision.NO_TOOL,
    LabelType.UNSUPPORTED: RoutingDecision.UNSUPPORTED,
    LabelType.MULTI_INTENT: RoutingDecision.MULTI_INTENT,
}


class Difficulty(StrEnum):
    """Difficulty and evaluation-slice category of an example."""

    STANDARD = "standard"
    HARD_NEGATIVE = "hard_negative"
    NEAR_OOD = "near_ood"
    FAR_OOD = "far_ood"
    NOISY = "noisy"
    ADVERSARIAL = "adversarial"
    CHALLENGE = "challenge"


class ProvenanceSource(StrEnum):
    """Honest record of how an example was created (separate from review state)."""

    HUMAN_AUTHORED = "human_authored"
    PROGRAMMATIC_DETERMINISTIC = "programmatic_deterministic"
    TEMPLATE_DERIVED = "template_derived"
    AI_ASSISTED_DRAFT = "ai_assisted_draft"
    PARAPHRASED_FROM_SEED = "paraphrased_from_seed"
    EXTERNAL_LICENSED = "external_licensed"


class ReviewStatus(StrEnum):
    """Independent human review state of an example."""

    UNREVIEWED = "unreviewed"
    NEEDS_REVIEW = "needs_review"
    PENDING_REVIEW = "pending_review"
    ACCEPTED = "accepted"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    REQUIRES_ADJUDICATION = "requires_adjudication"


class AnnotationCompleteness(StrEnum):
    """Distinguishes unannotated arguments from absent user-provided arguments."""

    COMPLETE = "complete"
    PARTIAL_ARGS = "partial_args"
    UNANNOTATED_ARGS = "unannotated_args"
    NOT_APPLICABLE = "not_applicable"


class ContrastRelation(StrEnum):
    """Relationship kind inside a ``contrast_group_id`` cluster."""

    MINIMAL_PAIR = "minimal_pair"
    NEGATION_FLIP = "negation_flip"
    ACTION_FLIP = "action_flip"
    BOUNDARY_OOD = "boundary_ood"
    ARGUMENT_OMISSION = "argument_omission"


class AnnotatorConfidence(StrEnum):
    """Annotator or drafter confidence in the assigned label."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


def _canonical_json_str(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _validate_expected_arguments_against_tool(
    tool: ToolDefinition,
    expected_arguments: dict[str, Any] | None,
    missing_arguments: tuple[str, ...],
    *,
    label_type: LabelType | None = None,
    strict_missing_partition: bool = False,
) -> list[str]:
    if expected_arguments is None:
        return []
    is_single_complete = label_type is LabelType.SINGLE_TOOL
    errors = validate_arguments_against_schema(
        tool,
        expected_arguments,
        missing_arguments=missing_arguments,
        require_all_required=is_single_complete,
        enforce_any_of=is_single_complete,
        path_prefix="expected_arguments",
    )
    if strict_missing_partition and label_type is LabelType.MISSING_ARGUMENTS:
        present_non_null = {k for k, v in expected_arguments.items() if v is not None}
        expected_missing = sorted(set(tool.required_parameters) - present_non_null)
        actual_missing = sorted(missing_arguments)
        if actual_missing != expected_missing:
            errors.append(
                "missing_arguments partition mismatch for "
                f"{tool.tool_id!r}: declared={actual_missing}, "
                f"expected(required - present_non_null)={expected_missing}"
            )
    return errors


class DatasetRecord(BaseModel):
    """Strict, immutable representation of one labeled ToolSelect example."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Metadata & versioning (never fed to models)
    example_id: str
    schema_version: str = "1.0.0"
    dataset_version: str
    catalog_id: str
    catalog_version: str
    catalog_hash: str

    # Model inputs (the ONLY fields exposed via extract_model_inputs)
    text: str = Field(min_length=1)
    context: str | None = None

    # Supervised targets / labels (never fed to models)
    label_type: LabelType
    routing_decision: RoutingDecision
    target_tool: str | None = None
    candidate_tools: tuple[str, ...] = ()
    expected_arguments: dict[str, Any] | None = None
    missing_arguments: tuple[str, ...] = ()

    # Evaluation / grouping / provenance metadata (never fed to models)
    domain: str
    difficulty: Difficulty = Difficulty.STANDARD
    slice_tags: tuple[str, ...] = ()
    confusion_pair: tuple[str, str] | None = None
    contrast_group_id: str | None = None
    group_id: str
    source: ProvenanceSource
    review_status: ReviewStatus = ReviewStatus.UNREVIEWED
    annotator_confidence: AnnotatorConfidence = AnnotatorConfidence.HIGH
    notes: str | None = None

    # Schema v1.1.0 optional metadata / lineage fields (defaulted for v1.0.0 compatibility)
    annotation_completeness: AnnotationCompleteness | None = None
    annotation_uncertainty: str | None = None
    human_authored: bool = False
    parent_example_id: str | None = None
    template_family_id: str | None = None
    generation_run_id: str | None = None
    contrast_relation: ContrastRelation | None = None
    evaluation_exposure: tuple[str, ...] = ()
    revision: int = Field(default=1, ge=1)
    review_history_count: int = Field(default=0, ge=0)

    @field_validator("example_id")
    @classmethod
    def _check_example_id(cls, value: str) -> str:
        if not _EXAMPLE_ID_RE.match(value):
            raise ValueError(f"Invalid example_id {value!r}; expected lowercase slug.")
        return value

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        if value not in SUPPORTED_DATASET_SCHEMA_VERSIONS:
            supported = ", ".join(SUPPORTED_DATASET_SCHEMA_VERSIONS)
            raise ValueError(
                f"Unsupported dataset schema_version {value!r}. Supported: {supported}."
            )
        return value

    @field_validator("dataset_version")
    @classmethod
    def _check_dataset_version(cls, value: str) -> str:
        if not _DATASET_VER_RE.match(value):
            raise ValueError(f"Invalid dataset_version {value!r}.")
        return value

    @field_validator("catalog_version")
    @classmethod
    def _check_catalog_version(cls, value: str) -> str:
        if not _SEMVER_RE.match(value):
            raise ValueError(f"Invalid catalog_version {value!r}; expected MAJOR.MINOR.PATCH.")
        return value

    @field_validator("catalog_hash")
    @classmethod
    def _check_catalog_hash(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError(f"Invalid catalog_hash {value!r}; expected 64 lowercase hex chars.")
        return value

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only.")
        if _CONTROL_CHAR_RE.search(value):
            raise ValueError("text contains disallowed control characters.")
        return value.strip()

    @field_validator("context")
    @classmethod
    def _check_context(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("context must be non-empty when provided (use null otherwise).")
        if _CONTROL_CHAR_RE.search(value):
            raise ValueError("context contains disallowed control characters.")
        return value.strip()

    @field_validator("group_id")
    @classmethod
    def _check_group_id(cls, value: str) -> str:
        if not _GROUP_ID_RE.match(value):
            raise ValueError(f"Invalid group_id {value!r}; expected lowercase slug.")
        return value

    @field_validator("contrast_group_id")
    @classmethod
    def _check_contrast_group_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _GROUP_ID_RE.match(value):
            raise ValueError(f"Invalid contrast_group_id {value!r}; expected lowercase slug.")
        return value

    @field_validator("target_tool")
    @classmethod
    def _check_target_tool(cls, value: str | None) -> str | None:
        if value is not None and not _TOOL_ID_RE.match(value):
            raise ValueError(f"Invalid target_tool {value!r}; expected 'domain.action'.")
        return value

    @field_validator("candidate_tools")
    @classmethod
    def _check_candidate_tools(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for tid in value:
            if not _TOOL_ID_RE.match(tid):
                raise ValueError(f"Invalid candidate_tools entry {tid!r}.")
            if tid in seen:
                raise ValueError(f"Duplicate candidate_tools entry {tid!r}.")
            seen.add(tid)
        return value

    @field_validator("missing_arguments")
    @classmethod
    def _check_missing_arguments(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("missing_arguments contains duplicate parameter names.")
        for name in value:
            if not name.strip():
                raise ValueError("missing_arguments entries must be non-empty.")
        return tuple(sorted(value))

    @field_validator("slice_tags")
    @classmethod
    def _check_slice_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: set[str] = set()
        for tag in value:
            if not _TAG_RE.match(tag):
                raise ValueError(f"Invalid slice_tag {tag!r}; expected lowercase snake_case.")
            if tag in cleaned:
                raise ValueError(f"Duplicate slice_tag {tag!r}.")
            cleaned.add(tag)
        return tuple(sorted(cleaned))

    @field_validator("confusion_pair")
    @classmethod
    def _check_confusion_pair(cls, value: tuple[str, str] | None) -> tuple[str, str] | None:
        if value is None:
            return None
        a, b = value
        if not _TOOL_ID_RE.match(a) or not _TOOL_ID_RE.match(b):
            raise ValueError(f"Invalid confusion_pair tool IDs: {value!r}.")
        if a == b:
            raise ValueError(f"confusion_pair must contain two distinct tools, got {a!r}.")
        return tuple(sorted((a, b)))  # type: ignore[return-value]

    @field_validator("notes")
    @classmethod
    def _check_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("annotation_uncertainty")
    @classmethod
    def _check_uncertainty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("parent_example_id")
    @classmethod
    def _check_parent_example_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _EXAMPLE_ID_RE.match(value):
            raise ValueError(f"Invalid parent_example_id {value!r}; expected lowercase slug.")
        return value

    @field_validator("template_family_id", "generation_run_id")
    @classmethod
    def _check_lineage_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _LINEAGE_ID_RE.match(value):
            raise ValueError(f"Invalid lineage identifier {value!r}.")
        return value

    @field_validator("evaluation_exposure")
    @classmethod
    def _check_evaluation_exposure(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: set[str] = set()
        for entry in value:
            if not _LINEAGE_ID_RE.match(entry):
                raise ValueError(f"Invalid evaluation_exposure tag {entry!r}.")
            if entry in cleaned:
                raise ValueError(f"Duplicate evaluation_exposure tag {entry!r}.")
            cleaned.add(entry)
        return tuple(sorted(cleaned))

    @model_validator(mode="after")
    def _validate_label_decision_consistency(self) -> DatasetRecord:
        expected_decision = LABEL_TO_DECISION[self.label_type]
        if self.routing_decision is not expected_decision:
            raise ValueError(
                f"label_type={self.label_type.value!r} requires "
                f"routing_decision={expected_decision.value!r}, "
                f"got {self.routing_decision.value!r}."
            )

        if self.label_type is LabelType.SINGLE_TOOL:
            if self.target_tool is None:
                raise ValueError("single_tool requires target_tool to be set.")
            if self.candidate_tools:
                raise ValueError("single_tool must have empty candidate_tools.")
            if self.missing_arguments:
                raise ValueError(
                    "single_tool must have empty missing_arguments "
                    "(use label_type='missing_arguments' when required fields are absent)."
                )

        elif self.label_type is LabelType.MISSING_ARGUMENTS:
            if self.target_tool is None:
                raise ValueError("missing_arguments requires target_tool to be set.")
            if self.candidate_tools:
                raise ValueError("missing_arguments must have empty candidate_tools.")
            if not self.missing_arguments:
                raise ValueError("missing_arguments requires at least one field name.")

        elif self.label_type is LabelType.AMBIGUOUS:
            if self.target_tool is not None:
                raise ValueError("ambiguous must have target_tool=null (never force one tool).")
            if len(self.candidate_tools) < 2:
                raise ValueError("ambiguous requires at least 2 candidate_tools.")
            if self.missing_arguments:
                raise ValueError("ambiguous must have empty missing_arguments.")
            if self.expected_arguments is not None:
                raise ValueError("ambiguous must not set expected_arguments.")

        elif self.label_type is LabelType.MULTI_INTENT:
            if self.target_tool is not None:
                raise ValueError("multi_intent must have target_tool=null.")
            if len(self.candidate_tools) < 2:
                raise ValueError("multi_intent requires at least 2 candidate_tools.")
            if self.missing_arguments:
                raise ValueError("multi_intent must have empty missing_arguments.")

        elif self.label_type in (LabelType.NO_TOOL, LabelType.UNSUPPORTED):
            if self.target_tool is not None:
                raise ValueError(f"{self.label_type.value} must have target_tool=null.")
            if self.candidate_tools:
                raise ValueError(f"{self.label_type.value} must have empty candidate_tools.")
            if self.missing_arguments:
                raise ValueError(f"{self.label_type.value} must have empty missing_arguments.")
            if self.expected_arguments is not None:
                raise ValueError(f"{self.label_type.value} must not set expected_arguments.")

        if (
            self.difficulty in (Difficulty.NEAR_OOD, Difficulty.FAR_OOD)
            and self.label_type is not LabelType.UNSUPPORTED
        ):
            raise ValueError(
                f"difficulty={self.difficulty.value!r} is only valid for label_type='unsupported', "
                f"got {self.label_type.value!r}."
            )
        if self.label_type is LabelType.UNSUPPORTED and self.difficulty not in (
            Difficulty.NEAR_OOD,
            Difficulty.FAR_OOD,
            Difficulty.ADVERSARIAL,
            Difficulty.CHALLENGE,
        ):
            raise ValueError(
                "unsupported examples must use difficulty 'near_ood', 'far_ood', "
                f"'adversarial', or 'challenge', got {self.difficulty.value!r}."
            )

        if self.human_authored and self.source is not ProvenanceSource.HUMAN_AUTHORED:
            raise ValueError(
                "human_authored=true requires source='human_authored' "
                f"(got source={self.source.value!r})."
            )
        if (
            self.schema_version != "1.0.0"
            and self.source is ProvenanceSource.HUMAN_AUTHORED
            and not self.human_authored
        ):
            raise ValueError(
                "source='human_authored' requires human_authored=true in schema v1.1.0+."
            )
        if self.parent_example_id is not None and self.parent_example_id == self.example_id:
            raise ValueError("parent_example_id must not equal example_id.")
        if self.contrast_relation is not None and self.contrast_group_id is None:
            raise ValueError("contrast_relation requires contrast_group_id to be set.")

        return self

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize deterministically for JSONL output and SHA-256 hashing.

        Records with ``schema_version == '1.0.0'`` omit v1.1.0 extension fields so
        historical Phase 3/4 hashes (such as ``pilot-v0.1``) remain bit-identical.
        """
        payload: dict[str, Any] = {
            "example_id": self.example_id,
            "schema_version": self.schema_version,
            "dataset_version": self.dataset_version,
            "catalog_id": self.catalog_id,
            "catalog_version": self.catalog_version,
            "catalog_hash": self.catalog_hash,
            "text": self.text,
            "context": self.context,
            "label_type": self.label_type.value,
            "routing_decision": self.routing_decision.value,
            "target_tool": self.target_tool,
            "candidate_tools": list(self.candidate_tools),
            "expected_arguments": self.expected_arguments,
            "missing_arguments": list(self.missing_arguments),
            "domain": self.domain,
            "difficulty": self.difficulty.value,
            "slice_tags": list(self.slice_tags),
            "confusion_pair": list(self.confusion_pair) if self.confusion_pair else None,
            "contrast_group_id": self.contrast_group_id,
            "group_id": self.group_id,
            "source": self.source.value,
            "review_status": self.review_status.value,
            "annotator_confidence": self.annotator_confidence.value,
            "notes": self.notes,
        }
        if self.schema_version != "1.0.0":
            payload.update(
                {
                    "annotation_completeness": (
                        self.annotation_completeness.value
                        if self.annotation_completeness is not None
                        else None
                    ),
                    "annotation_uncertainty": self.annotation_uncertainty,
                    "human_authored": self.human_authored,
                    "parent_example_id": self.parent_example_id,
                    "template_family_id": self.template_family_id,
                    "generation_run_id": self.generation_run_id,
                    "contrast_relation": (
                        self.contrast_relation.value if self.contrast_relation is not None else None
                    ),
                    "evaluation_exposure": list(self.evaluation_exposure),
                    "revision": self.revision,
                    "review_history_count": self.review_history_count,
                }
            )
        return payload


def extract_model_inputs(record: DatasetRecord) -> dict[str, str | None]:
    """Return ONLY the approved inference input fields (anti-leakage guard)."""
    return {"text": record.text, "context": record.context}


def assert_record_fields_partitioned() -> None:
    """Self-check that input, label, and metadata tuples cover DatasetRecord cleanly."""
    all_fields = set(DatasetRecord.model_fields)
    inp = set(MODEL_INPUT_FIELDS)
    lbl = set(LABEL_FIELDS)
    meta = set(METADATA_FIELDS)
    if inp & lbl or inp & meta or lbl & meta:
        raise AssertionError("MODEL_INPUT_FIELDS, LABEL_FIELDS, METADATA_FIELDS must be disjoint.")
    if (inp | lbl | meta) != all_fields:
        missing = sorted(all_fields - (inp | lbl | meta))
        extra = sorted((inp | lbl | meta) - all_fields)
        raise AssertionError(
            f"Field partition mismatch with DatasetRecord (missing={missing}, extra={extra})."
        )


def compute_dataset_hash(records: list[DatasetRecord] | tuple[DatasetRecord, ...]) -> str:
    """Compute a deterministic SHA-256 hash over records sorted by example_id."""
    ordered = sorted(records, key=lambda r: r.example_id)
    hasher = hashlib.sha256()
    for record in ordered:
        line = _canonical_json_str(record.to_canonical_dict()) + "\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def load_dataset_jsonl(path: str | Path) -> list[DatasetRecord]:
    """Load and schema-validate a UTF-8 JSONL dataset file.

    Raises:
        DatasetError: On missing file, malformed JSON line, non-object JSON line,
            or Pydantic validation failure, identifying the exact line number.
    """
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetError(f"Dataset file not found: {dataset_path}")

    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"Failed to read dataset {dataset_path}: {exc}") from exc

    records: list[DatasetRecord] = []
    errors: list[str] = []
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed: Any = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(parsed, dict):
            errors.append(f"line {line_no}: expected JSON object, got {type(parsed).__name__}")
            continue
        try:
            records.append(DatasetRecord.model_validate(parsed))
        except ValidationError as exc:
            example_hint = parsed.get("example_id", "<unknown>")
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"]) or "<record>"
            errors.append(f"line {line_no} ({example_hint}): {loc}: {first['msg']}")

    if errors:
        preview = "\n  ".join(errors[:25])
        suffix = f"\n  ... (+{len(errors) - 25} more)" if len(errors) > 25 else ""
        raise DatasetError(
            f"Dataset schema validation failed for {dataset_path} ({len(errors)} error(s)):\n  "
            f"{preview}{suffix}"
        )

    if not records:
        raise DatasetError(f"Dataset file {dataset_path} contains no records.")
    return records


def write_dataset_jsonl(path: str | Path, records: list[DatasetRecord]) -> None:
    """Write dataset records deterministically (sorted by example_id) as UTF-8 JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: r.example_id)
    lines = [_canonical_json_str(record.to_canonical_dict()) for record in ordered]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_dataset_records(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
    *,
    expected_dataset_version: str | None = None,
    require_all_tools_covered: bool = False,
    strict_missing_partition: bool = False,
) -> list[str]:
    """Validate dataset-wide invariants against an authoritative ToolCatalog.

    Returns a list of human-readable error strings (empty when valid).
    """
    errors: list[str] = []
    if not records:
        return ["Dataset contains zero records."]

    catalog_hash = catalog.content_hash()
    known_domains = {d.domain_id for d in catalog.domains}
    valid_domains = known_domains | SPECIAL_DOMAINS
    seen_ids: dict[str, int] = {}
    dataset_versions: set[str] = set()
    covered_tools: set[str] = set()

    for idx, rec in enumerate(records):
        rid = rec.example_id
        if rid in seen_ids:
            errors.append(f"{rid}: duplicate example_id (also seen at index {seen_ids[rid]}).")
        else:
            seen_ids[rid] = idx

        dataset_versions.add(rec.dataset_version)
        if expected_dataset_version is not None and rec.dataset_version != expected_dataset_version:
            errors.append(
                f"{rid}: dataset_version={rec.dataset_version!r} does not match expected "
                f"{expected_dataset_version!r}."
            )

        if rec.catalog_id != catalog.catalog_id:
            errors.append(
                f"{rid}: catalog_id={rec.catalog_id!r} != catalog {catalog.catalog_id!r}."
            )
        if rec.catalog_version != catalog.catalog_version:
            errors.append(
                f"{rid}: catalog_version={rec.catalog_version!r} != "
                f"catalog {catalog.catalog_version!r}."
            )
        if rec.catalog_hash != catalog_hash:
            errors.append(
                f"{rid}: catalog_hash={rec.catalog_hash[:12]}... does not match "
                f"catalog hash {catalog_hash[:12]}...."
            )

        if rec.domain not in valid_domains:
            errors.append(
                f"{rid}: domain={rec.domain!r} is not a catalog domain "
                f"or {sorted(SPECIAL_DOMAINS)}."
            )

        if rec.confusion_pair is not None:
            for tid in rec.confusion_pair:
                if not catalog.has_tool(tid):
                    errors.append(f"{rid}: confusion_pair references unknown tool {tid!r}.")

        if rec.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS):
            assert rec.target_tool is not None
            tool = catalog.find_tool(rec.target_tool)
            if tool is None:
                errors.append(f"{rid}: target_tool {rec.target_tool!r} does not exist in catalog.")
                continue
            if tool.availability is not AvailabilityStatus.ACTIVE:
                errors.append(
                    f"{rid}: target_tool {tool.tool_id!r} is not active "
                    f"({tool.availability.value})."
                )
            covered_tools.add(tool.tool_id)
            if rec.domain != tool.domain:
                errors.append(
                    f"{rid}: domain={rec.domain!r} does not match target_tool domain "
                    f"{tool.domain!r}."
                )
            if rec.label_type is LabelType.MISSING_ARGUMENTS:
                req_set = set(tool.required_parameters)
                bad_missing = sorted(set(rec.missing_arguments) - req_set)
                if bad_missing:
                    errors.append(
                        f"{rid}: missing_arguments {bad_missing} are not required parameters of "
                        f"{tool.tool_id!r} (required={sorted(req_set)})."
                    )
            for arg_err in _validate_expected_arguments_against_tool(
                tool,
                rec.expected_arguments,
                rec.missing_arguments,
                label_type=rec.label_type,
                strict_missing_partition=strict_missing_partition,
            ):
                errors.append(f"{rid}: {arg_err}")

        elif rec.label_type in (LabelType.AMBIGUOUS, LabelType.MULTI_INTENT):
            unknown_cands = [tid for tid in rec.candidate_tools if not catalog.has_tool(tid)]
            if unknown_cands:
                errors.append(
                    f"{rid}: candidate_tools references unknown tool(s): {unknown_cands}."
                )
                continue
            cand_domains = {catalog.get_tool(tid).domain for tid in rec.candidate_tools}
            if len(cand_domains) == 1:
                expected_dom = next(iter(cand_domains))
                if rec.domain != expected_dom:
                    errors.append(
                        f"{rid}: domain={rec.domain!r} should be {expected_dom!r} "
                        "to match candidate_tools."
                    )
            elif rec.domain != "multi_domain":
                errors.append(
                    f"{rid}: candidate_tools span domains {sorted(cand_domains)}, "
                    f"so domain must be 'multi_domain', got {rec.domain!r}."
                )

        elif rec.label_type is LabelType.UNSUPPORTED:
            if rec.difficulty is Difficulty.NEAR_OOD and rec.domain not in known_domains:
                errors.append(
                    f"{rid}: near_ood example must specify a valid catalog domain, "
                    f"got {rec.domain!r}."
                )
            if rec.difficulty is Difficulty.FAR_OOD and rec.domain != "out_of_domain":
                errors.append(
                    f"{rid}: far_ood example must set domain='out_of_domain', got {rec.domain!r}."
                )

        elif rec.label_type is LabelType.NO_TOOL and rec.domain not in (
            {"none", "multi_domain"} | known_domains
        ):
            errors.append(
                f"{rid}: no_tool domain must be 'none', 'multi_domain', or a catalog domain, "
                f"got {rec.domain!r}."
            )

    if expected_dataset_version is None and len(dataset_versions) > 1:
        errors.append(
            f"Multiple dataset_version values found in one file: {sorted(dataset_versions)}."
        )

    if require_all_tools_covered:
        missing_tools = sorted(set(catalog.tool_ids) - covered_tools)
        if missing_tools:
            errors.append(f"Catalog tools missing from supported examples: {missing_tools}.")

    return errors


def compute_dataset_stats(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
) -> dict[str, Any]:
    """Compute reproducible descriptive statistics for a validated dataset."""
    label_counts = Counter(r.label_type.value for r in records)
    decision_counts = Counter(r.routing_decision.value for r in records)
    domain_counts = Counter(r.domain for r in records)
    difficulty_counts = Counter(r.difficulty.value for r in records)
    source_counts = Counter(r.source.value for r in records)
    review_counts = Counter(r.review_status.value for r in records)
    slice_counts = Counter(tag for r in records for tag in r.slice_tags)
    tool_counts = Counter(
        r.target_tool
        for r in records
        if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
        and r.target_tool is not None
    )
    single_tool_only_counts = Counter(
        r.target_tool
        for r in records
        if r.label_type is LabelType.SINGLE_TOOL and r.target_tool is not None
    )
    missing_arg_tool_counts = Counter(
        r.target_tool
        for r in records
        if r.label_type is LabelType.MISSING_ARGUMENTS and r.target_tool is not None
    )
    pair_counts = Counter(
        f"{r.confusion_pair[0]} <-> {r.confusion_pair[1]}"
        for r in records
        if r.confusion_pair is not None
    )

    group_sizes = Counter(r.group_id for r in records)
    size_values = sorted(group_sizes.values())
    word_lengths = sorted(len(r.text.split()) for r in records)
    char_lengths = sorted(len(r.text) for r in records)

    def _summary_int(values: list[int]) -> dict[str, int | float]:
        if not values:
            return {"min": 0, "median": 0.0, "mean": 0.0, "p95": 0, "max": 0}
        n = len(values)
        mid = n // 2
        median = float(values[mid]) if n % 2 == 1 else (values[mid - 1] + values[mid]) / 2.0
        p95_idx = min(n - 1, round(0.95 * (n - 1)))
        return {
            "min": values[0],
            "median": round(median, 2),
            "mean": round(sum(values) / n, 2),
            "p95": values[p95_idx],
            "max": values[-1],
        }

    all_tools_dict = {tid: tool_counts.get(tid, 0) for tid in catalog.tool_ids}
    missing_tools = [tid for tid, count in all_tools_dict.items() if count == 0]
    nonzero_tool_counts = [c for c in all_tools_dict.values() if c > 0]
    imbalance_ratio = (
        round(max(nonzero_tool_counts) / min(nonzero_tool_counts), 4)
        if nonzero_tool_counts
        else 0.0
    )
    dataset_versions = sorted({r.dataset_version for r in records})
    human_authored_count = sum(1 for r in records if r.human_authored)
    completeness_counts = Counter(
        r.annotation_completeness.value if r.annotation_completeness is not None else "unspecified"
        for r in records
    )
    exposed_count = sum(1 for r in records if r.evaluation_exposure)
    lineage_from_parent = sum(1 for r in records if r.parent_example_id is not None)
    sorted_tool_counts = sorted(all_tools_dict.items(), key=lambda kv: (-kv[1], kv[0]))

    return {
        "dataset_versions": dataset_versions,
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": catalog.content_hash(),
        "dataset_hash": compute_dataset_hash(records),
        "record_count": len(records),
        "supported_tool_examples": sum(tool_counts.values()),
        "covered_tool_count": len(catalog.tool_ids) - len(missing_tools),
        "missing_tools": missing_tools,
        "human_authored_count": human_authored_count,
        "synthetic_or_non_human_count": len(records) - human_authored_count,
        "exposed_record_count": exposed_count,
        "with_parent_lineage_count": lineage_from_parent,
        "class_imbalance": {
            "min_tool_support": min(nonzero_tool_counts) if nonzero_tool_counts else 0,
            "max_tool_support": max(nonzero_tool_counts) if nonzero_tool_counts else 0,
            "max_to_min_ratio": imbalance_ratio,
            "most_frequent_tools": [
                {"tool_id": tid, "count": cnt} for tid, cnt in sorted_tool_counts[:5]
            ],
            "rarest_tools": [
                {"tool_id": tid, "count": cnt} for tid, cnt in sorted_tool_counts[-5:]
            ],
        },
        "unique_group_count": len(group_sizes),
        "examples_per_group": _summary_int(size_values),
        "word_length": _summary_int(word_lengths),
        "char_length": _summary_int(char_lengths),
        "label_type_counts": dict(sorted(label_counts.items())),
        "routing_decision_counts": dict(sorted(decision_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "review_status_counts": dict(sorted(review_counts.items())),
        "annotation_completeness_counts": dict(sorted(completeness_counts.items())),
        "slice_tag_counts": dict(sorted(slice_counts.items())),
        "confusion_pair_counts": dict(sorted(pair_counts.items())),
        "tool_counts": all_tools_dict,
        "single_tool_only_counts": dict(sorted(single_tool_only_counts.items())),
        "missing_arg_tool_counts": dict(sorted(missing_arg_tool_counts.items())),
        "contrast_group_count": len({r.contrast_group_id for r in records if r.contrast_group_id}),
        "with_expected_arguments_count": sum(
            1 for r in records if r.expected_arguments is not None
        ),
    }


def compute_readiness_summary(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
) -> dict[str, Any]:
    """Report routing readiness and argument-extraction readiness separately.

    Never treats unannotated ``single_tool`` rows as ``missing_arguments``.
    """
    total = len(records)
    supported = [
        r for r in records if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
    ]
    single_tool = [r for r in records if r.label_type is LabelType.SINGLE_TOOL]
    missing_arg = [r for r in records if r.label_type is LabelType.MISSING_ARGUMENTS]

    comp_counts = Counter(
        r.annotation_completeness.value if r.annotation_completeness is not None else "unspecified"
        for r in records
    )
    arg_validation_errors: list[str] = []
    validated_arg_records = 0
    for rec in supported:
        if rec.expected_arguments is None or rec.target_tool is None:
            continue
        tool = catalog.find_tool(rec.target_tool)
        if tool is None:
            continue
        validated_arg_records += 1
        for err in _validate_expected_arguments_against_tool(
            tool,
            rec.expected_arguments,
            rec.missing_arguments,
            label_type=rec.label_type,
        ):
            arg_validation_errors.append(f"{rec.example_id}: {err}")

    covered_tools = {r.target_tool for r in supported if r.target_tool is not None}
    human_reviewed = sum(
        1
        for r in records
        if r.review_status in (ReviewStatus.ACCEPTED, ReviewStatus.APPROVED, ReviewStatus.CORRECTED)
    )
    return {
        "routing_readiness": {
            "total_records": total,
            "supported_records": len(supported),
            "single_tool_records": len(single_tool),
            "missing_arguments_records": len(missing_arg),
            "non_supported_records": total - len(supported),
            "covered_tool_count": len(covered_tools),
            "human_reviewed_records": human_reviewed,
            "needs_review_records": sum(
                1 for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW
            ),
            "unreviewed_records": sum(
                1 for r in records if r.review_status is ReviewStatus.UNREVIEWED
            ),
            "status": (
                "ready_for_provisional_routing_experiments"
                if len(covered_tools) == len(catalog.tools)
                else "incomplete_tool_coverage"
            ),
        },
        "argument_extraction_readiness": {
            "complete": comp_counts.get(AnnotationCompleteness.COMPLETE.value, 0),
            "partial_args": comp_counts.get(AnnotationCompleteness.PARTIAL_ARGS.value, 0),
            "unannotated_args": comp_counts.get(AnnotationCompleteness.UNANNOTATED_ARGS.value, 0),
            "not_applicable": comp_counts.get(AnnotationCompleteness.NOT_APPLICABLE.value, 0),
            "unspecified": comp_counts.get("unspecified", 0),
            "annotated_records_validated": validated_arg_records,
            "argument_schema_error_count": len(arg_validation_errors),
            "argument_schema_errors_sample": arg_validation_errors[:25],
            "note": (
                "unannotated_args indicates expected_arguments has not been annotated yet; "
                "it is NOT equivalent to missing_arguments in the user request."
            ),
        },
    }


def load_and_validate_dataset(
    dataset_path: str | Path,
    catalog: ToolCatalog,
    *,
    expected_dataset_version: str | None = None,
    require_all_tools_covered: bool = False,
    strict_missing_partition: bool = False,
) -> list[DatasetRecord]:
    """Load a JSONL dataset and fail loudly if any catalog/schema invariant fails."""
    records = load_dataset_jsonl(dataset_path)
    errors = validate_dataset_records(
        records,
        catalog,
        expected_dataset_version=expected_dataset_version,
        require_all_tools_covered=require_all_tools_covered,
        strict_missing_partition=strict_missing_partition,
    )
    if errors:
        preview = "\n  ".join(errors[:25])
        suffix = f"\n  ... (+{len(errors) - 25} more)" if len(errors) > 25 else ""
        raise DatasetError(
            f"Dataset validation failed ({len(errors)} error(s)):\n  {preview}{suffix}"
        )
    return records
