"""Strict JSON-Schema-aware argument validation & tool requirement inspection (Phase 11).

Design invariants:
- Validation checks structural and constraint conformance against the authoritative
  catalog schema (``catalog/tools_v2.json`` or validated dynamic tool definitions).
- Schema validity NEVER proves semantic correctness of extracted values and NEVER
  authorizes execution (``execution_authorized=False``).
- Conditional ``anyOf`` requirements (e.g., ``finance.get_payment_status`` requiring
  ``payment_id`` OR ``invoice_id``) are enforced without falsely requiring all branches.
- Unknown fields are rejected whenever ``additionalProperties`` is ``false``.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from toolselect.catalog import ToolDefinition

EMAIL_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
)
ISO_DATE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATETIME_TZ_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+\-]\d{2}:\d{2})$"
)


class ValidationIssue(BaseModel):
    """Single structured schema or constraint violation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    code: str
    message: str
    severity: str = "error"


class ValidationResult(BaseModel):
    """Strict validation outcome for a tool's candidate argument dictionary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str
    is_valid: bool
    is_execution_ready: bool
    missing_required: list[str] = Field(default_factory=list)
    missing_any_of: list[list[str]] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    execution_authorized: bool = False
    note: str = (
        "Schema validity checks structure/constraints only; it does not prove semantic "
        "correctness or authorize execution."
    )


def _is_valid_email(value: str) -> bool:
    return bool(EMAIL_PATTERN.fullmatch(value.strip()))


def _is_valid_iso_date(value: str) -> bool:
    if not ISO_DATE_PATTERN.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_valid_iso_datetime_tz(value: str) -> bool:
    if not ISO_DATETIME_TZ_PATTERN.fullmatch(value):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _validate_scalar_or_composite(
    value: Any,
    prop_schema: dict[str, Any],
    path: str,
    issues: list[ValidationIssue],
) -> None:
    expected_type = prop_schema.get("type")

    if value is None:
        issues.append(
            ValidationIssue(
                path=path,
                code="null_value",
                message=f"Field '{path}' cannot be null.",
            )
        )
        return

    if expected_type == "boolean":
        if not isinstance(value, bool):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected boolean, got {type(value).__name__}.",
                )
            )
        return

    if expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected integer, got {type(value).__name__}.",
                )
            )
            return
        if "minimum" in prop_schema and value < prop_schema["minimum"]:
            issues.append(
                ValidationIssue(
                    path=path,
                    code="below_minimum",
                    message=f"Value {value} is below minimum {prop_schema['minimum']}.",
                )
            )
        if "maximum" in prop_schema and value > prop_schema["maximum"]:
            issues.append(
                ValidationIssue(
                    path=path,
                    code="above_maximum",
                    message=f"Value {value} exceeds maximum {prop_schema['maximum']}.",
                )
            )
        return

    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected number, got {type(value).__name__}.",
                )
            )
            return
        fval = float(value)
        if fval != fval or fval in (float("inf"), float("-inf")):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="non_finite_number",
                    message="Numeric value must be finite.",
                )
            )
            return
        if "minimum" in prop_schema and fval < float(prop_schema["minimum"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="below_minimum",
                    message=f"Value {fval} is below minimum {prop_schema['minimum']}.",
                )
            )
        if "maximum" in prop_schema and fval > float(prop_schema["maximum"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="above_maximum",
                    message=f"Value {fval} exceeds maximum {prop_schema['maximum']}.",
                )
            )
        return

    if expected_type == "string":
        if not isinstance(value, str):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected string, got {type(value).__name__}.",
                )
            )
            return
        if "minLength" in prop_schema and len(value) < int(prop_schema["minLength"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="too_short",
                    message=f"Length {len(value)} is below minLength {prop_schema['minLength']}.",
                )
            )
        if "maxLength" in prop_schema and len(value) > int(prop_schema["maxLength"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="too_long",
                    message=f"Length {len(value)} exceeds maxLength {prop_schema['maxLength']}.",
                )
            )
        if "enum" in prop_schema and value not in prop_schema["enum"]:
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_enum",
                    message=(f"Value {value!r} not in allowed enum {list(prop_schema['enum'])}."),
                )
            )
        if "pattern" in prop_schema and not re.fullmatch(prop_schema["pattern"], value):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="pattern_mismatch",
                    message=(f"Value {value!r} does not match pattern {prop_schema['pattern']!r}."),
                )
            )
        fmt = prop_schema.get("format")
        if fmt == "email" and not _is_valid_email(value):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_email",
                    message=f"Value {value!r} is not a valid email address.",
                )
            )
        elif fmt == "date" and not _is_valid_iso_date(value):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_date",
                    message=f"Value {value!r} is not a valid ISO 8601 date (YYYY-MM-DD).",
                )
            )
        elif fmt == "date-time" and not _is_valid_iso_datetime_tz(value):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_datetime",
                    message=(f"Value {value!r} is not a valid ISO 8601 date-time with timezone."),
                )
            )
        return

    if expected_type == "array":
        if not isinstance(value, list):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected array, got {type(value).__name__}.",
                )
            )
            return
        if "minItems" in prop_schema and len(value) < int(prop_schema["minItems"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="too_few_items",
                    message=(
                        f"Array length {len(value)} is below minItems {prop_schema['minItems']}."
                    ),
                )
            )
        if "maxItems" in prop_schema and len(value) > int(prop_schema["maxItems"]):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="too_many_items",
                    message=(
                        f"Array length {len(value)} exceeds maxItems {prop_schema['maxItems']}."
                    ),
                )
            )
        item_schema = prop_schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_scalar_or_composite(item, item_schema, f"{path}[{idx}]", issues)
        return

    if expected_type == "object":
        if not isinstance(value, dict):
            issues.append(
                ValidationIssue(
                    path=path,
                    code="invalid_type",
                    message=f"Expected object, got {type(value).__name__}.",
                )
            )
            return
        _validate_object_dict(value, prop_schema, path, issues)


def _validate_object_dict(
    data: dict[str, Any],
    schema: dict[str, Any],
    prefix: str,
    issues: list[ValidationIssue],
    *,
    missing_required_out: list[str] | None = None,
    missing_any_of_out: list[list[str]] | None = None,
    unknown_fields_out: list[str] | None = None,
) -> None:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional = schema.get("additionalProperties", True)

    for key in required:
        if key not in data or data[key] is None:
            full_path = f"{prefix}.{key}" if prefix else key
            if missing_required_out is not None:
                missing_required_out.append(key)
            issues.append(
                ValidationIssue(
                    path=full_path,
                    code="missing_required",
                    message=f"Required field '{full_path}' is missing.",
                )
            )

    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        satisfied = False
        branch_reqs: list[list[str]] = []
        for branch in any_of:
            req_keys = list(branch.get("required", []))
            branch_reqs.append(req_keys)
            if req_keys and all(k in data and data[k] is not None for k in req_keys):
                satisfied = True
        if not satisfied:
            if missing_any_of_out is not None:
                missing_any_of_out.extend(branch_reqs)
            labels = [" + ".join(b) for b in branch_reqs]
            issues.append(
                ValidationIssue(
                    path=prefix or "$",
                    code="missing_any_of",
                    message=f"At least one conditional group is required: {' OR '.join(labels)}.",
                )
            )

    for key, val in data.items():
        full_path = f"{prefix}.{key}" if prefix else key
        if key not in properties:
            if additional is False:
                if unknown_fields_out is not None:
                    unknown_fields_out.append(key)
                issues.append(
                    ValidationIssue(
                        path=full_path,
                        code="unknown_field",
                        message=f"Field '{full_path}' is not allowed by schema.",
                    )
                )
            continue
        _validate_scalar_or_composite(val, properties[key], full_path, issues)


def _check_cross_field_constraints(
    arguments: dict[str, Any],
    issues: list[ValidationIssue],
) -> None:
    """Deterministic cross-field consistency checks (ranges and dates)."""
    range_pairs = [
        ("min_amount", "max_amount"),
        ("date_from", "date_to"),
        ("due_from", "due_to"),
        ("created_from", "created_to"),
    ]
    for lo_key, hi_key in range_pairs:
        if lo_key not in arguments or hi_key not in arguments:
            continue
        lo_val = arguments[lo_key]
        hi_val = arguments[hi_key]
        if lo_val is None or hi_val is None:
            continue
        if (
            lo_key.endswith("_amount")
            and isinstance(lo_val, (int, float))
            and isinstance(hi_val, (int, float))
        ):
            if float(lo_val) > float(hi_val):
                issues.append(
                    ValidationIssue(
                        path=f"{lo_key},{hi_key}",
                        code="invalid_range",
                        message=f"{lo_key} ({lo_val}) cannot exceed {hi_key} ({hi_val}).",
                    )
                )
        elif (
            isinstance(lo_val, str)
            and isinstance(hi_val, str)
            and _is_valid_iso_date(lo_val)
            and _is_valid_iso_date(hi_val)
            and lo_val > hi_val
        ):
            issues.append(
                ValidationIssue(
                    path=f"{lo_key},{hi_key}",
                    code="invalid_date_range",
                    message=f"{lo_key} ({lo_val}) cannot be after {hi_key} ({hi_val}).",
                )
            )


def schema_to_dict(tool: ToolDefinition) -> dict[str, Any]:
    """Return a plain JSON-Schema dictionary from a ToolDefinition's input_schema."""
    raw = tool.input_schema
    if isinstance(raw, dict):
        return raw
    return raw.model_dump(mode="json", by_alias=True, exclude_none=True)


def validate_arguments_against_schema(
    tool: ToolDefinition,
    arguments: dict[str, Any],
    *,
    has_conflicts: bool = False,
    has_unresolved_relative_dates: bool = False,
) -> ValidationResult:
    """Validate candidate arguments strictly against a ToolDefinition's input schema."""
    if not isinstance(arguments, dict):
        return ValidationResult(
            tool_id=tool.tool_id,
            is_valid=False,
            is_execution_ready=False,
            issues=[
                ValidationIssue(
                    path="$",
                    code="invalid_type",
                    message=f"Arguments must be an object, got {type(arguments).__name__}.",
                )
            ],
            execution_authorized=False,
        )

    issues: list[ValidationIssue] = []
    missing_required: list[str] = []
    missing_any_of: list[list[str]] = []
    unknown_fields: list[str] = []

    _validate_object_dict(
        arguments,
        schema_to_dict(tool),
        "",
        issues,
        missing_required_out=missing_required,
        missing_any_of_out=missing_any_of,
        unknown_fields_out=unknown_fields,
    )
    _check_cross_field_constraints(arguments, issues)

    is_valid = len(issues) == 0
    is_execution_ready = is_valid and not has_conflicts and not has_unresolved_relative_dates

    return ValidationResult(
        tool_id=tool.tool_id,
        is_valid=is_valid,
        is_execution_ready=is_execution_ready,
        missing_required=sorted(set(missing_required)),
        missing_any_of=missing_any_of,
        unknown_fields=sorted(set(unknown_fields)),
        issues=issues,
        execution_authorized=False,
    )


def inspect_tool_requirements(tool: ToolDefinition) -> dict[str, Any]:
    """Return structured metadata describing a tool's argument contract."""
    schema = schema_to_dict(tool)
    properties = schema.get("properties", {})
    required = list(schema.get("required", []))
    any_of = schema.get("anyOf", [])

    fields: list[dict[str, Any]] = []
    for name, prop in properties.items():
        fields.append(
            {
                "name": name,
                "type": prop.get("type"),
                "required": name in required,
                "default": prop.get("default"),
                "has_default": "default" in prop,
                "format": prop.get("format"),
                "pattern": prop.get("pattern"),
                "enum": list(prop["enum"]) if "enum" in prop else None,
                "minimum": prop.get("minimum"),
                "maximum": prop.get("maximum"),
                "minLength": prop.get("minLength"),
                "maxLength": prop.get("maxLength"),
                "description": prop.get("description", ""),
            }
        )

    return {
        "tool_id": tool.tool_id,
        "name": tool.name,
        "domain": tool.domain,
        "operation": tool.operation,
        "risk_level": tool.risk_level,
        "confirmation_policy": tool.confirmation_policy,
        "required_permissions": list(tool.required_permissions),
        "required": required,
        "any_of": [list(b.get("required", [])) for b in any_of if isinstance(b, dict)],
        "additional_properties": schema.get("additionalProperties", True),
        "field_count": len(fields),
        "fields": fields,
        "execution_authorized": False,
    }
