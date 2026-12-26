"""Versioned tool catalog models, canonical schema validation, and hashing.

Design summary:
- Serialized storage format: canonical UTF-8 JSON (``catalog/tools_v1.json``).
- Runtime validation & invariants: frozen Pydantic v2 models with
  ``extra="forbid"``.
- Single source of truth: each tool defines one canonical ``input_schema``
  (JSON Schema object compatible with MCP ``inputSchema``). Required/optional
  parameter views and MCP exports are derived from it rather than duplicated.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SUPPORTED_CATALOG_SCHEMA_VERSIONS: Final[tuple[str, ...]] = ("1.0.0", "1.1.0")

_SEMVER_RE: Final[re.Pattern[str]] = re.compile(r"^\d+\.\d+\.\d+$")
_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_TZ_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_DOMAIN_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_TOOL_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
_PARAM_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_PERMISSION_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*(?::[a-z][a-z0-9_]*)+$")
_CATALOG_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]*$")


class CatalogError(ValueError):
    """Raised when a tool catalog cannot be read or fails validation."""


class ToolOperation(StrEnum):
    """Side-effect category of a tool."""

    READ = "read"
    WRITE = "write"


class RiskLevel(StrEnum):
    """Qualitative risk tier used by policy and confirmation rules."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ConfirmationPolicy(StrEnum):
    """Whether explicit human confirmation is required before execution."""

    NONE = "none"
    OPTIONAL = "optional"
    REQUIRED = "required"


class AvailabilityStatus(StrEnum):
    """Lifecycle availability status of a tool definition."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DISABLED = "disabled"


class JsonSchemaType(StrEnum):
    """Allowed JSON Schema primitive and container types for tool arguments."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


def _is_value_compatible_with_type(value: Any, schema_type: JsonSchemaType) -> bool:
    """Check strict JSON value type compatibility (distinguishing bool from int)."""
    if schema_type is JsonSchemaType.STRING:
        return isinstance(value, str)
    if schema_type is JsonSchemaType.INTEGER:
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type is JsonSchemaType.NUMBER:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type is JsonSchemaType.BOOLEAN:
        return isinstance(value, bool)
    if schema_type is JsonSchemaType.ARRAY:
        return isinstance(value, list)
    if schema_type is JsonSchemaType.OBJECT:
        return isinstance(value, dict)
    return False


def _validate_non_empty_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def _validate_unique_strings(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    cleaned_list: list[str] = []
    seen: set[str] = set()
    for item in values:
        cleaned = _validate_non_empty_text(item, field_name)
        key = cleaned.casefold()
        if key in seen:
            raise ValueError(f"{field_name} contains duplicate entry: {item!r}.")
        seen.add(key)
        cleaned_list.append(cleaned)
    return tuple(cleaned_list)


def _canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a JSON-compatible payload into deterministic UTF-8 bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


class ParameterSchema(BaseModel):
    """Canonical JSON Schema definition for a single tool argument or nested value."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    type: JsonSchemaType
    description: str = Field(min_length=1)
    enum: tuple[Any, ...] | None = None
    default: Any = None
    minimum: int | float | None = None
    maximum: int | float | None = None
    min_length: int | None = Field(default=None, alias="minLength", ge=0)
    max_length: int | None = Field(default=None, alias="maxLength", ge=0)
    pattern: str | None = None
    format: str | None = None
    items: ParameterSchema | None = None
    min_items: int | None = Field(default=None, alias="minItems", ge=0)
    max_items: int | None = Field(default=None, alias="maxItems", ge=0)
    properties: dict[str, ParameterSchema] | None = None
    required: tuple[str, ...] | None = None
    additional_properties: bool | None = Field(default=None, alias="additionalProperties")

    @field_validator("minimum", "maximum", mode="before")
    @classmethod
    def _reject_bool_bounds(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("minimum/maximum must be numeric, not boolean.")
        return value

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str) -> str:
        return _validate_non_empty_text(value, "parameter description")

    @field_validator("pattern")
    @classmethod
    def _check_pattern(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern {value!r}: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _validate_schema_consistency(self) -> ParameterSchema:
        is_numeric = self.type in (JsonSchemaType.INTEGER, JsonSchemaType.NUMBER)
        is_string = self.type is JsonSchemaType.STRING
        is_array = self.type is JsonSchemaType.ARRAY
        is_object = self.type is JsonSchemaType.OBJECT

        if (self.minimum is not None or self.maximum is not None) and not is_numeric:
            raise ValueError(f"minimum/maximum are only valid for integer/number, not {self.type}.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"minimum ({self.minimum}) must be <= maximum ({self.maximum}).")

        string_fields = (self.min_length, self.max_length, self.pattern, self.format)
        if any(f is not None for f in string_fields) and not is_string:
            raise ValueError(
                f"minLength/maxLength/pattern/format are only valid for string, not {self.type}."
            )
        if (
            self.min_length is not None
            and self.max_length is not None
            and self.min_length > self.max_length
        ):
            raise ValueError(
                f"minLength ({self.min_length}) must be <= maxLength ({self.max_length})."
            )

        if is_array and self.items is None:
            raise ValueError("Array parameter schema must specify 'items'.")
        if not is_array and any(
            f is not None for f in (self.items, self.min_items, self.max_items)
        ):
            raise ValueError(f"items/minItems/maxItems are only valid for array, not {self.type}.")
        if (
            self.min_items is not None
            and self.max_items is not None
            and self.min_items > self.max_items
        ):
            raise ValueError(f"minItems ({self.min_items}) must be <= maxItems ({self.max_items}).")

        object_fields = (self.properties, self.required, self.additional_properties)
        if not is_object and any(f is not None for f in object_fields):
            raise ValueError(
                "properties/required/additionalProperties are only valid for object, "
                f"not {self.type}."
            )
        if is_object and self.properties is not None:
            for prop_name in self.properties:
                if not _PARAM_NAME_RE.match(prop_name):
                    raise ValueError(
                        f"Nested object property name {prop_name!r} must be lower snake_case."
                    )
            if self.required is not None:
                if len(set(self.required)) != len(self.required):
                    raise ValueError("Nested object 'required' contains duplicate entries.")
                unknown = sorted(set(self.required) - set(self.properties))
                if unknown:
                    raise ValueError(
                        f"Nested object 'required' references unknown properties: {unknown}."
                    )
        elif is_object and self.required:
            raise ValueError("Nested object 'required' cannot be set without 'properties'.")

        if self.enum is not None:
            if len(self.enum) == 0:
                raise ValueError("'enum' must contain at least one value.")
            seen_enum: set[bytes] = set()
            for item in self.enum:
                if not _is_value_compatible_with_type(item, self.type):
                    raise ValueError(
                        f"Enum value {item!r} ({type(item).__name__}) does not match "
                        f"schema type {self.type!r}."
                    )
                encoded = _canonical_json_bytes(item)
                if encoded in seen_enum:
                    raise ValueError(f"'enum' contains duplicate value: {item!r}.")
                seen_enum.add(encoded)

        if self.default is not None:
            if not _is_value_compatible_with_type(self.default, self.type):
                raise ValueError(
                    f"Default value {self.default!r} ({type(self.default).__name__}) "
                    f"does not match schema type {self.type!r}."
                )
            if self.enum is not None and not any(
                _canonical_json_bytes(self.default) == _canonical_json_bytes(e) for e in self.enum
            ):
                raise ValueError(f"Default value {self.default!r} must be one of enum {self.enum}.")

        return self

    def to_json_schema(self) -> dict[str, Any]:
        """Export a clean JSON Schema mapping using standard camelCase keywords."""
        data = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        if self.properties is not None:
            data["properties"] = {
                key: self.properties[key].to_json_schema() for key in sorted(self.properties)
            }
        if self.required is not None:
            data["required"] = sorted(self.required)
        if self.items is not None:
            data["items"] = self.items.to_json_schema()
        return data


class RequiredClause(BaseModel):
    """One branch of a JSON Schema ``anyOf`` conditional required constraint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    required: tuple[str, ...] = Field(min_length=1)

    @field_validator("required")
    @classmethod
    def _check_clause_required(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("anyOf branch 'required' contains duplicate parameter names.")
        for name in value:
            if not _PARAM_NAME_RE.match(name):
                raise ValueError(f"Parameter name {name!r} in anyOf.required must be snake_case.")
        return tuple(sorted(value))


class ToolInputSchema(BaseModel):
    """Canonical top-level JSON Schema object for a tool's arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    type: Literal["object"] = "object"
    properties: dict[str, ParameterSchema] = Field(default_factory=dict)
    required: tuple[str, ...] = ()
    any_of: tuple[RequiredClause, ...] | None = Field(default=None, alias="anyOf")
    additional_properties: bool = Field(default=False, alias="additionalProperties")

    @model_validator(mode="after")
    def _validate_properties_and_required(self) -> ToolInputSchema:
        for name in self.properties:
            if not _PARAM_NAME_RE.match(name):
                raise ValueError(f"Parameter name {name!r} must be lower snake_case.")
        if len(set(self.required)) != len(self.required):
            raise ValueError("input_schema.required contains duplicate parameter names.")
        unknown = sorted(set(self.required) - set(self.properties))
        if unknown:
            raise ValueError(f"input_schema.required references unknown properties: {unknown}.")
        if self.any_of is not None:
            if len(self.any_of) < 2:
                raise ValueError("input_schema.anyOf must contain at least 2 clauses.")
            for clause in self.any_of:
                unknown_clause = sorted(set(clause.required) - set(self.properties))
                if unknown_clause:
                    raise ValueError(
                        f"input_schema.anyOf references unknown properties: {unknown_clause}."
                    )
            sorted_clauses = tuple(sorted(self.any_of, key=lambda c: c.required))
            object.__setattr__(self, "any_of", sorted_clauses)
        return self

    def to_json_schema(self) -> dict[str, Any]:
        """Export a canonical JSON Schema object compatible with MCP inputSchema."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                key: self.properties[key].to_json_schema() for key in sorted(self.properties)
            },
            "required": sorted(self.required),
            "additionalProperties": self.additional_properties,
        }
        if self.any_of is not None:
            schema["anyOf"] = [{"required": list(clause.required)} for clause in self.any_of]
        return schema


def validate_value_against_parameter_schema(
    value: Any,
    schema: ParameterSchema,
    *,
    path: str,
    allow_null: bool = False,
) -> list[str]:
    """Validate one argument value against a ``ParameterSchema`` recursively.

    Enforces strict JSON types (distinguishing ``bool`` from ``int``), enums,
    regex patterns, ``date`` / timezone-aware ``date-time`` / ``email`` formats,
    numeric bounds, string lengths, array item bounds, and nested object
    ``required`` / ``additionalProperties`` invariants.
    """
    if value is None:
        return [] if allow_null else [f"argument {path!r} must not be null"]

    if not _is_value_compatible_with_type(value, schema.type):
        return [
            f"argument {path!r} expected JSON type {schema.type.value!r}, "
            f"got {type(value).__name__} ({value!r})"
        ]

    errors: list[str] = []
    if schema.enum is not None:
        encoded = _canonical_json_bytes(value)
        if not any(_canonical_json_bytes(option) == encoded for option in schema.enum):
            errors.append(
                f"argument {path!r} value {value!r} is not in allowed enum {list(schema.enum)}"
            )

    if schema.type is JsonSchemaType.STRING:
        if schema.min_length is not None and len(value) < schema.min_length:
            errors.append(f"argument {path!r} length {len(value)} < minLength {schema.min_length}")
        if schema.max_length is not None and len(value) > schema.max_length:
            errors.append(f"argument {path!r} length {len(value)} > maxLength {schema.max_length}")
        if schema.pattern is not None and re.search(schema.pattern, value) is None:
            errors.append(
                f"argument {path!r} value {value!r} does not match pattern {schema.pattern!r}"
            )
        if schema.format == "date":
            if not _DATE_RE.match(value):
                errors.append(
                    f"argument {path!r} value {value!r} is not a valid ISO date (YYYY-MM-DD)"
                )
            else:
                try:
                    date.fromisoformat(value)
                except ValueError:
                    errors.append(f"argument {path!r} value {value!r} is not a valid calendar date")
        elif schema.format == "date-time":
            if not _DATETIME_TZ_RE.match(value):
                errors.append(
                    f"argument {path!r} value {value!r} must be ISO 8601 date-time with timezone"
                )
            else:
                try:
                    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        errors.append(f"argument {path!r} value {value!r} must include timezone")
                except ValueError:
                    errors.append(
                        f"argument {path!r} value {value!r} is not a valid ISO 8601 date-time"
                    )
        elif schema.format == "email" and not _EMAIL_RE.match(value):
            errors.append(f"argument {path!r} value {value!r} is not a valid email address")

    elif schema.type in (JsonSchemaType.INTEGER, JsonSchemaType.NUMBER):
        if schema.minimum is not None and value < schema.minimum:
            errors.append(f"argument {path!r} value {value!r} < minimum {schema.minimum}")
        if schema.maximum is not None and value > schema.maximum:
            errors.append(f"argument {path!r} value {value!r} > maximum {schema.maximum}")

    elif schema.type is JsonSchemaType.ARRAY:
        if schema.min_items is not None and len(value) < schema.min_items:
            errors.append(f"argument {path!r} length {len(value)} < minItems {schema.min_items}")
        if schema.max_items is not None and len(value) > schema.max_items:
            errors.append(f"argument {path!r} length {len(value)} > maxItems {schema.max_items}")
        if schema.items is not None:
            for idx, item in enumerate(value):
                errors.extend(
                    validate_value_against_parameter_schema(
                        item, schema.items, path=f"{path}[{idx}]", allow_null=False
                    )
                )

    elif schema.type is JsonSchemaType.OBJECT and schema.properties is not None:
        if schema.required is not None:
            for req_key in schema.required:
                if req_key not in value or value[req_key] is None:
                    errors.append(f"argument {path!r} missing required nested property {req_key!r}")
        for key, item in value.items():
            if key not in schema.properties:
                if schema.additional_properties is False:
                    errors.append(f"argument {path!r} has unknown nested property {key!r}")
                continue
            errors.extend(
                validate_value_against_parameter_schema(
                    item, schema.properties[key], path=f"{path}.{key}", allow_null=False
                )
            )
    return errors


def validate_arguments_against_schema(
    tool: ToolDefinition,
    arguments: dict[str, Any],
    *,
    missing_arguments: tuple[str, ...] | list[str] = (),
    require_all_required: bool = False,
    enforce_any_of: bool = True,
    path_prefix: str = "expected_arguments",
) -> list[str]:
    """Validate a mapping of arguments against a tool's canonical ``input_schema``."""
    errors: list[str] = []
    schema = tool.input_schema
    props = schema.properties
    missing_set = set(missing_arguments)

    for key, value in arguments.items():
        if key not in props:
            if not schema.additional_properties:
                errors.append(
                    f"{path_prefix}.{key}: unknown argument for tool {tool.tool_id!r} "
                    f"(valid: {sorted(props)})"
                )
            continue
        if key in missing_set and value is not None:
            errors.append(
                f"{path_prefix}.{key}: field is listed in missing_arguments "
                "so its value must be null or omitted"
            )
            continue
        errors.extend(
            validate_value_against_parameter_schema(
                value,
                props[key],
                path=f"{path_prefix}.{key}",
                allow_null=key in missing_set,
            )
        )

    if require_all_required:
        for req in sorted(schema.required):
            if req not in arguments or arguments[req] is None:
                errors.append(f"{path_prefix}: missing required argument {req!r}")

    if enforce_any_of and schema.any_of is not None and not missing_set:
        satisfied = any(
            all(req in arguments and arguments[req] is not None for req in clause.required)
            for clause in schema.any_of
        )
        if not satisfied:
            options = " OR ".join(str(list(c.required)) for c in schema.any_of)
            errors.append(
                f"{path_prefix}: conditional requirement not satisfied for {tool.tool_id!r}; "
                f"expected at least one of {options}"
            )

    return errors


class NegativeExample(BaseModel):
    """Example utterance that should NOT select this tool, with rationale."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    better_tool_id: str | None = None

    @field_validator("text", "reason")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _validate_non_empty_text(value, "negative example text/reason")

    @field_validator("better_tool_id")
    @classmethod
    def _check_better_tool_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _TOOL_ID_RE.match(value):
            raise ValueError(f"Invalid better_tool_id {value!r}; expected 'domain.action'.")
        return value


class DomainDefinition(BaseModel):
    """Metadata describing one functional domain in the tool catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain_id: str
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)

    @field_validator("domain_id")
    @classmethod
    def _check_domain_id(cls, value: str) -> str:
        if not _DOMAIN_ID_RE.match(value):
            raise ValueError(f"Invalid domain_id {value!r}; expected lower snake_case.")
        return value

    @field_validator("display_name", "description")
    @classmethod
    def _check_non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value, "domain metadata")


class ToolDefinition(BaseModel):
    """Authoritative definition of a single tool in the ToolSelect catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str
    name: str = Field(min_length=1)
    domain: str
    version: str
    description: str = Field(min_length=10)
    operation: ToolOperation
    capabilities: tuple[str, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = Field(min_length=1)
    positive_examples: tuple[str, ...] = Field(min_length=2)
    negative_examples: tuple[NegativeExample, ...] = Field(min_length=2)
    confused_with: tuple[str, ...] = ()
    input_schema: ToolInputSchema
    risk_level: RiskLevel
    required_permissions: tuple[str, ...] = Field(min_length=1)
    confirmation_policy: ConfirmationPolicy
    availability: AvailabilityStatus = AvailabilityStatus.ACTIVE
    deprecation_note: str | None = None
    replacement_tool_id: str | None = None

    @field_validator("tool_id")
    @classmethod
    def _check_tool_id(cls, value: str) -> str:
        if not _TOOL_ID_RE.match(value):
            raise ValueError(
                f"Invalid tool_id {value!r}; expected '<domain>.<action>' in lower snake_case."
            )
        return value

    @field_validator("name", "description")
    @classmethod
    def _check_text_fields(cls, value: str) -> str:
        return _validate_non_empty_text(value, "tool name/description")

    @field_validator("domain")
    @classmethod
    def _check_domain(cls, value: str) -> str:
        if not _DOMAIN_ID_RE.match(value):
            raise ValueError(f"Invalid domain {value!r}; expected lower snake_case.")
        return value

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        if not _SEMVER_RE.match(value):
            raise ValueError(f"Invalid tool version {value!r}; expected MAJOR.MINOR.PATCH.")
        return value

    @field_validator("capabilities", "limitations", "positive_examples")
    @classmethod
    def _check_unique_text_tuples(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_unique_strings(value, "tool list field")

    @field_validator("required_permissions")
    @classmethod
    def _check_permissions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        result: list[str] = []
        for perm in value:
            if not _PERMISSION_RE.match(perm):
                raise ValueError(
                    f"Invalid permission {perm!r}; expected colon-delimited lowercase segments "
                    "(e.g. 'finance:invoices:read') with no wildcards."
                )
            if perm in seen:
                raise ValueError(f"Duplicate permission declared: {perm!r}.")
            seen.add(perm)
            result.append(perm)
        return tuple(sorted(result))

    @field_validator("confused_with")
    @classmethod
    def _check_confused_with(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for tid in value:
            if not _TOOL_ID_RE.match(tid):
                raise ValueError(f"Invalid confused_with tool_id {tid!r}.")
            if tid in seen:
                raise ValueError(f"Duplicate confused_with entry: {tid!r}.")
            seen.add(tid)
        return tuple(sorted(value))

    @field_validator("replacement_tool_id")
    @classmethod
    def _check_replacement_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _TOOL_ID_RE.match(value):
            raise ValueError(f"Invalid replacement_tool_id {value!r}.")
        return value

    @model_validator(mode="after")
    def _validate_tool_invariants(self) -> ToolDefinition:
        prefix, _, _ = self.tool_id.partition(".")
        if prefix != self.domain:
            raise ValueError(
                f"tool_id prefix {prefix!r} does not match domain {self.domain!r} "
                f"for {self.tool_id!r}."
            )

        if self.tool_id in self.confused_with:
            raise ValueError(f"Tool {self.tool_id!r} cannot list itself in confused_with.")

        neg_texts = [item.text.casefold() for item in self.negative_examples]
        if len(set(neg_texts)) != len(neg_texts):
            raise ValueError(f"Tool {self.tool_id!r} has duplicate negative_examples text.")

        pos_texts = {item.casefold() for item in self.positive_examples}
        overlap = pos_texts & set(neg_texts)
        if overlap:
            raise ValueError(
                f"Tool {self.tool_id!r} has overlapping positive and negative examples: "
                f"{sorted(overlap)}."
            )

        if self.operation is ToolOperation.READ:
            if self.risk_level is not RiskLevel.LOW:
                raise ValueError(
                    f"Read tool {self.tool_id!r} must have risk_level='low', "
                    f"got {self.risk_level!r}."
                )
            if self.confirmation_policy is not ConfirmationPolicy.NONE:
                raise ValueError(
                    f"Read tool {self.tool_id!r} must have confirmation_policy='none', "
                    f"got {self.confirmation_policy!r}."
                )

        if (
            self.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
            and self.confirmation_policy is not ConfirmationPolicy.REQUIRED
        ):
            raise ValueError(
                f"Tool {self.tool_id!r} with risk_level={self.risk_level!r} must set "
                f"confirmation_policy='required', got {self.confirmation_policy!r}."
            )

        if self.availability is AvailabilityStatus.DEPRECATED:
            has_note = bool(self.deprecation_note and self.deprecation_note.strip())
            if not has_note and self.replacement_tool_id is None:
                raise ValueError(
                    f"Deprecated tool {self.tool_id!r} must specify deprecation_note "
                    "or replacement_tool_id."
                )
        if self.replacement_tool_id == self.tool_id:
            raise ValueError(f"Tool {self.tool_id!r} cannot replace itself.")

        return self

    @property
    def action_name(self) -> str:
        """Return the action portion of ``<domain>.<action>``."""
        return self.tool_id.partition(".")[2]

    @property
    def required_parameters(self) -> tuple[str, ...]:
        """Derived sorted tuple of required argument names from input_schema."""
        return tuple(sorted(self.input_schema.required))

    @property
    def optional_parameters(self) -> tuple[str, ...]:
        """Derived sorted tuple of optional argument names from input_schema."""
        required_set = set(self.input_schema.required)
        return tuple(
            sorted(name for name in self.input_schema.properties if name not in required_set)
        )

    def to_mcp_tool(self) -> dict[str, Any]:
        """Export an MCP-compatible tool descriptor derived from the canonical schema."""
        return {
            "name": self.tool_id,
            "description": self.description,
            "inputSchema": self.input_schema.to_json_schema(),
        }

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable representation of this tool."""
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "domain": self.domain,
            "version": self.version,
            "description": self.description,
            "operation": self.operation.value,
            "capabilities": list(self.capabilities),
            "limitations": list(self.limitations),
            "positive_examples": list(self.positive_examples),
            "negative_examples": [ex.model_dump(mode="json") for ex in self.negative_examples],
            "confused_with": list(self.confused_with),
            "input_schema": self.input_schema.to_json_schema(),
            "risk_level": self.risk_level.value,
            "required_permissions": list(self.required_permissions),
            "confirmation_policy": self.confirmation_policy.value,
            "availability": self.availability.value,
            "deprecation_note": self.deprecation_note,
            "replacement_tool_id": self.replacement_tool_id,
        }


class ToolCatalog(BaseModel):
    """Immutable, validated, deterministically ordered collection of tools."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str
    catalog_id: str
    catalog_version: str
    description: str = Field(min_length=1)
    domains: tuple[DomainDefinition, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        if value not in SUPPORTED_CATALOG_SCHEMA_VERSIONS:
            supported = ", ".join(SUPPORTED_CATALOG_SCHEMA_VERSIONS)
            raise ValueError(
                f"Unsupported catalog schema_version {value!r}. Supported: {supported}."
            )
        return value

    @field_validator("catalog_id")
    @classmethod
    def _check_catalog_id(cls, value: str) -> str:
        if not _CATALOG_ID_RE.match(value):
            raise ValueError(f"Invalid catalog_id {value!r}.")
        return value

    @field_validator("catalog_version")
    @classmethod
    def _check_catalog_version(cls, value: str) -> str:
        if not _SEMVER_RE.match(value):
            raise ValueError(f"Invalid catalog_version {value!r}; expected MAJOR.MINOR.PATCH.")
        return value

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str) -> str:
        return _validate_non_empty_text(value, "catalog description")

    @model_validator(mode="after")
    def _validate_catalog_integrity(self) -> ToolCatalog:
        domain_ids = [d.domain_id for d in self.domains]
        if len(set(domain_ids)) != len(domain_ids):
            duplicates = sorted({d for d in domain_ids if domain_ids.count(d) > 1})
            raise ValueError(f"Duplicate domain_id entries found: {duplicates}.")
        known_domains = set(domain_ids)

        tool_ids = [t.tool_id for t in self.tools]
        if len(set(tool_ids)) != len(tool_ids):
            duplicates = sorted({tid for tid in tool_ids if tool_ids.count(tid) > 1})
            raise ValueError(f"Duplicate tool_id entries found: {duplicates}.")
        known_tools = set(tool_ids)

        for tool in self.tools:
            if tool.domain not in known_domains:
                raise ValueError(
                    f"Tool {tool.tool_id!r} references undefined domain {tool.domain!r}."
                )
            for other in tool.confused_with:
                if other not in known_tools:
                    raise ValueError(
                        f"Tool {tool.tool_id!r} lists unknown confused_with tool {other!r}."
                    )
            if tool.replacement_tool_id is not None and tool.replacement_tool_id not in known_tools:
                raise ValueError(
                    f"Tool {tool.tool_id!r} references unknown replacement_tool_id "
                    f"{tool.replacement_tool_id!r}."
                )
            for neg in tool.negative_examples:
                if neg.better_tool_id is not None:
                    if neg.better_tool_id == tool.tool_id:
                        raise ValueError(
                            f"Tool {tool.tool_id!r} negative example cannot point to itself."
                        )
                    if neg.better_tool_id not in known_tools:
                        raise ValueError(
                            f"Tool {tool.tool_id!r} negative example references unknown "
                            f"better_tool_id {neg.better_tool_id!r}."
                        )

        # Enforce canonical deterministic ordering by domain_id / tool_id.
        sorted_domains = tuple(sorted(self.domains, key=lambda d: d.domain_id))
        sorted_tools = tuple(sorted(self.tools, key=lambda t: t.tool_id))
        object.__setattr__(self, "domains", sorted_domains)
        object.__setattr__(self, "tools", sorted_tools)
        return self

    @property
    def tool_ids(self) -> tuple[str, ...]:
        """Deterministically ordered tuple of all tool IDs."""
        return tuple(tool.tool_id for tool in self.tools)

    def has_tool(self, tool_id: str) -> bool:
        return any(tool.tool_id == tool_id for tool in self.tools)

    def find_tool(self, tool_id: str) -> ToolDefinition | None:
        for tool in self.tools:
            if tool.tool_id == tool_id:
                return tool
        return None

    def get_tool(self, tool_id: str) -> ToolDefinition:
        tool = self.find_tool(tool_id)
        if tool is None:
            raise KeyError(f"Tool not found in catalog {self.catalog_id!r}: {tool_id!r}")
        return tool

    def filter_tools(
        self,
        *,
        domain: str | None = None,
        risk_level: RiskLevel | str | None = None,
        availability: AvailabilityStatus | str | None = None,
        operation: ToolOperation | str | None = None,
        confirmation_policy: ConfirmationPolicy | str | None = None,
        permission: str | None = None,
    ) -> tuple[ToolDefinition, ...]:
        """Return deterministically ordered tools matching all supplied filters."""
        risk_filter = RiskLevel(risk_level) if isinstance(risk_level, str) else risk_level
        avail_filter = (
            AvailabilityStatus(availability) if isinstance(availability, str) else availability
        )
        op_filter = ToolOperation(operation) if isinstance(operation, str) else operation
        conf_filter = (
            ConfirmationPolicy(confirmation_policy)
            if isinstance(confirmation_policy, str)
            else confirmation_policy
        )

        matches: list[ToolDefinition] = []
        for tool in self.tools:
            if domain is not None and tool.domain != domain:
                continue
            if risk_filter is not None and tool.risk_level is not risk_filter:
                continue
            if avail_filter is not None and tool.availability is not avail_filter:
                continue
            if op_filter is not None and tool.operation is not op_filter:
                continue
            if conf_filter is not None and tool.confirmation_policy is not conf_filter:
                continue
            if permission is not None and permission not in tool.required_permissions:
                continue
            matches.append(tool)
        return tuple(matches)

    def domain_counts(self) -> dict[str, int]:
        """Count tools per domain in sorted domain order."""
        counts = {d.domain_id: 0 for d in self.domains}
        for tool in self.tools:
            counts[tool.domain] += 1
        return counts

    def risk_counts(self) -> dict[str, int]:
        """Count tools per risk tier in canonical enum order."""
        counts = {level.value: 0 for level in RiskLevel}
        for tool in self.tools:
            counts[tool.risk_level.value] += 1
        return counts

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return a canonical, key-sorted dictionary representation."""
        return {
            "schema_version": self.schema_version,
            "catalog_id": self.catalog_id,
            "catalog_version": self.catalog_version,
            "description": self.description,
            "domains": [d.model_dump(mode="json") for d in self.domains],
            "tools": [t.to_canonical_dict() for t in self.tools],
        }

    def content_hash(self) -> str:
        """Compute a deterministic SHA-256 hex digest of the canonical catalog."""
        return hashlib.sha256(_canonical_json_bytes(self.to_canonical_dict())).hexdigest()

    def to_mcp_tools(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        """Export MCP-compatible tool descriptors from the canonical catalog."""
        return [
            tool.to_mcp_tool()
            for tool in self.tools
            if not active_only or tool.availability is AvailabilityStatus.ACTIVE
        ]


def load_catalog(path: str | Path) -> ToolCatalog:
    """Load and strictly validate a canonical JSON tool catalog file.

    Raises:
        CatalogError: If the file is missing, unreadable, malformed JSON, not a
            JSON object at the root, or fails schema/invariant validation.
    """
    catalog_path = Path(path)
    if not catalog_path.is_file():
        raise CatalogError(f"Tool catalog file not found: {catalog_path}")

    try:
        raw_text = catalog_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogError(f"Failed to read tool catalog {catalog_path}: {exc}") from exc

    try:
        parsed: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CatalogError(f"Invalid JSON in tool catalog {catalog_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise CatalogError(
            f"Tool catalog root in {catalog_path} must be a JSON object, "
            f"got {type(parsed).__name__}."
        )

    try:
        return ToolCatalog.model_validate(parsed)
    except ValidationError as exc:
        raise CatalogError(f"Tool catalog validation failed for {catalog_path}:\n{exc}") from exc


DEFAULT_CATALOG_FILENAME: Final[str] = "tools_v2.json"
HISTORICAL_V1_CATALOG_FILENAME: Final[str] = "tools_v1.json"


@contextmanager
def resolve_default_catalog_path(
    repo_candidate: str | Path | None = None,
    *,
    filename: str = DEFAULT_CATALOG_FILENAME,
) -> Iterator[tuple[Path, str]]:
    """Resolve a tool catalog path without requiring the repo cwd.

    Resolution order:
    1. Explicit ``repo_candidate`` on disk (or ``catalog/<filename>``) (``"filesystem"``).
    2. Packaged copy shipped inside the ``toolselect`` wheel via
       ``importlib.resources`` (``"bundled_resource"``).
    3. Editable-checkout fallback relative to this module file
       (``"source_checkout"``).
    """
    candidate = Path(repo_candidate) if repo_candidate is not None else Path("catalog") / filename
    if candidate.is_file():
        yield candidate, "filesystem"
        return

    resource = importlib.resources.files("toolselect").joinpath("resources", filename)
    if resource.is_file():
        with importlib.resources.as_file(resource) as resolved_path:
            yield resolved_path, "bundled_resource"
        return

    source_fallback = Path(__file__).resolve().parents[2] / "catalog" / filename
    if source_fallback.is_file():
        yield source_fallback, "source_checkout"
        return

    raise CatalogError(
        f"Default tool catalog not found at {candidate}, no bundled package "
        f"resource 'toolselect/resources/{filename}', and no "
        f"source checkout copy at {source_fallback}."
    )


def load_bundled_catalog(filename: str = DEFAULT_CATALOG_FILENAME) -> ToolCatalog:
    """Load the requested catalog bundled in the wheel or source checkout.

    Defaults to the current authoritative catalog (``tools_v2.json``). Pass
    ``filename="tools_v1.json"`` to load the preserved historical v1 catalog.
    """
    with resolve_default_catalog_path(
        Path("__nonexistent__") / filename,
        filename=filename,
    ) as (path, _):
        return load_catalog(path)
