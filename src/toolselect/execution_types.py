"""Typed contracts, RBAC definitions, payload hashing, and redaction helpers (Phase 12).

Design invariants:
- Model predictions, retrieval scores, and schema validity NEVER authorize execution.
- All execution outcomes use explicit typed ``ExecutionStatus`` codes.
- Client-provided authorization flags are never trusted.
- Sensitive fields are deterministically redacted before audit storage or external output.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

POLICY_VERSION: Final[str] = "1.0.0"

_SENSITIVE_KEY_SUBSTRINGS: Final[tuple[str, ...]] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "card_number",
    "cvv",
    "ssn",
    "private_key",
)

_CARD_LIKE_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_BEARER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(bearer|token|api[_\-]?key)\s*[:=]\s*[^\s,;\"']+"
)


class ExecutionStatus(StrEnum):
    """Explicit structured outcomes for sandbox planning and execution."""

    SUCCESS = "success"
    DRY_RUN_PREVIEW = "dry_run_preview"
    VALIDATION_FAILURE = "validation_failure"
    PERMISSION_DENIED = "permission_denied"
    CONFIRMATION_REQUIRED = "confirmation_required"
    CONFIRMATION_EXPIRED = "confirmation_expired"
    CONFIRMATION_INVALID = "confirmation_invalid"
    RESOURCE_NOT_FOUND = "resource_not_found"
    RESOURCE_CONFLICT = "resource_conflict"
    BUSINESS_RULE_VIOLATION = "business_rule_violation"
    UNSUPPORTED_EXECUTION = "unsupported_execution"
    ABSTAINED = "abstained"
    NEEDS_ARGUMENTS = "needs_arguments"
    INTERNAL_ERROR = "internal_error"


# Synthetic enterprise RBAC role -> granted catalog permissions.
ROLE_PERMISSIONS: Final[dict[str, frozenset[str]]] = {
    "admin": frozenset(
        {
            "commerce:orders:read",
            "commerce:orders:cancel",
            "commerce:inventory:read",
            "commerce:refunds:request",
            "communication:messages:read",
            "communication:emails:draft",
            "communication:emails:send",
            "communication:internal:send",
            "communication:notifications:schedule",
            "documents:read",
            "documents:write",
            "documents:archive",
            "finance:invoices:read",
            "finance:invoices:write",
            "finance:payments:read",
            "finance:disputes:write",
            "projects:tasks:read",
            "projects:tasks:write",
            "projects:tasks:assign",
            "projects:sprints:read",
            "support:tickets:read",
            "support:tickets:write",
            "support:tickets:escalate",
        }
    ),
    "operator": frozenset(
        {
            "commerce:orders:read",
            "commerce:orders:cancel",
            "commerce:inventory:read",
            "commerce:refunds:request",
            "communication:messages:read",
            "communication:emails:draft",
            "communication:emails:send",
            "communication:internal:send",
            "communication:notifications:schedule",
            "documents:read",
            "documents:write",
            "finance:invoices:read",
            "finance:payments:read",
            "projects:tasks:read",
            "projects:tasks:write",
            "projects:tasks:assign",
            "projects:sprints:read",
            "support:tickets:read",
            "support:tickets:write",
            "support:tickets:escalate",
        }
    ),
    "finance_analyst": frozenset(
        {
            "finance:invoices:read",
            "finance:invoices:write",
            "finance:payments:read",
            "finance:disputes:write",
            "documents:read",
            "communication:messages:read",
        }
    ),
    "commerce_agent": frozenset(
        {
            "commerce:orders:read",
            "commerce:orders:cancel",
            "commerce:inventory:read",
            "commerce:refunds:request",
            "support:tickets:read",
            "support:tickets:write",
            "communication:emails:draft",
        }
    ),
    "support_agent": frozenset(
        {
            "support:tickets:read",
            "support:tickets:write",
            "support:tickets:escalate",
            "commerce:orders:read",
            "commerce:inventory:read",
            "documents:read",
            "communication:internal:send",
            "communication:emails:draft",
        }
    ),
    "project_manager": frozenset(
        {
            "projects:tasks:read",
            "projects:tasks:write",
            "projects:tasks:assign",
            "projects:sprints:read",
            "documents:read",
            "documents:write",
            "communication:internal:send",
            "communication:notifications:schedule",
        }
    ),
    "comms_agent": frozenset(
        {
            "communication:messages:read",
            "communication:emails:draft",
            "communication:emails:send",
            "communication:internal:send",
            "communication:notifications:schedule",
        }
    ),
    "docs_editor": frozenset(
        {
            "documents:read",
            "documents:write",
            "documents:archive",
        }
    ),
    "viewer": frozenset(
        {
            "commerce:orders:read",
            "commerce:inventory:read",
            "communication:messages:read",
            "documents:read",
            "finance:invoices:read",
            "finance:payments:read",
            "projects:tasks:read",
            "projects:sprints:read",
            "support:tickets:read",
        }
    ),
    "restricted": frozenset(),
}


class ActorContext(BaseModel):
    """Server-side authenticated caller context within a sandbox tenant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    actor_id: str
    role: str
    sandbox_id: str = "sandbox_acme"
    permissions: frozenset[str] = Field(default_factory=frozenset)
    is_active: bool = True

    def effective_permissions(self) -> frozenset[str]:
        """Return the union of explicit grants and canonical role permissions."""
        role_perms = ROLE_PERMISSIONS.get(self.role, frozenset())
        return role_perms | self.permissions

    @classmethod
    def for_role(
        cls,
        actor_id: str,
        role: str,
        *,
        sandbox_id: str = "sandbox_acme",
        extra_permissions: set[str] | frozenset[str] | None = None,
        is_active: bool = True,
    ) -> ActorContext:
        return cls(
            actor_id=actor_id,
            role=role,
            sandbox_id=sandbox_id,
            permissions=frozenset(extra_permissions or ()),
            is_active=is_active,
        )


class AuthDecision(BaseModel):
    """Outcome of the server-side authorization layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    status: ExecutionStatus
    reason_code: str
    reason: str
    required_permissions: list[str] = Field(default_factory=list)
    missing_permissions: list[str] = Field(default_factory=list)
    confirmation_required: bool = False
    risk_level: str | None = None
    policy_version: str = POLICY_VERSION


class ConfirmationRequest(BaseModel):
    """Bound two-step confirmation artifact persisted in SQLite."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    confirmation_id: str
    tool_id: str
    payload_hash: str
    actor_id: str
    sandbox_id: str
    catalog_version: str
    policy_version: str
    binding_digest: str
    status: str
    created_at: str
    expires_at: str
    summary: str
    redacted_arguments: dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    """Validated, authorization-checked plan prior to execution or dry-run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correlation_id: str
    tool_id: str
    sandbox_id: str
    actor_id: str
    catalog_version: str
    policy_version: str
    validated_arguments: dict[str, Any] = Field(default_factory=dict)
    payload_hash: str
    validation_valid: bool
    validation_issues: list[dict[str, Any]] = Field(default_factory=list)
    auth: AuthDecision
    expected_affected_entities: list[str] = Field(default_factory=list)
    expected_side_effects: list[str] = Field(default_factory=list)
    confirmation_required: bool = False
    eligible_for_execution: bool = False
    execution_authorized: bool = False


class ExecutionResult(BaseModel):
    """Typed result returned by ``SandboxExecutor``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ExecutionStatus
    correlation_id: str
    tool_id: str | None = None
    sandbox_id: str
    actor_id: str
    catalog_version: str
    policy_version: str = POLICY_VERSION
    dry_run: bool = False
    idempotency_key: str | None = None
    idempotent_replay: bool = False
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    affected_count: int = 0
    affected_entities: list[str] = Field(default_factory=list)
    side_effects: list[str] = Field(default_factory=list)
    validation_issues: list[dict[str, Any]] = Field(default_factory=list)
    permission_decision: str
    confirmation_status: str = "not_required"
    confirmation_request: ConfirmationRequest | None = None
    error_code: str | None = None
    duration_ms: float = 0.0
    timestamp: str
    execution_authorized: bool = False


class AuditRecord(BaseModel):
    """Persistent operational audit record for every execution/rejection event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    audit_id: str
    correlation_id: str
    sandbox_id: str
    actor_id: str
    tool_id: str | None = None
    dry_run: bool
    idempotency_key: str | None = None
    idempotent_replay: bool
    redacted_arguments: dict[str, Any]
    payload_hash: str | None = None
    permission_decision: str
    confirmation_status: str
    execution_status: str
    error_code: str | None = None
    affected_count: int
    affected_entities: list[str]
    duration_ms: float
    created_at: str


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(UTC)


def format_utc(dt: datetime) -> str:
    """Serialize datetime as canonical ISO-8601 UTC string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string into timezone-aware UTC datetime."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def canonical_json(payload: Any) -> str:
    """Serialize payload deterministically for hashing and idempotency checks."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_payload_hash(payload: Any) -> str:
    """Return SHA-256 hex digest of canonically serialized payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _redact_string(value: str, *, max_len: int = 160) -> str:
    redacted = _BEARER_RE.sub(r"\1=[REDACTED]", value)
    redacted = _CARD_LIKE_RE.sub("[REDACTED_NUMBER]", redacted)
    if len(redacted) > max_len:
        return redacted[:max_len] + f"...[truncated:{len(redacted)}]"
    return redacted


def redact_arguments(value: Any, *, _key: str | None = None, max_len: int = 160) -> Any:
    """Recursively redact sensitive fields and truncate long free text for audit logs."""
    if _key is not None:
        lowered = _key.lower()
        if any(sub in lowered for sub in _SENSITIVE_KEY_SUBSTRINGS):
            return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact_arguments(v, _key=str(k), max_len=max_len) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_arguments(item, _key=_key, max_len=max_len) for item in value]
    if isinstance(value, str):
        if _key and _key.lower() in {"body", "note", "description", "message"}:
            redacted = _redact_string(value, max_len=80)
            return redacted
        return _redact_string(value, max_len=max_len)
    return value
