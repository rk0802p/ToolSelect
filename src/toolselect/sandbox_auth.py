"""Server-side authorization and bound two-step confirmation layer (Phase 12).

Security invariants:
- Authorization is evaluated exclusively server-side against ``ActorContext`` and the
  authoritative ``ToolCatalog`` metadata (``risk_level``, ``required_permissions``,
  ``confirmation_policy``, ``availability``).
- High classifier confidence, retrieval scores, schema validity, or client-provided
  authorization flags NEVER grant permission to execute.
- Dynamic overlay tools without an explicitly registered approved handler are denied
  with ``UNSUPPORTED_EXECUTION``.
- Confirmation requests are cryptographically bound to tool ID, normalized payload hash,
  actor ID, sandbox ID, catalog version, policy version, expiration, and unique ID.
- Confirmation consumption is atomic inside the execution transaction so replays and
  concurrent double-spends are rejected.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Any, Final

from toolselect.catalog import AvailabilityStatus, ConfirmationPolicy, ToolDefinition
from toolselect.execution_types import (
    POLICY_VERSION,
    ActorContext,
    AuthDecision,
    ConfirmationRequest,
    ExecutionStatus,
    format_utc,
    parse_utc,
    redact_arguments,
)

DEFAULT_CONFIRMATION_TTL_SECONDS: Final[int] = 300
_LOCAL_BINDING_SECRET: Final[bytes] = b"toolselect-phase12-synthetic-sandbox-binding-v1"


def compute_confirmation_binding_digest(
    *,
    confirmation_id: str,
    tool_id: str,
    payload_hash: str,
    actor_id: str,
    sandbox_id: str,
    catalog_version: str,
    policy_version: str,
    expires_at: str,
    binding_secret: bytes | None = None,
) -> str:
    """Compute HMAC-SHA256 digest binding a confirmation to exact execution context."""
    canonical = json.dumps(
        {
            "confirmation_id": confirmation_id,
            "tool_id": tool_id,
            "payload_hash": payload_hash,
            "actor_id": actor_id,
            "sandbox_id": sandbox_id,
            "catalog_version": catalog_version,
            "policy_version": policy_version,
            "expires_at": expires_at,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    secret = _LOCAL_BINDING_SECRET if binding_secret is None else binding_secret
    return hmac.new(secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def authorize_execution(
    tool: ToolDefinition | None,
    actor: ActorContext,
    *,
    has_approved_handler: bool,
    validation_valid: bool,
    policy_version: str = POLICY_VERSION,
    expected_sandbox_id: str | None = None,
) -> AuthDecision:
    """Evaluate server-side authorization strictly from catalog & actor context."""
    if not actor.is_active:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.PERMISSION_DENIED,
            reason_code="inactive_actor",
            reason=f"Actor '{actor.actor_id}' is inactive and cannot execute tools.",
            policy_version=policy_version,
        )

    if expected_sandbox_id is not None and actor.sandbox_id != expected_sandbox_id:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.PERMISSION_DENIED,
            reason_code="sandbox_scope_mismatch",
            reason=(
                f"Actor sandbox '{actor.sandbox_id}' does not match target sandbox "
                f"'{expected_sandbox_id}'."
            ),
            policy_version=policy_version,
        )

    if tool is None:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.UNSUPPORTED_EXECUTION,
            reason_code="unknown_tool",
            reason="Requested tool is not registered in the authoritative catalog.",
            policy_version=policy_version,
        )

    if tool.availability != AvailabilityStatus.ACTIVE:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.UNSUPPORTED_EXECUTION,
            reason_code="tool_inactive",
            reason=f"Tool '{tool.tool_id}' is not active (availability={tool.availability.value}).",
            risk_level=tool.risk_level.value,
            policy_version=policy_version,
        )

    if not has_approved_handler:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.UNSUPPORTED_EXECUTION,
            reason_code="no_approved_handler",
            reason=(
                f"Tool '{tool.tool_id}' has no explicitly registered approved sandbox handler."
            ),
            risk_level=tool.risk_level.value,
            policy_version=policy_version,
        )

    required_perms = list(tool.required_permissions)
    granted = actor.effective_permissions()
    missing = sorted(p for p in required_perms if p not in granted)
    confirmation_required = tool.confirmation_policy == ConfirmationPolicy.REQUIRED

    if missing:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.PERMISSION_DENIED,
            reason_code="missing_permissions",
            reason=(
                f"Actor '{actor.actor_id}' (role={actor.role}) lacks required permissions: "
                f"{', '.join(missing)}."
            ),
            required_permissions=required_perms,
            missing_permissions=missing,
            confirmation_required=confirmation_required,
            risk_level=tool.risk_level.value,
            policy_version=policy_version,
        )

    if not validation_valid:
        return AuthDecision(
            allowed=False,
            status=ExecutionStatus.VALIDATION_FAILURE,
            reason_code="schema_validation_failed",
            reason="Arguments failed strict catalog schema validation.",
            required_permissions=required_perms,
            missing_permissions=[],
            confirmation_required=confirmation_required,
            risk_level=tool.risk_level.value,
            policy_version=policy_version,
        )

    return AuthDecision(
        allowed=True,
        status=ExecutionStatus.SUCCESS,
        reason_code="authorized",
        reason="Actor satisfies required catalog permissions and scope.",
        required_permissions=required_perms,
        missing_permissions=[],
        confirmation_required=confirmation_required,
        risk_level=tool.risk_level.value,
        policy_version=policy_version,
    )


def create_confirmation_request(
    conn: sqlite3.Connection,
    *,
    tool: ToolDefinition,
    validated_arguments: dict[str, Any],
    payload_hash: str,
    actor: ActorContext,
    catalog_version: str,
    policy_version: str = POLICY_VERSION,
    now_utc: datetime,
    ttl_seconds: int = DEFAULT_CONFIRMATION_TTL_SECONDS,
    binding_secret: bytes | None = None,
) -> ConfirmationRequest:
    """Persist a bound confirmation request in SQLite and return its typed contract."""
    confirmation_id = f"cnf_{uuid.uuid4().hex[:16]}"
    created_at = format_utc(now_utc)
    expires_at = format_utc(now_utc + timedelta(seconds=ttl_seconds))
    binding_digest = compute_confirmation_binding_digest(
        confirmation_id=confirmation_id,
        tool_id=tool.tool_id,
        payload_hash=payload_hash,
        actor_id=actor.actor_id,
        sandbox_id=actor.sandbox_id,
        catalog_version=catalog_version,
        policy_version=policy_version,
        expires_at=expires_at,
        binding_secret=binding_secret,
    )
    redacted = redact_arguments(validated_arguments)
    summary = (
        f"Confirm execution of {tool.tool_id} (risk={tool.risk_level.value}) "
        f"in {actor.sandbox_id} by {actor.actor_id}."
    )
    conn.execute(
        """
        INSERT INTO confirmation_requests (
            confirmation_id, sandbox_id, actor_id, tool_id, payload_hash,
            catalog_version, policy_version, binding_digest, status, summary,
            redacted_arguments_json, created_at, expires_at, consumed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            confirmation_id,
            actor.sandbox_id,
            actor.actor_id,
            tool.tool_id,
            payload_hash,
            catalog_version,
            policy_version,
            binding_digest,
            "pending",
            summary,
            json.dumps(redacted, sort_keys=True),
            created_at,
            expires_at,
        ),
    )
    return ConfirmationRequest(
        confirmation_id=confirmation_id,
        tool_id=tool.tool_id,
        payload_hash=payload_hash,
        actor_id=actor.actor_id,
        sandbox_id=actor.sandbox_id,
        catalog_version=catalog_version,
        policy_version=policy_version,
        binding_digest=binding_digest,
        status="pending",
        created_at=created_at,
        expires_at=expires_at,
        summary=summary,
        redacted_arguments=redacted if isinstance(redacted, dict) else {},
    )


def verify_and_consume_confirmation(
    conn: sqlite3.Connection,
    *,
    confirmation_id: str,
    tool_id: str,
    payload_hash: str,
    actor: ActorContext,
    catalog_version: str,
    policy_version: str = POLICY_VERSION,
    now_utc: datetime,
    binding_secret: bytes | None = None,
) -> tuple[bool, ExecutionStatus, str, str]:
    """Verify exact binding and atomically consume confirmation inside an active transaction.

    Returns ``(ok, status, error_code, message)``.
    """
    row = conn.execute(
        """
        SELECT confirmation_id, sandbox_id, actor_id, tool_id, payload_hash,
               catalog_version, policy_version, binding_digest, status, expires_at
        FROM confirmation_requests
        WHERE confirmation_id = ?
        """,
        (confirmation_id,),
    ).fetchone()

    if row is None:
        return (
            False,
            ExecutionStatus.CONFIRMATION_INVALID,
            "confirmation_not_found",
            f"Confirmation '{confirmation_id}' was not found.",
        )

    if row["status"] != "pending":
        return (
            False,
            ExecutionStatus.CONFIRMATION_INVALID,
            "confirmation_already_consumed",
            f"Confirmation '{confirmation_id}' is no longer pending (status={row['status']}).",
        )

    expires_at = parse_utc(row["expires_at"])
    if now_utc >= expires_at:
        conn.execute(
            "UPDATE confirmation_requests SET status = 'expired' WHERE confirmation_id = ?",
            (confirmation_id,),
        )
        return (
            False,
            ExecutionStatus.CONFIRMATION_EXPIRED,
            "confirmation_expired",
            f"Confirmation '{confirmation_id}' expired at {row['expires_at']}.",
        )

    # Strict binding checks (constant-time digest comparison after field checks)
    checks = [
        (row["sandbox_id"] == actor.sandbox_id, "sandbox_mismatch"),
        (row["actor_id"] == actor.actor_id, "actor_mismatch"),
        (row["tool_id"] == tool_id, "tool_mismatch"),
        (row["payload_hash"] == payload_hash, "payload_mismatch"),
        (row["catalog_version"] == catalog_version, "catalog_version_mismatch"),
        (row["policy_version"] == policy_version, "policy_version_mismatch"),
    ]
    for ok, code in checks:
        if not ok:
            return (
                False,
                ExecutionStatus.CONFIRMATION_INVALID,
                code,
                f"Confirmation '{confirmation_id}' does not match this execution ({code}).",
            )

    expected_digest = compute_confirmation_binding_digest(
        confirmation_id=row["confirmation_id"],
        tool_id=row["tool_id"],
        payload_hash=row["payload_hash"],
        actor_id=row["actor_id"],
        sandbox_id=row["sandbox_id"],
        catalog_version=row["catalog_version"],
        policy_version=row["policy_version"],
        expires_at=row["expires_at"],
        binding_secret=binding_secret,
    )
    if not hmac.compare_digest(expected_digest, row["binding_digest"]):
        return (
            False,
            ExecutionStatus.CONFIRMATION_INVALID,
            "binding_digest_mismatch",
            f"Confirmation '{confirmation_id}' failed integrity verification.",
        )

    cursor = conn.execute(
        """
        UPDATE confirmation_requests
        SET status = 'consumed', consumed_at = ?
        WHERE confirmation_id = ? AND status = 'pending'
        """,
        (format_utc(now_utc), confirmation_id),
    )
    if cursor.rowcount != 1:
        return (
            False,
            ExecutionStatus.CONFIRMATION_INVALID,
            "confirmation_race_conflict",
            f"Confirmation '{confirmation_id}' was already consumed concurrently.",
        )

    return (True, ExecutionStatus.SUCCESS, "confirmed", "Confirmation verified and consumed.")
