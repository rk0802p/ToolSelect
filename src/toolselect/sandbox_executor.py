"""Sandbox execution orchestrator: planning, dry-run, idempotency, audit & pipeline integration.

Maintains strict separation between:
1. Proposed tool (``ToolProposal`` from Phases 9-11)
2. Validated tool proposal (Phase 11 strict schema validation)
3. Execution-eligible request (``ExecutionPlan``)
4. Explicitly authorized execution (server-side RBAC + bound confirmation)
5. Completed audited execution result (``ExecutionResult`` + ``AuditRecord``)
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from typing import Any

from toolselect.catalog import ToolCatalog, ToolDefinition
from toolselect.execution_types import (
    POLICY_VERSION,
    ActorContext,
    AuditRecord,
    ExecutionPlan,
    ExecutionResult,
    ExecutionStatus,
    canonical_payload_hash,
    format_utc,
    redact_arguments,
    utc_now,
)
from toolselect.pipeline import ToolProposal
from toolselect.policy import DecisionType
from toolselect.sandbox_auth import (
    DEFAULT_CONFIRMATION_TTL_SECONDS,
    authorize_execution,
    create_confirmation_request,
    verify_and_consume_confirmation,
)
from toolselect.sandbox_db import SandboxDatabase
from toolselect.sandbox_handlers import APPROVED_HANDLERS, HandlerFunc
from toolselect.validation import validate_arguments_against_schema


class SandboxExecutor:
    """Executes validated, authorized tool calls inside an isolated SQLite sandbox."""

    def __init__(
        self,
        db: SandboxDatabase,
        catalog: ToolCatalog,
        *,
        policy_version: str = POLICY_VERSION,
        confirmation_ttl_seconds: int = DEFAULT_CONFIRMATION_TTL_SECONDS,
        binding_secret: bytes | None = None,
        handlers: dict[str, HandlerFunc] | None = None,
    ) -> None:
        self.db = db
        self.catalog = catalog
        self.policy_version = policy_version
        self.confirmation_ttl_seconds = confirmation_ttl_seconds
        self._binding_secret = binding_secret
        self._handlers = APPROVED_HANDLERS if handlers is None else handlers
        self._tools_by_id: dict[str, ToolDefinition] = {t.tool_id: t for t in catalog.tools}

    def _get_tool(self, tool_id: str) -> ToolDefinition | None:
        return self._tools_by_id.get(tool_id)

    def _record_audit(
        self,
        result: ExecutionResult,
        arguments: dict[str, Any] | None,
        payload_hash: str | None,
    ) -> None:
        audit_id = f"aud_{uuid.uuid4().hex[:16]}"
        redacted = redact_arguments(arguments) if isinstance(arguments, dict) else {}
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO execution_audit_log (
                    audit_id, correlation_id, sandbox_id, actor_id, tool_id, dry_run,
                    idempotency_key, idempotent_replay, redacted_arguments_json, payload_hash,
                    permission_decision, confirmation_status, execution_status, error_code,
                    affected_count, affected_entities_json, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    result.correlation_id,
                    result.sandbox_id,
                    result.actor_id,
                    result.tool_id,
                    1 if result.dry_run else 0,
                    result.idempotency_key,
                    1 if result.idempotent_replay else 0,
                    json.dumps(redacted, sort_keys=True),
                    payload_hash,
                    result.permission_decision,
                    result.confirmation_status,
                    result.status.value,
                    result.error_code,
                    result.affected_count,
                    json.dumps(result.affected_entities),
                    round(result.duration_ms, 4),
                    result.timestamp,
                ),
            )

    def _finalize(
        self,
        result: ExecutionResult,
        arguments: dict[str, Any] | None,
        payload_hash: str | None,
        *,
        record_audit: bool = True,
    ) -> ExecutionResult:
        if record_audit:
            self._record_audit(result, arguments, payload_hash)
        return result

    def create_execution_plan(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        actor: ActorContext,
        *,
        correlation_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> ExecutionPlan:
        """Validate arguments, evaluate server-side authorization, and preview side effects."""
        corr_id = correlation_id or f"req_{uuid.uuid4().hex[:12]}"
        now = now_utc or utc_now()
        tool = self._get_tool(tool_id)
        has_handler = tool_id in self._handlers

        if tool is not None:
            validation = validate_arguments_against_schema(tool, arguments)
            val_valid = validation.is_valid
            val_issues = [i.model_dump() for i in validation.issues]
        else:
            val_valid = False
            val_issues = [
                {
                    "path": "$",
                    "code": "unknown_tool",
                    "message": f"Tool '{tool_id}' is not in catalog.",
                    "severity": "error",
                }
            ]

        auth = authorize_execution(
            tool,
            actor,
            has_approved_handler=has_handler,
            validation_valid=val_valid,
            policy_version=self.policy_version,
            expected_sandbox_id=actor.sandbox_id,
        )
        payload_hash = (
            canonical_payload_hash(arguments)
            if isinstance(arguments, dict)
            else canonical_payload_hash(str(arguments))
        )

        entities: list[str] = []
        side_effects: list[str] = []
        if auth.allowed and tool is not None and has_handler:
            with self.db.read() as conn:
                preview = self._handlers[tool_id](
                    conn, actor.sandbox_id, actor, arguments, True, now
                )
                entities = preview.affected_entities
                side_effects = preview.side_effects

        return ExecutionPlan(
            correlation_id=corr_id,
            tool_id=tool_id,
            sandbox_id=actor.sandbox_id,
            actor_id=actor.actor_id,
            catalog_version=self.catalog.catalog_version,
            policy_version=self.policy_version,
            validated_arguments=arguments if val_valid and isinstance(arguments, dict) else {},
            payload_hash=payload_hash,
            validation_valid=val_valid,
            validation_issues=val_issues,
            auth=auth,
            expected_affected_entities=entities,
            expected_side_effects=side_effects,
            confirmation_required=auth.confirmation_required,
            eligible_for_execution=auth.allowed,
            execution_authorized=False,
        )

    def execute_tool(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        actor: ActorContext,
        *,
        dry_run: bool = False,
        confirmation_id: str | None = None,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
        now_utc: datetime | None = None,
        client_authorized: bool | None = None,  # Explicitly ignored for security
    ) -> ExecutionResult:
        """Execute (or dry-run) one tool request with auth, confirmation, idempotency & audit."""
        del client_authorized  # Client-supplied authorization flags are NEVER trusted.
        t0 = time.perf_counter()
        corr_id = correlation_id or f"req_{uuid.uuid4().hex[:12]}"
        now = now_utc or utc_now()
        ts = format_utc(now)

        if not isinstance(arguments, dict):
            res = ExecutionResult(
                status=ExecutionStatus.VALIDATION_FAILURE,
                correlation_id=corr_id,
                tool_id=tool_id,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                dry_run=dry_run,
                idempotency_key=idempotency_key,
                message="Arguments must be a JSON object.",
                permission_decision="not_evaluated",
                error_code="invalid_arguments_type",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(res, None, None)

        payload_hash = canonical_payload_hash(arguments)
        tool = self._get_tool(tool_id)
        has_handler = tool_id in self._handlers

        validation = (
            validate_arguments_against_schema(tool, arguments) if tool is not None else None
        )
        val_valid = validation.is_valid if validation is not None else False
        val_issues = [i.model_dump() for i in validation.issues] if validation is not None else []

        auth = authorize_execution(
            tool,
            actor,
            has_approved_handler=has_handler,
            validation_valid=val_valid,
            policy_version=self.policy_version,
        )

        if not auth.allowed:
            res = ExecutionResult(
                status=auth.status,
                correlation_id=corr_id,
                tool_id=tool_id,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                dry_run=dry_run,
                idempotency_key=idempotency_key,
                message=auth.reason,
                validation_issues=val_issues,
                permission_decision=auth.reason_code,
                confirmation_status="required" if auth.confirmation_required else "not_required",
                error_code=auth.reason_code,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(res, arguments, payload_hash)

        assert tool is not None
        handler = self._handlers[tool_id]

        # Dry-run path: read-only preview, never commits mutations or consumes confirmations
        if dry_run:
            with self.db.read() as conn:
                outcome = handler(conn, actor.sandbox_id, actor, arguments, True, now)
            res = ExecutionResult(
                status=outcome.status,
                correlation_id=corr_id,
                tool_id=tool_id,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                dry_run=True,
                idempotency_key=idempotency_key,
                message=outcome.message,
                data=outcome.data,
                affected_count=outcome.affected_count,
                affected_entities=outcome.affected_entities,
                side_effects=outcome.side_effects,
                permission_decision=auth.reason_code,
                confirmation_status="required" if auth.confirmation_required else "not_required",
                error_code=outcome.error_code,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(res, arguments, payload_hash)

        # Mutating / live path: atomic BEGIN IMMEDIATE transaction
        try:
            with self.db.transaction() as conn:
                # 1. Idempotency check BEFORE confirmation consumption or handler execution
                if idempotency_key:
                    idem = conn.execute(
                        """
                        SELECT actor_id, tool_id, payload_hash, result_json, status
                        FROM idempotency_records
                        WHERE sandbox_id = ? AND idempotency_key = ?
                        """,
                        (actor.sandbox_id, idempotency_key),
                    ).fetchone()
                    if idem is not None:
                        if (
                            idem["actor_id"] == actor.actor_id
                            and idem["tool_id"] == tool_id
                            and idem["payload_hash"] == payload_hash
                        ):
                            prior = ExecutionResult.model_validate_json(idem["result_json"])
                            replayed = prior.model_copy(
                                update={
                                    "correlation_id": corr_id,
                                    "idempotent_replay": True,
                                    "duration_ms": (time.perf_counter() - t0) * 1000.0,
                                    "timestamp": ts,
                                }
                            )
                            pending_result = replayed
                            break_to_audit = True
                        else:
                            conflict = ExecutionResult(
                                status=ExecutionStatus.RESOURCE_CONFLICT,
                                correlation_id=corr_id,
                                tool_id=tool_id,
                                sandbox_id=actor.sandbox_id,
                                actor_id=actor.actor_id,
                                catalog_version=self.catalog.catalog_version,
                                policy_version=self.policy_version,
                                idempotency_key=idempotency_key,
                                message=(
                                    f"Idempotency key '{idempotency_key}' was already used with a "
                                    "different request payload, tool, or actor."
                                ),
                                permission_decision=auth.reason_code,
                                confirmation_status=(
                                    "required" if auth.confirmation_required else "not_required"
                                ),
                                error_code="idempotency_key_conflict",
                                duration_ms=(time.perf_counter() - t0) * 1000.0,
                                timestamp=ts,
                                execution_authorized=False,
                            )
                            # Defer audit write until after transaction exits
                            pending_result = conflict
                            break_to_audit = True
                    else:
                        break_to_audit = False
                        pending_result = None
                else:
                    break_to_audit = False
                    pending_result = None

                if not break_to_audit:
                    # 2. Confirmation check & atomic consumption
                    conf_status = "not_required"
                    if auth.confirmation_required:
                        if not confirmation_id:
                            conf_req = create_confirmation_request(
                                conn,
                                tool=tool,
                                validated_arguments=arguments,
                                payload_hash=payload_hash,
                                actor=actor,
                                catalog_version=self.catalog.catalog_version,
                                policy_version=self.policy_version,
                                now_utc=now,
                                ttl_seconds=self.confirmation_ttl_seconds,
                                binding_secret=self._binding_secret,
                            )
                            pending_result = ExecutionResult(
                                status=ExecutionStatus.CONFIRMATION_REQUIRED,
                                correlation_id=corr_id,
                                tool_id=tool_id,
                                sandbox_id=actor.sandbox_id,
                                actor_id=actor.actor_id,
                                catalog_version=self.catalog.catalog_version,
                                policy_version=self.policy_version,
                                idempotency_key=idempotency_key,
                                message=(
                                    f"Explicit confirmation required for '{tool_id}' "
                                    f"(risk={tool.risk_level.value})."
                                ),
                                permission_decision=auth.reason_code,
                                confirmation_status="pending",
                                confirmation_request=conf_req,
                                error_code="confirmation_required",
                                duration_ms=(time.perf_counter() - t0) * 1000.0,
                                timestamp=ts,
                                execution_authorized=False,
                            )
                            break_to_audit = True
                        else:
                            ok, st, err_code, msg = verify_and_consume_confirmation(
                                conn,
                                confirmation_id=confirmation_id,
                                tool_id=tool_id,
                                payload_hash=payload_hash,
                                actor=actor,
                                catalog_version=self.catalog.catalog_version,
                                policy_version=self.policy_version,
                                now_utc=now,
                                binding_secret=self._binding_secret,
                            )
                            if not ok:
                                pending_result = ExecutionResult(
                                    status=st,
                                    correlation_id=corr_id,
                                    tool_id=tool_id,
                                    sandbox_id=actor.sandbox_id,
                                    actor_id=actor.actor_id,
                                    catalog_version=self.catalog.catalog_version,
                                    policy_version=self.policy_version,
                                    idempotency_key=idempotency_key,
                                    message=msg,
                                    permission_decision=auth.reason_code,
                                    confirmation_status=err_code,
                                    error_code=err_code,
                                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                                    timestamp=ts,
                                    execution_authorized=False,
                                )
                                break_to_audit = True
                            else:
                                conf_status = "confirmed"

                if not break_to_audit:
                    # 3. Execute approved handler
                    outcome = handler(conn, actor.sandbox_id, actor, arguments, False, now)
                    pending_result = ExecutionResult(
                        status=outcome.status,
                        correlation_id=corr_id,
                        tool_id=tool_id,
                        sandbox_id=actor.sandbox_id,
                        actor_id=actor.actor_id,
                        catalog_version=self.catalog.catalog_version,
                        policy_version=self.policy_version,
                        idempotency_key=idempotency_key,
                        message=outcome.message,
                        data=outcome.data,
                        affected_count=outcome.affected_count,
                        affected_entities=outcome.affected_entities,
                        side_effects=outcome.side_effects,
                        permission_decision=auth.reason_code,
                        confirmation_status=conf_status,
                        error_code=outcome.error_code,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        timestamp=ts,
                        execution_authorized=(outcome.status == ExecutionStatus.SUCCESS),
                    )
                    # Record idempotency outcome inside the same atomic transaction
                    if idempotency_key and outcome.status == ExecutionStatus.SUCCESS:
                        conn.execute(
                            """
                            INSERT INTO idempotency_records (
                                sandbox_id, actor_id, idempotency_key, tool_id,
                                payload_hash, result_json, status, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                actor.sandbox_id,
                                actor.actor_id,
                                idempotency_key,
                                tool_id,
                                payload_hash,
                                pending_result.model_dump_json(),
                                outcome.status.value,
                                ts,
                            ),
                        )
        except Exception:
            # Transaction already rolled back by SandboxDatabase.transaction().
            # Never expose raw stack traces or SQL details to callers.
            err_res = ExecutionResult(
                status=ExecutionStatus.INTERNAL_ERROR,
                correlation_id=corr_id,
                tool_id=tool_id,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                idempotency_key=idempotency_key,
                message="Internal sandbox execution failure; transaction was rolled back.",
                permission_decision=auth.reason_code,
                confirmation_status="unknown",
                error_code="internal_execution_error",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(err_res, arguments, payload_hash)

        assert pending_result is not None
        return self._finalize(pending_result, arguments, payload_hash)

    def execute_proposal(
        self,
        proposal: ToolProposal,
        actor: ActorContext,
        *,
        dry_run: bool = False,
        confirmation_id: str | None = None,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> ExecutionResult:
        """Connect a Phase 9-11 ``ToolProposal`` to Phase 12 execution safely.

        Abstained, clarified, or incomplete proposals NEVER reach any tool handler.
        """
        t0 = time.perf_counter()
        corr_id = correlation_id or f"req_{uuid.uuid4().hex[:12]}"
        ts = format_utc(now_utc or utc_now())

        if proposal.decision_type != DecisionType.ROUTE or proposal.selected_tool is None:
            res = ExecutionResult(
                status=(
                    ExecutionStatus.NEEDS_ARGUMENTS
                    if proposal.decision_type == DecisionType.NEEDS_ARGUMENTS
                    else ExecutionStatus.ABSTAINED
                ),
                correlation_id=corr_id,
                tool_id=proposal.selected_tool,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                dry_run=dry_run,
                idempotency_key=idempotency_key,
                message=(
                    f"Proposal did not route for execution "
                    f"(decision={proposal.decision_type.value}, status={proposal.proposal_status})."
                ),
                permission_decision="skipped_non_routed_proposal",
                confirmation_status="not_required",
                error_code=proposal.proposal_status,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(res, None, None)

        if not proposal.execution_ready_proposal or proposal.extraction is None:
            res = ExecutionResult(
                status=ExecutionStatus.NEEDS_ARGUMENTS,
                correlation_id=corr_id,
                tool_id=proposal.selected_tool,
                sandbox_id=actor.sandbox_id,
                actor_id=actor.actor_id,
                catalog_version=self.catalog.catalog_version,
                policy_version=self.policy_version,
                dry_run=dry_run,
                idempotency_key=idempotency_key,
                message="Proposal is not execution-ready (missing or invalid arguments).",
                permission_decision="skipped_incomplete_proposal",
                confirmation_status="not_required",
                error_code=proposal.proposal_status,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                timestamp=ts,
                execution_authorized=False,
            )
            return self._finalize(res, None, None)

        return self.execute_tool(
            proposal.selected_tool,
            proposal.extraction.normalized_arguments,
            actor,
            dry_run=dry_run,
            confirmation_id=confirmation_id,
            idempotency_key=idempotency_key,
            correlation_id=corr_id,
            now_utc=now_utc,
        )


def query_audit_log(
    db: SandboxDatabase,
    *,
    sandbox_id: str | None = None,
    actor_id: str | None = None,
    tool_id: str | None = None,
    execution_status: str | None = None,
    correlation_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[AuditRecord]:
    """Query persistent operational audit log with optional filters and pagination."""
    clauses: list[str] = []
    params: list[Any] = []
    if sandbox_id is not None:
        clauses.append("sandbox_id = ?")
        params.append(sandbox_id)
    if actor_id is not None:
        clauses.append("actor_id = ?")
        params.append(actor_id)
    if tool_id is not None:
        clauses.append("tool_id = ?")
        params.append(tool_id)
    if execution_status is not None:
        clauses.append("execution_status = ?")
        params.append(execution_status)
    if correlation_id is not None:
        clauses.append("correlation_id = ?")
        params.append(correlation_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.extend([limit, max(0, offset)])
    sql = (
        "SELECT audit_id, correlation_id, sandbox_id, actor_id, tool_id, dry_run, "
        "idempotency_key, idempotent_replay, redacted_arguments_json, payload_hash, "
        "permission_decision, confirmation_status, execution_status, error_code, "
        "affected_count, affected_entities_json, duration_ms, created_at "
        f"FROM execution_audit_log {where} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?"
    )
    with db.read() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        AuditRecord(
            audit_id=r["audit_id"],
            correlation_id=r["correlation_id"],
            sandbox_id=r["sandbox_id"],
            actor_id=r["actor_id"],
            tool_id=r["tool_id"],
            dry_run=bool(r["dry_run"]),
            idempotency_key=r["idempotency_key"],
            idempotent_replay=bool(r["idempotent_replay"]),
            redacted_arguments=json.loads(r["redacted_arguments_json"]),
            payload_hash=r["payload_hash"],
            permission_decision=r["permission_decision"],
            confirmation_status=r["confirmation_status"],
            execution_status=r["execution_status"],
            error_code=r["error_code"],
            affected_count=int(r["affected_count"]),
            affected_entities=json.loads(r["affected_entities_json"]),
            duration_ms=float(r["duration_ms"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 4)


def benchmark_execution(
    executor: SandboxExecutor,
    *,
    actor: ActorContext,
    runs: int = 30,
    warmup: int = 5,
) -> dict[str, Any]:
    """Measure real SQLite sandbox latency for read, dry-run, and confirmed write paths."""
    read_lat: list[float] = []
    dry_lat: list[float] = []
    auth_deny_lat: list[float] = []
    write_lat: list[float] = []

    viewer = ActorContext.for_role("bench_viewer", "viewer", sandbox_id=actor.sandbox_id)

    for _ in range(warmup):
        executor.execute_tool("finance.search_invoices", {"status": "overdue"}, actor)

    for _ in range(runs):
        res = executor.execute_tool("finance.search_invoices", {"status": "overdue"}, actor)
        read_lat.append(res.duration_ms)

        dry = executor.execute_tool(
            "commerce.cancel_order",
            {"order_id": "ORD-5103", "reason": "bench preview"},
            actor,
            dry_run=True,
        )
        dry_lat.append(dry.duration_ms)

        deny = executor.execute_tool(
            "commerce.cancel_order",
            {"order_id": "ORD-5103", "reason": "bench deny"},
            viewer,
        )
        auth_deny_lat.append(deny.duration_ms)

    for i in range(runs):
        w = executor.execute_tool(
            "support.add_ticket_note",
            {"ticket_id": "TKT-4091", "note": f"Benchmark note #{i}"},
            actor,
            idempotency_key=f"bench_note_{uuid.uuid4().hex[:8]}_{i}",
        )
        write_lat.append(w.duration_ms)

    return {
        "runs": runs,
        "warmup": warmup,
        "read_search_invoices_ms": {
            "p50": _percentile(read_lat, 50),
            "p95": _percentile(read_lat, 95),
            "mean": round(sum(read_lat) / len(read_lat), 4),
        },
        "dry_run_cancel_order_ms": {
            "p50": _percentile(dry_lat, 50),
            "p95": _percentile(dry_lat, 95),
            "mean": round(sum(dry_lat) / len(dry_lat), 4),
        },
        "permission_denied_ms": {
            "p50": _percentile(auth_deny_lat, 50),
            "p95": _percentile(auth_deny_lat, 95),
            "mean": round(sum(auth_deny_lat) / len(auth_deny_lat), 4),
        },
        "write_idempotent_ticket_note_ms": {
            "p50": _percentile(write_lat, 50),
            "p95": _percentile(write_lat, 95),
            "mean": round(sum(write_lat) / len(write_lat), 4),
        },
    }
