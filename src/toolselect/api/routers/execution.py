"""Authenticated sandbox execution, confirmation, and audit endpoints (Phase 13)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from toolselect.api.auth import get_current_actor
from toolselect.api.config import API_VERSION, ApiSettings
from toolselect.api.errors import ApiError, get_correlation_id
from toolselect.api.schemas import (
    AuditListResponse,
    ConfirmApiRequest,
    ExecuteApiRequest,
    ExecuteApiResponse,
    ExecuteProposalApiRequest,
    ExecuteProposalApiResponse,
    PlanApiRequest,
    PlanApiResponse,
)
from toolselect.api.services import ModelLifecycleError, ModelRegistry, SandboxService
from toolselect.execution_types import ActorContext, ExecutionStatus
from toolselect.sandbox_executor import query_audit_log

router = APIRouter(prefix=f"/api/{API_VERSION}/execution", tags=["execution"])

_STATUS_TO_HTTP: dict[ExecutionStatus, int] = {
    ExecutionStatus.SUCCESS: 200,
    ExecutionStatus.DRY_RUN_PREVIEW: 200,
    ExecutionStatus.CONFIRMATION_REQUIRED: 202,
    ExecutionStatus.ABSTAINED: 200,
    ExecutionStatus.NEEDS_ARGUMENTS: 200,
    ExecutionStatus.VALIDATION_FAILURE: 422,
    ExecutionStatus.PERMISSION_DENIED: 403,
    ExecutionStatus.CONFIRMATION_EXPIRED: 409,
    ExecutionStatus.CONFIRMATION_INVALID: 409,
    ExecutionStatus.RESOURCE_NOT_FOUND: 404,
    ExecutionStatus.RESOURCE_CONFLICT: 409,
    ExecutionStatus.BUSINESS_RULE_VIOLATION: 409,
    ExecutionStatus.UNSUPPORTED_EXECUTION: 403,
    ExecutionStatus.INTERNAL_ERROR: 500,
}


def _require_sandbox(request: Request) -> SandboxService:
    sandbox: SandboxService = request.app.state.sandbox
    if not sandbox.is_ready():
        raise ApiError(
            status_code=503,
            error_code="sandbox_unavailable",
            message="Sandbox execution database is not available.",
        )
    return sandbox


def _parse_ref_dt(raw: str | None) -> datetime | None:
    if raw is None or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ApiError(
            status_code=422,
            error_code="invalid_reference_datetime",
            message="reference_datetime must be a valid ISO-8601 timestamp.",
        ) from exc


@router.post("/plan", response_model=PlanApiResponse)
def create_plan(
    request: Request,
    body: PlanApiRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> PlanApiResponse:
    """Create a validated, authorization-checked execution plan without mutating state."""
    sandbox = _require_sandbox(request)
    assert sandbox.executor is not None
    plan = sandbox.executor.create_execution_plan(
        body.tool_id,
        body.arguments,
        actor,
        correlation_id=get_correlation_id(request),
    )
    return PlanApiResponse(plan=plan)


@router.post("/dry-run", response_model=ExecuteApiResponse)
def dry_run_tool(
    request: Request,
    body: PlanApiRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> JSONResponse:
    """Preview an authorized tool operation with ``dry_run=True`` (never commits writes)."""
    sandbox = _require_sandbox(request)
    assert sandbox.executor is not None
    result = sandbox.executor.execute_tool(
        body.tool_id,
        body.arguments,
        actor,
        dry_run=True,
        correlation_id=get_correlation_id(request),
    )
    http_code = _STATUS_TO_HTTP.get(result.status, 200)
    return JSONResponse(
        status_code=http_code,
        content=ExecuteApiResponse(result=result).model_dump(mode="json"),
    )


@router.post("/execute", response_model=ExecuteApiResponse)
def execute_tool(
    request: Request,
    body: ExecuteApiRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> JSONResponse:
    """Execute a tool call strictly under the authenticated actor's server-side permissions."""
    sandbox = _require_sandbox(request)
    assert sandbox.executor is not None
    result = sandbox.executor.execute_tool(
        body.tool_id,
        body.arguments,
        actor,
        dry_run=body.dry_run,
        confirmation_id=body.confirmation_id,
        idempotency_key=body.idempotency_key,
        correlation_id=get_correlation_id(request),
    )
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        conf_ev = None
        if result.status == ExecutionStatus.CONFIRMATION_REQUIRED:
            conf_ev = "required"
        elif result.status in {
            ExecutionStatus.CONFIRMATION_EXPIRED,
            ExecutionStatus.CONFIRMATION_INVALID,
        }:
            conf_ev = "rejected"
        telemetry.record_execution_outcome(
            status=result.status.value,
            duration_ms=getattr(result, "duration_ms", None),
            confirmation_event=conf_ev,
        )
    request.state.outcome = result.status.value
    http_code = _STATUS_TO_HTTP.get(result.status, 200)
    return JSONResponse(
        status_code=http_code,
        content=ExecuteApiResponse(result=result).model_dump(mode="json"),
    )


@router.post("/confirm", response_model=ExecuteApiResponse)
def confirm_and_execute(
    request: Request,
    body: ConfirmApiRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> JSONResponse:
    """Consume a bound confirmation request atomically and execute the matching operation."""
    sandbox = _require_sandbox(request)
    assert sandbox.executor is not None
    result = sandbox.executor.execute_tool(
        body.tool_id,
        body.arguments,
        actor,
        dry_run=False,
        confirmation_id=body.confirmation_id,
        idempotency_key=body.idempotency_key,
        correlation_id=get_correlation_id(request),
    )
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        conf_ev = "consumed" if result.status == ExecutionStatus.SUCCESS else "rejected"
        telemetry.record_execution_outcome(
            status=result.status.value,
            duration_ms=getattr(result, "duration_ms", None),
            confirmation_event=conf_ev,
        )
    request.state.outcome = result.status.value
    http_code = _STATUS_TO_HTTP.get(result.status, 200)
    return JSONResponse(
        status_code=http_code,
        content=ExecuteApiResponse(result=result).model_dump(mode="json"),
    )


@router.post("/proposals/execute", response_model=ExecuteProposalApiResponse)
def execute_natural_language_request(
    request: Request,
    body: ExecuteProposalApiRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> JSONResponse:
    """Run Phases 9 -> 11 -> 12 pipeline end-to-end (defaults to ``dry_run=True``)."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    sandbox = _require_sandbox(request)
    assert sandbox.executor is not None

    if not body.text.strip():
        raise ApiError(
            status_code=422,
            error_code="empty_request_text",
            message="Input text must be non-empty.",
        )
    if len(body.text) > settings.max_request_chars:
        raise ApiError(
            status_code=413,
            error_code="input_too_large",
            message=f"Input text exceeds max length of {settings.max_request_chars} characters.",
        )
    if body.top_k > settings.max_top_k:
        raise ApiError(
            status_code=422,
            error_code="top_k_exceeds_limit",
            message=f"top_k must be <= {settings.max_top_k}.",
        )
    ref_dt = _parse_ref_dt(body.reference_datetime)

    try:
        proposal = models.propose(body.text, top_k=body.top_k, reference_datetime=ref_dt)
    except ModelLifecycleError as exc:
        raise ApiError(
            status_code=503,
            error_code="inference_unavailable",
            message=str(exc),
        ) from exc

    result = sandbox.executor.execute_proposal(
        proposal,
        actor,
        dry_run=body.dry_run,
        confirmation_id=body.confirmation_id,
        idempotency_key=body.idempotency_key,
        correlation_id=get_correlation_id(request),
    )
    http_code = _STATUS_TO_HTTP.get(result.status, 200)
    return JSONResponse(
        status_code=http_code,
        content=ExecuteProposalApiResponse(proposal=proposal, result=result).model_dump(
            mode="json"
        ),
    )


@router.get("/results/{correlation_id}", response_model=AuditListResponse)
def get_execution_result(
    request: Request,
    correlation_id: str,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> AuditListResponse:
    """Retrieve recorded execution outcome(s) scoped strictly to the caller's sandbox."""
    sandbox = _require_sandbox(request)
    assert sandbox.db is not None
    records = query_audit_log(
        sandbox.db,
        sandbox_id=actor.sandbox_id,
        correlation_id=correlation_id,
        limit=20,
    )
    if actor.role != "admin":
        records = [r for r in records if r.actor_id == actor.actor_id]
    if not records:
        raise ApiError(
            status_code=404,
            error_code="execution_result_not_found",
            message="No permitted execution record found for that correlation_id.",
        )
    return AuditListResponse(
        sandbox_id=actor.sandbox_id,
        total_returned=len(records),
        offset=0,
        limit=20,
        records=records,
    )


@router.get("/audit", response_model=AuditListResponse)
def list_audit_records(
    request: Request,
    tool_id: str | None = Query(default=None),
    execution_status: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> AuditListResponse:
    """Inspect operational audit records strictly scoped to the caller's sandbox."""
    settings: ApiSettings = request.app.state.settings
    sandbox = _require_sandbox(request)
    assert sandbox.db is not None
    eff_limit = min(limit, settings.max_page_limit)
    # Non-admins may only inspect their own execution audit trail inside their sandbox.
    actor_filter = None if actor.role == "admin" else actor.actor_id
    records = query_audit_log(
        sandbox.db,
        sandbox_id=actor.sandbox_id,
        actor_id=actor_filter,
        tool_id=tool_id,
        execution_status=execution_status,
        limit=eff_limit,
        offset=offset,
    )
    return AuditListResponse(
        sandbox_id=actor.sandbox_id,
        total_returned=len(records),
        offset=offset,
        limit=eff_limit,
        records=records,
    )
