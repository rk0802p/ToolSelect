"""Sandbox entity inspection and restricted administrative endpoints (Phase 13)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from toolselect.api.auth import get_current_actor, require_admin
from toolselect.api.config import API_VERSION, ApiSettings
from toolselect.api.errors import ApiError
from toolselect.api.schemas import (
    SandboxAdminResponse,
    SandboxEntitiesResponse,
    SandboxResetApiRequest,
)
from toolselect.api.services import SandboxService
from toolselect.execution_types import ActorContext
from toolselect.sandbox_db import check_db_integrity, list_sandbox_entities

router = APIRouter(prefix=f"/api/{API_VERSION}/sandbox", tags=["sandbox"])


def _require_sandbox(request: Request) -> SandboxService:
    sandbox: SandboxService = request.app.state.sandbox
    if not sandbox.is_ready():
        raise ApiError(
            status_code=503,
            error_code="sandbox_unavailable",
            message="Sandbox database is not available.",
        )
    return sandbox


@router.get("/entities", response_model=SandboxEntitiesResponse)
def inspect_sandbox_entities(
    request: Request,
    entity_type: str = Query(default="orders"),
    limit: int = Query(default=25, ge=1, le=100),
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> SandboxEntitiesResponse:
    """Inspect synthetic entities strictly within the authenticated actor's sandbox."""
    if actor.role == "restricted":
        raise ApiError(
            status_code=403,
            error_code="permission_denied",
            message="Restricted role cannot inspect sandbox entities.",
        )
    sandbox = _require_sandbox(request)
    assert sandbox.db is not None
    try:
        rows = list_sandbox_entities(
            sandbox.db,
            entity_type,
            sandbox_id=actor.sandbox_id,
            limit=limit,
        )
    except ValueError as exc:
        raise ApiError(
            status_code=400,
            error_code="invalid_entity_type",
            message=str(exc),
        ) from exc
    return SandboxEntitiesResponse(
        sandbox_id=actor.sandbox_id,
        entities={"entity_type": entity_type, "count": len(rows), "items": rows},
    )


@router.post("/admin/init", response_model=SandboxAdminResponse)
def admin_init_sandbox(
    request: Request,
    _actor: ActorContext = Depends(require_admin),  # noqa: B008
) -> SandboxAdminResponse:
    """Ensure schema migrations and integrity for the configured sandbox (admin only)."""
    settings: ApiSettings = request.app.state.settings
    if not settings.enable_admin_endpoints:
        raise ApiError(
            status_code=403,
            error_code="admin_endpoints_disabled",
            message="Administrative sandbox endpoints are disabled in this configuration.",
        )
    sandbox = _require_sandbox(request)
    assert sandbox.db is not None
    version = sandbox.db.migrate()
    integrity = check_db_integrity(sandbox.db)
    return SandboxAdminResponse(
        status="initialized",
        schema_version=version,
        integrity_ok=bool(integrity["integrity_ok"] and integrity["foreign_keys_ok"]),
    )


@router.post("/admin/reset", response_model=SandboxAdminResponse)
def admin_reset_sandbox(
    request: Request,
    body: SandboxResetApiRequest,
    _actor: ActorContext = Depends(require_admin),  # noqa: B008
) -> SandboxAdminResponse:
    """Reset and optionally re-seed the synthetic sandbox (requires admin + flag + confirm)."""
    settings: ApiSettings = request.app.state.settings
    if not settings.enable_admin_endpoints:
        raise ApiError(
            status_code=403,
            error_code="admin_endpoints_disabled",
            message="Administrative sandbox endpoints are disabled in this configuration.",
        )
    if not body.confirm_reset:
        raise ApiError(
            status_code=400,
            error_code="reset_confirmation_required",
            message="Explicit confirm_reset=true is required to reset the sandbox database.",
        )
    sandbox = _require_sandbox(request)
    assert sandbox.db is not None
    sandbox.db.reset(confirm_reset=True, reseed=body.seed)
    integrity = check_db_integrity(sandbox.db)
    return SandboxAdminResponse(
        status="reset_complete",
        schema_version=sandbox.db.schema_version(),
        integrity_ok=bool(integrity["integrity_ok"] and integrity["foreign_keys_ok"]),
    )
