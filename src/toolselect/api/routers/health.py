"""Health, readiness, and service metadata endpoints (Phase 13)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from toolselect.api.config import API_VERSION, APP_VERSION, ApiSettings
from toolselect.api.schemas import (
    ComponentStatus,
    LivenessResponse,
    ReadinessResponse,
    ServiceMetaResponse,
)
from toolselect.api.services import ModelRegistry, SandboxService
from toolselect.execution_types import ROLE_PERMISSIONS
from toolselect.mcp_naming import get_mcp_status_metadata

router = APIRouter(tags=["health"])


@router.get("/health/live", response_model=LivenessResponse)
def liveness() -> LivenessResponse:
    """Process liveness check (no external dependencies)."""
    return LivenessResponse()


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(request: Request) -> JSONResponse:
    """Readiness check reflecting catalog, model lifecycle, and sandbox DB availability."""
    models: ModelRegistry = request.app.state.models
    sandbox: SandboxService = request.app.state.sandbox
    components: dict[str, ComponentStatus] = dict(models.components)
    components["sandbox_db"] = sandbox.status
    ready = models.is_ready_for_inference() and sandbox.is_ready()
    payload = ReadinessResponse(
        ready=ready,
        catalog_version=models.catalog.catalog_version if models.catalog else None,
        catalog_hash=models.catalog.content_hash() if models.catalog else None,
        components=components,
    )
    return JSONResponse(status_code=200 if ready else 503, content=payload.model_dump())


@router.get(f"/api/{API_VERSION}/meta", response_model=ServiceMetaResponse)
def service_metadata(request: Request) -> ServiceMetaResponse:
    """Public operational metadata (no secrets, hardware specs, or filesystem paths)."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    sandbox: SandboxService = request.app.state.sandbox
    return ServiceMetaResponse(
        app_version=APP_VERSION,
        api_version=API_VERSION,
        catalog_id=models.catalog.catalog_id if models.catalog else None,
        catalog_version=models.catalog.catalog_version if models.catalog else None,
        catalog_hash=models.catalog.content_hash() if models.catalog else None,
        tool_count=len(models.catalog.tools) if models.catalog else 0,
        active_model_version=models.model_version,
        active_policy_version=models.policy_version,
        active_runtime=models.active_runtime,
        ood_mode=models.ood_dependencies.mode if models.ood_dependencies else None,
        requires_embeddings=models.requires_embeddings,
        embeddings_loaded=models.encoder is not None,
        retrieval_available=models.retrieval_index is not None,
        extraction_method=(
            "weak_bio_logreg" if models.slot_tagger is not None else "deterministic_schema_v1"
        ),
        sandbox_schema_version=sandbox.db.schema_version() if sandbox.db else None,
        admin_endpoints_enabled=settings.enable_admin_endpoints,
        supported_roles=sorted(ROLE_PERMISSIONS.keys()),
        startup_ms=models.startup_ms,
        mcp_integration=get_mcp_status_metadata(
            catalog_version=models.catalog.catalog_version if models.catalog else None,
            tool_count=len(models.catalog.tools) if models.catalog else 0,
            allow_sandbox_execution=False,
        ),
    )
