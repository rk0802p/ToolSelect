"""Catalog inspection and requirements endpoints (Phase 13)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from toolselect.api.config import API_VERSION, ApiSettings
from toolselect.api.errors import ApiError
from toolselect.api.schemas import ToolListResponse, ToolRequirementsResponse, ToolSummary
from toolselect.api.services import ModelRegistry
from toolselect.sandbox_handlers import APPROVED_HANDLERS

router = APIRouter(prefix=f"/api/{API_VERSION}/catalog", tags=["catalog"])


def _get_models(request: Request) -> ModelRegistry:
    models: ModelRegistry = request.app.state.models
    if models.catalog is None:
        raise ApiError(
            status_code=503,
            error_code="catalog_unavailable",
            message="Tool catalog is not loaded.",
        )
    return models


@router.get("/tools", response_model=ToolListResponse)
def list_tools(
    request: Request,
    domain: str | None = Query(default=None),
    risk_level: str | None = Query(default=None),
    confirmation_policy: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> ToolListResponse:
    """List registered catalog tools with optional domain, risk, and pagination filters."""
    settings: ApiSettings = request.app.state.settings
    models = _get_models(request)
    assert models.catalog is not None
    eff_limit = min(limit, settings.max_page_limit)

    filtered = list(models.catalog.tools)
    if domain:
        filtered = [t for t in filtered if t.domain == domain]
    if risk_level:
        filtered = [t for t in filtered if t.risk_level.value == risk_level]
    if confirmation_policy:
        filtered = [t for t in filtered if t.confirmation_policy.value == confirmation_policy]

    total = len(filtered)
    page = filtered[offset : offset + eff_limit]
    summaries = [
        ToolSummary(
            tool_id=t.tool_id,
            domain=t.domain,
            summary=t.description,
            risk_level=t.risk_level.value,
            confirmation_policy=t.confirmation_policy.value,
            required_permissions=list(t.required_permissions),
            availability=t.availability.value,
            executable_in_sandbox=t.tool_id in APPROVED_HANDLERS,
        )
        for t in page
    ]
    return ToolListResponse(
        catalog_version=models.catalog.catalog_version,
        total=total,
        offset=offset,
        limit=eff_limit,
        tools=summaries,
    )


@router.get("/tools/{tool_id}", response_model=dict[str, Any])
def get_tool_detail(request: Request, tool_id: str) -> dict[str, Any]:
    """Retrieve the authoritative schema and metadata for a single registered tool."""
    models = _get_models(request)
    tool = models.tools_by_id.get(tool_id)
    if tool is None:
        raise ApiError(
            status_code=404,
            error_code="tool_not_found",
            message=f"Tool '{tool_id}' is not registered in the catalog.",
        )
    data = tool.model_dump(mode="json")
    data["executable_in_sandbox"] = tool_id in APPROVED_HANDLERS
    return {"api_version": API_VERSION, "tool": data}


@router.get("/tools/{tool_id}/requirements", response_model=ToolRequirementsResponse)
def get_tool_requirements(request: Request, tool_id: str) -> ToolRequirementsResponse:
    """Inspect required, optional, and conditional (`anyOf`) arguments for a tool."""
    models = _get_models(request)
    tool = models.tools_by_id.get(tool_id)
    if tool is None:
        raise ApiError(
            status_code=404,
            error_code="tool_not_found",
            message=f"Tool '{tool_id}' is not registered in the catalog.",
        )
    schema = tool.input_schema.model_dump(mode="json")
    props = schema.get("properties", {})
    req = list(schema.get("required", []))
    optional = sorted(k for k in props if k not in req)
    conditional = list(schema.get("any_of", []) or schema.get("anyOf", []))
    return ToolRequirementsResponse(
        tool_id=tool.tool_id,
        domain=tool.domain,
        risk_level=tool.risk_level.value,
        confirmation_policy=tool.confirmation_policy.value,
        required_permissions=list(tool.required_permissions),
        required_arguments=req,
        optional_arguments=optional,
        conditional_requirements=conditional,
        argument_schema=schema,
        executable_in_sandbox=tool_id in APPROVED_HANDLERS,
    )


@router.get("/meta", response_model=dict[str, Any])
def get_catalog_meta(request: Request) -> dict[str, Any]:
    """Return catalog version, hash, domain distribution, and risk breakdown."""
    models = _get_models(request)
    assert models.catalog is not None
    domains: dict[str, int] = {}
    risks: dict[str, int] = {}
    for tool in models.catalog.tools:
        domains[tool.domain] = domains.get(tool.domain, 0) + 1
        risks[tool.risk_level.value] = risks.get(tool.risk_level.value, 0) + 1
    return {
        "api_version": API_VERSION,
        "catalog_id": models.catalog.catalog_id,
        "catalog_version": models.catalog.catalog_version,
        "catalog_hash": models.catalog.content_hash(),
        "tool_count": len(models.catalog.tools),
        "executable_count": sum(1 for t in models.catalog.tools if t.tool_id in APPROVED_HANDLERS),
        "domains": dict(sorted(domains.items())),
        "risk_levels": dict(sorted(risks.items())),
    }
