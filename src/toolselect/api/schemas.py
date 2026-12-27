"""Versioned Pydantic v2 request and response schemas for the ToolSelect API (Phase 13)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from toolselect.api.config import API_VERSION, APP_VERSION
from toolselect.execution_types import (
    AuditRecord,
    ExecutionPlan,
    ExecutionResult,
)
from toolselect.extraction import ExtractionResult
from toolselect.pipeline import ToolProposal
from toolselect.policy import RoutingDecision
from toolselect.validation import ValidationResult


# ---------------------------------------------------------------------------
# Health & Service Metadata
# ---------------------------------------------------------------------------
class LivenessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    app_version: str = APP_VERSION
    api_version: str = API_VERSION


class ComponentStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str  # loaded | skipped | not_loaded | error
    detail: str | None = None


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ready: bool
    app_version: str = APP_VERSION
    api_version: str = API_VERSION
    catalog_version: str | None = None
    catalog_hash: str | None = None
    components: dict[str, ComponentStatus]


class ServiceMetaResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_version: str = APP_VERSION
    api_version: str = API_VERSION
    catalog_id: str | None = None
    catalog_version: str | None = None
    catalog_hash: str | None = None
    tool_count: int = 0
    active_model_version: str | None = None
    active_policy_version: str | None = None
    active_runtime: str = "uninitialized"
    ood_mode: str | None = None
    requires_embeddings: bool = False
    embeddings_loaded: bool = False
    retrieval_available: bool = False
    extraction_method: str = "deterministic_schema_v1"
    sandbox_schema_version: int | None = None
    admin_endpoints_enabled: bool = False
    supported_roles: list[str]
    startup_ms: float | None = None
    mcp_integration: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
class ToolSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str
    domain: str
    summary: str
    risk_level: str
    confirmation_policy: str
    required_permissions: list[str]
    availability: str
    executable_in_sandbox: bool


class ToolListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    catalog_version: str
    total: int
    offset: int
    limit: int
    tools: list[ToolSummary]


class ToolRequirementsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    tool_id: str
    domain: str
    risk_level: str
    confirmation_policy: str
    required_permissions: list[str]
    required_arguments: list[str]
    optional_arguments: list[str]
    conditional_requirements: list[dict[str, Any]]
    argument_schema: dict[str, Any]
    executable_in_sandbox: bool


# ---------------------------------------------------------------------------
# Inference (strictly read-only — never mutates the sandbox database)
# ---------------------------------------------------------------------------
class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=10000)
    top_k: int = Field(default=3, ge=1, le=30)


class ClassifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    correlation_id: str
    routing: RoutingDecision
    latency_ms: float
    execution_authorized: bool = False


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=10000)
    method: str = Field(default="tfidf_wordchar")
    top_k: int = Field(default=5, ge=1, le=30)


class RetrieveCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int
    tool_id: str
    score: float
    domain: str | None = None
    summary: str | None = None
    score_type: str = "retrieval_similarity_not_probability"


class RetrieveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    correlation_id: str
    method: str
    catalog_version: str
    candidates: list[RetrieveCandidate]
    latency_ms: float
    execution_authorized: bool = False


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=10000)
    tool_id: str = Field(..., min_length=1, max_length=128)
    reference_datetime: str | None = None


class ExtractResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    correlation_id: str
    tool_id: str
    extraction: ExtractionResult
    latency_ms: float
    execution_authorized: bool = False


class ValidateArgsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ValidateArgsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    correlation_id: str
    tool_id: str
    validation: ValidationResult
    execution_authorized: bool = False


class ProposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=10000)
    top_k: int = Field(default=3, ge=1, le=30)
    reference_datetime: str | None = None


class ProposeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    correlation_id: str
    proposal: ToolProposal
    model_version: str
    policy_version: str
    latency_ms: float
    execution_authorized: bool = False


# ---------------------------------------------------------------------------
# Execution (strictly server-side RBAC, actor identity from auth token only)
# ---------------------------------------------------------------------------
class PlanApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class PlanApiResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    plan: ExecutionPlan


class ExecuteApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = False
    confirmation_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ConfirmApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str = Field(..., min_length=1, max_length=128)
    tool_id: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ExecuteProposalApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=10000)
    top_k: int = Field(default=3, ge=1, le=30)
    reference_datetime: str | None = None
    dry_run: bool = True
    confirmation_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ExecuteApiResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    result: ExecutionResult


class ExecuteProposalApiResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    proposal: ToolProposal
    result: ExecutionResult


class AuditListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    sandbox_id: str
    total_returned: int
    offset: int
    limit: int
    records: list[AuditRecord]


# ---------------------------------------------------------------------------
# Sandbox Inspection & Admin
# ---------------------------------------------------------------------------
class SandboxEntitiesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    sandbox_id: str
    entities: dict[str, Any]


class SandboxResetApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_reset: bool = False
    seed: bool = True


class SandboxAdminResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    status: str
    schema_version: int
    integrity_ok: bool
