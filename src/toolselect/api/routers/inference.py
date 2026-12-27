"""Versioned inference endpoints (strictly read-only; never mutates the sandbox)."""

from __future__ import annotations

import time
from datetime import datetime

from fastapi import APIRouter, Request

from toolselect.api.config import API_VERSION, ApiSettings
from toolselect.api.errors import ApiError, get_correlation_id
from toolselect.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    ExtractRequest,
    ExtractResponse,
    ProposeRequest,
    ProposeResponse,
    RetrieveCandidate,
    RetrieveRequest,
    RetrieveResponse,
    ValidateArgsRequest,
    ValidateArgsResponse,
)
from toolselect.api.services import ModelLifecycleError, ModelRegistry
from toolselect.extraction import extract_and_normalize_arguments
from toolselect.validation import validate_arguments_against_schema

router = APIRouter(prefix=f"/api/{API_VERSION}/inference", tags=["inference"])


def _check_limits(settings: ApiSettings, text: str, *, top_k: int | None = None) -> None:
    if not text.strip():
        raise ApiError(
            status_code=422,
            error_code="empty_request_text",
            message="Input text must be non-empty.",
        )
    if len(text) > settings.max_request_chars:
        raise ApiError(
            status_code=413,
            error_code="input_too_large",
            message=f"Input text exceeds max length of {settings.max_request_chars} characters.",
        )
    if top_k is not None and top_k > settings.max_top_k:
        raise ApiError(
            status_code=422,
            error_code="top_k_exceeds_limit",
            message=f"top_k must be <= {settings.max_top_k}.",
        )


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


@router.post("/classify", response_model=ClassifyResponse)
def classify_request(request: Request, body: ClassifyRequest) -> ClassifyResponse:
    """Classify a request with calibrated confidence, OOD checks, and abstention policy."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    _check_limits(settings, body.text, top_k=body.top_k)

    t0 = time.perf_counter()
    try:
        routing = models.classify(body.text, top_k=body.top_k)
    except ModelLifecycleError as exc:
        raise ApiError(
            status_code=503,
            error_code="inference_unavailable",
            message=str(exc),
        ) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    telemetry = getattr(request.app.state, "telemetry", None)
    reason_str = str(getattr(routing, "reason_code", "unknown"))
    ood_val = getattr(routing, "primary_ood_score", None)
    max_p = getattr(routing, "calibrated_confidence", None)
    if telemetry is not None:
        decision_str = str(getattr(routing, "decision", "") or "").lower()
        telemetry.record_stage_latency("classification", elapsed_ms)
        telemetry.record_inference_outcome(
            outcome=reason_str,
            selected_tool=getattr(routing, "selected_tool", None),
            max_calibrated_prob=float(max_p) if isinstance(max_p, (int, float)) else None,
            ood_score=float(ood_val) if isinstance(ood_val, (int, float)) else None,
            model_version=models.model_version,
            policy_version=models.policy_version,
            clarification_requested=decision_str == "clarify",
            abstained=decision_str == "abstain",
        )
    request.state.outcome = reason_str
    request.state.stage_timings_ms = {"classification": elapsed_ms}

    return ClassifyResponse(
        correlation_id=get_correlation_id(request),
        routing=routing,
        latency_ms=elapsed_ms,
        execution_authorized=False,
    )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_tools(request: Request, body: RetrieveRequest) -> RetrieveResponse:
    """Retrieve and rank top-k candidate tools using the persistent Phase 10 index."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    _check_limits(settings, body.query, top_k=body.top_k)

    t0 = time.perf_counter()
    try:
        raw_candidates = models.retrieve(body.query, method=body.method, top_k=body.top_k)
    except ModelLifecycleError as exc:
        raise ApiError(
            status_code=503,
            error_code="retrieval_unavailable",
            message=str(exc),
        ) from exc
    except Exception as exc:
        raise ApiError(
            status_code=400,
            error_code="retrieval_request_failed",
            message="Unsupported retrieval method or query error.",
        ) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        telemetry.record_stage_latency("semantic_retrieval", elapsed_ms)
    request.state.stage_timings_ms = {"semantic_retrieval": elapsed_ms}

    assert models.catalog is not None
    return RetrieveResponse(
        correlation_id=get_correlation_id(request),
        method=body.method,
        catalog_version=models.catalog.catalog_version,
        candidates=[RetrieveCandidate(**c) for c in raw_candidates],
        latency_ms=elapsed_ms,
        execution_authorized=False,
    )


@router.post("/extract", response_model=ExtractResponse)
def extract_arguments(request: Request, body: ExtractRequest) -> ExtractResponse:
    """Extract and normalize structured arguments for a specified registered tool."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    _check_limits(settings, body.text)
    tool = models.tools_by_id.get(body.tool_id)
    if tool is None:
        raise ApiError(
            status_code=404,
            error_code="tool_not_found",
            message=f"Tool '{body.tool_id}' is not registered in the catalog.",
        )
    ref_dt = _parse_ref_dt(body.reference_datetime)

    t0 = time.perf_counter()
    if models.slot_tagger is not None:
        extraction = models.slot_tagger.extract(body.text, tool)
    else:
        extraction = extract_and_normalize_arguments(
            body.text,
            tool,
            reference_datetime=ref_dt,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None:
        telemetry.record_stage_latency("argument_extraction", elapsed_ms)
    request.state.stage_timings_ms = {"argument_extraction": elapsed_ms}

    return ExtractResponse(
        correlation_id=get_correlation_id(request),
        tool_id=body.tool_id,
        extraction=extraction,
        latency_ms=elapsed_ms,
        execution_authorized=False,
    )


@router.post("/validate", response_model=ValidateArgsResponse)
def validate_arguments(request: Request, body: ValidateArgsRequest) -> ValidateArgsResponse:
    """Validate structured arguments strictly against the authoritative tool schema."""
    models: ModelRegistry = request.app.state.models
    tool = models.tools_by_id.get(body.tool_id)
    if tool is None:
        raise ApiError(
            status_code=404,
            error_code="tool_not_found",
            message=f"Tool '{body.tool_id}' is not registered in the catalog.",
        )
    result = validate_arguments_against_schema(tool, body.arguments)
    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None and not result.is_valid:
        telemetry.record_execution_outcome(status="validation_failure")
    return ValidateArgsResponse(
        correlation_id=get_correlation_id(request),
        tool_id=body.tool_id,
        validation=result,
        execution_authorized=False,
    )


@router.post("/propose", response_model=ProposeResponse)
def propose_tool(request: Request, body: ProposeRequest) -> ProposeResponse:
    """Run the unified read-only Phases 9-11 routing + extraction + validation pipeline."""
    settings: ApiSettings = request.app.state.settings
    models: ModelRegistry = request.app.state.models
    _check_limits(settings, body.text, top_k=body.top_k)
    ref_dt = _parse_ref_dt(body.reference_datetime)

    t0 = time.perf_counter()
    try:
        proposal = models.propose(body.text, top_k=body.top_k, reference_datetime=ref_dt)
    except ModelLifecycleError as exc:
        raise ApiError(
            status_code=503,
            error_code="inference_unavailable",
            message=str(exc),
        ) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    telemetry = getattr(request.app.state, "telemetry", None)
    extraction = proposal.extraction
    val_obj = getattr(extraction, "validation", None) if extraction is not None else None
    val_failed = bool(val_obj is not None and not getattr(val_obj, "is_valid", True))
    reason_str = str(proposal.routing_reason_code or proposal.proposal_status)
    max_p = proposal.calibrated_confidence
    if max_p is None and proposal.candidate_tools:
        first_prob = proposal.candidate_tools[0].get("calibrated_prob")
        if isinstance(first_prob, (int, float)):
            max_p = float(first_prob)
    if telemetry is not None:
        decision_str = str(proposal.decision_type or "").lower()
        telemetry.record_stage_latency("classification", elapsed_ms)
        telemetry.record_inference_outcome(
            outcome=reason_str,
            selected_tool=proposal.selected_tool,
            max_calibrated_prob=float(max_p) if isinstance(max_p, (int, float)) else None,
            ood_score=None,
            model_version=models.model_version,
            policy_version=models.policy_version,
            validation_failed=val_failed,
            clarification_requested=decision_str == "clarify"
            or bool(proposal.clarification_questions),
            abstained=decision_str == "abstain",
        )
    request.state.outcome = reason_str
    request.state.stage_timings_ms = {"classification": elapsed_ms}

    return ProposeResponse(
        correlation_id=get_correlation_id(request),
        proposal=proposal,
        model_version=models.model_version or "unavailable",
        policy_version=models.policy_version or "unavailable",
        latency_ms=elapsed_ms,
        execution_authorized=False,
    )
