"""Phase 17 monitoring, drift, reviewed feedback, and model lifecycle endpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from toolselect.api.auth import get_current_actor, require_admin
from toolselect.api.config import API_VERSION, ApiSettings
from toolselect.api.errors import ApiError
from toolselect.api.services import ModelRegistry
from toolselect.drift import evaluate_all_drift_checks, extract_reference_stats_from_policy
from toolselect.execution_types import ActorContext
from toolselect.feedback import (
    FeedbackError,
    OpsDatabase,
    export_reviewed_feedback_dataset,
    list_feedback,
    submit_feedback,
    transition_feedback_state,
)
from toolselect.model_registry import (
    ModelRegistryError,
    find_rollback_target,
    get_bundle,
    list_bundles,
    list_lifecycle_events,
    mark_bundle_active,
    register_bundle_from_policy,
    verify_bundle_compatibility,
)
from toolselect.observability import TelemetryCollector

router = APIRouter(prefix=f"/api/{API_VERSION}", tags=["monitoring"])


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class FeedbackSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback_type: str = Field(..., min_length=1, max_length=64)
    request_excerpt: str = Field(..., min_length=1, max_length=500)
    correlation_id: str | None = Field(default=None, max_length=64)
    predicted_tool_id: str | None = Field(default=None, max_length=128)
    expected_tool_id: str | None = Field(default=None, max_length=128)
    notes: str | None = Field(default=None, max_length=500)
    source_kind: str = Field(default="user_submitted", max_length=32)


class FeedbackReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to_state: str = Field(..., min_length=1, max_length=32)
    review_notes: str | None = Field(default=None, max_length=500)


class FeedbackExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_version: str | None = Field(default=None, max_length=64)


class ModelRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_artifact_path: str = Field(..., min_length=1, max_length=256)
    bundle_id: str | None = Field(default=None, max_length=128)


class ModelActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=256)


class ModelRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_rollback: bool = False
    target_bundle_id: str | None = Field(default=None, max_length=128)
    reason: str | None = Field(default=None, max_length=256)


def _get_ops_db(request: Request) -> OpsDatabase:
    ops_db: OpsDatabase | None = getattr(request.app.state, "ops_db", None)
    if ops_db is None:
        raise ApiError(
            status_code=503,
            error_code="ops_db_unavailable",
            message="Operational monitoring database is not available.",
        )
    return ops_db


def _get_telemetry(request: Request) -> TelemetryCollector:
    telemetry: TelemetryCollector | None = getattr(request.app.state, "telemetry", None)
    if telemetry is None:
        raise ApiError(
            status_code=503,
            error_code="telemetry_unavailable",
            message="Telemetry collector is not available.",
        )
    return telemetry


# ---------------------------------------------------------------------------
# Monitoring, traces, drift & Prometheus metrics
# ---------------------------------------------------------------------------
@router.get("/monitoring/summary")
def monitoring_summary(
    request: Request,
    model_version: str | None = Query(default=None, max_length=128),
    _actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """Return bounded operational metrics and observable inference distributions."""
    telemetry = _get_telemetry(request)
    models: ModelRegistry = request.app.state.models
    ops_db = _get_ops_db(request)

    snap = telemetry.snapshot(
        active_model_version=models.model_version,
        active_policy_version=models.policy_version,
        model_version_filter=model_version,
    )
    snap["active_bundle_id"] = models.active_bundle_id
    # Attach compact feedback queue counts scoped to caller's sandbox
    actor_fb = list_feedback(ops_db, sandbox_id=_actor.sandbox_id, limit=200)
    queue_counts: dict[str, int] = {}
    for row in actor_fb:
        st = str(row["review_state"])
        queue_counts[st] = queue_counts.get(st, 0) + 1
    snap["feedback_queue"] = {
        "total": len(actor_fb),
        "by_state": queue_counts,
    }
    return {"api_version": API_VERSION, "monitoring": snap}


@router.get("/monitoring/traces")
def monitoring_traces(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    _admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Return recent sanitized request traces (admin only; no raw prompts or tokens)."""
    telemetry = _get_telemetry(request)
    return {
        "api_version": API_VERSION,
        "traces": telemetry.recent_traces(limit=limit),
    }


@router.get("/monitoring/drift")
def monitoring_drift(
    request: Request,
    min_samples: int | None = Query(default=None, ge=5, le=1000),
    _actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """Evaluate lightweight PSI/JS/rate drift checks against policy/dev reference stats."""
    settings: ApiSettings = request.app.state.settings
    telemetry = _get_telemetry(request)
    models: ModelRegistry = request.app.state.models
    tool_ids = list(models.tools_by_id.keys())
    reference = extract_reference_stats_from_policy(models.policy_meta, tool_ids)
    observations = telemetry.get_drift_observations()
    eff_min = min_samples if min_samples is not None else settings.monitoring_min_drift_samples
    result = evaluate_all_drift_checks(
        observations=observations,
        reference=reference,
        min_samples=eff_min,
    )
    return {"api_version": API_VERSION, "drift": result}


@router.get("/monitoring/metrics", response_class=PlainTextResponse)
def prometheus_metrics(
    request: Request,
    _admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> PlainTextResponse:
    """Prometheus text exposition endpoint (admin authenticated)."""
    telemetry = _get_telemetry(request)
    return PlainTextResponse(
        content=telemetry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ---------------------------------------------------------------------------
# Reviewed feedback workflow
# ---------------------------------------------------------------------------
@router.post("/feedback", status_code=201)
def create_feedback(
    request: Request,
    body: FeedbackSubmitRequest,
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """Submit privacy-redacted structured feedback tied to active model/policy versions."""
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    try:
        record = submit_feedback(
            ops_db,
            sandbox_id=actor.sandbox_id,
            actor_id=actor.actor_id,
            feedback_type=body.feedback_type,
            request_excerpt=body.request_excerpt,
            correlation_id=body.correlation_id,
            predicted_tool_id=body.predicted_tool_id,
            expected_tool_id=body.expected_tool_id,
            notes=body.notes,
            model_version=models.model_version,
            policy_version=models.policy_version,
            catalog_version=models.catalog.catalog_version if models.catalog else None,
            source_kind=body.source_kind,
        )
    except FeedbackError as exc:
        code = "duplicate_feedback" if "Duplicate" in str(exc) else "invalid_feedback"
        status = 409 if code == "duplicate_feedback" else 422
        raise ApiError(status_code=status, error_code=code, message=str(exc)) from exc
    return {"api_version": API_VERSION, "feedback": record}


@router.get("/feedback")
def get_feedback_list(
    request: Request,
    review_state: str | None = Query(default=None),
    feedback_type: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """List feedback scoped strictly to caller's sandbox (admins see all actors)."""
    ops_db = _get_ops_db(request)
    actor_filter = None if actor.role == "admin" else actor.actor_id
    items = list_feedback(
        ops_db,
        sandbox_id=actor.sandbox_id,
        actor_id=actor_filter,
        review_state=review_state,
        feedback_type=feedback_type,
        limit=limit,
        offset=offset,
    )
    return {
        "api_version": API_VERSION,
        "sandbox_id": actor.sandbox_id,
        "total_returned": len(items),
        "items": items,
    }


@router.post("/feedback/{feedback_id}/review")
def review_feedback_item(
    request: Request,
    feedback_id: str,
    body: FeedbackReviewRequest,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Transition a feedback item through the review state machine (admin only)."""
    ops_db = _get_ops_db(request)
    try:
        updated = transition_feedback_state(
            ops_db,
            feedback_id=feedback_id,
            sandbox_id=admin.sandbox_id,
            to_state=body.to_state,
            reviewer_id=admin.actor_id,
            review_notes=body.review_notes,
        )
    except KeyError as exc:
        raise ApiError(status_code=404, error_code="feedback_not_found", message=str(exc)) from exc
    except FeedbackError as exc:
        raise ApiError(
            status_code=409, error_code="invalid_review_transition", message=str(exc)
        ) from exc
    return {"api_version": API_VERSION, "feedback": updated}


@router.post("/feedback/export")
def export_feedback_candidate(
    request: Request,
    body: FeedbackExportRequest,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Export eligible accepted_correction items to a separate candidate JSONL (admin only)."""
    settings: ApiSettings = request.app.state.settings
    ops_db = _get_ops_db(request)
    export_dir = settings.ops_db_path.parent / "feedback_exports"
    try:
        manifest = export_reviewed_feedback_dataset(
            ops_db,
            sandbox_id=admin.sandbox_id,
            output_dir=export_dir,
            candidate_version=body.candidate_version,
        )
    except FeedbackError as exc:
        raise ApiError(
            status_code=422, error_code="feedback_export_rejected", message=str(exc)
        ) from exc
    return {"api_version": API_VERSION, "export": manifest}


# ---------------------------------------------------------------------------
# Model registry, compatibility checks, promotion & rollback
# ---------------------------------------------------------------------------
@router.get("/models")
def get_model_bundles(
    request: Request,
    _actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """List registered immutable model bundles and the active/rollback pointers."""
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    bundles = list_bundles(ops_db)
    rollback_target = find_rollback_target(ops_db, current_bundle_id=models.active_bundle_id)
    return {
        "api_version": API_VERSION,
        "active_bundle_id": models.active_bundle_id,
        "active_model_version": models.model_version,
        "active_policy_version": models.policy_version,
        "rollback_target_bundle_id": rollback_target["bundle_id"] if rollback_target else None,
        "bundles": bundles,
    }


@router.get("/models/events")
def get_model_events(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    _actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> dict[str, Any]:
    """List model lifecycle events (registrations, validations, activations, rollbacks)."""
    ops_db = _get_ops_db(request)
    return {
        "api_version": API_VERSION,
        "events": list_lifecycle_events(ops_db, limit=limit),
    }


@router.post("/models/register", status_code=201)
def register_model_bundle(
    request: Request,
    body: ModelRegisterRequest,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Register a server-side policy bundle confined to ``allowed_artifacts_root`` (admin)."""
    settings: ApiSettings = request.app.state.settings
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    if models.catalog is None:
        raise ApiError(
            status_code=503, error_code="catalog_unavailable", message="Catalog is not loaded."
        )
    try:
        bundle = register_bundle_from_policy(
            ops_db,
            policy_artifact_path=Path(body.policy_artifact_path),
            catalog=models.catalog,
            allowed_artifacts_root=settings.allowed_artifacts_root,
            bundle_id=body.bundle_id,
            prune_unused_ood_features=settings.prune_unused_ood_features,
            actor_id=admin.actor_id,
            mark_active=False,
        )
    except (ModelRegistryError, FileNotFoundError, ValueError) as exc:
        raise ApiError(
            status_code=422, error_code="bundle_registration_failed", message=str(exc)
        ) from exc
    return {"api_version": API_VERSION, "bundle": bundle}


@router.post("/models/{bundle_id}/validate")
def validate_model_bundle(
    request: Request,
    bundle_id: str,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Re-verify artifact checksums and catalog compatibility for a bundle (admin)."""
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    if models.catalog is None:
        raise ApiError(
            status_code=503, error_code="catalog_unavailable", message="Catalog is not loaded."
        )
    try:
        bundle = verify_bundle_compatibility(
            ops_db,
            bundle_id=bundle_id,
            catalog=models.catalog,
            actor_id=admin.actor_id,
        )
    except KeyError as exc:
        raise ApiError(status_code=404, error_code="bundle_not_found", message=str(exc)) from exc
    return {"api_version": API_VERSION, "bundle": bundle}


@router.post("/models/{bundle_id}/activate")
def activate_model_bundle(
    request: Request,
    bundle_id: str,
    body: ModelActivateRequest,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Atomically verify and activate a registered model bundle (admin only)."""
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    if models.catalog is None:
        raise ApiError(
            status_code=503, error_code="catalog_unavailable", message="Catalog is not loaded."
        )

    t0 = time.perf_counter()
    try:
        checked = verify_bundle_compatibility(
            ops_db,
            bundle_id=bundle_id,
            catalog=models.catalog,
            actor_id=admin.actor_id,
        )
    except KeyError as exc:
        raise ApiError(status_code=404, error_code="bundle_not_found", message=str(exc)) from exc

    if checked["compatibility_status"] != "compatible":
        raise ApiError(
            status_code=409,
            error_code="bundle_incompatible",
            message=f"Bundle cannot be activated: {checked['compatibility_detail']}",
        )

    try:
        models.activate_policy_bundle(
            Path(checked["policy_artifact_path"]),
            bundle_id=bundle_id,
        )
    except Exception as exc:
        raise ApiError(
            status_code=500,
            error_code="bundle_activation_failed",
            message="Failed to swap active model bundle; previous bundle remains active.",
        ) from exc

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    updated = mark_bundle_active(
        ops_db,
        bundle_id=bundle_id,
        actor_id=admin.actor_id,
        event_type="activated",
        reason=body.reason or "admin_promotion",
        duration_ms=elapsed_ms,
    )
    return {
        "api_version": API_VERSION,
        "bundle": updated,
        "activation_ms": round(elapsed_ms, 4),
    }


@router.post("/models/rollback")
def rollback_model_bundle(
    request: Request,
    body: ModelRollbackRequest,
    admin: ActorContext = Depends(require_admin),  # noqa: B008
) -> dict[str, Any]:
    """Atomically roll back to the previous compatible model bundle (admin + confirm)."""
    if not body.confirm_rollback:
        raise ApiError(
            status_code=422,
            error_code="rollback_confirmation_required",
            message="Explicit confirm_rollback=true is required to perform a model rollback.",
        )
    ops_db = _get_ops_db(request)
    models: ModelRegistry = request.app.state.models
    if models.catalog is None:
        raise ApiError(
            status_code=503, error_code="catalog_unavailable", message="Catalog is not loaded."
        )

    if body.target_bundle_id:
        target = get_bundle(ops_db, body.target_bundle_id)
        if target is None:
            raise ApiError(
                status_code=404,
                error_code="bundle_not_found",
                message=f"Target bundle '{body.target_bundle_id}' not found.",
            )
    else:
        target = find_rollback_target(ops_db, current_bundle_id=models.active_bundle_id)
        if target is None:
            raise ApiError(
                status_code=409,
                error_code="no_rollback_target",
                message="No previous compatible model bundle is available for rollback.",
            )

    t0 = time.perf_counter()
    checked = verify_bundle_compatibility(
        ops_db,
        bundle_id=str(target["bundle_id"]),
        catalog=models.catalog,
        actor_id=admin.actor_id,
    )
    if checked["compatibility_status"] != "compatible":
        raise ApiError(
            status_code=409,
            error_code="rollback_target_incompatible",
            message=(
                f"Rollback target failed compatibility checks: {checked['compatibility_detail']}"
            ),
        )

    models.activate_policy_bundle(
        Path(checked["policy_artifact_path"]),
        bundle_id=str(target["bundle_id"]),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    updated = mark_bundle_active(
        ops_db,
        bundle_id=str(target["bundle_id"]),
        actor_id=admin.actor_id,
        event_type="rolled_back",
        reason=body.reason or "admin_rollback",
        duration_ms=elapsed_ms,
    )
    return {
        "api_version": API_VERSION,
        "bundle": updated,
        "rollback_ms": round(elapsed_ms, 4),
    }
