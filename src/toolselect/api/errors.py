"""Structured error handling, correlation IDs, and sanitization for the API (Phase 13)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from toolselect.api.config import API_VERSION

logger = logging.getLogger("toolselect.api")


class ErrorResponse(BaseModel):
    """Consistent sanitized JSON error envelope."""

    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    error_code: str
    message: str
    correlation_id: str
    details: dict[str, Any] | None = None


class ApiError(Exception):
    """Typed application error mapped directly to a sanitized HTTP response."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details


def get_correlation_id(request: Request) -> str:
    """Return the correlation ID attached to the current HTTP request."""
    cid = getattr(request.state, "correlation_id", None)
    if isinstance(cid, str) and cid:
        return cid
    return f"req_{uuid.uuid4().hex[:12]}"


def install_middleware_and_handlers(app: FastAPI) -> None:
    """Attach correlation-ID/timing middleware and sanitized exception handlers."""

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Any:
        incoming = request.headers.get("X-Correlation-ID", "").strip()
        if incoming and len(incoming) <= 64 and all(c.isalnum() or c in "-_" for c in incoming):
            corr_id = incoming
        else:
            corr_id = f"req_{uuid.uuid4().hex[:12]}"
        request.state.correlation_id = corr_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Correlation-ID"] = corr_id
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.3f}"
        response.headers["X-API-Version"] = API_VERSION
        telemetry = getattr(request.app.state, "telemetry", None)
        if telemetry is not None:
            models = getattr(request.app.state, "models", None)
            stage_timings = getattr(request.state, "stage_timings_ms", None)
            telemetry.record_http_request(
                correlation_id=corr_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=elapsed_ms,
                model_version=getattr(models, "model_version", None),
                policy_version=getattr(models, "policy_version", None),
                outcome=getattr(request.state, "outcome", None),
                error_class=getattr(request.state, "error_class", None),
                stage_timings_ms=stage_timings if isinstance(stage_timings, dict) else None,
            )
            telemetry.record_stage_latency("request_processing", elapsed_ms)
        logger.info(
            "http_request method=%s path=%s status=%s duration_ms=%.3f correlation_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            corr_id,
        )
        return response

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            correlation_id=get_correlation_id(request),
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "type": str(err.get("type", "validation_error")),
                "msg": str(err.get("msg", "Invalid input.")),
            }
            for err in exc.errors()[:20]
        ]
        body = ErrorResponse(
            error_code="request_validation_failed",
            message="Request payload failed validation.",
            correlation_id=get_correlation_id(request),
            details={"errors": sanitized_errors},
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        body = ErrorResponse(
            error_code=f"http_{exc.status_code}",
            message=str(exc.detail) if exc.detail else "Request failed.",
            correlation_id=get_correlation_id(request),
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        corr_id = get_correlation_id(request)
        logger.error(
            "unhandled_error type=%s correlation_id=%s",
            type(exc).__name__,
            corr_id,
        )
        body = ErrorResponse(
            error_code="internal_server_error",
            message="An internal error occurred. Reference the correlation_id for diagnostics.",
            correlation_id=corr_id,
        )
        return JSONResponse(status_code=500, content=body.model_dump())
