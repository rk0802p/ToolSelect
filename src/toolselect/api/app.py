"""FastAPI application factory with persistent lifecycle management (Phase 13)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from toolselect.api.auth import TokenRegistry
from toolselect.api.config import API_VERSION, APP_VERSION, ApiSettings
from toolselect.api.errors import install_middleware_and_handlers
from toolselect.api.routers import catalog, execution, health, inference, sandbox
from toolselect.api.services import ModelRegistry, SandboxService


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Build and configure the ToolSelect FastAPI application."""
    cfg = settings if settings is not None else ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        models = ModelRegistry(cfg)
        if cfg.load_models_on_startup:
            models.load_all()
        else:
            models._load_catalog()

        sandbox_service = SandboxService(cfg, models.catalog)
        sandbox_service.initialize()

        app.state.settings = cfg
        app.state.token_registry = TokenRegistry(
            auth_secret=cfg.auth_secret,
            tokens_json=cfg.auth_tokens_json,
        )
        app.state.models = models
        app.state.sandbox = sandbox_service
        try:
            yield
        finally:
            sandbox_service.shutdown()
            models.shutdown()

    app = FastAPI(
        title="ToolSelect API",
        description=(
            "CPU-first, trainable natural-language tool selection, routing, structured "
            "argument extraction, and authorized synthetic sandbox execution API. "
            "All tool execution is strictly confined to local synthetic data."
        ),
        version=APP_VERSION,
        openapi_url=f"/api/{API_VERSION}/openapi.json",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    # Explicit, restricted CORS policy (wildcard '*' is rejected by ApiSettings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Correlation-ID"],
        expose_headers=["X-Correlation-ID", "X-Response-Time-Ms", "X-API-Version"],
    )

    install_middleware_and_handlers(app)

    app.include_router(health.router)
    app.include_router(catalog.router)
    app.include_router(inference.router)
    app.include_router(execution.router)
    app.include_router(sandbox.router)

    return app


def create_app_from_env() -> FastAPI:
    """ASGI factory entrypoint for ``uvicorn --factory toolselect.api.app:create_app_from_env``."""
    return create_app(ApiSettings.from_env())
