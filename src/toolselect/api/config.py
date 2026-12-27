"""Environment-driven configuration for the ToolSelect FastAPI service (Phase 13).

Security invariants:
- No hardcoded production secrets or silent fallback to insecure defaults.
- ``auth_secret`` and ``confirmation_secret`` must be explicitly provided via
  environment variables or explicit constructor arguments (e.g., isolated tests).
- CORS origins are explicitly restricted; wildcard ``*`` is rejected.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

API_VERSION: Final[str] = "v1"
APP_VERSION: Final[str] = "0.1.0"
MIN_SECRET_LENGTH: Final[int] = 16


class ApiConfigError(ValueError):
    """Raised when required API configuration or secrets are missing or invalid."""


def _parse_csv(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ApiConfigError(f"Invalid boolean configuration value: {raw!r}")


class ApiSettings(BaseModel):
    """Validated runtime settings for the ToolSelect HTTP API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Required server-side secrets (never hardcoded)
    auth_secret: str
    confirmation_secret: str

    # Optional JSON map of static bearer token SHA-256 hex digest -> actor metadata
    auth_tokens_json: str | None = None

    # Artifact & database paths (server-controlled; never accepted via HTTP)
    catalog_path: Path = Path("catalog/tools_v2.json")
    policy_artifact_path: Path = Path(
        "artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json"
    )
    retrieval_index_dir: Path | None = Path("artifacts/retrieval_phase10/index_v2_full")
    slot_tagger_dir: Path | None = None
    embeddings_config_path: Path = Path("configs/embeddings_minilm_l6_v2.yaml")
    sandbox_db_path: Path = Path("artifacts/sandbox/api_sandbox.sqlite3")
    ops_db_path: Path = Path("artifacts/monitoring/ops.sqlite3")
    allowed_artifacts_root: Path = Path("artifacts")
    local_files_only: bool = True

    # Lifecycle & serving controls
    load_models_on_startup: bool = True
    seed_sandbox_if_empty: bool = True
    enable_admin_endpoints: bool = False
    monitoring_min_drift_samples: int = Field(default=30, ge=5, le=1000)
    register_available_bundles_on_startup: bool = True
    confirmation_ttl_seconds: int = Field(default=300, ge=30, le=3600)
    inference_runtime: str = (
        "auto"  # auto | native_sklearn | native_pytorch | onnx_runtime | onnx_int8
    )
    prune_unused_ood_features: bool = True
    onnx_artifact_dir: Path | None = None
    ort_num_threads: int = Field(default=4, ge=1, le=16)

    # Security & request limits
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    max_request_chars: int = Field(default=2000, ge=10, le=10000)
    max_top_k: int = Field(default=20, ge=1, le=30)
    default_page_limit: int = Field(default=50, ge=1, le=200)
    max_page_limit: int = Field(default=200, ge=1, le=500)

    @field_validator("auth_secret", "confirmation_secret")
    @classmethod
    def _validate_secret(cls, value: str) -> str:
        if not value or len(value.strip()) < MIN_SECRET_LENGTH:
            raise ApiConfigError(
                f"Secrets must be explicitly configured (min {MIN_SECRET_LENGTH} characters)."
            )
        return value

    @field_validator("cors_origins")
    @classmethod
    def _validate_cors_origins(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        for origin in origins:
            if origin.strip() == "*":
                raise ApiConfigError("Wildcard CORS origin '*' is not permitted.")
        return origins

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Load API settings strictly from ``TOOLSELECT_*`` environment variables."""
        auth_secret = os.environ.get("TOOLSELECT_AUTH_SECRET", "")
        confirmation_secret = os.environ.get("TOOLSELECT_CONFIRMATION_SECRET", "")
        if not auth_secret or not confirmation_secret:
            raise ApiConfigError(
                "Both TOOLSELECT_AUTH_SECRET and TOOLSELECT_CONFIRMATION_SECRET must be set "
                "in the environment."
            )

        retrieval_env = os.environ.get("TOOLSELECT_RETRIEVAL_INDEX_DIR")
        tagger_env = os.environ.get("TOOLSELECT_SLOT_TAGGER_DIR")
        onnx_env = os.environ.get("TOOLSELECT_ONNX_ARTIFACT_DIR")
        return cls(
            auth_secret=auth_secret,
            confirmation_secret=confirmation_secret,
            auth_tokens_json=os.environ.get("TOOLSELECT_AUTH_TOKENS_JSON"),
            catalog_path=Path(os.environ.get("TOOLSELECT_CATALOG_PATH", "catalog/tools_v2.json")),
            policy_artifact_path=Path(
                os.environ.get(
                    "TOOLSELECT_POLICY_ARTIFACT_PATH",
                    "artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json",
                )
            ),
            retrieval_index_dir=(
                Path(retrieval_env)
                if retrieval_env and retrieval_env.strip()
                else Path("artifacts/retrieval_phase10/index_v2_full")
            ),
            slot_tagger_dir=Path(tagger_env) if tagger_env and tagger_env.strip() else None,
            embeddings_config_path=Path(
                os.environ.get(
                    "TOOLSELECT_EMBEDDINGS_CONFIG_PATH",
                    "configs/embeddings_minilm_l6_v2.yaml",
                )
            ),
            sandbox_db_path=Path(
                os.environ.get(
                    "TOOLSELECT_SANDBOX_DB_PATH",
                    "artifacts/sandbox/api_sandbox.sqlite3",
                )
            ),
            ops_db_path=Path(
                os.environ.get(
                    "TOOLSELECT_OPS_DB_PATH",
                    "artifacts/monitoring/ops.sqlite3",
                )
            ),
            allowed_artifacts_root=Path(
                os.environ.get("TOOLSELECT_ALLOWED_ARTIFACTS_ROOT", "artifacts")
            ),
            local_files_only=_parse_bool(os.environ.get("TOOLSELECT_LOCAL_FILES_ONLY"), True),
            load_models_on_startup=_parse_bool(
                os.environ.get("TOOLSELECT_LOAD_MODELS_ON_STARTUP"), True
            ),
            seed_sandbox_if_empty=_parse_bool(
                os.environ.get("TOOLSELECT_SEED_SANDBOX_IF_EMPTY"), True
            ),
            enable_admin_endpoints=_parse_bool(
                os.environ.get("TOOLSELECT_ENABLE_ADMIN_ENDPOINTS"), False
            ),
            monitoring_min_drift_samples=int(
                os.environ.get("TOOLSELECT_MONITORING_MIN_DRIFT_SAMPLES", "30")
            ),
            register_available_bundles_on_startup=_parse_bool(
                os.environ.get("TOOLSELECT_REGISTER_AVAILABLE_BUNDLES"), True
            ),
            confirmation_ttl_seconds=int(
                os.environ.get("TOOLSELECT_CONFIRMATION_TTL_SECONDS", "300")
            ),
            inference_runtime=os.environ.get("TOOLSELECT_INFERENCE_RUNTIME", "auto").strip(),
            prune_unused_ood_features=_parse_bool(
                os.environ.get("TOOLSELECT_PRUNE_UNUSED_OOD_FEATURES"), True
            ),
            onnx_artifact_dir=Path(onnx_env) if onnx_env and onnx_env.strip() else None,
            ort_num_threads=int(os.environ.get("TOOLSELECT_ORT_NUM_THREADS", "4")),
            cors_origins=_parse_csv(
                os.environ.get("TOOLSELECT_CORS_ORIGINS"),
                ("http://localhost:5173", "http://127.0.0.1:5173"),
            ),
            max_request_chars=int(os.environ.get("TOOLSELECT_MAX_REQUEST_CHARS", "2000")),
            max_top_k=int(os.environ.get("TOOLSELECT_MAX_TOP_K", "20")),
        )
