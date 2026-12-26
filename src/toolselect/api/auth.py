"""Server-side bearer token authentication and RBAC dependencies (Phase 13).

Security invariants:
- Actor identity, role, sandbox_id, and permissions are derived strictly from verified
  server-side authentication tokens (HMAC-SHA256 signed tokens or pre-registered
  SHA-256 hashed static tokens loaded from environment configuration).
- Client-supplied headers or body fields claiming roles, actors, or authorization are
  never trusted.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from toolselect.api.errors import ApiError
from toolselect.execution_types import ROLE_PERMISSIONS, ActorContext

_bearer_scheme = HTTPBearer(auto_error=False)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def issue_access_token(
    actor: ActorContext,
    *,
    auth_secret: str,
    ttl_seconds: int = 3600,
    now_epoch: float | None = None,
) -> str:
    """Mint a compact HMAC-SHA256 signed bearer token bound to ``actor``."""
    if actor.role not in ROLE_PERMISSIONS:
        raise ValueError(f"Unknown sandbox role: {actor.role!r}")
    now = int(time.time() if now_epoch is None else now_epoch)
    payload = {
        "sub": actor.actor_id,
        "role": actor.role,
        "sandbox_id": actor.sandbox_id,
        "perms": sorted(actor.permissions),
        "active": bool(actor.is_active),
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    encoded = _b64url_encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    sig = hmac.new(auth_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"ts1.{encoded}.{_b64url_encode(sig)}"


def verify_access_token(
    token: str,
    *,
    auth_secret: str,
    now_epoch: float | None = None,
) -> ActorContext:
    """Verify an HMAC-SHA256 signed ``ts1.*`` bearer token and return ``ActorContext``."""
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "ts1":
        raise ApiError(
            status_code=401,
            error_code="invalid_token_format",
            message="Invalid authentication token.",
        )
    _prefix, encoded, sig_b64 = parts
    expected_sig = hmac.new(
        auth_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(_b64url_encode(expected_sig), sig_b64):
        raise ApiError(
            status_code=401,
            error_code="invalid_token_signature",
            message="Invalid authentication token.",
        )
    try:
        payload = json.loads(_b64url_decode(encoded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ApiError(
            status_code=401,
            error_code="invalid_token_payload",
            message="Invalid authentication token.",
        ) from exc

    now = time.time() if now_epoch is None else now_epoch
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or now >= exp:
        raise ApiError(
            status_code=401,
            error_code="token_expired",
            message="Authentication token has expired.",
        )

    role = str(payload.get("role", ""))
    if role not in ROLE_PERMISSIONS:
        raise ApiError(
            status_code=401,
            error_code="invalid_token_role",
            message="Authentication token carries an unsupported role.",
        )

    actor = ActorContext(
        actor_id=str(payload["sub"]),
        role=role,
        sandbox_id=str(payload["sandbox_id"]),
        permissions=frozenset(str(p) for p in payload.get("perms", ())),
        is_active=bool(payload.get("active", True)),
    )
    if not actor.is_active:
        raise ApiError(
            status_code=403,
            error_code="inactive_actor",
            message="Authenticated actor account is inactive.",
        )
    return actor


class TokenRegistry:
    """Server-side registry of SHA-256 hashed static tokens + HMAC token verifier."""

    def __init__(self, *, auth_secret: str, tokens_json: str | None = None) -> None:
        self._auth_secret = auth_secret
        self._static_tokens: dict[str, ActorContext] = {}
        if tokens_json and tokens_json.strip():
            raw: dict[str, dict[str, Any]] = json.loads(tokens_json)
            for token_sha256, meta in raw.items():
                self._static_tokens[token_sha256.lower()] = ActorContext(
                    actor_id=str(meta["actor_id"]),
                    role=str(meta["role"]),
                    sandbox_id=str(meta["sandbox_id"]),
                    permissions=frozenset(str(p) for p in meta.get("permissions", ())),
                    is_active=bool(meta.get("is_active", True)),
                )

    def authenticate(self, raw_token: str) -> ActorContext:
        if raw_token.startswith("ts1."):
            return verify_access_token(raw_token, auth_secret=self._auth_secret)

        digest = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        for stored_digest, actor in self._static_tokens.items():
            if hmac.compare_digest(stored_digest, digest):
                if not actor.is_active:
                    raise ApiError(
                        status_code=403,
                        error_code="inactive_actor",
                        message="Authenticated actor account is inactive.",
                    )
                return actor

        raise ApiError(
            status_code=401,
            error_code="invalid_credentials",
            message="Invalid authentication token.",
        )


def get_current_actor(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),  # noqa: B008
) -> ActorContext:
    """FastAPI dependency returning the verified server-side ``ActorContext``."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise ApiError(
            status_code=401,
            error_code="authentication_required",
            message="Bearer authentication token is required.",
        )
    registry: TokenRegistry = request.app.state.token_registry
    return registry.authenticate(credentials.credentials)


def require_admin(
    actor: ActorContext = Depends(get_current_actor),  # noqa: B008
) -> ActorContext:
    """Restrict administrative endpoints strictly to active ``admin`` actors."""
    if actor.role != "admin":
        raise ApiError(
            status_code=403,
            error_code="admin_role_required",
            message="This operation requires the admin role.",
        )
    return actor
