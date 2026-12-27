"""Optional Model Context Protocol (MCP) stdio server for ToolSelect (Phase 18).

Key design and security invariants:
- Optional integration: importing this module does not force core ML/CLI users
  to install ``mcp``. Call ``require_mcp_sdk()`` or instantiate the server only
  when the ``mcp`` extra is installed.
- Reuses existing ``ModelRegistry``, ``SandboxExecutor``, and
  ``TelemetryCollector`` directly — no parallel execution or routing paths.
- Trusted server-side ``ActorContext``: client tool arguments can never set
  ``actor_id``, ``role``, ``sandbox_id``, ``permissions``, or
  ``execution_authorized``.
- Least-privilege default: ``allow_sandbox_execution=False`` by default.
  Administrative operations (model activation/rollback, feedback export,
  sandbox reset) are never exposed via MCP.
- Strict stdio isolation: all operational logging goes to ``stderr`` so
  ``stdout`` carries only clean JSON-RPC protocol frames.
- Read-only resources expose only public catalog metadata, active non-sensitive
  model metadata, sanitized aggregate evaluation metrics, and architecture
  overview. Raw datasets, secrets, private logs, and arbitrary filesystem paths
  are strictly inaccessible.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from toolselect.api.auth import verify_access_token
from toolselect.api.config import APP_VERSION, ApiSettings
from toolselect.api.services import ModelRegistry, SandboxService
from toolselect.catalog import ToolCatalog, ToolDefinition
from toolselect.execution_types import ROLE_PERMISSIONS, ActorContext, ExecutionStatus
from toolselect.mcp_naming import (
    FORBIDDEN_PRIVILEGE_ARGS,
    META_CLASSIFY_REQUEST,
    META_CONFIRM_EXECUTE,
    META_INSPECT_AUDIT,
    META_INSPECT_TOOL,
    META_PREVIEW_OP,
    META_PROPOSE_TOOL,
    META_RETRIEVE_TOOLS,
    META_VALIDATE_ARGS,
    PROMPT_SAFE_WORKFLOW,
    RESOURCE_ARCH_OVERVIEW,
    RESOURCE_CATALOG_SUMMARY,
    RESOURCE_EVAL_SUMMARY,
    RESOURCE_MODEL_ACTIVE,
    RESOURCE_TOOL_PREFIX,
    McpCatalogMap,
    build_mcp_tool_descriptor,
    build_meta_tool_descriptors,
    is_mcp_sdk_available,
)
from toolselect.observability import TelemetryCollector, redact_text
from toolselect.retrieval import DynamicCatalogRegistry
from toolselect.sandbox_executor import query_audit_log
from toolselect.sandbox_handlers import APPROVED_HANDLERS
from toolselect.validation import validate_arguments_against_schema

logger = logging.getLogger("toolselect.mcp")

_DEFAULT_EVAL_SUMMARY_PATH = Path("frontend/public/data/evaluation_summary.json")


def require_mcp_sdk() -> None:
    """Raise an actionable RuntimeError if the optional ``mcp`` extra is missing."""
    if not is_mcp_sdk_available():
        raise RuntimeError(
            "Optional 'mcp' Python SDK is not installed. "
            "Install it with: uv sync --extra mcp  (or pip install 'toolselect[mcp]')."
        )


def _configure_stdio_logging() -> None:
    """Ensure all Python logging targets stderr so stdout remains pure JSON-RPC."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
            handler.setStream(sys.stderr)
    if not root.handlers:
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        root.addHandler(stderr_handler)
    logger.setLevel(logging.INFO)


@dataclass(frozen=True)
class McpServerConfig:
    """Configuration for a local ToolSelect MCP stdio server."""

    api_settings: ApiSettings
    actor: ActorContext
    allow_sandbox_execution: bool = False
    expose_catalog_tools: bool = True
    eval_summary_path: Path = _DEFAULT_EVAL_SUMMARY_PATH
    overlay_path: Path | None = None
    allowed_overlay_tool_ids: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_env(cls) -> McpServerConfig:
        """Build trusted MCP config from environment variables.

        Requires ``TOOLSELECT_MCP_ACCESS_TOKEN`` (signed with
        ``TOOLSELECT_AUTH_SECRET``) OR explicit
        ``TOOLSELECT_MCP_DEV_ACTOR_ID`` + ``TOOLSELECT_MCP_DEV_ROLE`` +
        ``TOOLSELECT_MCP_DEV_SANDBOX_ID`` for local synthetic demos.
        """
        api_settings = ApiSettings.from_env()
        token = os.environ.get("TOOLSELECT_MCP_ACCESS_TOKEN", "").strip()
        if token:
            actor = verify_access_token(token, auth_secret=api_settings.auth_secret)
        else:
            dev_actor_id = os.environ.get("TOOLSELECT_MCP_DEV_ACTOR_ID", "mcp_demo_viewer").strip()
            dev_role = os.environ.get("TOOLSELECT_MCP_DEV_ROLE", "viewer").strip()
            dev_sandbox_id = os.environ.get("TOOLSELECT_MCP_DEV_SANDBOX_ID", "sbx_acme").strip()
            if dev_role not in ROLE_PERMISSIONS:
                raise ValueError(f"Unsupported TOOLSELECT_MCP_DEV_ROLE: {dev_role!r}")
            # Never silently grant admin via fallback dev identity.
            if dev_role == "admin":
                raise ValueError(
                    "TOOLSELECT_MCP_DEV_ROLE='admin' is not allowed without a signed "
                    "TOOLSELECT_MCP_ACCESS_TOKEN."
                )
            actor = ActorContext(
                actor_id=dev_actor_id,
                role=dev_role,
                sandbox_id=dev_sandbox_id,
                permissions=ROLE_PERMISSIONS[dev_role],
            )
        allow_exec = os.environ.get("TOOLSELECT_MCP_ALLOW_EXECUTION", "false").lower() == "true"
        expose_cat = os.environ.get("TOOLSELECT_MCP_EXPOSE_CATALOG_TOOLS", "true").lower() == "true"
        overlay_raw = os.environ.get("TOOLSELECT_MCP_OVERLAY_PATH", "").strip()
        return cls(
            api_settings=api_settings,
            actor=actor,
            allow_sandbox_execution=allow_exec,
            expose_catalog_tools=expose_cat,
            overlay_path=Path(overlay_raw) if overlay_raw else None,
        )


def _reject_privilege_args(arguments: dict[str, Any]) -> str | None:
    """Return error message if a client tries to pass forbidden privilege fields."""
    bad = sorted(k for k in arguments if k in FORBIDDEN_PRIVILEGE_ARGS)
    if bad:
        return (
            f"Client-supplied privilege/identity argument(s) are forbidden: {', '.join(bad)}. "
            "Actor identity and authorization are derived strictly from server-side context."
        )
    return None


def _parse_reference_time(raw: Any) -> datetime | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ValueError("reference_time must be an ISO-8601 string with timezone.")
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("reference_time must include an explicit timezone offset.")
    return dt


class ToolSelectMcpRuntime:
    """Reusable core runtime backing the MCP protocol handlers.

    Separated from stdio transport so tests can verify initialization, schema
    accuracy, authorization, and telemetry cleanly alongside full SDK stdio tests.
    """

    def __init__(
        self,
        config: McpServerConfig,
        *,
        models: ModelRegistry | None = None,
        sandbox: SandboxService | None = None,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        self.config = config
        self.models = models or ModelRegistry(config.api_settings)
        self.owns_models = models is None
        self.sandbox = sandbox
        self.owns_sandbox = sandbox is None
        self.telemetry = telemetry or TelemetryCollector()
        self.catalog_map: McpCatalogMap | None = None
        self.dynamic_registry: DynamicCatalogRegistry | None = None
        self._initialized = False
        self.startup_ms: float = 0.0

    def initialize(self) -> None:
        if self._initialized:
            return
        t0 = time.perf_counter()
        if self.owns_models:
            if self.config.api_settings.load_models_on_startup:
                self.models.load_all()
            else:
                self.models._load_catalog()
        if self.models.catalog is None:
            raise RuntimeError("ToolSelect catalog failed to load for MCP server.")

        if self.sandbox is None:
            self.sandbox = SandboxService(self.config.api_settings, self.models.catalog)
            self.sandbox.initialize()
        if not self.sandbox.is_ready():
            raise RuntimeError("ToolSelect synthetic sandbox failed to initialize for MCP server.")

        self.telemetry.set_allowed_tools(frozenset(self.models.tools_by_id.keys()))
        self.catalog_map = McpCatalogMap.from_catalog(self.models.catalog, active_only=True)

        if self.config.overlay_path is not None:
            self.dynamic_registry = DynamicCatalogRegistry.load_overlay(
                self.models.catalog, self.config.overlay_path
            )

        self.startup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._initialized = True

    def shutdown(self) -> None:
        if self.owns_sandbox and self.sandbox is not None:
            self.sandbox.shutdown()
        if self.owns_models:
            self.models.shutdown()
        self._initialized = False

    def _active_catalog(self) -> ToolCatalog:
        if self.models.catalog is None:
            raise RuntimeError("Catalog is not loaded.")
        return self.models.catalog

    def _resolve_tool(self, identifier: str) -> ToolDefinition | None:
        catalog = self._active_catalog()
        tool = catalog.find_tool(identifier)
        if tool is not None:
            return tool
        if self.catalog_map is not None:
            canonical = self.catalog_map.mcp_to_canonical.get(identifier)
            if canonical is not None:
                return catalog.find_tool(canonical)
        return None

    def list_tool_descriptors(self) -> list[dict[str, Any]]:
        """Return all MCP tool descriptors (meta-tools + optional catalog tools)."""
        self.initialize()
        descriptors = build_meta_tool_descriptors(
            allow_sandbox_execution=self.config.allow_sandbox_execution
        )
        if self.config.expose_catalog_tools:
            catalog = self._active_catalog()
            for tool in catalog.tools:
                if tool.availability.value != "active":
                    continue
                descriptors.append(
                    build_mcp_tool_descriptor(
                        tool,
                        is_overlay=False,
                        approved_handlers=APPROVED_HANDLERS,
                    )
                )
            if self.dynamic_registry is not None:
                base_ids = set(catalog.tool_ids)
                for tid, raw in sorted(self.dynamic_registry.overlay.added_tools.items()):
                    if tid in base_ids:
                        continue
                    if (
                        self.config.allowed_overlay_tool_ids
                        and tid not in self.config.allowed_overlay_tool_ids
                    ):
                        continue
                    ov_tool = ToolDefinition.model_validate(raw)
                    # Dynamic overlay tools stay non-executable unless an approved handler exists.
                    descriptors.append(
                        build_mcp_tool_descriptor(
                            ov_tool,
                            is_overlay=True,
                            approved_handlers=APPROVED_HANDLERS,
                        )
                    )
        return descriptors

    def call_tool(
        self, name: str, raw_arguments: dict[str, Any] | None
    ) -> tuple[dict[str, Any], bool]:
        """Dispatch an MCP tool call and return ``(json_payload, is_error)``."""
        self.initialize()
        t0 = time.perf_counter()
        correlation_id = f"mcp_{uuid.uuid4().hex[:16]}"
        args = raw_arguments if isinstance(raw_arguments, dict) else {}

        priv_err = _reject_privilege_args(args)
        if priv_err is not None:
            dur = (time.perf_counter() - t0) * 1000.0
            self.telemetry.record_mcp_call(
                tool_name=name,
                duration_ms=dur,
                outcome="permission_denied",
                error_class="forbidden_privilege_arg",
                permission_denied=True,
            )
            return (
                {
                    "ok": False,
                    "error_code": "forbidden_privilege_arg",
                    "message": priv_err,
                    "correlation_id": correlation_id,
                },
                True,
            )

        try:
            payload, is_error, outcome, err_cls, perm_denied, conf_req = self._dispatch_tool(
                name, args, correlation_id
            )
        except Exception as exc:
            logger.warning(
                "mcp_tool_error correlation_id=%s tool=%s type=%s",
                correlation_id,
                name,
                type(exc).__name__,
            )
            payload = {
                "ok": False,
                "error_code": "internal_error",
                "message": "Tool execution encountered an internal error.",
                "correlation_id": correlation_id,
            }
            is_error = True
            outcome = "error"
            err_cls = type(exc).__name__
            perm_denied = False
            conf_req = False

        dur = (time.perf_counter() - t0) * 1000.0
        self.telemetry.record_mcp_call(
            tool_name=name,
            duration_ms=dur,
            outcome=outcome,
            error_class=err_cls,
            permission_denied=perm_denied,
            confirmation_required=conf_req,
        )
        payload.setdefault("correlation_id", correlation_id)
        payload.setdefault("latency_ms", round(dur, 3))
        payload.setdefault("model_version", self.models.model_version)
        payload.setdefault("catalog_version", self._active_catalog().catalog_version)
        return payload, is_error

    def _dispatch_tool(
        self, name: str, args: dict[str, Any], correlation_id: str
    ) -> tuple[dict[str, Any], bool, str, str | None, bool, bool]:
        if name == META_CLASSIFY_REQUEST:
            query = str(args.get("query", "")).strip()
            if not query or len(query) > 2000:
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_input",
                        "message": "query must be a non-empty string up to 2000 characters.",
                    },
                    True,
                    "invalid_input",
                    "invalid_input",
                    False,
                    False,
                )
            decision = self.models.classify(query)
            return (
                {
                    "ok": True,
                    "decision_type": decision.decision_type.value,
                    "selected_tool": decision.selected_tool,
                    "calibrated_confidence": decision.calibrated_confidence,
                    "candidate_tools": decision.candidate_tools,
                    "reason_code": decision.reason_code,
                    "uncertainty_scores": decision.uncertainty_scores,
                    "execution_authorized": False,
                    "policy_version": self.models.policy_version,
                },
                False,
                decision.decision_type.value,
                None,
                False,
                False,
            )

        if name == META_RETRIEVE_TOOLS:
            query = str(args.get("query", "")).strip()
            top_k_raw = args.get("top_k", 5)
            if not query or len(query) > 2000:
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_input",
                        "message": "query must be a non-empty string up to 2000 characters.",
                    },
                    True,
                    "invalid_input",
                    "invalid_input",
                    False,
                    False,
                )
            if (
                not isinstance(top_k_raw, int)
                or isinstance(top_k_raw, bool)
                or not 1 <= top_k_raw <= 30
            ):
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_input",
                        "message": "top_k must be an integer between 1 and 30.",
                    },
                    True,
                    "invalid_input",
                    "invalid_input",
                    False,
                    False,
                )
            candidates = self.models.retrieve(query, method="tfidf_wordchar", top_k=top_k_raw)
            return (
                {
                    "ok": True,
                    "strategy": "tfidf_wordchar",
                    "score_semantics": "ranking_score_not_probability",
                    "candidates": candidates,
                    "execution_authorized": False,
                },
                False,
                "retrieved",
                None,
                False,
                False,
            )

        if name == META_PROPOSE_TOOL:
            query = str(args.get("query", "")).strip()
            if not query or len(query) > 2000:
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_input",
                        "message": "query must be a non-empty string up to 2000 characters.",
                    },
                    True,
                    "invalid_input",
                    "invalid_input",
                    False,
                    False,
                )
            try:
                ref_time = _parse_reference_time(args.get("reference_time"))
            except ValueError as exc:
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_reference_time",
                        "message": str(exc),
                    },
                    True,
                    "invalid_input",
                    "invalid_reference_time",
                    False,
                    False,
                )
            proposal = self.models.propose(query, reference_datetime=ref_time)
            data = proposal.model_dump(mode="json")
            data["ok"] = True
            data["execution_authorized"] = False
            return (data, False, str(proposal.proposal_status), None, False, False)

        if name == META_INSPECT_TOOL:
            tool_id = str(args.get("tool_id", "")).strip()
            tool = self._resolve_tool(tool_id)
            if tool is None:
                return (
                    {
                        "ok": False,
                        "error_code": "tool_not_found",
                        "message": (
                            f"Unknown tool identifier: {redact_text(tool_id, max_chars=80)!r}."
                        ),
                    },
                    True,
                    "tool_not_found",
                    "tool_not_found",
                    False,
                    False,
                )
            desc = build_mcp_tool_descriptor(tool, approved_handlers=APPROVED_HANDLERS)
            return (
                {
                    "ok": True,
                    "tool_id": tool.tool_id,
                    "mcp_name": desc["name"],
                    "description": tool.description,
                    "required_parameters": list(tool.required_parameters),
                    "optional_parameters": list(tool.optional_parameters),
                    "input_schema": desc["inputSchema"],
                    "meta": desc["meta"],
                },
                False,
                "inspected",
                None,
                False,
                False,
            )

        if name == META_VALIDATE_ARGS:
            tool_id = str(args.get("tool_id", "")).strip()
            candidate_args = args.get("arguments")
            tool = self._resolve_tool(tool_id)
            if tool is None:
                return (
                    {
                        "ok": False,
                        "error_code": "tool_not_found",
                        "message": (
                            f"Unknown tool identifier: {redact_text(tool_id, max_chars=80)!r}."
                        ),
                    },
                    True,
                    "tool_not_found",
                    "tool_not_found",
                    False,
                    False,
                )
            if not isinstance(candidate_args, dict):
                return (
                    {
                        "ok": False,
                        "error_code": "invalid_input",
                        "message": "arguments must be a JSON object.",
                    },
                    True,
                    "invalid_input",
                    "invalid_input",
                    False,
                    False,
                )
            validation = validate_arguments_against_schema(tool, candidate_args)
            return (
                {
                    "ok": True,
                    "tool_id": tool.tool_id,
                    "validation": validation.model_dump(mode="json"),
                    "execution_authorized": False,
                    "semantic_note": (
                        "Schema validity confirms structural compliance only; it does not "
                        "verify semantic accuracy or authorize execution."
                    ),
                },
                False,
                "valid" if validation.is_valid else "validation_failed",
                None if validation.is_valid else "schema_validation_failed",
                False,
                False,
            )

        if name == META_PREVIEW_OP:
            return self._execute_sandbox_tool(
                str(args.get("tool_id", "")).strip(),
                args.get("arguments"),
                correlation_id=correlation_id,
                dry_run=True,
                confirmation_id=None,
                idempotency_key=None,
            )

        if name == META_CONFIRM_EXECUTE:
            if not self.config.allow_sandbox_execution:
                return (
                    {
                        "ok": False,
                        "error_code": "execution_disabled",
                        "message": (
                            "Sandbox mutation execution is disabled for this MCP server "
                            "(least-privilege default)."
                        ),
                    },
                    True,
                    "permission_denied",
                    "execution_disabled",
                    True,
                    False,
                )
            conf_id = str(args.get("confirmation_id", "")).strip()
            if not conf_id:
                return (
                    {
                        "ok": False,
                        "error_code": "confirmation_required",
                        "message": "A bound confirmation_id is required.",
                    },
                    True,
                    "confirmation_required",
                    "confirmation_required",
                    False,
                    True,
                )
            idem = args.get("idempotency_key")
            return self._execute_sandbox_tool(
                str(args.get("tool_id", "")).strip(),
                args.get("arguments"),
                correlation_id=correlation_id,
                dry_run=False,
                confirmation_id=conf_id,
                idempotency_key=str(idem).strip()
                if isinstance(idem, str) and idem.strip()
                else None,
            )

        if name == META_INSPECT_AUDIT:
            limit_raw = args.get("limit", 20)
            limit = (
                limit_raw if isinstance(limit_raw, int) and not isinstance(limit_raw, bool) else 20
            )
            limit = max(1, min(limit, 100))
            corr_filter = args.get("correlation_id")
            assert self.sandbox is not None and self.sandbox.db is not None
            records = query_audit_log(
                self.sandbox.db,
                sandbox_id=self.config.actor.sandbox_id,
                actor_id=(
                    None if self.config.actor.role == "admin" else self.config.actor.actor_id
                ),
                correlation_id=(
                    str(corr_filter).strip()
                    if isinstance(corr_filter, str) and corr_filter.strip()
                    else None
                ),
                limit=limit,
            )
            return (
                {
                    "ok": True,
                    "sandbox_id": self.config.actor.sandbox_id,
                    "count": len(records),
                    "records": [r.model_dump(mode="json") for r in records],
                },
                False,
                "audit_inspected",
                None,
                False,
                False,
            )

        # Canonical catalog tool invocation via SandboxExecutor
        canonical_id = (
            self.catalog_map.mcp_to_canonical.get(name) if self.catalog_map is not None else None
        )
        if canonical_id is None:
            return (
                {
                    "ok": False,
                    "error_code": "unknown_tool",
                    "message": f"Unknown MCP tool: {redact_text(name, max_chars=80)!r}.",
                },
                True,
                "unknown_tool",
                "unknown_tool",
                False,
                False,
            )

        if not self.config.allow_sandbox_execution:
            return (
                {
                    "ok": False,
                    "error_code": "execution_disabled",
                    "message": (
                        f"Direct execution of {canonical_id!r} is disabled under the default "
                        "least-privilege MCP configuration. Use toolselect_preview_operation "
                        "for dry-run previews or enable TOOLSELECT_MCP_ALLOW_EXECUTION=true."
                    ),
                },
                True,
                "permission_denied",
                "execution_disabled",
                True,
                False,
            )

        return self._execute_sandbox_tool(
            canonical_id,
            args,
            correlation_id=correlation_id,
            dry_run=False,
            confirmation_id=None,
            idempotency_key=None,
        )

    def _execute_sandbox_tool(
        self,
        tool_id: str,
        arguments: Any,
        *,
        correlation_id: str,
        dry_run: bool,
        confirmation_id: str | None,
        idempotency_key: str | None,
    ) -> tuple[dict[str, Any], bool, str, str | None, bool, bool]:
        tool = self._resolve_tool(tool_id)
        if tool is None:
            return (
                {
                    "ok": False,
                    "error_code": "tool_not_found",
                    "message": f"Unknown tool identifier: {redact_text(tool_id, max_chars=80)!r}.",
                },
                True,
                "tool_not_found",
                "tool_not_found",
                False,
                False,
            )
        if not isinstance(arguments, dict):
            return (
                {
                    "ok": False,
                    "error_code": "invalid_input",
                    "message": "arguments must be a JSON object.",
                },
                True,
                "invalid_input",
                "invalid_input",
                False,
                False,
            )
        assert self.sandbox is not None and self.sandbox.executor is not None
        res = self.sandbox.executor.execute_tool(
            tool_id=tool.tool_id,
            arguments=arguments,
            actor=self.config.actor,
            dry_run=dry_run,
            confirmation_id=confirmation_id,
            idempotency_key=idempotency_key,
            correlation_id=correlation_id,
        )
        self.telemetry.record_execution_outcome(
            status=res.status.value,
            duration_ms=res.duration_ms,
            confirmation_event=(
                "required"
                if res.status is ExecutionStatus.CONFIRMATION_REQUIRED
                else (
                    "consumed"
                    if confirmation_id and res.status is ExecutionStatus.SUCCESS
                    else None
                )
            ),
        )
        is_ok = res.status in {ExecutionStatus.SUCCESS, ExecutionStatus.DRY_RUN_PREVIEW}
        return (
            {
                "ok": is_ok,
                "result": res.model_dump(mode="json"),
                "synthetic_sandbox": True,
            },
            not is_ok,
            res.status.value,
            res.error_code,
            res.status is ExecutionStatus.PERMISSION_DENIED,
            res.status is ExecutionStatus.CONFIRMATION_REQUIRED,
        )

    def list_resources(self) -> list[dict[str, str]]:
        """Return safe read-only MCP resource descriptors."""
        self.initialize()
        catalog = self._active_catalog()
        resources = [
            {
                "uri": RESOURCE_CATALOG_SUMMARY,
                "name": "ToolSelect Catalog Summary",
                "description": "Public versioned catalog metadata, domains, and 30 tool summaries.",
                "mimeType": "application/json",
            },
            {
                "uri": RESOURCE_MODEL_ACTIVE,
                "name": "Active Model Metadata",
                "description": "Non-sensitive active model, policy, runtime, and catalog hash.",
                "mimeType": "application/json",
            },
            {
                "uri": RESOURCE_ARCH_OVERVIEW,
                "name": "ToolSelect Architecture Overview",
                "description": "High-level pipeline architecture and safety boundaries.",
                "mimeType": "text/markdown",
            },
        ]
        if self.config.eval_summary_path.is_file():
            resources.append(
                {
                    "uri": RESOURCE_EVAL_SUMMARY,
                    "name": "Sanitized Aggregate Evaluation Summary",
                    "description": "Published aggregate Phase 14-15 metrics (no raw test records).",
                    "mimeType": "application/json",
                }
            )
        for tool in catalog.tools:
            if tool.availability.value == "active":
                resources.append(
                    {
                        "uri": f"{RESOURCE_TOOL_PREFIX}{tool.tool_id}",
                        "name": tool.name,
                        "description": f"Canonical JSON Schema and constraints for {tool.tool_id}.",
                        "mimeType": "application/json",
                    }
                )
        return resources

    def read_resource(self, uri: str) -> tuple[str, str]:
        """Read a safe read-only MCP resource and return ``(text, mime_type)``."""
        self.initialize()
        if ".." in uri or "\\" in uri:
            raise ValueError("Invalid resource URI.")
        catalog = self._active_catalog()

        if uri == RESOURCE_CATALOG_SUMMARY:
            payload = {
                "catalog_id": catalog.catalog_id,
                "catalog_version": catalog.catalog_version,
                "catalog_hash": catalog.content_hash(),
                "domain_counts": catalog.domain_counts(),
                "risk_counts": catalog.risk_counts(),
                "tools": [
                    {
                        "tool_id": t.tool_id,
                        "mcp_name": build_mcp_tool_descriptor(t)["name"],
                        "domain": t.domain,
                        "operation": t.operation.value,
                        "risk_level": t.risk_level.value,
                        "confirmation_policy": t.confirmation_policy.value,
                        "availability": t.availability.value,
                        "executable": t.tool_id in APPROVED_HANDLERS,
                    }
                    for t in catalog.tools
                ],
            }
            return json.dumps(payload, indent=2), "application/json"

        if uri == RESOURCE_MODEL_ACTIVE:
            payload = {
                "app_version": APP_VERSION,
                "active_model_version": self.models.model_version,
                "active_policy_version": self.models.policy_version,
                "active_runtime": self.models.active_runtime,
                "ood_mode": (
                    self.models.ood_dependencies.mode if self.models.ood_dependencies else None
                ),
                "requires_embeddings": self.models.requires_embeddings,
                "catalog_version": catalog.catalog_version,
                "catalog_hash": catalog.content_hash(),
                "allow_sandbox_execution": self.config.allow_sandbox_execution,
                "synthetic_sandbox_only": True,
            }
            return json.dumps(payload, indent=2), "application/json"

        if uri == RESOURCE_EVAL_SUMMARY:
            if not self.config.eval_summary_path.is_file():
                raise ValueError("Sanitized evaluation summary is not available.")
            return self.config.eval_summary_path.read_text(encoding="utf-8"), "application/json"

        if uri == RESOURCE_ARCH_OVERVIEW:
            text = (
                "# ToolSelect Architecture Overview\n\n"
                "Request -> Classification/Retrieval -> Calibration -> OOD Abstention Policy "
                "-> Argument Extraction -> Schema Validation -> Authorization "
                "-> Bound Confirmation -> Synthetic SQLite Sandbox -> Audit Log\n\n"
                "- All tool execution is strictly confined to local synthetic data.\n"
                "- Model predictions and MCP calls never bypass RBAC or confirmation rules.\n"
            )
            return text, "text/markdown"

        if uri.startswith(RESOURCE_TOOL_PREFIX):
            tool_id = uri[len(RESOURCE_TOOL_PREFIX) :]
            tool = self._resolve_tool(tool_id)
            if tool is None:
                raise ValueError(
                    f"Unknown catalog tool resource: {redact_text(tool_id, max_chars=80)}"
                )
            desc = build_mcp_tool_descriptor(tool, approved_handlers=APPROVED_HANDLERS)
            return json.dumps(desc, indent=2), "application/json"

        raise ValueError(
            f"Resource URI not permitted or not found: {redact_text(uri, max_chars=120)}"
        )


def create_mcp_server(runtime: ToolSelectMcpRuntime) -> Any:
    """Create a low-level ``mcp.server.lowlevel.Server`` backed by ``runtime``."""
    require_mcp_sdk()
    from mcp import types
    from mcp.server.lowlevel import Server

    server = Server("toolselect-mcp")

    @server.list_tools()
    async def handle_list_tools() -> list[types.Tool]:
        tools: list[types.Tool] = []
        for desc in runtime.list_tool_descriptors():
            annotations = (
                types.ToolAnnotations(**desc["annotations"]) if "annotations" in desc else None
            )
            tools.append(
                types.Tool(
                    name=desc["name"],
                    description=desc["description"],
                    inputSchema=desc["inputSchema"],
                    annotations=annotations,
                )
            )
        return tools

    @server.call_tool()
    async def handle_call_tool(
        name: str, arguments: dict[str, Any] | None
    ) -> list[types.TextContent]:
        payload, _is_error = runtime.call_tool(name, arguments)
        return [types.TextContent(type="text", text=json.dumps(payload, indent=2))]

    @server.list_resources()
    async def handle_list_resources() -> list[types.Resource]:
        return [
            types.Resource(
                uri=r["uri"],
                name=r["name"],
                description=r["description"],
                mimeType=r["mimeType"],
            )
            for r in runtime.list_resources()
        ]

    @server.read_resource()
    async def handle_read_resource(uri: Any) -> str:
        text, _mime = runtime.read_resource(str(uri))
        return text

    @server.list_prompts()
    async def handle_list_prompts() -> list[types.Prompt]:
        return [
            types.Prompt(
                name=PROMPT_SAFE_WORKFLOW,
                description=(
                    "Guide an agent through ToolSelect's safe synthetic workflow: "
                    "propose -> validate -> preview -> confirm -> execute."
                ),
                arguments=[
                    types.PromptArgument(
                        name="request",
                        description="Natural-language user request to route safely.",
                        required=True,
                    )
                ],
            )
        ]

    @server.get_prompt()
    async def handle_get_prompt(
        name: str, arguments: dict[str, str] | None
    ) -> types.GetPromptResult:
        if name != PROMPT_SAFE_WORKFLOW:
            raise ValueError(f"Unknown prompt: {name!r}")
        req_text = (arguments or {}).get("request", "").strip() or "<user request>"
        return types.GetPromptResult(
            description="Safe synthetic ToolSelect routing and execution workflow",
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(
                        type="text",
                        text=(
                            f"Evaluate this request using ToolSelect safely:\n\n{req_text}\n\n"
                            "Steps:\n"
                            "1. Call `toolselect_propose_tool` to route, calibrate, check OOD, "
                            "and extract arguments.\n"
                            "2. If abstained or clarified, stop and ask the user.\n"
                            "3. Call `toolselect_preview_operation` to dry-run and inspect "
                            "permissions/confirmation requirements.\n"
                            "4. Never assume execution is authorized; only proceed via "
                            "`toolselect_confirm_and_execute` when an explicit bound "
                            "confirmation_id is provided."
                        ),
                    ),
                )
            ],
        )

    return server


async def run_stdio_server(config: McpServerConfig | None = None) -> None:
    """Initialize and run the ToolSelect MCP server over local stdio transport."""
    require_mcp_sdk()
    _configure_stdio_logging()
    from mcp.server.stdio import stdio_server

    cfg = config if config is not None else McpServerConfig.from_env()
    runtime = ToolSelectMcpRuntime(cfg)
    runtime.initialize()
    server = create_mcp_server(runtime)
    logger.info(
        "toolselect_mcp_started transport=stdio actor_role=%s sandbox_id=%s "
        "allow_execution=%s startup_ms=%.2f",
        cfg.actor.role,
        cfg.actor.sandbox_id,
        cfg.allow_sandbox_execution,
        runtime.startup_ms,
    )
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        runtime.shutdown()


def serve_stdio_sync(config: McpServerConfig | None = None) -> None:
    """Synchronous entrypoint for CLI invocation."""
    asyncio.run(run_stdio_server(config))
