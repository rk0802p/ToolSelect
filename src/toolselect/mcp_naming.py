"""Deterministic MCP naming, schema derivation, and capability metadata (Phase 18).

This module has **no** dependency on the optional ``mcp`` SDK so the core CLI,
FastAPI metadata endpoint, and catalog tooling can inspect MCP compatibility
without installing protocol dependencies.

Security & correctness invariants:
- Canonical ToolSelect tool IDs (e.g. ``finance.search_invoices``) map
  deterministically to MCP-safe names (e.g. ``finance__search_invoices``)
  matching ``^[a-zA-Z0-9_-]{1,64}$`` with collision detection.
- Input schemas are derived directly from ``ToolDefinition.to_mcp_tool()``
  rather than duplicated by hand.
- Meta-tools (``toolselect_*``) never accept client-supplied ``actor_id``,
  ``role``, ``sandbox_id``, ``permissions``, or ``execution_authorized`` fields.
- Dynamic catalog overlay tools remain strictly ``executable=False`` unless an
  approved server-side handler exists in ``APPROVED_HANDLERS``.
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from typing import Any, Final

from toolselect.catalog import AvailabilityStatus, ToolCatalog, ToolDefinition
from toolselect.sandbox_handlers import APPROVED_HANDLERS

MCP_SUPPORTED_TRANSPORT: Final[str] = "stdio"
MCP_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

META_CLASSIFY_REQUEST: Final[str] = "toolselect_classify_request"
META_RETRIEVE_TOOLS: Final[str] = "toolselect_retrieve_tools"
META_PROPOSE_TOOL: Final[str] = "toolselect_propose_tool"
META_INSPECT_TOOL: Final[str] = "toolselect_inspect_tool_requirements"
META_VALIDATE_ARGS: Final[str] = "toolselect_validate_arguments"
META_PREVIEW_OP: Final[str] = "toolselect_preview_operation"
META_CONFIRM_EXECUTE: Final[str] = "toolselect_confirm_and_execute"
META_INSPECT_AUDIT: Final[str] = "toolselect_inspect_audit"

META_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {
        META_CLASSIFY_REQUEST,
        META_RETRIEVE_TOOLS,
        META_PROPOSE_TOOL,
        META_INSPECT_TOOL,
        META_VALIDATE_ARGS,
        META_PREVIEW_OP,
        META_CONFIRM_EXECUTE,
        META_INSPECT_AUDIT,
    }
)

RESOURCE_CATALOG_SUMMARY: Final[str] = "toolselect://catalog/summary"
RESOURCE_MODEL_ACTIVE: Final[str] = "toolselect://model/active"
RESOURCE_EVAL_SUMMARY: Final[str] = "toolselect://evaluation/summary"
RESOURCE_ARCH_OVERVIEW: Final[str] = "toolselect://architecture/overview"
RESOURCE_TOOL_PREFIX: Final[str] = "toolselect://catalog/tools/"

PROMPT_SAFE_WORKFLOW: Final[str] = "safe_tool_workflow"

# Explicitly forbidden argument names that could attempt client-side privilege escalation.
FORBIDDEN_PRIVILEGE_ARGS: Final[frozenset[str]] = frozenset(
    {
        "actor_id",
        "role",
        "roles",
        "sandbox_id",
        "tenant_id",
        "permissions",
        "is_admin",
        "execution_authorized",
        "bypass_confirmation",
        "skip_auth",
    }
)


def is_mcp_sdk_available() -> bool:
    """Return True if the optional ``mcp`` Python SDK is importable."""
    return importlib.util.find_spec("mcp") is not None


def to_mcp_tool_name(tool_id: str) -> str:
    """Map a canonical ToolSelect ID (``domain.action``) to an MCP-safe name."""
    cleaned = tool_id.strip().replace(".", "__")
    if not MCP_NAME_RE.match(cleaned):
        raise ValueError(
            f"Tool ID {tool_id!r} cannot be mapped to a valid MCP tool name (got {cleaned!r})."
        )
    if cleaned in META_TOOL_NAMES:
        raise ValueError(
            f"Canonical tool ID {tool_id!r} collides with reserved MCP meta-tool {cleaned!r}."
        )
    return cleaned


@dataclass(frozen=True)
class McpCatalogMap:
    """Collision-checked bidirectional mapping between canonical and MCP tool names."""

    canonical_to_mcp: dict[str, str]
    mcp_to_canonical: dict[str, str]

    @classmethod
    def from_catalog(cls, catalog: ToolCatalog, *, active_only: bool = True) -> McpCatalogMap:
        c2m: dict[str, str] = {}
        m2c: dict[str, str] = {}
        for tool in catalog.tools:
            if active_only and tool.availability is not AvailabilityStatus.ACTIVE:
                continue
            mcp_name = to_mcp_tool_name(tool.tool_id)
            if mcp_name in m2c:
                raise ValueError(
                    f"MCP name collision between {m2c[mcp_name]!r} and "
                    f"{tool.tool_id!r}: {mcp_name!r}"
                )
            c2m[tool.tool_id] = mcp_name
            m2c[mcp_name] = tool.tool_id
        return cls(canonical_to_mcp=c2m, mcp_to_canonical=m2c)


def build_mcp_tool_descriptor(
    tool: ToolDefinition,
    *,
    is_overlay: bool = False,
    approved_handlers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive a rich MCP tool descriptor directly from the canonical catalog definition.

    Distinguishes discoverability, retrievability, and executability explicitly.
    """
    handlers = APPROVED_HANDLERS if approved_handlers is None else approved_handlers
    base = tool.to_mcp_tool()
    executable = (
        (tool.availability is AvailabilityStatus.ACTIVE)
        and (tool.tool_id in handlers)
        and (not is_overlay or tool.tool_id in handlers)
    )
    risk_note = (
        f" [domain={tool.domain}, op={tool.operation.value}, "
        f"risk={tool.risk_level.value}, confirmation={tool.confirmation_policy.value}]"
    )
    return {
        "name": to_mcp_tool_name(tool.tool_id),
        "description": f"{base['description']}{risk_note}",
        "inputSchema": base["inputSchema"],
        "annotations": {
            "readOnlyHint": tool.operation.value == "read",
            "destructiveHint": tool.risk_level.value in {"high", "critical"},
            "idempotentHint": tool.operation.value == "read",
            "openWorldHint": False,
        },
        "meta": {
            "canonical_tool_id": tool.tool_id,
            "domain": tool.domain,
            "operation": tool.operation.value,
            "risk_level": tool.risk_level.value,
            "confirmation_policy": tool.confirmation_policy.value,
            "required_permissions": list(tool.required_permissions),
            "discoverable": True,
            "retrievable": tool.availability is AvailabilityStatus.ACTIVE,
            "executable": executable,
            "source": "dynamic_overlay" if is_overlay else "canonical_catalog",
        },
    }


def build_meta_tool_descriptors(*, allow_sandbox_execution: bool = False) -> list[dict[str, Any]]:
    """Return JSON-Schema descriptors for ToolSelect MCP inference & safety tools.

    Administrative operations (model activation/rollback, feedback export,
    sandbox reset) are intentionally excluded from MCP exposure.
    """
    tools: list[dict[str, Any]] = [
        {
            "name": META_CLASSIFY_REQUEST,
            "description": (
                "Classify a natural-language request using the active ToolSelect ML model, "
                "calibrator, and OOD abstention policy. Never executes any tool."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "Natural-language user request.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_RETRIEVE_TOOLS,
            "description": (
                "Retrieve top-k relevant catalog tools for a natural-language request. "
                "Returns ranking scores (not probabilities or authorization). Never executes."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "Natural-language user request.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "default": 5,
                        "description": "Maximum number of candidate tools to return.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_PROPOSE_TOOL,
            "description": (
                "Run the unified ToolSelect pipeline (route, calibrate, OOD check, extract "
                "arguments, validate schema). Preserves abstention/clarification decisions "
                "and always returns execution_authorized=false."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "Natural-language user request.",
                    },
                    "reference_time": {
                        "type": "string",
                        "description": (
                            "Optional ISO-8601 timestamp with timezone used to resolve "
                            "relative dates explicitly."
                        ),
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_INSPECT_TOOL,
            "description": (
                "Inspect a canonical ToolSelect tool's JSON Schema, required/optional fields, "
                "conditional constraints, risk tier, confirmation policy, and permissions."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 100,
                        "description": "Canonical tool ID (e.g. 'finance.search_invoices') "
                        "or MCP tool name (e.g. 'finance__search_invoices').",
                    },
                },
                "required": ["tool_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_VALIDATE_ARGS,
            "description": (
                "Strictly validate candidate arguments against a canonical ToolSelect tool "
                "schema without executing anything."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 100,
                        "description": "Canonical tool ID or MCP tool name.",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Candidate argument dictionary to validate.",
                    },
                },
                "required": ["tool_id", "arguments"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_PREVIEW_OP,
            "description": (
                "Run a dry-run preview of a canonical tool operation inside the synthetic "
                "sandbox using the trusted server-side actor context. Never mutates state."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 100,
                        "description": "Canonical tool ID or MCP tool name.",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Validated tool arguments.",
                    },
                },
                "required": ["tool_id", "arguments"],
                "additionalProperties": False,
            },
        },
        {
            "name": META_INSPECT_AUDIT,
            "description": (
                "Inspect recent redacted execution audit records visible to the trusted "
                "server-side actor context (tenant-scoped)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                    },
                    "correlation_id": {
                        "type": "string",
                        "maxLength": 128,
                    },
                },
                "additionalProperties": False,
            },
        },
    ]

    if allow_sandbox_execution:
        tools.append(
            {
                "name": META_CONFIRM_EXECUTE,
                "description": (
                    "Execute a previously prepared confirmation-required synthetic sandbox "
                    "operation using its bound confirmation_id and the trusted server-side "
                    "actor context. Consumes confirmation atomically."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tool_id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 100,
                            "description": "Canonical tool ID or MCP tool name.",
                        },
                        "arguments": {
                            "type": "object",
                            "description": "Exact normalized arguments bound to the confirmation.",
                        },
                        "confirmation_id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 128,
                            "description": "Bound confirmation identifier from prior step.",
                        },
                        "idempotency_key": {
                            "type": "string",
                            "maxLength": 128,
                            "description": "Optional idempotency key to prevent duplicate writes.",
                        },
                    },
                    "required": ["tool_id", "arguments", "confirmation_id"],
                    "additionalProperties": False,
                },
            }
        )
    return tools


def get_mcp_status_metadata(
    *,
    catalog_version: str | None = None,
    tool_count: int = 0,
    allow_sandbox_execution: bool = False,
) -> dict[str, Any]:
    """Return non-sensitive MCP capability metadata for API/UI status views."""
    sdk_installed = is_mcp_sdk_available()
    meta_names = sorted(
        t["name"]
        for t in build_meta_tool_descriptors(allow_sandbox_execution=allow_sandbox_execution)
    )
    return {
        "sdk_installed": sdk_installed,
        "enabled": sdk_installed,
        "transport": MCP_SUPPORTED_TRANSPORT,
        "remote_listener_active": False,
        "least_privilege_default": True,
        "allow_sandbox_execution": allow_sandbox_execution,
        "catalog_version": catalog_version,
        "discoverable_catalog_tools": tool_count,
        "meta_tools": meta_names,
        "admin_tools_exposed": False,
        "connection_note": (
            "Local stdio MCP servers are launched on demand by each MCP client. "
            "No persistent remote MCP listener or external client connection is claimed."
        ),
    }
