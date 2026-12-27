# Phase 18 — Optional Model Context Protocol (MCP) Integration

**Status:** Complete locally (not committed, pushed, or deployed)

## 1. Objective & Scope

Phase 18 adds an **optional**, least-privilege **Model Context Protocol (MCP)** integration layer for ToolSelect so MCP-compatible AI agents and developer hosts can discover ToolSelect capabilities, inspect catalog-derived JSON Schemas, run calibrated routing/retrieval/proposal inference, and perform controlled synthetic sandbox operations without bypassing any existing authorization, confirmation, idempotency, or audit safeguards.

## 2. Pre-Phase-18 Verification (Phase 17 Carry-Over)

Completed before starting MCP implementation:

- Full backend regression suite: `uv run pytest -q` → **243 passed, 1 deselected in 88.52s**.
- Restarted FastAPI backend on `http://127.0.0.1:8000` with Phase 17 endpoints live:
  - `GET /health/ready` → `200`, `ready: true`, active model `svm_wordchar_c1_hinge+temperature_scaling`.
  - `GET /api/v1/monitoring/summary` → `200`, `live_accuracy_available: false`.
  - `GET /api/v1/monitoring/drift` → `200`, `overall_status: "insufficient_data"`.
  - `GET /api/v1/models` → `200`, 4 registered bundles, active `svm_wordchar_c1_hinge__94925463`.
  - Live atomic promotion (`200`) and rollback (`200`) confirmed restoring `svm_wordchar_c1_hinge__94925463`.
- Browser smoke test on `http://127.0.0.1:5173` (`1440×900`): `API Ready`, `Operations` auth gate renders honest sign-in prompt when unauthenticated, zero console errors, no horizontal overflow, `System & Auth` displays readiness and active model.
- `.gitignore` updated to ignore `/artifacts/monitoring/`, `/artifacts/sandbox/`, `/frontend/node_modules/`, and `/frontend/dist/`.
- Playwright E2E remains unavailable locally (low-RAM laptop constraint) and is explicitly not claimed as passed.

## 3. MCP Architecture & Dependency Choice

- **Optional extra:** `mcp = ["mcp>=1.27,<2"]` in `pyproject.toml` (installed `mcp==1.30.0`, `uv.lock` 72 packages). Core ML, CLI, and FastAPI workflows do **not** require `mcp`.
- **Why v1.x pinned (`<2`):** The `mcp` 1.x line (`1.30.0`) provides stable `mcp.server.lowlevel.Server`, `mcp.server.stdio.stdio_server`, and `ClientSession` compatibility with current MCP hosts (Claude Desktop, Cursor, MCP Inspector).
- **Transport:** Local **stdio** transport (`toolselect mcp-serve` / `python -m toolselect mcp-serve`). All operational logging targets `stderr` so `stdout` carries only clean JSON-RPC frames. No unauthenticated remote HTTP/SSE listener is exposed.

| Module | Responsibility |
| --- | --- |
| `src/toolselect/mcp_naming.py` | Zero-SDK-dependency deterministic naming (`domain.action` → `domain__action`), collision checks, catalog-derived JSON Schema export, meta-tool descriptors, forbidden privilege-argument list, dynamic overlay executability metadata, and API/UI status metadata. |
| `src/toolselect/mcp_server.py` | Optional `mcp` SDK low-level stdio server (`ToolSelectMcpRuntime`, `create_mcp_server`, `run_stdio_server`). Reuses `ModelRegistry`, `SandboxExecutor`, `query_audit_log`, and `TelemetryCollector` directly. |
| `src/toolselect/observability.py` | Extended with bounded-cardinality MCP counters (`toolselect_mcp_calls_total`, `toolselect_mcp_permission_denials_total`, `toolselect_mcp_confirmations_required_total`) and latency histogram. |
| `src/toolselect/api/routers/health.py` & `schemas.py` | Exposes non-sensitive `mcp_integration` metadata on `GET /api/v1/meta`. |
| `src/toolselect/cli.py` | Added `toolselect mcp-inspect` and `toolselect mcp-serve`. |
| `frontend/src/pages/StatusAuthPage.tsx` | Added concise, honest **MCP Integration (Optional)** panel with safe client configuration snippet (no embedded credentials, no fake active client state). |

## 4. Tool, Resource & Prompt Inventory

### Meta-Tools (`toolselect_*`)
- `toolselect_classify_request` — classify, calibrate, and check OOD abstention (never executes).
- `toolselect_retrieve_tools` — lexical retrieval shortlist with ranking scores (never executes).
- `toolselect_propose_tool` — unified Phases 9–11 proposal (preserves abstention/clarification; `execution_authorized=false`).
- `toolselect_inspect_tool_requirements` — canonical JSON Schema, constraints, risk tier, permissions, confirmation policy.
- `toolselect_validate_arguments` — strict schema validation without execution.
- `toolselect_preview_operation` — dry-run sandbox preview via `SandboxExecutor` (never mutates).
- `toolselect_inspect_audit` — tenant-scoped, redacted audit records via `query_audit_log`.
- `toolselect_confirm_and_execute` — exposed **only** when `TOOLSELECT_MCP_ALLOW_EXECUTION=true`; consumes bound `confirmation_id` atomically with idempotency support.

### Canonical Catalog Tools (30)
Mapped deterministically from `catalog/tools_v2.json` via `domain.action` → `domain__action` with schemas generated directly from `ToolDefinition.to_mcp_tool()["inputSchema"]`. Under the default least-privilege configuration (`TOOLSELECT_MCP_ALLOW_EXECUTION=false`), direct execution returns `execution_disabled`.

### Read-Only Resources & Prompt
- `toolselect://catalog/summary` — public catalog metadata and 30 tool summaries.
- `toolselect://catalog/tools/{tool_id}` — canonical schema and metadata per active tool.
- `toolselect://model/active` — non-sensitive active model, policy, runtime, and catalog hash.
- `toolselect://evaluation/summary` — sanitized aggregate Phase 14–15 metrics (if present).
- `toolselect://architecture/overview` — concise architecture summary markdown.
- Prompt: `safe_tool_workflow` — guides agents through propose → validate → preview → confirm → execute.

## 5. Authentication, Security & Dynamic Catalog Boundaries

- **Trusted server-side context:** Actor identity, role, sandbox ID, and permissions come exclusively from `TOOLSELECT_MCP_ACCESS_TOKEN` (signed with `TOOLSELECT_AUTH_SECRET`) or non-admin local dev env vars (`TOOLSELECT_MCP_DEV_ROLE` rejects `admin` without a signed token).
- **No privilege escalation via arguments:** Client-supplied `actor_id`, `role`, `roles`, `sandbox_id`, `tenant_id`, `permissions`, `is_admin`, `execution_authorized`, `bypass_confirmation`, or `skip_auth` are rejected immediately with `forbidden_privilege_arg`.
- **No admin MCP tools:** Model promotion/rollback, feedback export, and sandbox reset are never exposed through MCP.
- **No secret/data leaks:** Resource URIs reject `..`, backslashes, arbitrary paths, raw datasets, and raw audit logs.
- **Dynamic catalog overlays:** Overlay tools are explicitly marked `discoverable=true`, `retrievable=true`, and `executable=false` unless an approved handler exists in `APPROVED_HANDLERS`.

## 6. Example MCP Client Configuration (No Embedded Credentials)

```json
{
  "mcpServers": {
    "toolselect": {
      "command": "uv",
      "args": ["run", "--extra", "mcp", "toolselect", "mcp-serve"]
    }
  }
}
```

## 7. Measured Benchmarks (Local In-Process MCP Memory Stream)

Measured with `svm_wordchar_c1_hinge` default bundle (sparse SVM + OOD feature pruning), SQLite WAL, `n=5` warmup:

| Operation | Sample Count | p50 | p95 | Mean |
| --- | --- | --- | --- | --- |
| Server initialization (`initialize()`) | 1 | `634.14 ms` | — | — |
| MCP protocol handshake (`session.initialize()`) | 1 | `2.44 ms` | — | — |
| Tool discovery (`list_tools()`, 37 tools) | 10 | `1.07 ms` | `1.48 ms` | — |
| Warm proposal (`toolselect_propose_tool`) | 30 | `3.34 ms` | `3.57 ms` | `3.37 ms` |
| Read-only preview (`toolselect_preview_operation`) | 20 | `7.89 ms` | `10.02 ms` | `7.89 ms` |

Local in-process measurements reflect JSON-RPC framing overhead without OS pipe latency or production concurrency.

## 8. Verification Summary

- `uv run pytest tests/test_phase18_mcp.py -v` → **8/8 passed** (naming/schemas, admin exclusion, privilege-arg rejection, least-privilege default, resource restrictions, dynamic overlay non-executability, classify/retrieve/abstain/validate/preview/confirm/replay/audit/RBAC flow, SDK `ClientSession` roundtrip, and real `python -m toolselect mcp-serve` stdio subprocess handshake).
- `uv run toolselect mcp-inspect` → confirmed 30 catalog tools, 7 default meta-tools, `stdio` transport, `Allow sandbox execution: False`.
- Backend regression tests (`test_phase13_api`, `test_phase14_optimization`, `test_phase17_monitoring`, `test_phase18_mcp`, `test_cli`), Ruff lint/format, `uv lock --check`, and frontend `typecheck`/`lint`/`test`/`build` run (see final summary).

## 9. Limitations & Phase 19 Readiness

- Only local **stdio** transport is implemented; Streamable HTTP with origin validation and OAuth/token transport security is deferred to future deployment work if needed.
- External third-party MCP tool import/execution is intentionally not enabled.
- All tool execution remains strictly confined to the local synthetic SQLite sandbox.
- Ready to proceed to **Phase 19** (reproducible deployment, model/dataset cards, benchmark report, public dry-run demo) when explicitly instructed.
