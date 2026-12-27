"""Phase 18 tests: MCP naming, schemas, security boundaries, sandbox, and SDK protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

anyio = pytest.importorskip("anyio", reason="optional mcp extra not installed")
pytest.importorskip("mcp", reason="optional mcp extra not installed")

from toolselect.api.config import ApiSettings  # noqa: E402
from toolselect.catalog import load_catalog  # noqa: E402
from toolselect.execution_types import ROLE_PERMISSIONS, ActorContext  # noqa: E402
from toolselect.mcp_naming import (  # noqa: E402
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
    RESOURCE_MODEL_ACTIVE,
    RESOURCE_TOOL_PREFIX,
    McpCatalogMap,
    build_mcp_tool_descriptor,
    get_mcp_status_metadata,
    is_mcp_sdk_available,
    to_mcp_tool_name,
)
from toolselect.mcp_server import (  # noqa: E402
    McpServerConfig,
    ToolSelectMcpRuntime,
    create_mcp_server,
)
from toolselect.retrieval import DynamicCatalogRegistry  # noqa: E402

POLICY_PATH = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")
CATALOG_PATH = Path("catalog/tools_v2.json")

_HAS_ARTIFACTS = POLICY_PATH.is_file() and CATALOG_PATH.is_file()


def _make_runtime(
    tmp_path: Path,
    *,
    role: str = "admin",
    sandbox_id: str = "sandbox_acme",
    allow_execution: bool = False,
    load_models: bool = True,
    overlay_path: Path | None = None,
) -> ToolSelectMcpRuntime:
    settings = ApiSettings(
        auth_secret="test-auth-secret-phase18-only-not-for-prod",
        confirmation_secret="test-confirm-secret-phase18-only-not-for-prod",
        catalog_path=CATALOG_PATH,
        policy_artifact_path=POLICY_PATH,
        sandbox_db_path=tmp_path / "mcp_sandbox.sqlite3",
        ops_db_path=tmp_path / "mcp_ops.sqlite3",
        load_models_on_startup=load_models and _HAS_ARTIFACTS,
        prune_unused_ood_features=True,
    )
    actor = ActorContext(
        actor_id=f"u_{role}_test",
        role=role,
        sandbox_id=sandbox_id,
        permissions=ROLE_PERMISSIONS[role],
    )
    cfg = McpServerConfig(
        api_settings=settings,
        actor=actor,
        allow_sandbox_execution=allow_execution,
        overlay_path=overlay_path,
    )
    runtime = ToolSelectMcpRuntime(cfg)
    runtime.initialize()
    return runtime


def test_deterministic_mcp_naming_and_schema_derivation() -> None:
    catalog = load_catalog(CATALOG_PATH)
    cmap = McpCatalogMap.from_catalog(catalog, active_only=True)
    assert len(cmap.canonical_to_mcp) == len(catalog.tools)
    assert len(cmap.mcp_to_canonical) == len(catalog.tools)

    for tool in catalog.tools:
        mcp_name = to_mcp_tool_name(tool.tool_id)
        assert cmap.canonical_to_mcp[tool.tool_id] == mcp_name
        assert cmap.mcp_to_canonical[mcp_name] == tool.tool_id
        desc = build_mcp_tool_descriptor(tool)
        assert desc["inputSchema"] == tool.to_mcp_tool()["inputSchema"]
        assert desc["meta"]["discoverable"] is True
        assert desc["meta"]["executable"] is True
        # Admin/privilege words should not be fabricated into catalog names
        assert "." not in desc["name"]


def test_admin_tools_excluded_and_status_metadata_honest() -> None:
    meta = get_mcp_status_metadata(
        catalog_version="2.0.0", tool_count=30, allow_sandbox_execution=False
    )
    assert meta["transport"] == "stdio"
    assert meta["remote_listener_active"] is False
    assert meta["admin_tools_exposed"] is False
    assert META_CONFIRM_EXECUTE not in meta["meta_tools"]
    for forbidden_substr in ("rollback", "activate", "reset", "export"):
        assert all(forbidden_substr not in name for name in meta["meta_tools"])


def test_privilege_args_rejected_and_least_privilege_default(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, role="viewer", allow_execution=False, load_models=False)
    try:
        for bad_arg in ("actor_id", "role", "sandbox_id", "permissions", "execution_authorized"):
            payload, is_err = rt.call_tool(
                META_INSPECT_TOOL, {"tool_id": "finance.search_invoices", bad_arg: "admin"}
            )
            assert is_err is True
            assert payload["error_code"] == "forbidden_privilege_arg"

        # Least-privilege default blocks direct canonical execution
        payload, is_err = rt.call_tool("finance__search_invoices", {"currency": "USD"})
        assert is_err is True
        assert payload["error_code"] == "execution_disabled"

        # Telemetry records MCP permission denials separately
        summary = rt.telemetry.snapshot()
        assert summary["mcp"]["permission_denials"] >= 6
        prom = rt.telemetry.render_prometheus()
        assert "toolselect_mcp_calls_total" in prom
        assert "toolselect_mcp_permission_denials_total" in prom
    finally:
        rt.shutdown()


def test_resource_access_restrictions(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, load_models=False)
    try:
        uris = {r["uri"] for r in rt.list_resources()}
        assert RESOURCE_CATALOG_SUMMARY in uris
        assert RESOURCE_MODEL_ACTIVE in uris
        assert RESOURCE_ARCH_OVERVIEW in uris
        assert f"{RESOURCE_TOOL_PREFIX}finance.search_invoices" in uris

        raw_cat, mime = rt.read_resource(RESOURCE_CATALOG_SUMMARY)
        assert mime == "application/json"
        parsed = json.loads(raw_cat)
        assert len(parsed["tools"]) == 30

        raw_model, _ = rt.read_resource(RESOURCE_MODEL_ACTIVE)
        model_info = json.loads(raw_model)
        assert "auth_secret" not in raw_model.lower()
        assert model_info["synthetic_sandbox_only"] is True

        for bad_uri in (
            "file:///etc/passwd",
            "toolselect://catalog/tools/../../secrets",
            "toolselect://datasets/test.jsonl",
            "toolselect://audit/raw",
        ):
            with pytest.raises(ValueError):
                rt.read_resource(bad_uri)
    finally:
        rt.shutdown()


def test_dynamic_overlay_tools_remain_non_executable(tmp_path: Path) -> None:
    catalog = load_catalog(CATALOG_PATH)
    reg = DynamicCatalogRegistry(catalog)
    ov_tool = {
        "tool_id": "finance.export_tax_packet",
        "name": "Export Tax Packet",
        "domain": "finance",
        "version": "1.0.0",
        "description": "Synthetic experimental dynamic tool with no approved handler.",
        "operation": "read",
        "capabilities": ["export tax packet"],
        "limitations": ["No sandbox handler implemented"],
        "positive_examples": [
            "Export the annual tax packet for fiscal year 2025.",
            "Download our 2024 tax packet archive.",
        ],
        "negative_examples": [
            {
                "text": "Send an invoice reminder email to Acme Corp.",
                "reason": "Belongs to communication/invoicing rather than tax packet export.",
            },
            {
                "text": "List overdue invoices in USD.",
                "reason": "Invoice search query, not tax packet export.",
            },
        ],
        "input_schema": {
            "type": "object",
            "properties": {"fiscal_year": {"type": "integer", "description": "Tax fiscal year."}},
            "required": ["fiscal_year"],
            "additionalProperties": False,
        },
        "risk_level": "low",
        "required_permissions": ["finance:read"],
        "confirmation_policy": "none",
        "availability": "active",
    }
    reg.register_tool(ov_tool)
    ov_path = tmp_path / "overlay.json"
    reg.save_overlay(ov_path)

    rt = _make_runtime(tmp_path, allow_execution=True, load_models=False, overlay_path=ov_path)
    try:
        descs = rt.list_tool_descriptors()
        found = [d for d in descs if d["name"] == "finance__export_tax_packet"]
        assert len(found) == 1
        assert found[0]["meta"]["discoverable"] is True
        assert found[0]["meta"]["retrievable"] is True
        assert found[0]["meta"]["executable"] is False
        assert found[0]["meta"]["source"] == "dynamic_overlay"

        # Attempting to execute an overlay tool without an approved handler must fail
        payload, is_err = rt.call_tool("finance__export_tax_packet", {"fiscal_year": 2025})
        assert is_err is True
        assert payload["error_code"] == "unknown_tool"
    finally:
        rt.shutdown()


@pytest.mark.skipif(not _HAS_ARTIFACTS, reason="Local Phase 9 policy artifact required")
def test_inference_validation_execution_confirmation_and_audit(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, role="admin", allow_execution=True, load_models=True)
    try:
        # 1. Classify supported request
        cls_out, err = rt.call_tool(
            META_CLASSIFY_REQUEST, {"query": "Find overdue invoices for Acme Corp in USD"}
        )
        assert err is False
        assert cls_out["execution_authorized"] is False
        assert cls_out["candidate_tools"]

        # 2. Retrieve tools
        ret_out, err = rt.call_tool(
            META_RETRIEVE_TOOLS, {"query": "refund an order payment", "top_k": 3}
        )
        assert err is False
        assert ret_out["score_semantics"] == "ranking_score_not_probability"
        assert len(ret_out["candidates"]) == 3

        # 3. Propose unsupported request -> abstains safely
        ood_out, err = rt.call_tool(
            META_PROPOSE_TOOL, {"query": "Book me a flight from Tokyo to Paris next Friday"}
        )
        assert err is False
        assert ood_out["execution_authorized"] is False
        assert ood_out["proposal_status"] in {
            "abstained",
            "routing_abstain",
            "routing_clarify",
            "clarification_needed",
        }

        # 4. Validate arguments (valid vs invalid)
        val_bad, err = rt.call_tool(
            META_VALIDATE_ARGS,
            {"tool_id": "finance.search_invoices", "arguments": {"unknown_field": 1}},
        )
        assert err is False
        assert val_bad["validation"]["is_valid"] is False

        # 5. Dry-run preview (never mutates)
        prev, err = rt.call_tool(
            META_PREVIEW_OP,
            {"tool_id": "finance.search_invoices", "arguments": {"status": "overdue"}},
        )
        assert err is False
        assert prev["result"]["status"] == "dry_run_preview"

        # 6. High-risk mutation requires confirmation -> reject direct execution
        mut_args = {
            "to": ["billing@acme.example"],
            "subject": "Quarterly Invoice Follow-up",
            "body": "Please review your open synthetic sandbox invoice balance.",
        }
        req_conf, err = rt.call_tool("communication__send_email", mut_args)
        assert err is True
        assert req_conf["result"]["status"] == "confirmation_required"
        conf_id = req_conf["result"]["confirmation_request"]["confirmation_id"]

        # 7. Confirm and execute atomically with idempotency key
        exec_ok, err = rt.call_tool(
            META_CONFIRM_EXECUTE,
            {
                "tool_id": "communication.send_email",
                "arguments": mut_args,
                "confirmation_id": conf_id,
                "idempotency_key": "mcp-idem-001",
            },
        )
        assert err is False
        assert exec_ok["result"]["status"] == "success"
        corr_id = exec_ok["correlation_id"]

        # 8. Replay of consumed confirmation is rejected
        replay, err = rt.call_tool(
            META_CONFIRM_EXECUTE,
            {
                "tool_id": "communication.send_email",
                "arguments": mut_args,
                "confirmation_id": conf_id,
            },
        )
        assert err is True
        assert replay["result"]["status"] in {"confirmation_invalid", "confirmation_expired"}

        # 9. Audit correlation lookup
        aud, err = rt.call_tool(META_INSPECT_AUDIT, {"correlation_id": corr_id, "limit": 5})
        assert err is False
        assert aud["count"] == 1
        assert aud["records"][0]["tool_id"] == "communication.send_email"

        # 10. RBAC permission denial with low-privilege actor
        rt_viewer = _make_runtime(tmp_path, role="viewer", allow_execution=True, load_models=False)
        try:
            denied, err = rt_viewer.call_tool("communication__send_email", mut_args)
            assert err is True
            assert denied["result"]["status"] == "permission_denied"
        finally:
            rt_viewer.shutdown()
    finally:
        rt.shutdown()


@pytest.mark.skipif(not is_mcp_sdk_available(), reason="Optional mcp SDK not installed")
def test_mcp_sdk_protocol_roundtrip(tmp_path: Path) -> None:
    """Exercise actual MCP ClientSession <-> Server JSON-RPC protocol over memory streams."""
    from mcp.client.session import ClientSession

    rt = _make_runtime(tmp_path, role="viewer", allow_execution=False, load_models=_HAS_ARTIFACTS)
    server = create_mcp_server(rt)

    async def _run() -> None:
        c2s_send, c2s_recv = anyio.create_memory_object_stream[Any](16)
        s2c_send, s2c_recv = anyio.create_memory_object_stream[Any](16)

        async def _serve() -> None:
            await server.run(c2s_recv, s2c_send, server.create_initialization_options())

        async with anyio.create_task_group() as tg:
            tg.start_soon(_serve)
            async with ClientSession(s2c_recv, c2s_send) as session:
                init = await session.initialize()
                assert init.serverInfo.name == "toolselect-mcp"

                tools_resp = await session.list_tools()
                names = {t.name for t in tools_resp.tools}
                assert META_PROPOSE_TOOL in names
                assert "finance__search_invoices" in names
                assert META_CONFIRM_EXECUTE not in names

                res_resp = await session.list_resources()
                assert any(str(r.uri) == RESOURCE_CATALOG_SUMMARY for r in res_resp.resources)

                read_resp = await session.read_resource(RESOURCE_CATALOG_SUMMARY)
                assert json.loads(read_resp.contents[0].text)["catalog_version"] == "2.0.0"

                prompts_resp = await session.list_prompts()
                assert any(p.name == PROMPT_SAFE_WORKFLOW for p in prompts_resp.prompts)

                gp = await session.get_prompt(
                    PROMPT_SAFE_WORKFLOW, {"request": "Check order ORD-1001"}
                )
                assert len(gp.messages) == 1

                call_resp = await session.call_tool(
                    META_INSPECT_TOOL, {"tool_id": "finance.search_invoices"}
                )
                parsed = json.loads(call_resp.content[0].text)
                assert parsed["ok"] is True
                assert parsed["tool_id"] == "finance.search_invoices"

                if _HAS_ARTIFACTS:
                    prop_resp = await session.call_tool(
                        META_PROPOSE_TOOL,
                        {"query": "Show overdue invoices in USD"},
                    )
                    prop_data = json.loads(prop_resp.content[0].text)
                    assert prop_data["ok"] is True
                    assert prop_data["execution_authorized"] is False

            await c2s_send.aclose()
            await s2c_send.aclose()
            tg.cancel_scope.cancel()

    try:
        anyio.run(_run)
    finally:
        rt.shutdown()


@pytest.mark.skipif(not is_mcp_sdk_available(), reason="Optional mcp SDK not installed")
def test_mcp_stdio_subprocess_handshake(tmp_path: Path) -> None:
    """Launch real `python -m toolselect mcp-serve` over stdio and verify clean JSON-RPC."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "toolselect", "mcp-serve"],
        env={
            "TOOLSELECT_AUTH_SECRET": "stdio-test-auth-secret-phase18",
            "TOOLSELECT_CONFIRMATION_SECRET": "stdio-test-confirm-secret-phase18",
            "TOOLSELECT_SANDBOX_DB_PATH": str(tmp_path / "stdio_sbx.sqlite3"),
            "TOOLSELECT_OPS_DB_PATH": str(tmp_path / "stdio_ops.sqlite3"),
            "TOOLSELECT_MCP_DEV_ROLE": "viewer",
            "TOOLSELECT_MCP_DEV_SANDBOX_ID": "sandbox_acme",
            "TOOLSELECT_MCP_ALLOW_EXECUTION": "false",
        },
    )

    async def _run() -> None:
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            init = await session.initialize()
            assert init.serverInfo.name == "toolselect-mcp"
            tools_resp = await session.list_tools()
            assert len(tools_resp.tools) >= 37  # 7 meta-tools + 30 catalog tools
            call_resp = await session.call_tool(
                META_INSPECT_TOOL, {"tool_id": "commerce.get_order_status"}
            )
            payload = json.loads(call_resp.content[0].text)
            assert payload["ok"] is True
            assert payload["tool_id"] == "commerce.get_order_status"

    anyio.run(_run)
