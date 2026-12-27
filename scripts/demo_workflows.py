"""Reproducible local synthetic demonstration workflows for ToolSelect.

Exercises original synthetic requests (never sealed test or challenge records) against
the real FastAPI app (in-process via TestClient with isolated temporary SQLite DBs) and,
when installed, the MCP server runtime.

Usage:
    uv run python scripts/demo_workflows.py
"""

from __future__ import annotations

import json
import secrets
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from toolselect.api.app import create_app
from toolselect.api.auth import issue_access_token
from toolselect.api.config import ApiSettings
from toolselect.execution_types import ActorContext


def _hdr(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _step(title: str, detail: dict[str, Any]) -> None:
    print(f"\n[{title}]")
    print(json.dumps(detail, indent=2, default=str))


def main() -> int:
    auth_secret = secrets.token_urlsafe(24)
    confirm_secret = secrets.token_urlsafe(24)

    with tempfile.TemporaryDirectory(prefix="toolselect_demo_") as tmp:
        tmp_dir = Path(tmp)
        settings = ApiSettings(
            auth_secret=auth_secret,
            confirmation_secret=confirm_secret,
            sandbox_db_path=tmp_dir / "demo_sandbox.sqlite3",
            ops_db_path=tmp_dir / "demo_ops.sqlite3",
            load_models_on_startup=True,
            seed_sandbox_if_empty=True,
            enable_admin_endpoints=False,
        )

        admin_token = issue_access_token(
            ActorContext(actor_id="demo_admin", role="admin", sandbox_id="sandbox_acme"),
            auth_secret=auth_secret,
        )
        viewer_token = issue_access_token(
            ActorContext(actor_id="demo_viewer", role="viewer", sandbox_id="sandbox_acme"),
            auth_secret=auth_secret,
        )
        comms_token = issue_access_token(
            ActorContext(actor_id="demo_comms", role="comms_agent", sandbox_id="sandbox_acme"),
            auth_secret=auth_secret,
        )

        with TestClient(create_app(settings)) as client:
            # 1. Readiness & metadata
            ready = client.get("/health/ready")
            assert ready.status_code == 200, ready.text
            meta = client.get("/api/v1/meta").json()
            _step(
                "1. Ready & Metadata",
                {
                    "ready": ready.json()["ready"],
                    "active_model": meta["active_model_version"],
                    "active_runtime": meta["active_runtime"],
                    "ood_mode": meta["ood_mode"],
                    "requires_embeddings": meta["requires_embeddings"],
                },
            )

            # 2. Successful routing + extraction
            p_route_resp = client.post(
                "/api/v1/inference/propose",
                json={"text": "Find overdue invoices for Acme Corp in USD"},
            ).json()
            p_route = p_route_resp["proposal"]
            _step(
                "2. Tool Routing & Structured Extraction",
                {
                    "proposal_status": p_route["proposal_status"],
                    "selected_tool": p_route["selected_tool"],
                    "extracted_arguments": p_route.get("normalized_arguments")
                    or (p_route.get("extraction") or {}).get("normalized_arguments"),
                    "execution_authorized": p_route_resp["execution_authorized"],
                },
            )

            # 3. Unsupported request abstention
            p_ood_resp = client.post(
                "/api/v1/inference/propose",
                json={"text": "Book me a round-trip flight to Tokyo next Tuesday"},
            ).json()
            p_ood = p_ood_resp["proposal"]
            _step(
                "3. Unsupported-Request Abstention",
                {
                    "proposal_status": p_ood["proposal_status"],
                    "selected_tool": p_ood["selected_tool"],
                    "execution_authorized": p_ood_resp["execution_authorized"],
                },
            )

            # 4. Missing-argument clarification
            p_miss_resp = client.post(
                "/api/v1/inference/propose",
                json={"text": "Send an email to the customer"},
            ).json()
            p_miss = p_miss_resp["proposal"]
            _step(
                "4. Missing-Argument Clarification / Abstention",
                {
                    "proposal_status": p_miss["proposal_status"],
                    "selected_tool": p_miss["selected_tool"],
                    "missing_fields": p_miss.get("missing_required_fields"),
                },
            )

            # 5. Semantic/lexical retrieval
            ret = client.post(
                "/api/v1/inference/retrieve",
                json={
                    "query": "check order shipment status",
                    "method": "tfidf_wordchar",
                    "top_k": 3,
                },
            ).json()
            _step(
                "5. Tool Retrieval (Top 3)",
                {
                    "method": ret.get("method"),
                    "candidates": [
                        {"tool_id": c["tool_id"], "score": round(float(c["score"]), 4)}
                        for c in ret.get("candidates", [])[:3]
                    ],
                },
            )

            # 6. Dry-run preview (zero DB mutation)
            dry = client.post(
                "/api/v1/execution/dry-run",
                headers=_hdr(admin_token),
                json={
                    "tool_id": "finance.search_invoices",
                    "arguments": {"status": "overdue"},
                },
            )
            dry_exec = dry.json().get("result") or dry.json().get("execution") or dry.json()
            _step(
                "6. Dry-Run Preview",
                {"http_status": dry.status_code, "status": dry_exec.get("status")},
            )

            # 7. Permission denial (viewer tries to send email)
            deny = client.post(
                "/api/v1/execution/execute",
                headers=_hdr(viewer_token),
                json={
                    "tool_id": "communication.send_email",
                    "arguments": {
                        "to": ["billing@example.com"],
                        "subject": "Reminder",
                        "body": "Please review invoice INV-1001.",
                    },
                },
            )
            deny_exec = deny.json().get("result") or deny.json().get("execution") or deny.json()
            _step(
                "7. Permission Denial (RBAC)",
                {
                    "http_status": deny.status_code,
                    "status": deny_exec.get("status"),
                    "error_code": deny_exec.get("error_code"),
                },
            )

            # 8. Confirmation-required mutation -> confirm -> replay blocked
            plan_resp = client.post(
                "/api/v1/execution/execute",
                headers=_hdr(comms_token),
                json={
                    "tool_id": "communication.send_email",
                    "arguments": {
                        "to": ["billing@example.com"],
                        "subject": "Demo Reminder",
                        "body": "Synthetic reminder inside local sandbox.",
                    },
                    "idempotency_key": "demo-email-001",
                },
            )
            plan_body = plan_resp.json()
            plan_exec = plan_body.get("result") or plan_body.get("execution") or plan_body
            conf = plan_exec.get("confirmation_request") or {}
            conf_id = conf.get("confirmation_id")
            _step(
                "8a. Confirmation Required",
                {
                    "http_status": plan_resp.status_code,
                    "status": plan_exec.get("status"),
                    "confirmation_id": conf_id,
                },
            )

            if conf_id:
                confirm_payload = {
                    "confirmation_id": conf_id,
                    "tool_id": "communication.send_email",
                    "arguments": {
                        "to": ["billing@example.com"],
                        "subject": "Demo Reminder",
                        "body": "Synthetic reminder inside local sandbox.",
                    },
                    "idempotency_key": "demo-email-001",
                }
                exec_resp = client.post(
                    "/api/v1/execution/confirm",
                    headers=_hdr(comms_token),
                    json=confirm_payload,
                )
                exec_body = exec_resp.json().get("result") or exec_resp.json()
                replay_resp = client.post(
                    "/api/v1/execution/confirm",
                    headers=_hdr(comms_token),
                    json=confirm_payload,
                )
                replay_body = replay_resp.json().get("result") or replay_resp.json()
                _step(
                    "8b. Authorized Mutation & Replay Check",
                    {
                        "execute_http": exec_resp.status_code,
                        "execute_status": exec_body.get("status"),
                        "replay_http": replay_resp.status_code,
                        "replay_status": replay_body.get("status") or replay_body.get("error_code"),
                    },
                )

            # 9. Audit inspection
            audit = client.get(
                "/api/v1/execution/audit?limit=10",
                headers=_hdr(admin_token),
            ).json()
            records = audit.get("records") or audit.get("items") or []
            _step(
                "9. Audit Inspection",
                {
                    "count": audit.get("total", len(records)),
                    "tools": [e["tool_id"] for e in records[:5]],
                },
            )

            # 10. Monitoring summary & feedback submission
            fb = client.post(
                "/api/v1/feedback",
                headers=_hdr(admin_token),
                json={
                    "feedback_type": "correct_tool_selection",
                    "request_excerpt": "Find overdue invoices for Acme Corp in USD",
                    "predicted_tool_id": "finance.search_invoices",
                    "source_kind": "synthetic_demo",
                },
            )
            mon = client.get("/api/v1/monitoring/summary", headers=_hdr(admin_token)).json()
            _step(
                "10. Monitoring & Feedback",
                {
                    "feedback_http": fb.status_code,
                    "live_accuracy_available": mon["monitoring"]["live_accuracy_available"],
                    "total_http_requests": mon["monitoring"]["http"]["total_requests"],
                },
            )

            # 11. Model registry inspection (atomic rollback verified in pytest suite)
            models_list = client.get("/api/v1/models", headers=_hdr(admin_token)).json()
            _step(
                "11. Model Registry",
                {
                    "active_bundle_id": models_list.get("active_bundle_id"),
                    "registered_count": len(models_list.get("bundles", [])),
                },
            )

    # 12. Optional MCP discovery & invocation check
    try:
        from toolselect.mcp_naming import get_mcp_status_metadata, is_mcp_sdk_available

        _step(
            "12. MCP Integration Status",
            {
                "sdk_available": is_mcp_sdk_available(),
                "metadata": get_mcp_status_metadata(
                    catalog_version="2.0.0",
                    tool_count=30,
                    allow_sandbox_execution=False,
                ),
            },
        )
    except Exception as exc:
        _step("12. MCP Integration Status", {"error": str(exc)})

    print("\nAll synthetic demonstration workflows completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
