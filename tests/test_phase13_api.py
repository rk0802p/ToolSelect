"""Comprehensive Phase 13 FastAPI integration, security, and concurrency tests."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from toolselect.api.auth import issue_access_token
from toolselect.api.config import ApiConfigError, ApiSettings
from toolselect.execution_types import ActorContext

TEST_AUTH_SECRET = "test-auth-secret-phase13-0123456789abcdef"
TEST_CONF_SECRET = "test-conf-secret-phase13-fedcba9876543210"
POLICY_PATH = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")
RETRIEVAL_DIR = Path("artifacts/retrieval_phase10/index_v2_full")


def _make_settings(
    tmp_path: Path,
    *,
    enable_admin: bool = False,
    policy_path: Path = POLICY_PATH,
    retrieval_dir: Path | None = RETRIEVAL_DIR,
    auth_tokens_json: str | None = None,
) -> ApiSettings:
    return ApiSettings(
        auth_secret=TEST_AUTH_SECRET,
        confirmation_secret=TEST_CONF_SECRET,
        auth_tokens_json=auth_tokens_json,
        catalog_path=Path("catalog/tools_v2.json"),
        policy_artifact_path=policy_path,
        retrieval_index_dir=retrieval_dir,
        sandbox_db_path=tmp_path / "test_api_sandbox.sqlite3",
        enable_admin_endpoints=enable_admin,
        cors_origins=("http://localhost:5173",),
        max_request_chars=500,
        max_top_k=10,
    )


def _auth_header(
    actor_id: str,
    role: str,
    *,
    sandbox_id: str = "sandbox_acme",
    ttl_seconds: int = 3600,
    now_epoch: float | None = None,
) -> dict[str, str]:
    actor = ActorContext.for_role(actor_id, role, sandbox_id=sandbox_id)
    token = issue_access_token(
        actor,
        auth_secret=TEST_AUTH_SECRET,
        ttl_seconds=ttl_seconds,
        now_epoch=now_epoch,
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api_client(tmp_path: Path):
    from toolselect.api import create_app

    app = create_app(_make_settings(tmp_path, enable_admin=False))
    with TestClient(app) as client:
        yield client


def test_config_rejects_missing_secrets_and_wildcard_cors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TOOLSELECT_AUTH_SECRET", raising=False)
    monkeypatch.delenv("TOOLSELECT_CONFIRMATION_SECRET", raising=False)
    with pytest.raises(ApiConfigError):
        ApiSettings.from_env()

    with pytest.raises(ValueError):
        ApiSettings(
            auth_secret=TEST_AUTH_SECRET,
            confirmation_secret=TEST_CONF_SECRET,
            cors_origins=("*",),
        )


@pytest.mark.skipif(
    not POLICY_PATH.exists() or not RETRIEVAL_DIR.exists(),
    reason="Local Phase 9 policy / Phase 10 retrieval artifacts not generated in this environment.",
)
def test_health_readiness_meta_and_cors(api_client: TestClient) -> None:
    live = api_client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert "X-Correlation-ID" in live.headers
    assert "X-Response-Time-Ms" in live.headers
    assert live.headers["X-API-Version"] == "v1"

    ready = api_client.get("/health/ready")
    assert ready.status_code == 200
    r_data = ready.json()
    assert r_data["ready"] is True
    assert r_data["components"]["catalog"]["status"] == "loaded"
    assert r_data["components"]["policy_classifier"]["status"] == "loaded"
    assert r_data["components"]["embeddings_encoder"]["status"] == "skipped"
    assert r_data["components"]["retrieval_index"]["status"] == "loaded"
    assert r_data["components"]["sandbox_db"]["status"] == "loaded"

    meta = api_client.get("/api/v1/meta")
    assert meta.status_code == 200
    m_data = meta.json()
    assert m_data["tool_count"] == 30
    assert m_data["embeddings_loaded"] == m_data["requires_embeddings"]
    assert len(m_data["supported_roles"]) == 10
    assert "auth_secret" not in meta.text
    assert "confirmation_secret" not in meta.text
    assert str(Path.cwd()) not in meta.text

    # CORS check: allowed origin reflected, disallowed origin not echoed
    ok_cors = api_client.options(
        "/api/v1/catalog/tools",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ok_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"

    bad_cors = api_client.options(
        "/api/v1/catalog/tools",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert bad_cors.headers.get("access-control-allow-origin") is None


def test_readiness_reports_503_on_missing_policy_artifact(tmp_path: Path) -> None:
    from toolselect.api import create_app

    settings = _make_settings(tmp_path, policy_path=tmp_path / "missing_policy.json")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["ready"] is False
        assert ready.json()["components"]["policy_classifier"]["status"] == "error"


def test_catalog_endpoints_and_filtering(api_client: TestClient) -> None:
    all_tools = api_client.get("/api/v1/catalog/tools?limit=10&offset=0")
    assert all_tools.status_code == 200
    body = all_tools.json()
    assert body["total"] == 30
    assert len(body["tools"]) == 10

    fin = api_client.get("/api/v1/catalog/tools?domain=finance&risk_level=high")
    assert fin.status_code == 200
    ids = [t["tool_id"] for t in fin.json()["tools"]]
    assert "finance.create_invoice" in ids
    assert all(t["domain"] == "finance" and t["risk_level"] == "high" for t in fin.json()["tools"])

    detail = api_client.get("/api/v1/catalog/tools/finance.get_payment_status")
    assert detail.status_code == 200
    assert detail.json()["tool"]["executable_in_sandbox"] is True

    reqs = api_client.get("/api/v1/catalog/tools/finance.get_payment_status/requirements")
    assert reqs.status_code == 200
    assert len(reqs.json()["conditional_requirements"]) >= 1

    missing = api_client.get("/api/v1/catalog/tools/nonexistent.tool")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "tool_not_found"

    cat_meta = api_client.get("/api/v1/catalog/meta")
    assert cat_meta.status_code == 200
    assert cat_meta.json()["executable_count"] == 30


@pytest.mark.skipif(
    not POLICY_PATH.exists() or not RETRIEVAL_DIR.exists(),
    reason="Local Phase 9 policy / Phase 10 retrieval artifacts not generated in this environment.",
)
def test_inference_endpoints_limits_and_abstention(api_client: TestClient) -> None:
    # Classify supported request
    clf = api_client.post(
        "/api/v1/inference/classify",
        json={"text": "Find overdue invoices for Acme Corp", "top_k": 3},
    )
    assert clf.status_code == 200
    c_data = clf.json()
    assert c_data["execution_authorized"] is False
    assert c_data["routing"]["decision_type"] == "route"
    assert c_data["routing"]["selected_tool"] == "finance.search_invoices"

    # Retrieve lexical top-k
    ret = api_client.post(
        "/api/v1/inference/retrieve",
        json={"query": "cancel customer order", "method": "tfidf_wordchar", "top_k": 5},
    )
    assert ret.status_code == 200
    r_data = ret.json()
    assert r_data["execution_authorized"] is False
    assert len(r_data["candidates"]) == 5
    assert r_data["candidates"][0]["score_type"] == "retrieval_similarity_not_probability"

    # Extract & validate
    ext = api_client.post(
        "/api/v1/inference/extract",
        json={
            "text": "Find overdue invoices for Acme Corp in USD",
            "tool_id": "finance.search_invoices",
        },
    )
    assert ext.status_code == 200
    assert ext.json()["execution_authorized"] is False
    assert ext.json()["extraction"]["normalized_arguments"].get("status") == "overdue"

    val_bad = api_client.post(
        "/api/v1/inference/validate",
        json={"tool_id": "finance.search_invoices", "arguments": {"status": "bogus_status"}},
    )
    assert val_bad.status_code == 200
    assert val_bad.json()["validation"]["is_valid"] is False

    # Unified proposal: OOD abstention preserved (valid 200 application outcome)
    ood = api_client.post(
        "/api/v1/inference/propose",
        json={"text": "Book me a flight to Mars tomorrow"},
    )
    assert ood.status_code == 200
    assert ood.json()["proposal"]["decision_type"] == "abstain"
    assert ood.json()["proposal"]["extraction_performed"] is False

    # Unified proposal: missing arguments
    miss = api_client.post(
        "/api/v1/inference/propose",
        json={"text": "Request a refund on order ORD-4821"},
    )
    assert miss.status_code == 200
    assert miss.json()["proposal"]["decision_type"] in {"needs_arguments", "abstain", "clarify"}

    # Limits enforced
    too_big = api_client.post("/api/v1/inference/classify", json={"text": "a" * 600})
    assert too_big.status_code == 413
    too_k = api_client.post(
        "/api/v1/inference/classify", json={"text": "search invoices", "top_k": 20}
    )
    assert too_k.status_code == 422
    empty = api_client.post("/api/v1/inference/classify", json={"text": "   "})
    assert empty.status_code == 422

    # Inference endpoints never create execution audit rows
    admin_hdr = _auth_header("admin_1", "admin")
    audit = api_client.get("/api/v1/execution/audit", headers=admin_hdr)
    assert audit.status_code == 200
    assert audit.json()["total_returned"] == 0


def test_auth_spoofing_and_rbac_boundaries(api_client: TestClient) -> None:
    # Missing auth -> 401
    assert api_client.get("/api/v1/execution/audit").status_code == 401
    assert (
        api_client.post(
            "/api/v1/execution/execute",
            json={"tool_id": "finance.search_invoices", "arguments": {"status": "overdue"}},
        ).status_code
        == 401
    )

    # Tampered token -> 401
    bad_hdr = {"Authorization": "Bearer ts1.eyJhIjoxfQ.invalidsig"}
    assert api_client.get("/api/v1/execution/audit", headers=bad_hdr).status_code == 401

    # Expired token -> 401
    expired_hdr = _auth_header("viewer_1", "viewer", ttl_seconds=10, now_epoch=1000.0)
    assert api_client.get("/api/v1/execution/audit", headers=expired_hdr).status_code == 401

    # Client-supplied auth/role spoofing rejected by strict Pydantic schema (extra="forbid")
    viewer_hdr = _auth_header("viewer_1", "viewer")
    spoof_body = api_client.post(
        "/api/v1/execution/execute",
        headers={**viewer_hdr, "X-Role": "admin", "X-Actor-Id": "admin_1"},
        json={
            "tool_id": "commerce.cancel_order",
            "arguments": {"order_id": "ORD-5103", "reason": "spoof"},
            "client_authorized": True,
        },
    )
    assert spoof_body.status_code == 422

    # Spoofed headers ignored; viewer denied cancel_order (403)
    denied = api_client.post(
        "/api/v1/execution/execute",
        headers={**viewer_hdr, "X-Role": "admin", "X-Actor-Id": "admin_1"},
        json={
            "tool_id": "commerce.cancel_order",
            "arguments": {"order_id": "ORD-5103", "reason": "spoof"},
        },
    )
    assert denied.status_code == 403
    assert denied.json()["result"]["status"] == "permission_denied"

    # Cross-tenant isolation: northwind cannot see acme's seeded order
    nw_hdr = _auth_header("nw_admin", "admin", sandbox_id="sandbox_northwind")
    cross_read = api_client.post(
        "/api/v1/execution/execute",
        headers=nw_hdr,
        json={"tool_id": "commerce.get_order_status", "arguments": {"order_id": "ORD-4821"}},
    )
    assert cross_read.status_code == 404
    assert cross_read.json()["result"]["status"] == "resource_not_found"


def test_confirmation_lifecycle_idempotency_and_concurrency(api_client: TestClient) -> None:
    admin_hdr = _auth_header("admin_1", "admin")
    other_admin_hdr = _auth_header("admin_2", "admin")
    args = {"order_id": "ORD-5103", "reason": "Customer requested cancellation"}

    # Dry run does not mutate order status
    dry = api_client.post(
        "/api/v1/execution/dry-run",
        headers=admin_hdr,
        json={"tool_id": "commerce.cancel_order", "arguments": args},
    )
    assert dry.status_code == 200
    assert dry.json()["result"]["status"] == "dry_run_preview"

    # Step 1: execute without confirmation -> 202 confirmation_required
    req_conf = api_client.post(
        "/api/v1/execution/execute",
        headers=admin_hdr,
        json={"tool_id": "commerce.cancel_order", "arguments": args},
    )
    assert req_conf.status_code == 202
    conf = req_conf.json()["result"]["confirmation_request"]
    assert conf is not None
    conf_id = conf["confirmation_id"]

    # Tampered payload rejected (409)
    tampered = api_client.post(
        "/api/v1/execution/confirm",
        headers=admin_hdr,
        json={
            "confirmation_id": conf_id,
            "tool_id": "commerce.cancel_order",
            "arguments": {"order_id": "ORD-5103", "reason": "TAMPERED"},
        },
    )
    assert tampered.status_code == 409
    assert tampered.json()["result"]["error_code"] == "payload_mismatch"

    # Cross-actor confirmation rejected (409)
    cross_actor = api_client.post(
        "/api/v1/execution/confirm",
        headers=other_admin_hdr,
        json={
            "confirmation_id": conf_id,
            "tool_id": "commerce.cancel_order",
            "arguments": args,
        },
    )
    assert cross_actor.status_code == 409
    assert cross_actor.json()["result"]["error_code"] == "actor_mismatch"

    # Concurrent double-spend race: only ONE request may consume confirmation
    def _attempt_confirm(_i: int) -> int:
        r = api_client.post(
            "/api/v1/execution/confirm",
            headers=admin_hdr,
            json={
                "confirmation_id": conf_id,
                "tool_id": "commerce.cancel_order",
                "arguments": args,
            },
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = sorted(pool.map(_attempt_confirm, range(2)))
    assert statuses == [200, 409]

    # Replay rejected (409)
    replay = api_client.post(
        "/api/v1/execution/confirm",
        headers=admin_hdr,
        json={"confirmation_id": conf_id, "tool_id": "commerce.cancel_order", "arguments": args},
    )
    assert replay.status_code == 409

    # Idempotency replay & conflict on direct write
    idem_key = "api-idem-note-001"
    w1 = api_client.post(
        "/api/v1/execution/execute",
        headers=admin_hdr,
        json={
            "tool_id": "support.add_ticket_note",
            "arguments": {"ticket_id": "TKT-4091", "note": "First note"},
            "idempotency_key": idem_key,
        },
    )
    assert w1.status_code == 200
    assert w1.json()["result"]["idempotent_replay"] is False

    w2 = api_client.post(
        "/api/v1/execution/execute",
        headers=admin_hdr,
        json={
            "tool_id": "support.add_ticket_note",
            "arguments": {"ticket_id": "TKT-4091", "note": "First note"},
            "idempotency_key": idem_key,
        },
    )
    assert w2.status_code == 200
    assert w2.json()["result"]["idempotent_replay"] is True

    w_conflict = api_client.post(
        "/api/v1/execution/execute",
        headers=admin_hdr,
        json={
            "tool_id": "support.add_ticket_note",
            "arguments": {"ticket_id": "TKT-4091", "note": "DIFFERENT note"},
            "idempotency_key": idem_key,
        },
    )
    assert w_conflict.status_code == 409
    assert w_conflict.json()["result"]["status"] == "resource_conflict"

    # Execution result lookup by correlation_id works & is tenant-scoped
    corr_id = w1.json()["result"]["correlation_id"]
    lookup = api_client.get(f"/api/v1/execution/results/{corr_id}", headers=admin_hdr)
    assert lookup.status_code == 200
    assert lookup.json()["total_returned"] >= 1

    nw_hdr = _auth_header("nw_admin", "admin", sandbox_id="sandbox_northwind")
    assert api_client.get(f"/api/v1/execution/results/{corr_id}", headers=nw_hdr).status_code == 404


@pytest.mark.skipif(
    not POLICY_PATH.exists() or not RETRIEVAL_DIR.exists(),
    reason="Local Phase 9 policy / Phase 10 retrieval artifacts not generated in this environment.",
)
def test_end_to_end_proposal_execution_and_admin_guards(tmp_path: Path) -> None:
    from toolselect.api import create_app

    static_tok = "static-demo-token-0123456789"
    static_sha = hashlib.sha256(static_tok.encode("utf-8")).hexdigest()
    tokens_json = json.dumps(
        {
            static_sha: {
                "actor_id": "static_admin",
                "role": "admin",
                "sandbox_id": "sandbox_acme",
                "permissions": [],
                "is_active": True,
            }
        }
    )
    settings = _make_settings(tmp_path, enable_admin=True, auth_tokens_json=tokens_json)
    with TestClient(create_app(settings)) as client:
        static_hdr = {"Authorization": f"Bearer {static_tok}"}
        viewer_hdr = _auth_header("v1", "viewer")

        # End-to-end supported read (default dry_run=True)
        ok = client.post(
            "/api/v1/execution/proposals/execute",
            headers=static_hdr,
            json={"text": "Find overdue invoices for Acme Corp"},
        )
        assert ok.status_code == 200
        assert ok.json()["proposal"]["selected_tool"] == "finance.search_invoices"
        assert ok.json()["result"]["status"] == "dry_run_preview"

        # End-to-end abstention preserved
        abstain = client.post(
            "/api/v1/execution/proposals/execute",
            headers=static_hdr,
            json={"text": "Book me a flight to Mars tomorrow", "dry_run": False},
        )
        assert abstain.status_code == 200
        assert abstain.json()["result"]["status"] == "abstained"

        # Sandbox entity inspection works for allowed roles
        ent = client.get("/api/v1/sandbox/entities?entity_type=orders&limit=5", headers=viewer_hdr)
        assert ent.status_code == 200
        assert ent.json()["entities"]["count"] >= 1

        # Admin reset guards
        assert (
            client.post(
                "/api/v1/sandbox/admin/reset",
                headers=viewer_hdr,
                json={"confirm_reset": True},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/sandbox/admin/reset",
                headers=static_hdr,
                json={"confirm_reset": False},
            ).status_code
            == 400
        )
        reset_ok = client.post(
            "/api/v1/sandbox/admin/reset",
            headers=static_hdr,
            json={"confirm_reset": True, "seed": True},
        )
        assert reset_ok.status_code == 200
        assert reset_ok.json()["integrity_ok"] is True
