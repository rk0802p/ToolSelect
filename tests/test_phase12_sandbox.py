"""Comprehensive deterministic tests for Phase 12 sandbox, auth, confirmation & audit."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from toolselect.catalog import ToolCatalog, ToolDefinition, load_catalog
from toolselect.cli import main as cli_main
from toolselect.execution_types import ActorContext, ExecutionStatus
from toolselect.extraction import ArgumentStatus, ExtractionResult
from toolselect.pipeline import ToolProposal
from toolselect.policy import DecisionType
from toolselect.sandbox_db import (
    DEFAULT_SANDBOX_ID,
    SECONDARY_SANDBOX_ID,
    check_db_integrity,
    initialize_sandbox,
)
from toolselect.sandbox_executor import SandboxExecutor, query_audit_log
from toolselect.sandbox_handlers import APPROVED_HANDLERS
from toolselect.validation import ValidationResult

NOW = datetime(2026, 12, 27, 10, 0, 0, tzinfo=UTC)


@pytest.fixture()
def catalog() -> ToolCatalog:
    return load_catalog("catalog/tools_v2.json")


@pytest.fixture()
def sandbox_env(tmp_path: Path, catalog: ToolCatalog):
    db_path = tmp_path / "test_sandbox.sqlite3"
    db, _counts = initialize_sandbox(db_path, seed=True)
    executor = SandboxExecutor(db, catalog)
    admin = ActorContext.for_role("admin_01", "admin", sandbox_id=DEFAULT_SANDBOX_ID)
    yield db, executor, admin, db_path
    db.close()


def _confirm_and_execute(
    executor: SandboxExecutor,
    tool_id: str,
    args: dict,
    actor: ActorContext,
    *,
    idempotency_key: str | None = None,
    now_utc: datetime = NOW,
):
    first = executor.execute_tool(
        tool_id,
        args,
        actor,
        idempotency_key=idempotency_key,
        now_utc=now_utc,
    )
    assert first.status == ExecutionStatus.CONFIRMATION_REQUIRED
    assert first.confirmation_request is not None
    cid = first.confirmation_request.confirmation_id
    second = executor.execute_tool(
        tool_id,
        args,
        actor,
        confirmation_id=cid,
        idempotency_key=idempotency_key,
        now_utc=now_utc + timedelta(seconds=5),
    )
    return cid, first, second


def test_db_integrity_and_handler_coverage(sandbox_env, catalog: ToolCatalog) -> None:
    db, _executor, _admin, _db_path = sandbox_env
    integrity = check_db_integrity(db)
    assert integrity["schema_version"] == 1
    assert integrity["integrity_ok"] is True
    assert integrity["foreign_keys_ok"] is True

    catalog_ids = {t.tool_id for t in catalog.tools}
    assert catalog_ids == set(APPROVED_HANDLERS.keys())
    assert len(APPROVED_HANDLERS) == 30


def test_reset_requires_explicit_confirm_flag(sandbox_env) -> None:
    db, _executor, _admin, _db_path = sandbox_env
    with pytest.raises(ValueError, match="confirm_reset=True"):
        db.reset(confirm_reset=False)
    counts = db.reset(confirm_reset=True, reseed=True)
    assert counts["orders"] >= 5


def test_all_30_tools_execute_successfully(sandbox_env) -> None:
    _db, ex, admin, _db_path = sandbox_env

    # Commerce (5)
    assert (
        ex.execute_tool("commerce.get_order_status", {"order_id": "ORD-4821"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool("commerce.search_orders", {"status": "pending"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    inv = ex.execute_tool(
        "commerce.check_inventory",
        {"sku": "SKU-1042", "warehouse_id": "WH-EAST"},
        admin,
        now_utc=NOW,
    )
    assert inv.status == ExecutionStatus.SUCCESS and inv.data["total_available"] == 35
    _, _, cancel_res = _confirm_and_execute(
        ex,
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Customer requested cancel"},
        admin,
    )
    assert cancel_res.status == ExecutionStatus.SUCCESS
    _, _, refund_res = _confirm_and_execute(
        ex,
        "commerce.request_refund",
        {"order_id": "ORD-4821", "amount": 49.99, "currency": "USD", "reason": "damaged_item"},
        admin,
    )
    assert refund_res.status == ExecutionStatus.SUCCESS

    # Communication (5)
    assert (
        ex.execute_tool("communication.search_messages", {"query": "invoice"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "communication.draft_email",
            {"to": ["alice@example.com"], "subject": "Draft Hi", "body": "Hello draft"},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "communication.send_internal_message",
            {"target": "#ops-alerts", "message": "All systems green", "priority": "normal"},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    _, _, email_res = _confirm_and_execute(
        ex,
        "communication.send_email",
        {"to": ["buyer@acme.example"], "subject": "Update", "body": "Replacement shipped."},
        admin,
    )
    assert email_res.status == ExecutionStatus.SUCCESS
    _, _, sched_res = _confirm_and_execute(
        ex,
        "communication.schedule_notification",
        {
            "recipient": "#finance-team",
            "channel": "internal",
            "message": "Reconcile invoices",
            "send_at": "2026-12-30T09:00:00Z",
        },
        admin,
    )
    assert sched_res.status == ExecutionStatus.SUCCESS

    # Documents (5)
    assert (
        ex.execute_tool("documents.get_document", {"document_id": "DOC-312"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool("documents.search_documents", {"query": "refund"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "documents.summarize_document",
            {"document_id": "DOC-312", "style": "bullets", "max_sentences": 2},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "documents.create_document",
            {
                "title": "Sandbox Runbook",
                "body": "Step 1: verify.",
                "category": "runbook",
                "tags": ["ops"],
            },
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    _, _, arch_res = _confirm_and_execute(
        ex,
        "documents.archive_document",
        {"document_id": "DOC-104", "reason": "Superseded by v2 guide"},
        admin,
    )
    assert arch_res.status == ExecutionStatus.SUCCESS

    # Finance (5)
    assert (
        ex.execute_tool("finance.search_invoices", {"status": "overdue"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "finance.get_invoice_details", {"invoice_id": "INV-2026-014"}, admin, now_utc=NOW
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "finance.get_payment_status", {"payment_id": "PAY-3019"}, admin, now_utc=NOW
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "finance.get_payment_status", {"invoice_id": "INV-2026-014"}, admin, now_utc=NOW
        )
    ).status == ExecutionStatus.SUCCESS
    _, _, inv_create = _confirm_and_execute(
        ex,
        "finance.create_invoice",
        {
            "customer_id": "cust_204",
            "currency": "USD",
            "due_date": "2027-01-15",
            "line_items": [{"description": "Consulting", "quantity": 2, "unit_price": 150.0}],
        },
        admin,
    )
    assert inv_create.status == ExecutionStatus.SUCCESS and inv_create.data["total_amount"] == 300.0
    _, _, disp_res = _confirm_and_execute(
        ex,
        "finance.flag_billing_dispute",
        {
            "reference_id": "INV-2026-055",
            "reason_code": "duplicate_charge",
            "disputed_amount": 100.0,
            "description": "Duplicate fee reported by AP team.",
        },
        admin,
    )
    assert disp_res.status == ExecutionStatus.SUCCESS

    # Projects (5)
    assert (
        ex.execute_tool("projects.search_tasks", {"project_id": "billing-v2"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "projects.get_sprint_summary", {"project_id": "billing-v2"}, admin, now_utc=NOW
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "projects.create_task",
            {"project_id": "platform", "title": "Add sandbox tests", "priority": "high"},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "projects.assign_task",
            {"task_id": "TSK-204", "assignee_id": "user_22"},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "projects.update_task_status",
            {"task_id": "TSK-204", "status": "done"},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS

    # Support (5)
    assert (
        ex.execute_tool("support.search_tickets", {"status": "open"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "support.create_ticket",
            {
                "customer_id": "cust_302",
                "subject": "SSO login issue",
                "description": "Cannot sign in via Okta.",
                "category": "account",
                "priority": "high",
            },
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "support.add_ticket_note",
            {"ticket_id": "TKT-4091", "note": "Verified EU-west logs."},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    assert (
        ex.execute_tool(
            "support.update_ticket_status",
            {"ticket_id": "TKT-5508", "status": "resolved", "resolution_summary": "Sent receipt."},
            admin,
            now_utc=NOW,
        )
    ).status == ExecutionStatus.SUCCESS
    _, _, esc_res = _confirm_and_execute(
        ex,
        "support.escalate_ticket",
        {"ticket_id": "TKT-4091", "target_tier": "tier_3", "reason": "Enterprise checkout down."},
        admin,
    )
    assert esc_res.status == ExecutionStatus.SUCCESS


def test_permissions_inactive_actor_and_client_flag_ignored(sandbox_env) -> None:
    _db, ex, _admin, _db_path = sandbox_env
    viewer = ActorContext.for_role("viewer_01", "viewer", sandbox_id=DEFAULT_SANDBOX_ID)
    inactive = ActorContext.for_role(
        "inactive_01", "admin", sandbox_id=DEFAULT_SANDBOX_ID, is_active=False
    )

    # Viewer denied mutation even with client_authorized=True
    denied = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Try bypass"},
        viewer,
        client_authorized=True,
        now_utc=NOW,
    )
    assert denied.status == ExecutionStatus.PERMISSION_DENIED
    assert denied.execution_authorized is False

    # Inactive actor denied read
    inact_res = ex.execute_tool(
        "finance.search_invoices", {"status": "overdue"}, inactive, now_utc=NOW
    )
    assert inact_res.status == ExecutionStatus.PERMISSION_DENIED
    assert inact_res.error_code == "inactive_actor"


def test_cross_tenant_isolation(sandbox_env) -> None:
    _db, ex, acme_admin, _db_path = sandbox_env
    # Northwind entities must not be visible or mutable by Acme admin
    assert (
        ex.execute_tool(
            "commerce.get_order_status", {"order_id": "ORD-9901"}, acme_admin, now_utc=NOW
        )
    ).status == ExecutionStatus.RESOURCE_NOT_FOUND
    assert (
        ex.execute_tool(
            "documents.get_document", {"document_id": "DOC-901"}, acme_admin, now_utc=NOW
        )
    ).status == ExecutionStatus.RESOURCE_NOT_FOUND
    assert (
        ex.execute_tool(
            "finance.get_invoice_details", {"invoice_id": "INV-2026-901"}, acme_admin, now_utc=NOW
        )
    ).status == ExecutionStatus.RESOURCE_NOT_FOUND

    nw_admin = ActorContext.for_role("nw_admin_01", "admin", sandbox_id=SECONDARY_SANDBOX_ID)
    nw_ok = ex.execute_tool(
        "commerce.get_order_status", {"order_id": "ORD-9901"}, nw_admin, now_utc=NOW
    )
    assert nw_ok.status == ExecutionStatus.SUCCESS


def test_confirmation_binding_expiry_tamper_cross_user_and_replay(sandbox_env) -> None:
    _db, ex, admin, _db_path = sandbox_env
    other_admin = ActorContext.for_role("ops_01", "operator", sandbox_id=DEFAULT_SANDBOX_ID)

    # 1. Payload tampering rejected
    req = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Original reason"},
        admin,
        now_utc=NOW,
    )
    cid = req.confirmation_request.confirmation_id
    tampered = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-3390", "reason": "Different order"},
        admin,
        confirmation_id=cid,
        now_utc=NOW + timedelta(seconds=10),
    )
    assert tampered.status == ExecutionStatus.CONFIRMATION_INVALID
    assert tampered.error_code == "payload_mismatch"

    # 2. Cross-actor rejected
    cross_actor = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Original reason"},
        other_admin,
        confirmation_id=cid,
        now_utc=NOW + timedelta(seconds=10),
    )
    assert cross_actor.status == ExecutionStatus.CONFIRMATION_INVALID
    assert cross_actor.error_code == "actor_mismatch"

    # 3. Valid confirmation succeeds, replay rejected
    ok = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Original reason"},
        admin,
        confirmation_id=cid,
        now_utc=NOW + timedelta(seconds=10),
    )
    assert ok.status == ExecutionStatus.SUCCESS
    replay = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Original reason"},
        admin,
        confirmation_id=cid,
        now_utc=NOW + timedelta(seconds=15),
    )
    assert replay.status == ExecutionStatus.CONFIRMATION_INVALID
    assert replay.error_code == "confirmation_already_consumed"

    # 4. Expired confirmation rejected
    req2 = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-3390", "reason": "Expire test"},
        admin,
        now_utc=NOW,
    )
    cid2 = req2.confirmation_request.confirmation_id
    expired = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-3390", "reason": "Expire test"},
        admin,
        confirmation_id=cid2,
        now_utc=NOW + timedelta(seconds=600),
    )
    assert expired.status == ExecutionStatus.CONFIRMATION_EXPIRED


def test_concurrent_confirmation_consumption_allows_only_one(sandbox_env) -> None:
    _db, ex, admin, _db_path = sandbox_env
    args = {"order_id": "ORD-5103", "reason": "Concurrency race"}
    req = ex.execute_tool("commerce.cancel_order", args, admin, now_utc=NOW)
    cid = req.confirmation_request.confirmation_id

    results: list[ExecutionStatus] = []
    lock = threading.Lock()

    def worker() -> None:
        r = ex.execute_tool(
            "commerce.cancel_order",
            args,
            admin,
            confirmation_id=cid,
            now_utc=NOW + timedelta(seconds=2),
        )
        with lock:
            results.append(r.status)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results.count(ExecutionStatus.SUCCESS) == 1
    assert results.count(ExecutionStatus.CONFIRMATION_INVALID) == 1


def test_idempotency_replay_and_conflict(sandbox_env) -> None:
    db, ex, admin, _db_path = sandbox_env
    args = {
        "customer_id": "cust_204",
        "currency": "USD",
        "due_date": "2027-02-01",
        "line_items": [{"description": "Audit work", "quantity": 1, "unit_price": 500.0}],
    }
    _, _, first = _confirm_and_execute(
        ex, "finance.create_invoice", args, admin, idempotency_key="idem_inv_1"
    )
    assert first.status == ExecutionStatus.SUCCESS

    # Repeat with same key and same payload -> returns recorded outcome, NO second invoice
    second = ex.execute_tool(
        "finance.create_invoice", args, admin, idempotency_key="idem_inv_1", now_utc=NOW
    )
    assert second.status == ExecutionStatus.SUCCESS
    assert second.idempotent_replay is True
    assert second.data["invoice_id"] == first.data["invoice_id"]

    # Reuse same key with modified payload -> RESOURCE_CONFLICT
    bad_args = {**args, "due_date": "2027-03-01"}
    conflict = ex.execute_tool(
        "finance.create_invoice", bad_args, admin, idempotency_key="idem_inv_1", now_utc=NOW
    )
    assert conflict.status == ExecutionStatus.RESOURCE_CONFLICT
    assert conflict.error_code == "idempotency_key_conflict"

    with db.read() as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM invoices WHERE sandbox_id = ? AND due_date = '2027-02-01'",
            (DEFAULT_SANDBOX_ID,),
        ).fetchone()["c"]
    assert cnt == 1


def test_dry_run_does_not_mutate_db(sandbox_env) -> None:
    db, ex, admin, _db_path = sandbox_env
    res = ex.execute_tool(
        "commerce.cancel_order",
        {"order_id": "ORD-5103", "reason": "Preview only"},
        admin,
        dry_run=True,
        now_utc=NOW,
    )
    assert res.status == ExecutionStatus.DRY_RUN_PREVIEW
    assert res.dry_run is True
    with db.read() as conn:
        st = conn.execute(
            "SELECT status FROM orders WHERE sandbox_id = ? AND order_id = 'ORD-5103'",
            (DEFAULT_SANDBOX_ID,),
        ).fetchone()["status"]
    assert st == "pending"


def test_business_rule_violations_and_sql_injection_safety(sandbox_env) -> None:
    _db, ex, admin, _db_path = sandbox_env
    # Cancel already delivered order
    _, _, cancel_del = _confirm_and_execute(
        ex, "commerce.cancel_order", {"order_id": "ORD-4821", "reason": "Too late"}, admin
    )
    assert cancel_del.status == ExecutionStatus.BUSINESS_RULE_VIOLATION

    # Refund exceeding order total
    _, _, over_ref = _confirm_and_execute(
        ex,
        "commerce.request_refund",
        {"order_id": "ORD-4821", "amount": 9999.0, "currency": "USD", "reason": "damaged_item"},
        admin,
    )
    assert over_ref.status == ExecutionStatus.BUSINESS_RULE_VIOLATION

    # Past scheduled notification
    _, _, past_ntf = _confirm_and_execute(
        ex,
        "communication.schedule_notification",
        {
            "recipient": "#ops",
            "channel": "internal",
            "message": "Past reminder",
            "send_at": "2020-01-01T00:00:00Z",
        },
        admin,
    )
    assert past_ntf.status == ExecutionStatus.BUSINESS_RULE_VIOLATION

    # SQL injection attempt treated strictly as literal string
    sqli = ex.execute_tool(
        "documents.search_documents",
        {"query": "' OR '1'='1; DROP TABLE documents; --"},
        admin,
        now_utc=NOW,
    )
    assert sqli.status == ExecutionStatus.SUCCESS
    assert sqli.data["count"] == 0
    # Documents table intact
    assert (
        ex.execute_tool("documents.get_document", {"document_id": "DOC-312"}, admin, now_utc=NOW)
    ).status == ExecutionStatus.SUCCESS


def test_transaction_rollback_sanitizes_internal_error(
    tmp_path: Path, catalog: ToolCatalog
) -> None:
    db_path = tmp_path / "rollback.sqlite3"
    db, _ = initialize_sandbox(db_path, seed=True)

    def crashing_handler(conn, sandbox_id, actor, args, dry_run, now):
        conn.execute(
            "UPDATE orders SET status = 'cancelled' WHERE sandbox_id = ? AND order_id = 'ORD-5103'",
            (sandbox_id,),
        )
        raise RuntimeError("SECRET_DB_STACK_TRACE_DETAIL")

    custom_handlers = dict(APPROVED_HANDLERS)
    custom_handlers["projects.create_task"] = crashing_handler
    ex = SandboxExecutor(db, catalog, handlers=custom_handlers)
    admin = ActorContext.for_role("admin_01", "admin")

    res = ex.execute_tool(
        "projects.create_task",
        {"project_id": "platform", "title": "Trigger crash"},
        admin,
        now_utc=NOW,
    )
    assert res.status == ExecutionStatus.INTERNAL_ERROR
    assert "SECRET_DB_STACK_TRACE_DETAIL" not in res.message
    with db.read() as conn:
        st = conn.execute(
            "SELECT status FROM orders WHERE sandbox_id = ? AND order_id = 'ORD-5103'",
            (DEFAULT_SANDBOX_ID,),
        ).fetchone()["status"]
    assert st == "pending"  # Rolled back!
    db.close()


def test_dynamic_tool_without_handler_and_abstained_proposal_blocked(
    tmp_path: Path, catalog: ToolCatalog
) -> None:
    dyn_tool = ToolDefinition.model_validate(
        {
            "tool_id": "finance.approve_bonus",
            "name": "Approve Bonus",
            "domain": "finance",
            "version": "1.0.0",
            "description": "Dynamic HR bonus approval tool without sandbox handler.",
            "operation": "write",
            "capabilities": ["Approve bonus"],
            "limitations": ["No handler registered"],
            "positive_examples": ["Approve bonus for emp_1.", "Give emp_2 a bonus."],
            "negative_examples": [
                {
                    "text": "Search invoices",
                    "reason": "Wrong domain",
                    "better_tool_id": "finance.search_invoices",
                },
                {
                    "text": "Get order status",
                    "reason": "Wrong domain",
                    "better_tool_id": "commerce.get_order_status",
                },
            ],
            "input_schema": {
                "type": "object",
                "properties": {"employee_id": {"type": "string", "description": "Employee ID"}},
                "required": ["employee_id"],
                "additionalProperties": False,
            },
            "risk_level": "high",
            "required_permissions": ["finance:invoices:write"],
            "confirmation_policy": "required",
            "availability": "active",
        }
    )
    extended_catalog = catalog.model_copy(update={"tools": [*catalog.tools, dyn_tool]})
    db, _ = initialize_sandbox(tmp_path / "dyn.sqlite3", seed=True)
    ex = SandboxExecutor(db, extended_catalog)
    admin = ActorContext.for_role("admin_01", "admin")

    # Even if upstream router falsely routes to finance.approve_bonus, block (no handler)
    fake_ext = ExtractionResult(
        tool_id="finance.approve_bonus",
        extraction_method="deterministic_schema_v1",
        status=ArgumentStatus.COMPLETE,
        normalized_arguments={"employee_id": "emp_1"},
        validation=ValidationResult(
            tool_id="finance.approve_bonus", is_valid=True, is_execution_ready=True
        ),
    )
    bad_proposal = ToolProposal(
        request_text="Approve bonus for emp_1",
        decision_type=DecisionType.ROUTE,
        selected_tool="finance.approve_bonus",
        routing_reason_code="upstream_false_accept",
        routing_reason_detail="Simulated false accept",
        extraction_performed=True,
        extraction=fake_ext,
        proposal_status="ready_for_phase12_auth",
        execution_ready_proposal=True,
    )
    blocked = ex.execute_proposal(bad_proposal, admin, now_utc=NOW)
    assert blocked.status == ExecutionStatus.UNSUPPORTED_EXECUTION
    assert blocked.error_code == "no_approved_handler"

    # Abstained proposal never invokes handler
    abstained_proposal = ToolProposal(
        request_text="Book me a flight to Mars",
        decision_type=DecisionType.ABSTAIN,
        selected_tool=None,
        routing_reason_code="ood_below_threshold",
        routing_reason_detail="OOD request",
        proposal_status="routing_abstain",
        execution_ready_proposal=False,
    )
    abs_res = ex.execute_proposal(abstained_proposal, admin, now_utc=NOW)
    assert abs_res.status == ExecutionStatus.ABSTAINED
    db.close()


def test_audit_log_records_rejections_and_redacts_secrets(sandbox_env) -> None:
    db, ex, admin, _db_path = sandbox_env
    ex.execute_tool(
        "support.add_ticket_note",
        {"ticket_id": "TKT-4091", "note": "User pasted token=sk_live_secret12345"},
        admin,
        now_utc=NOW,
    )
    records = query_audit_log(db, tool_id="support.add_ticket_note", limit=5)
    assert len(records) >= 1
    assert "sk_live_secret12345" not in json.dumps(records[0].redacted_arguments)
    assert "[REDACTED]" in records[0].redacted_arguments["note"]


def test_cli_sandbox_smoke_commands(tmp_path: Path, capsys) -> None:
    db_path = str(tmp_path / "cli_sb.sqlite3")
    assert cli_main(["sandbox-init", "--db", db_path, "--json"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["integrity_ok"] is True

    # Reset without --confirm-reset must fail cleanly
    assert cli_main(["sandbox-reset", "--db", db_path]) == 1
    capsys.readouterr()

    # Dry-run execute works via CLI
    assert (
        cli_main(
            [
                "sandbox-execute",
                "--db",
                db_path,
                "--tool-id",
                "finance.search_invoices",
                "--arguments-json",
                '{"status":"overdue"}',
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    exec_out = json.loads(capsys.readouterr().out)
    assert exec_out["status"] == "dry_run_preview"

    # Audit log captures CLI execution
    assert cli_main(["sandbox-audit", "--db", db_path, "--json"]) == 0
    aud_out = json.loads(capsys.readouterr().out)
    assert len(aud_out) >= 1
