"""Deterministic tests for Phase 11 argument extraction, validation & pipeline."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from toolselect.catalog import ToolDefinition, load_catalog
from toolselect.cli import main as cli_main
from toolselect.dataset import load_and_validate_dataset
from toolselect.extraction import ArgumentStatus, extract_and_normalize_arguments
from toolselect.pipeline import build_proposal_from_routing
from toolselect.policy import DecisionType, PolicyThresholds, RoutingDecision, decide_single
from toolselect.slot_tagger import WeakSlotTagger, build_weak_bio_dataset
from toolselect.splits import load_split_manifest
from toolselect.validation import inspect_tool_requirements, validate_arguments_against_schema

CATALOG_PATH = Path("catalog/tools_v2.json")


def _catalog():
    return load_catalog(CATALOG_PATH)


def test_missing_required_arguments_and_clarification():
    cat = _catalog()
    tool = cat.get_tool("commerce.cancel_order")
    res = extract_and_normalize_arguments("Cancel order ORD-4821.", tool)
    assert res.status == ArgumentStatus.MISSING_ARGUMENTS
    assert res.normalized_arguments["order_id"] == "ORD-4821"
    assert "reason" in res.missing_fields
    assert not res.validation.is_execution_ready
    assert not res.execution_authorized
    assert any("reason" in q for q in res.clarification_questions)


def test_optional_arguments_and_negation_boolean():
    cat = _catalog()
    tool = cat.get_tool("commerce.cancel_order")
    res = extract_and_normalize_arguments(
        "Cancel order ORD-9188, reason: fraud alert, skip the customer email.",
        tool,
    )
    assert res.status == ArgumentStatus.COMPLETE
    assert res.normalized_arguments["order_id"] == "ORD-9188"
    assert res.normalized_arguments["notify_customer"] is False
    assert res.validation.is_valid
    assert not res.execution_authorized


def test_unsupported_currency_mention_never_fabricated():
    cat = _catalog()
    tool = cat.get_tool("finance.search_invoices")
    res = extract_and_normalize_arguments(
        "Find overdue invoices for Acme Corp in USD",
        tool,
    )
    assert "currency" not in res.normalized_arguments
    assert res.normalized_arguments.get("status") == "overdue"
    assert res.normalized_arguments.get("customer_query") == "Acme Corp"
    assert any(m.mention == "USD" for m in res.unsupported_mentions)
    assert res.validation.is_valid
    assert not res.execution_authorized


def test_incorrect_enum_and_unknown_field_rejected():
    cat = _catalog()
    tool = cat.get_tool("support.escalate_ticket")
    val = validate_arguments_against_schema(
        tool,
        {
            "ticket_id": "TKT-4091",
            "target_tier": "oncall_ninja",
            "reason": "Critical outage",
            "hallucinated_extra": "nope",
        },
    )
    assert not val.is_valid
    assert not val.is_execution_ready
    assert "hallucinated_extra" in val.unknown_fields
    codes = {iss.code for iss in val.issues}
    assert "invalid_enum" in codes
    assert "unknown_field" in codes


def test_conflicting_currencies_flagged():
    cat = _catalog()
    tool = cat.get_tool("finance.create_invoice")
    res = extract_and_normalize_arguments(
        "Create a draft invoice for cust_328 in EUR due 2027-03-27 totaling 89.95 USD.",
        tool,
    )
    assert res.status == ArgumentStatus.CONFLICTING_ARGUMENTS
    assert any(c.field_name == "currency" for c in res.conflicts)
    assert not res.validation.is_execution_ready
    assert not res.execution_authorized


def test_relative_date_requires_explicit_reference_clock():
    cat = _catalog()
    tool = cat.get_tool("finance.create_invoice")
    # Without reference clock -> unresolved relative date clarification
    res_unanchored = extract_and_normalize_arguments(
        "Create a draft invoice for cust_204 due tomorrow with 2 hours "
        "of consulting at $150 each in USD.",
        tool,
    )
    assert res_unanchored.status == ArgumentStatus.AMBIGUOUS_ARGUMENTS
    assert res_unanchored.unresolved_relative_dates
    assert not res_unanchored.validation.is_execution_ready

    # With explicit reference clock -> deterministically resolved
    ref_dt = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
    res_anchored = extract_and_normalize_arguments(
        "Create a draft invoice for cust_204 due tomorrow with 2 hours "
        "of consulting at $150 each in USD.",
        tool,
        reference_datetime=ref_dt,
    )
    assert res_anchored.normalized_arguments["due_date"] == "2027-01-11"
    assert res_anchored.status == ArgumentStatus.COMPLETE
    assert res_anchored.validation.is_valid


def test_invalid_identifier_pattern_and_cross_field_bounds():
    cat = _catalog()
    inv_tool = cat.get_tool("finance.get_invoice_details")
    v_bad_id = validate_arguments_against_schema(inv_tool, {"invoice_id": "BAD-123"})
    assert not v_bad_id.is_valid
    assert any(i.code == "pattern_mismatch" for i in v_bad_id.issues)

    search_tool = cat.get_tool("finance.search_invoices")
    v_bad_range = validate_arguments_against_schema(
        search_tool, {"min_amount": 500, "max_amount": 100}
    )
    assert not v_bad_range.is_valid
    assert any(i.code == "invalid_range" for i in v_bad_range.issues)


def test_nested_line_items_and_email_arrays():
    cat = _catalog()
    inv_tool = cat.get_tool("finance.create_invoice")
    res = extract_and_normalize_arguments(
        "Create a draft invoice for cust_204 due 2027-01-15 with 2 hours "
        "of consulting at $150 each in USD.",
        inv_tool,
    )
    assert res.status == ArgumentStatus.COMPLETE
    assert len(res.normalized_arguments["line_items"]) == 1
    assert res.normalized_arguments["line_items"][0]["quantity"] == 2
    assert res.normalized_arguments["line_items"][0]["unit_price"] == 150.0

    mail_tool = cat.get_tool("communication.send_email")
    res_mail = extract_and_normalize_arguments(
        "Send an email to buyer@acme.example cc ops@acme.example "
        "with subject 'Order Update' saying their package shipped.",
        mail_tool,
    )
    assert res_mail.normalized_arguments["to"] == ["buyer@acme.example"]
    assert res_mail.normalized_arguments["cc"] == ["ops@acme.example"]
    assert res_mail.validation.is_valid


def test_conditional_any_of_payment_status():
    cat = _catalog()
    tool = cat.get_tool("finance.get_payment_status")
    reqs = inspect_tool_requirements(tool)
    assert sorted(reqs["any_of"]) == [["invoice_id"], ["payment_id"]]

    # Providing only payment_id satisfies anyOf
    r_pay = extract_and_normalize_arguments("Has payment PAY-3019 settled yet?", tool)
    assert r_pay.status == ArgumentStatus.COMPLETE
    assert r_pay.normalized_arguments == {"payment_id": "PAY-3019"}
    assert "invoice_id" not in r_pay.missing_fields

    # Providing only invoice_id satisfies anyOf
    r_inv = extract_and_normalize_arguments("Did invoice INV-2026-014 payment clear?", tool)
    assert r_inv.status == ArgumentStatus.COMPLETE
    assert r_inv.normalized_arguments == {"invoice_id": "INV-2026-014"}

    # Providing neither fails anyOf
    r_none = extract_and_normalize_arguments("Did that payment settle yet?", tool)
    assert r_none.status == ArgumentStatus.MISSING_ARGUMENTS
    assert sorted(r_none.missing_any_of) == [["invoice_id"], ["payment_id"]]
    assert not r_none.validation.is_valid


def test_abstention_preservation_and_unknown_tool():
    cat = _catalog()
    abstain_decision = decide_single(
        calibrated_probs=np.array([0.4, 0.35, 0.25]),
        raw_scores=np.array([0.2, 0.1, -0.1]),
        score_kind="linear_margin",
        classes=["finance.search_invoices", "finance.get_payment_status", "commerce.cancel_order"],
        ood_scores={"neg_entropy": -0.9},
        thresholds=PolicyThresholds(
            primary_ood_signal="neg_entropy",
            ood_threshold=-0.1,
            min_confidence_threshold=0.5,
            clarify_margin_threshold=0.1,
        ),
        model_version="test",
        policy_version="test",
    )
    assert abstain_decision.decision_type == DecisionType.ABSTAIN
    prop = build_proposal_from_routing("Find overdue invoices", abstain_decision, cat)
    assert not prop.extraction_performed
    assert prop.extraction is None
    assert not prop.execution_authorized

    # Unknown tool routed -> blocked safely
    unknown_route = RoutingDecision(
        decision_type=DecisionType.ROUTE,
        selected_tool="fake.nonexistent_tool",
        calibrated_confidence=0.99,
        raw_score_kind="test",
        top1_raw_score=2.0,
        top1_top2_margin=0.9,
        reason_code="test",
        reason_detail="test",
        model_version="test",
        policy_version="test",
    )
    prop_u = build_proposal_from_routing("Do something", unknown_route, cat)
    assert prop_u.decision_type == DecisionType.ABSTAIN
    assert not prop_u.extraction_performed
    assert prop_u.proposal_status == "blocked_unknown_tool"


def test_dynamic_catalog_tool_schema_driven_extraction():
    cat = _catalog()
    dyn_tool = ToolDefinition(
        tool_id="finance.export_ledger_csv",
        name="Export Ledger CSV",
        domain="finance",
        version="1.0.0",
        description="Export ledger entries for a date range in CSV format.",
        operation="read",
        capabilities=["Export ledger entries"],
        limitations=["Read-only"],
        positive_examples=[
            "Export ledger from 2026-01-01 to 2026-01-31 in USD",
            "Download ledger CSV for 2026-02-01 to 2026-02-28 in EUR",
        ],
        negative_examples=[
            {
                "text": "Create an invoice for cust_101",
                "reason": "Creates invoice instead of exporting ledger",
                "better_tool_id": "finance.create_invoice",
            },
            {
                "text": "Check order ORD-4821",
                "reason": "Checks order status instead of exporting ledger",
                "better_tool_id": "commerce.get_order_status",
            },
        ],
        confused_with=[],
        input_schema={
            "type": "object",
            "properties": {
                "date_from": {
                    "type": "string",
                    "format": "date",
                    "description": "Start date (YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "format": "date",
                    "description": "End date (YYYY-MM-DD).",
                },
                "currency": {
                    "type": "string",
                    "enum": ["USD", "EUR"],
                    "description": "ISO currency code.",
                },
            },
            "required": ["date_from", "date_to"],
            "additionalProperties": False,
        },
        risk_level="low",
        required_permissions=["finance:ledger:export"],
        confirmation_policy="none",
        availability="active",
    )
    routing = RoutingDecision(
        decision_type=DecisionType.ROUTE,
        selected_tool=dyn_tool.tool_id,
        calibrated_confidence=0.9,
        raw_score_kind="ranker",
        top1_raw_score=3.2,
        top1_top2_margin=1.1,
        reason_code="dynamic_test",
        reason_detail="dynamic_test",
        model_version="test",
        policy_version="test",
    )
    prop = build_proposal_from_routing(
        "Export ledger from 2026-01-01 to 2026-01-31 in USD",
        routing,
        cat,
        dynamic_tool_def=dyn_tool,
    )
    assert prop.is_dynamic_catalog_tool
    assert prop.extraction_performed
    assert prop.extraction is not None
    assert prop.extraction.normalized_arguments == {
        "date_from": "2026-01-01",
        "date_to": "2026-01-31",
        "currency": "USD",
    }
    assert prop.execution_ready_proposal
    assert not prop.execution_authorized


def test_weak_slot_tagger_roundtrip_and_tamper_rejection(tmp_path: Path):
    cat = _catalog()
    manifest = load_split_manifest("data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json")
    all_records = load_and_validate_dataset("data/v1_3_draft/dataset_v1_3_draft.jsonl", cat)
    by_id = {r.example_id: r for r in all_records}
    train_subset = [
        by_id[i] for i in manifest.split_example_ids["train"] if by_id[i].expected_arguments
    ][:80]

    feats, labels, _groups, stats = build_weak_bio_dataset(train_subset)
    assert feats and labels
    assert stats["records_used"] > 0

    tagger = WeakSlotTagger.fit(train_subset, c=1.0, n_cv_folds=2, seed=42)
    model_dir = tmp_path / "tagger"
    tagger.save(model_dir)
    loaded = WeakSlotTagger.load(model_dir)
    out = loaded.extract(
        "Check status of order ORD-4821", cat.get_tool("commerce.get_order_status")
    )
    assert out.execution_authorized is False

    # Tamper with artifact -> must raise SHA-256 mismatch
    mpath = model_dir / "slot_tagger.joblib"
    mpath.write_bytes(mpath.read_bytes() + b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        WeakSlotTagger.load(model_dir)


def test_cli_phase11_commands_and_error_handling(capsys):
    rc = cli_main(
        [
            "extract-args",
            "--tool-id",
            "finance.search_invoices",
            "--text",
            "Find overdue invoices for Acme Corp in USD",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execution_authorized"] is False
    assert "currency" not in payload["normalized_arguments"]

    rc_val = cli_main(
        [
            "validate-args",
            "--tool-id",
            "finance.get_payment_status",
            "--arguments-json",
            '{"payment_id": "PAY-3019"}',
            "--json",
        ]
    )
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["is_valid"] is True

    rc_req = cli_main(
        ["inspect-tool-requirements", "--tool-id", "finance.get_payment_status", "--json"]
    )
    assert rc_req == 0
    req_out = json.loads(capsys.readouterr().out)
    assert sorted(req_out["any_of"]) == [["invoice_id"], ["payment_id"]]

    # Invalid tool ID -> non-zero exit
    rc_bad = cli_main(["extract-args", "--tool-id", "does.not_exist", "--text", "hello"])
    assert rc_bad == 1
