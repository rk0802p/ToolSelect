"""Regression tests for Phase 5.1 remediation (5.1A-5.1H)."""

from __future__ import annotations

import json
from pathlib import Path

from toolselect.catalog import load_catalog, validate_arguments_against_schema
from toolselect.challenge import ChallengeManifest, ChallengeStatus
from toolselect.dataset import (
    AnnotationCompleteness,
    DatasetRecord,
    Difficulty,
    LabelType,
    ProvenanceSource,
    ReviewStatus,
    RoutingDecision,
    compute_dataset_hash,
    compute_readiness_summary,
    load_dataset_jsonl,
    validate_dataset_records,
)
from toolselect.dedup import build_group_components
from toolselect.splits import (
    create_five_way_splits,
    is_historically_exposed,
    load_split_manifest,
    propagate_historical_exposure,
    verify_split_manifest,
)

V1_CAT_HASH = "9e210a32100c99f61d9b2b45ffc762f5abe1bb2ba65d74f73cd9cab2611205ae"
PILOT_HASH = "062a39910b86e108625d377f6932d440d0bcebdf7d5613cc785c2c81af116b07"
PILOT_SPLIT_HASH = "0dcc880b37d1ac4861be967c39725edff3108596d276df30f820891e722b1b4f"
V1_DRAFT_HASH = "6b90c3463fc67f21c9f27d33d7c04787802c57abd6cb35be9ef8f3d944c95ca2"
V1_DRAFT_SPLIT_HASH = "fe8e4d4edef3ccc918e8ceb35028775f4978519b06c2c21fba491be20e9bfc1d"


def _make_rec(
    example_id: str,
    text: str,
    *,
    catalog_hash: str,
    catalog_version: str = "2.0.0",
    group_id: str | None = None,
    template_family_id: str | None = None,
    parent_example_id: str | None = None,
    contrast_group_id: str | None = None,
    evaluation_exposure: tuple[str, ...] = (),
    target_tool: str | None = "finance.search_invoices",
    label_type: LabelType = LabelType.SINGLE_TOOL,
    domain: str = "finance",
    expected_arguments: dict | None = None,
    missing_arguments: tuple[str, ...] = (),
) -> DatasetRecord:
    dec_map = {
        LabelType.SINGLE_TOOL: RoutingDecision.ROUTE,
        LabelType.MISSING_ARGUMENTS: RoutingDecision.NEEDS_ARGUMENTS,
        LabelType.AMBIGUOUS: RoutingDecision.CLARIFY,
        LabelType.NO_TOOL: RoutingDecision.NO_TOOL,
        LabelType.UNSUPPORTED: RoutingDecision.UNSUPPORTED,
        LabelType.MULTI_INTENT: RoutingDecision.MULTI_INTENT,
    }
    return DatasetRecord(
        example_id=example_id,
        schema_version="1.1.0",
        dataset_version="test-v1.1",
        catalog_id="toolselect-enterprise-ops",
        catalog_version=catalog_version,
        catalog_hash=catalog_hash,
        text=text,
        label_type=label_type,
        routing_decision=dec_map[label_type],
        target_tool=target_tool,
        expected_arguments=expected_arguments,
        missing_arguments=missing_arguments,
        domain=domain,
        difficulty=Difficulty.STANDARD,
        group_id=group_id or f"grp_{example_id}",
        template_family_id=template_family_id,
        parent_example_id=parent_example_id,
        contrast_group_id=contrast_group_id,
        evaluation_exposure=evaluation_exposure,
        source=ProvenanceSource.TEMPLATE_DERIVED,
        review_status=ReviewStatus.UNREVIEWED,
        annotation_completeness=(
            AnnotationCompleteness.COMPLETE
            if expected_arguments is not None
            else AnnotationCompleteness.UNANNOTATED_ARGS
        ),
    )


# ---------------------------------------------------------------------------
# Phase 5.1D — Catalog v2 contract consistency & v1 preservation
# ---------------------------------------------------------------------------
def test_catalog_v1_preserved_and_v2_contracts_fixed() -> None:
    v1 = load_catalog("catalog/tools_v1.json")
    assert v1.content_hash() == V1_CAT_HASH

    v2 = load_catalog("catalog/tools_v2.json")
    assert v2.schema_version == "1.1.0"
    assert v2.catalog_version == "2.0.0"
    assert len(v2.tools) == 30
    assert v2.content_hash() != V1_CAT_HASH

    # 1. finance.get_payment_status enforces anyOf([payment_id], [invoice_id])
    gps = v2.get_tool("finance.get_payment_status")
    assert gps.input_schema.any_of is not None
    assert "anyOf" in gps.input_schema.to_json_schema()
    assert validate_arguments_against_schema(gps, {})
    assert validate_arguments_against_schema(gps, {"payment_id": "PAY-12345"}) == []
    assert validate_arguments_against_schema(gps, {"invoice_id": "INV-2026-014"}) == []
    assert validate_arguments_against_schema(gps, {"payment_id": "BAD-1"})

    # 2. commerce.request_refund keeps amount required and has explicit amounts in examples
    rr = v2.get_tool("commerce.request_refund")
    assert "amount" in rr.required_parameters
    for ex in rr.positive_examples:
        assert "$" in ex or "USD" in ex

    # 3. support.escalate_ticket matches 4-value target_tier enum
    esc = v2.get_tool("support.escalate_ticket")
    assert esc.input_schema.properties["target_tier"].enum == (
        "tier_2",
        "tier_3",
        "security",
        "billing_specialist",
    )
    assert "tier_2, tier_3, security, or billing_specialist" in esc.description

    # 4-6. Search tool optional filters exposed matching descriptions
    assert {"recipient", "date_to"} <= set(
        v2.get_tool("communication.search_messages").input_schema.properties
    )
    assert {"created_from", "created_to"} <= set(
        v2.get_tool("support.search_tickets").input_schema.properties
    )
    assert "max_amount" in v2.get_tool("commerce.search_orders").input_schema.properties
    assert "max_amount" in v2.get_tool("finance.search_invoices").input_schema.properties


# ---------------------------------------------------------------------------
# Phase 5.1E — Strict argument schema validation & readiness separation
# ---------------------------------------------------------------------------
def test_strict_argument_schema_validation_checks_all_constraints() -> None:
    v2 = load_catalog("catalog/tools_v2.json")

    inv_tool = v2.get_tool("finance.create_invoice")
    # Valid invoice payload
    valid_inv = {
        "customer_id": "cust_204",
        "currency": "USD",
        "due_date": "2027-02-15",
        "line_items": [{"description": "Advisory", "quantity": 2, "unit_price": 150.0}],
    }
    assert validate_arguments_against_schema(inv_tool, valid_inv, require_all_required=True) == []
    # Invalid calendar date, bool as quantity, negative price, unknown nested prop
    bad_inv = {
        "customer_id": "cust_204",
        "currency": "JPY",
        "due_date": "2027-02-30",
        "line_items": [{"description": "A", "quantity": True, "unit_price": -5.0, "extra": 1}],
        "surprise": "nope",
    }
    errs = validate_arguments_against_schema(inv_tool, bad_inv, require_all_required=True)
    assert any("enum" in e for e in errs)
    assert any("calendar date" in e for e in errs)
    assert any("expected JSON type 'integer'" in e for e in errs)
    assert any("minimum" in e for e in errs)
    assert any("unknown nested property 'extra'" in e for e in errs)
    assert any("unknown argument for tool" in e for e in errs)

    # Naive timestamp without timezone must fail date-time check
    sched_tool = v2.get_tool("communication.schedule_notification")
    naive_errs = validate_arguments_against_schema(
        sched_tool,
        {
            "recipient": "#ops-alerts",
            "channel": "internal",
            "message": "Check logs",
            "send_at": "2027-01-10T10:00:00",
        },
        require_all_required=True,
    )
    assert any("timezone" in e for e in naive_errs)
    assert (
        validate_arguments_against_schema(
            sched_tool,
            {
                "recipient": "#ops-alerts",
                "channel": "internal",
                "message": "Check logs",
                "send_at": "2027-01-10T10:00:00Z",
            },
            require_all_required=True,
        )
        == []
    )

    # Email format validation & missing required field on single_tool
    email_tool = v2.get_tool("communication.send_email")
    email_errs = validate_arguments_against_schema(
        email_tool,
        {"to": ["not-an-email"], "subject": "Hi"},
        require_all_required=True,
    )
    assert any("email address" in e for e in email_errs)
    assert any("missing required argument 'body'" in e for e in email_errs)

    # Readiness separation: unannotated single_tool != missing_arguments
    r_unann = _make_rec("ex_u1", "Show overdue invoices for Acme.", catalog_hash=v2.content_hash())
    r_miss = _make_rec(
        "ex_m1",
        "Cancel order ORD-1234.",
        catalog_hash=v2.content_hash(),
        target_tool="commerce.cancel_order",
        label_type=LabelType.MISSING_ARGUMENTS,
        domain="commerce",
        missing_arguments=("reason",),
    )
    readiness = compute_readiness_summary([r_unann, r_miss], v2)
    assert readiness["routing_readiness"]["single_tool_records"] == 1
    assert readiness["routing_readiness"]["missing_arguments_records"] == 1
    assert readiness["argument_extraction_readiness"]["unannotated_args"] == 2
    assert validate_dataset_records([r_unann, r_miss], v2) == []


# ---------------------------------------------------------------------------
# Phase 5.1A — Historical exposure propagation & exclusion regression tests
# ---------------------------------------------------------------------------
def test_historical_exposure_markers_and_propagation() -> None:
    v2 = load_catalog("catalog/tools_v2.json")
    h = v2.content_hash()
    assert is_historically_exposed(["pilot_v0_1:train"])
    assert is_historically_exposed(["pilot_v0_1:dev"])
    assert is_historically_exposed(["phase4:cv_train_dev"])
    assert is_historically_exposed(["phase4:diagnostic_eval"])
    assert is_historically_exposed(["pilot_v0_1:pilot_test"])
    assert is_historically_exposed(["pilot_v0_1:review_sample"])
    assert not is_historically_exposed([])

    parent = _make_rec("ex_p1", "Parent query alpha", catalog_hash=h)
    child = _make_rec("ex_c1", "Child query beta", catalog_hash=h, parent_example_id="ex_p1")
    grand = _make_rec("ex_g1", "Grandchild query gamma", catalog_hash=h, parent_example_id="ex_c1")
    prop = propagate_historical_exposure(
        [parent, child, grand],
        external_parent_exposures={"ex_p1": ["pilot_v0_1:train", "phase4:cv_train_dev"]},
    )
    by_id = {r.example_id: r for r in prop}
    # Parent itself has no in-set parent, external map applies via parent_example_id
    assert "phase4:cv_train_dev" in by_id["ex_c1"].evaluation_exposure
    assert "pilot_v0_1:train" in by_id["ex_g1"].evaluation_exposure

    # Regression: create_five_way_splits must keep exposed records AND connected peers out of test
    recs = [
        _make_rec(
            f"ex_{i:02d}",
            f"Unique historical test case number {i} for invoices",
            catalog_hash=h,
            evaluation_exposure=("phase4:cv_train_dev",) if i == 0 else (),
            group_id="grp_shared_exp" if i in (0, 1) else f"grp_{i:02d}",
        )
        for i in range(10)
    ]
    manifest = create_five_way_splits(recs, v2, seed=42, include_template_families=True)
    test_ids = set(manifest.split_example_ids["test"])
    assert "ex_00" not in test_ids
    assert "ex_01" not in test_ids  # connected peer excluded too
    assert (
        verify_split_manifest(
            manifest,
            recs,
            v2,
            check_exposure_isolation=True,
            check_template_family_isolation=True,
        )
        == []
    )


# ---------------------------------------------------------------------------
# Phase 5.1B — Template family & extra_pair_links connected components
# ---------------------------------------------------------------------------
def test_component_builder_unifies_template_families_and_pair_links() -> None:
    v2 = load_catalog("catalog/tools_v2.json")
    h = v2.content_hash()
    r1 = _make_rec("ex_a1", "Alpha request one", catalog_hash=h, template_family_id="fam:x")
    r2 = _make_rec("ex_a2", "Alpha request two", catalog_hash=h, template_family_id="fam:x")
    r3 = _make_rec("ex_b1", "Beta request one", catalog_hash=h, template_family_id="fam:y")
    r4 = _make_rec("ex_c1", "Gamma request one", catalog_hash=h, template_family_id="fam:z")

    comps = build_group_components(
        [r1, r2, r3, r4],
        include_template_families=True,
        extra_pair_links=[("ex_a2", "ex_b1")],
    )
    assert comps["ex_a1"] == comps["ex_a2"] == comps["ex_b1"]
    assert comps["ex_c1"] != comps["ex_a1"]


# ---------------------------------------------------------------------------
# Phase 5.1C / 5.1F / 5.1G / 5.1H - Real dataset-v1.1-draft & preservation invariants
# ---------------------------------------------------------------------------
def test_phase5_1_dataset_artifacts_and_preserved_history() -> None:
    # Historical Phase 3-5 artifacts strictly preserved
    v1_cat = load_catalog("catalog/tools_v1.json")
    pilot = load_dataset_jsonl("data/pilot/pilot_v0_1.jsonl")
    pilot_split = load_split_manifest("data/pilot/splits/pilot_v0_1_seed42.json")
    v1_draft = load_dataset_jsonl("data/v1_draft/dataset_v1_0_draft.jsonl")
    v1_split = load_split_manifest("data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json")
    assert v1_cat.content_hash() == V1_CAT_HASH
    assert compute_dataset_hash(pilot) == PILOT_HASH
    assert pilot_split.content_hash() == PILOT_SPLIT_HASH
    assert compute_dataset_hash(v1_draft) == V1_DRAFT_HASH
    assert v1_split.content_hash() == V1_DRAFT_SPLIT_HASH

    # Remediated v1.1 draft integrity
    v2_cat = load_catalog("catalog/tools_v2.json")
    v1_1 = load_dataset_jsonl("data/v1_1_draft/dataset_v1_1_draft.jsonl")
    v1_1_split = load_split_manifest("data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json")
    assert (
        validate_dataset_records(
            v1_1,
            v2_cat,
            expected_dataset_version="dataset-v1.1-draft",
            require_all_tools_covered=True,
        )
        == []
    )
    assert (
        verify_split_manifest(
            v1_1_split,
            v1_1,
            v2_cat,
            require_no_missing_labels=True,
            require_no_missing_tools=True,
            check_contrastive_isolation=True,
            check_exposure_isolation=True,
            check_template_family_isolation=True,
        )
        == []
    )

    test_ids = set(v1_1_split.split_example_ids["test"])
    assert all(r.parent_example_id is None for r in v1_1 if r.example_id in test_ids)
    assert all(
        not is_historically_exposed(r.evaluation_exposure) for r in v1_1 if r.example_id in test_ids
    )

    # Spot-check semantic corrections (A-F)
    by_fam: dict[str, list[DatasetRecord]] = {}
    for r in v1_1:
        if r.template_family_id:
            by_fam.setdefault(r.template_family_id, []).append(r)

    assert all(
        "status" not in r.missing_arguments for r in by_fam["miss:projects.update_task_status:1"]
    )
    assert all(
        "status" not in r.missing_arguments for r in by_fam["miss:support.update_ticket_status:1"]
    )
    assert all(
        r.label_type is LabelType.MISSING_ARGUMENTS and r.missing_arguments == ("note",)
        for r in by_fam["tpl:support.add_ticket_note:2"]
    )
    assert all(
        r.label_type is LabelType.SINGLE_TOOL and r.target_tool == "projects.create_task"
        for r in by_fam["mi:7"]
    )
    assert all(
        r.label_type is LabelType.MISSING_ARGUMENTS and r.missing_arguments == ("project_id",)
        for r in by_fam["tpl:projects.get_sprint_summary:4"]
    )
    for r in v1_1:
        if r.target_tool == "communication.schedule_notification" and r.parent_example_id is None:
            assert r.label_type is LabelType.MISSING_ARGUMENTS
            assert "send_at" in r.missing_arguments

    # Review & challenge honesty
    pilot_insp = json.loads(
        Path("data/v1_1_draft/pilot_review_inspection.json").read_text(encoding="utf-8")
    )
    assert pilot_insp["total_items"] == 100
    assert pilot_insp["isolated_pilot_test_item_count"] == 15
    assert pilot_insp["human_verdicts_completed"] == 0

    batch = json.loads(
        Path("data/v1_1_draft/review_batches/v1_1_dev_batch_01.json").read_text(encoding="utf-8")
    )
    assert batch["item_count"] == 120
    assert "test" not in batch["split_counts"]
    assert all(item["verdict"] == "pending" for item in batch["items"])

    ch_manifest = ChallengeManifest.model_validate(
        json.loads(Path("data/challenge/manifest_v2.json").read_text(encoding="utf-8"))
    )
    assert ch_manifest.status is ChallengeStatus.PENDING_HUMAN
    assert ch_manifest.record_count == 0
    assert ch_manifest.human_authored_count == 0

    brief = Path("data/challenge/contributor_brief.md").read_text(encoding="utf-8")
    for tid in v2_cat.tool_ids:
        assert tid in brief
    assert "v1_000" not in brief
    assert "grp_fam_" not in brief
