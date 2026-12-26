"""Regression tests for Phase 5.3 annotation-policy remediation and dataset-v1.2-draft."""

from __future__ import annotations

import json
from pathlib import Path

from toolselect.catalog import load_catalog
from toolselect.dataset import (
    LABEL_TO_DECISION,
    DatasetRecord,
    Difficulty,
    LabelType,
    ProvenanceSource,
    ReviewStatus,
    compute_dataset_hash,
    load_dataset_jsonl,
    validate_dataset_records,
)
from toolselect.remediate_v1_2 import (
    DEFAULT_REMEDIATION_CONFIG_PATH,
    classify_invoice_date,
    detect_currencies,
    has_bare_on_call,
    load_remediation_config,
)
from toolselect.splits import load_split_manifest, verify_split_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
CAT_V2_PATH = REPO_ROOT / "catalog" / "tools_v2.json"
V1_1_PATH = REPO_ROOT / "data" / "v1_1_draft" / "dataset_v1_1_draft.jsonl"
V1_1_SPLIT_PATH = (
    REPO_ROOT / "data" / "v1_1_draft" / "splits" / "dataset_v1_1_draft_5way_seed42.json"
)
V1_2_DIR = REPO_ROOT / "data" / "v1_2_draft"
V1_2_PATH = V1_2_DIR / "dataset_v1_2_draft.jsonl"
V1_2_SPLIT_PATH = V1_2_DIR / "splits" / "dataset_v1_2_draft_5way_seed42.json"
V1_2_MANIFEST_PATH = V1_2_DIR / "manifest.json"
V1_2_CORR_PATH = V1_2_DIR / "correction_log.jsonl"
V1_2_POLICY_PATH = V1_2_DIR / "policy_decisions_log.jsonl"
V1_2_SIDECAR_PATH = V1_2_DIR / "sidecar_metadata.jsonl"
V1_2_NDUP_PATH = V1_2_DIR / "near_duplicate_audit.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def test_historical_v1_1_and_catalog_v2_remain_immutable() -> None:
    cat = load_catalog(CAT_V2_PATH)
    assert cat.content_hash() == "f71daf4031baf149875cd85dcacf2c3650ed1779d56666a523619a615e03ca7b"
    v1_1 = load_dataset_jsonl(V1_1_PATH)
    assert compute_dataset_hash(v1_1) == (
        "4053b3dd339cb78442014055ef7d3be946725571545fda23342ca7484dd919f3"
    )
    sm11 = load_split_manifest(V1_1_SPLIT_PATH)
    assert sm11.content_hash() == "91a5f1dda75a90264088d4f31f45b8081a233c17d158c34667608e06cf65647d"


def test_v1_2_strict_validation_and_split_preservation() -> None:
    cat = load_catalog(CAT_V2_PATH)
    v1_1 = load_dataset_jsonl(V1_1_PATH)
    v1_2 = load_dataset_jsonl(V1_2_PATH)
    sm11 = load_split_manifest(V1_1_SPLIT_PATH)
    sm12 = load_split_manifest(V1_2_SPLIT_PATH)

    assert len(v1_2) == len(v1_1) == 6215
    assert (
        validate_dataset_records(
            v1_2,
            cat,
            expected_dataset_version="dataset-v1.2-draft",
            require_all_tools_covered=True,
            strict_missing_partition=True,
        )
        == []
    )
    assert (
        verify_split_manifest(
            sm12,
            v1_2,
            cat,
            require_no_missing_labels=True,
            require_no_missing_tools=True,
            check_contrastive_isolation=True,
            check_exposure_isolation=True,
            check_template_family_isolation=True,
        )
        == []
    )

    # Exact split membership preserved (zero records moved across splits).
    assert sm12.split_example_ids == sm11.split_example_ids

    # Exact text, context, group, template family, and exposure preserved.
    by_id_11 = {r.example_id: r for r in v1_1}
    for r12 in v1_2:
        r11 = by_id_11[r12.example_id]
        assert r12.text == r11.text
        assert r12.context == r11.context
        assert r12.group_id == r11.group_id
        assert r12.template_family_id == r11.template_family_id
        assert r12.evaluation_exposure == r11.evaluation_exposure
        assert r12.schema_version == "1.1.0"


def test_sealed_test_semantically_unmodified_and_unleaked() -> None:
    v1_1 = load_dataset_jsonl(V1_1_PATH)
    v1_2 = load_dataset_jsonl(V1_2_PATH)
    sm12 = load_split_manifest(V1_2_SPLIT_PATH)
    test_ids = set(sm12.split_example_ids["test"])
    by_id_11 = {r.example_id: r for r in v1_1}

    for r12 in v1_2:
        if r12.example_id in test_ids:
            d11 = by_id_11[r12.example_id].to_canonical_dict()
            d12 = r12.to_canonical_dict()
            d11.pop("dataset_version")
            d12.pop("dataset_version")
            assert d11 == d12

    for log_path in (V1_2_CORR_PATH, V1_2_POLICY_PATH, V1_2_SIDECAR_PATH, V1_2_NDUP_PATH):
        raw = log_path.read_text(encoding="utf-8")
        assert not any(f'"{tid}"' in raw for tid in test_ids), (
            f"Sealed test ID leaked in {log_path}"
        )


def test_policy_invariants_on_non_test_v1_2() -> None:
    v1_2 = load_dataset_jsonl(V1_2_PATH)
    sm12 = load_split_manifest(V1_2_SPLIT_PATH)
    id_to_split = {eid: sp for sp, eids in sm12.split_example_ids.items() for eid in eids}
    by_id = {r.example_id: r for r in v1_2}

    non_test = [r for r in v1_2 if id_to_split[r.example_id] != "test"]

    # P-ENUM & P-MIXED: zero bare on_call remain routed/multi_intent in non-test.
    for r in non_test:
        if r.target_tool == "support.escalate_ticket" or (
            r.label_type is LabelType.MULTI_INTENT
            and "support.escalate_ticket" in r.candidate_tools
        ):
            assert not has_bare_on_call(r.text), f"Bare on_call leaked in {r.example_id}"

    # Qualifier-only on-call rows remain support.escalate_ticket.
    qual_rows = [
        r
        for r in non_test
        if r.target_tool == "support.escalate_ticket"
        and ("on-call" in r.text.lower() or "on_call" in r.text.lower())
    ]
    assert len(qual_rows) == 5

    # P-ROLLUP Option A2: zero burndown rows on get_sprint_summary; dev drops 12 -> 2.
    assert not any(
        r.target_tool == "projects.get_sprint_summary" and "burndown" in r.text.lower()
        for r in non_test
    )
    dev_sprint = [
        r
        for r in non_test
        if id_to_split[r.example_id] == "dev" and r.target_tool == "projects.get_sprint_summary"
    ]
    assert len(dev_sprint) == 2

    # P-INVOICE: zero conflicting-currency create_invoice rows stay single_tool.
    for r in non_test:
        if r.target_tool == "finance.create_invoice" and len(detect_currencies(r.text)) > 1:
            assert r.label_type is LabelType.MISSING_ARGUMENTS
            assert "line_items" in r.missing_arguments
            assert r.review_status is ReviewStatus.NEEDS_REVIEW

    # P-DATE: zero unflagged yearless/relative due_dates on non-test create_invoice.
    for r in non_test:
        if r.target_tool == "finance.create_invoice" and "due_date" not in r.missing_arguments:
            kind, _ = classify_invoice_date(r.text)
            assert kind in ("iso_full", "numeric_slash_unambiguous"), (
                f"{r.example_id} unflagged due_date ({kind}): {r.text!r}"
            )

    # Exclusive bound shifts applied to pilot annotated search rows.
    assert by_id["v1p_ex_000150"].expected_arguments["date_from"] == "2026-12-11"
    assert by_id["v1p_ex_000479"].expected_arguments["due_before"] == "2027-01-31"
    assert by_id["v1p_ex_000088"].expected_arguments["date_to"] == "2026-11-29"
    assert by_id["v1p_ex_000397"].expected_arguments["due_to"] == "2026-12-14"
    assert by_id["v1p_ex_000464"].expected_arguments["due_before"] == "2027-01-14"

    # P-ARCHIVE, P-CONTENT, P-DISPUTE, P-FILTER, P-AMBIG spot invariants.
    assert by_id["v1_001521"].label_type is LabelType.MISSING_ARGUMENTS
    assert by_id["v1_001521"].missing_arguments == ("reason",)
    assert by_id["v1_003433"].missing_arguments == ("note",)
    assert by_id["v1_002178"].missing_arguments == ("reason_code",)
    assert by_id["v1_001141"].label_type is LabelType.SINGLE_TOOL
    assert by_id["v1_001141"].expected_arguments == {"query": "urgent"}
    assert "communication.draft_email" not in by_id["v1_004839"].candidate_tools
    assert "finance.flag_billing_dispute" not in by_id["v1_004609"].candidate_tools
    assert by_id["v1_004679"].target_tool == "projects.search_tasks"
    assert by_id["v1p_ex_000753"].target_tool == "projects.search_tasks"
    assert by_id["v1p_ex_000390"].annotation_completeness.value == "partial_args"

    # Three owner-resolved cases.
    assert by_id["v1_001490"].label_type is LabelType.MISSING_ARGUMENTS
    assert by_id["v1_001490"].missing_arguments == ("message",)
    assert by_id["v1_004576"].label_type is LabelType.AMBIGUOUS
    assert by_id["v1_004576"].candidate_tools == ("projects.create_task", "support.create_ticket")
    assert by_id["v1p_ex_000709"].label_type is LabelType.AMBIGUOUS
    assert by_id["v1p_ex_000709"].candidate_tools == (
        "finance.get_payment_status",
        "finance.search_invoices",
    )


def test_provenance_honesty_and_no_duplicate_correction_entries() -> None:
    v1_2 = load_dataset_jsonl(V1_2_PATH)
    # Zero human-verified verdicts in automated dataset-v1.2-draft.
    assert all(
        r.review_status
        not in (ReviewStatus.ACCEPTED, ReviewStatus.APPROVED, ReviewStatus.CORRECTED)
        for r in v1_2
    )
    assert all(not r.human_authored for r in v1_2)

    corr = _load_jsonl(V1_2_CORR_PATH)
    ids = [c["example_id"] for c in corr]
    assert len(ids) == len(set(ids)) == 185
    assert all(c["human_verified"] is False for c in corr)
    assert all(c["human_verified_individual_record"] is False for c in corr)
    assert all(c["new_revision"] == c["previous_revision"] + 1 for c in corr)

    # All 21 amendment IDs from config appear exactly once in correction_log.
    cfg = load_remediation_config(DEFAULT_REMEDIATION_CONFIG_PATH)
    amend_ids = {a.example_id for a in cfg.proposed_amendments}
    assert len(amend_ids) == 21
    assert amend_ids.issubset(set(ids))

    # Revision incremented iff record appears in correction_log.
    v1_1_by_id = {r.example_id: r for r in load_dataset_jsonl(V1_1_PATH)}
    changed_ids = set(ids)
    for r12 in v1_2:
        expected_rev = v1_1_by_id[r12.example_id].revision + (
            1 if r12.example_id in changed_ids else 0
        )
        assert r12.revision == expected_rev

    # Owner policy decisions log records all 3 adjudicated cases.
    pol = _load_jsonl(V1_2_POLICY_PATH)
    assert {p["example_id"] for p in pol} == {"v1_001490", "v1_004576", "v1p_ex_000709"}
    assert all(p["reviewer_kind"] == "project_owner_policy_decision" for p in pol)
    assert all(p["human_verified_individual_record"] is False for p in pol)


def test_strict_missing_partition_and_any_of_limitation_regression() -> None:
    cat = load_catalog(CAT_V2_PATH)
    chash = cat.content_hash()

    # Missing 'due_date' omitted from missing_arguments passes legacy check, fails strict check.
    bad_partition = DatasetRecord(
        example_id="reg_part_001",
        schema_version="1.1.0",
        dataset_version="dataset-v1.2-draft",
        catalog_id=cat.catalog_id,
        catalog_version=cat.catalog_version,
        catalog_hash=chash,
        text="Create a USD invoice for cust_101 due Jan 12 totaling $50.",
        label_type=LabelType.MISSING_ARGUMENTS,
        routing_decision=LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
        target_tool="finance.create_invoice",
        expected_arguments={"currency": "USD", "customer_id": "cust_101"},
        missing_arguments=("line_items",),
        domain="finance",
        difficulty=Difficulty.STANDARD,
        group_id="grp_reg_part_001",
        source=ProvenanceSource.PROGRAMMATIC_DETERMINISTIC,
    )
    assert validate_dataset_records([bad_partition], cat, strict_missing_partition=False) == []
    strict_errs = validate_dataset_records([bad_partition], cat, strict_missing_partition=True)
    assert len(strict_errs) == 1
    assert "missing_arguments partition mismatch" in strict_errs[0]
    assert "due_date" in strict_errs[0]

    # Known conditional anyOf limitation (deferred to Phase 11):
    # - single_tool with empty args fails anyOf enforcement.
    # - missing_arguments with ['payment_id'] fails because input_schema.required == ().
    ps_empty = DatasetRecord(
        example_id="reg_anyof_001",
        schema_version="1.1.0",
        dataset_version="dataset-v1.2-draft",
        catalog_id=cat.catalog_id,
        catalog_version=cat.catalog_version,
        catalog_hash=chash,
        text="Did that payment clear?",
        label_type=LabelType.SINGLE_TOOL,
        routing_decision=LABEL_TO_DECISION[LabelType.SINGLE_TOOL],
        target_tool="finance.get_payment_status",
        expected_arguments={},
        missing_arguments=(),
        domain="finance",
        difficulty=Difficulty.STANDARD,
        group_id="grp_reg_anyof_001",
        source=ProvenanceSource.PROGRAMMATIC_DETERMINISTIC,
    )
    anyof_errs = validate_dataset_records([ps_empty], cat, strict_missing_partition=True)
    assert any("conditional requirement not satisfied" in e for e in anyof_errs)

    ps_missing_opt = DatasetRecord(
        example_id="reg_anyof_002",
        schema_version="1.1.0",
        dataset_version="dataset-v1.2-draft",
        catalog_id=cat.catalog_id,
        catalog_version=cat.catalog_version,
        catalog_hash=chash,
        text="Did that payment clear?",
        label_type=LabelType.MISSING_ARGUMENTS,
        routing_decision=LABEL_TO_DECISION[LabelType.MISSING_ARGUMENTS],
        target_tool="finance.get_payment_status",
        expected_arguments=None,
        missing_arguments=("payment_id",),
        domain="finance",
        difficulty=Difficulty.STANDARD,
        group_id="grp_reg_anyof_002",
        source=ProvenanceSource.PROGRAMMATIC_DETERMINISTIC,
    )
    opt_errs = validate_dataset_records([ps_missing_opt], cat, strict_missing_partition=True)
    assert any("are not required parameters" in e for e in opt_errs)
