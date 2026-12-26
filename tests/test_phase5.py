"""Tests for Phase 5 schema, review, challenge, audits, and 5-way splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from toolselect.catalog import load_catalog
from toolselect.challenge import (
    ChallengeManifest,
    ChallengeRecord,
    ChallengeStatus,
    export_contributor_brief,
    validate_challenge_dataset,
)
from toolselect.cli import main
from toolselect.dataset import (
    AnnotationCompleteness,
    ContrastRelation,
    DatasetRecord,
    LabelType,
    ProvenanceSource,
    ReviewStatus,
    assert_record_fields_partitioned,
    compute_dataset_hash,
    compute_dataset_stats,
    extract_model_inputs,
    load_and_validate_dataset,
)
from toolselect.dataset_builder import (
    build_expanded_dataset,
    load_dataset_build_config,
)
from toolselect.dedup import (
    audit_catalog_overlap,
    audit_dataset_overlap,
    build_group_components,
    sweep_near_duplicate_thresholds,
)
from toolselect.experiments import select_split_records
from toolselect.review import (
    ReviewEntry,
    ReviewerKind,
    ReviewLabelSnapshot,
    apply_review_entries,
    compute_cohens_kappa,
    export_review_batch,
    import_review_batch,
    load_review_ledger,
)
from toolselect.splits import (
    SplitRoleViolationError,
    create_five_way_splits,
    guard_split_access,
    load_split_manifest,
    load_verified_split_subset,
    verify_split_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "catalog" / "tools_v1.json"
PILOT_PATH = REPO_ROOT / "data" / "pilot" / "pilot_v0_1.jsonl"
PILOT_SPLIT_PATH = REPO_ROOT / "data" / "pilot" / "splits" / "pilot_v0_1_seed42.json"
V1_DATASET_PATH = REPO_ROOT / "data" / "v1_draft" / "dataset_v1_0_draft.jsonl"
V1_SPLIT_PATH = REPO_ROOT / "data" / "v1_draft" / "splits" / "dataset_v1_0_draft_5way_seed42.json"


def _v1_rec(
    *,
    example_id: str = "ex_v1_001",
    text: str = "Cancel order ORD-91823 before shipment because wrong size was picked.",
    label_type: str = "single_tool",
    routing_decision: str = "route",
    target_tool: str | None = "commerce.cancel_order",
    candidate_tools: tuple[str, ...] = (),
    missing_arguments: tuple[str, ...] = (),
    domain: str = "commerce",
    difficulty: str = "standard",
    group_id: str = "grp_v1_001",
    contrast_group_id: str | None = None,
    contrast_relation: ContrastRelation | None = None,
    parent_example_id: str | None = None,
    evaluation_exposure: tuple[str, ...] = (),
    source: ProvenanceSource = ProvenanceSource.TEMPLATE_DERIVED,
    human_authored: bool = False,
    review_status: ReviewStatus = ReviewStatus.UNREVIEWED,
    annotation_completeness: AnnotationCompleteness
    | None = AnnotationCompleteness.UNANNOTATED_ARGS,
) -> DatasetRecord:
    cat = load_catalog(CATALOG_PATH)
    return DatasetRecord.model_validate(
        {
            "example_id": example_id,
            "schema_version": "1.1.0",
            "dataset_version": "dataset-v1.0-draft",
            "catalog_id": cat.catalog_id,
            "catalog_version": cat.catalog_version,
            "catalog_hash": cat.content_hash(),
            "text": text,
            "context": None,
            "label_type": label_type,
            "routing_decision": routing_decision,
            "target_tool": target_tool,
            "candidate_tools": candidate_tools,
            "expected_arguments": None,
            "missing_arguments": missing_arguments,
            "domain": domain,
            "difficulty": difficulty,
            "slice_tags": (),
            "confusion_pair": None,
            "contrast_group_id": contrast_group_id,
            "contrast_relation": contrast_relation,
            "group_id": group_id,
            "source": source,
            "human_authored": human_authored,
            "review_status": review_status,
            "annotator_confidence": "high",
            "notes": None,
            "annotation_completeness": annotation_completeness,
            "parent_example_id": parent_example_id,
            "evaluation_exposure": evaluation_exposure,
        }
    )


def test_pilot_v0_1_hash_preserved_with_schema_v1_1_extension() -> None:
    assert_record_fields_partitioned()
    cat = load_catalog(CATALOG_PATH)
    pilot_recs = load_and_validate_dataset(PILOT_PATH, cat)
    assert compute_dataset_hash(pilot_recs) == (
        "062a39910b86e108625d377f6932d440d0bcebdf7d5613cc785c2c81af116b07"
    )
    assert "human_authored" not in pilot_recs[0].to_canonical_dict()
    v1_rec = _v1_rec()
    assert "human_authored" in v1_rec.to_canonical_dict()
    assert set(extract_model_inputs(v1_rec)) == {"text", "context"}


def test_schema_v1_1_human_authorship_and_lineage_guards() -> None:
    # Cannot claim human_authored=True with synthetic source
    with pytest.raises(ValidationError, match="human_authored=true requires"):
        _v1_rec(source=ProvenanceSource.TEMPLATE_DERIVED, human_authored=True)

    # In v1.1.0, source=human_authored requires human_authored=True
    with pytest.raises(ValidationError, match="requires human_authored=true"):
        _v1_rec(source=ProvenanceSource.HUMAN_AUTHORED, human_authored=False)

    # Self-parent forbidden
    with pytest.raises(ValidationError, match="parent_example_id must not equal"):
        _v1_rec(example_id="ex_self", parent_example_id="ex_self")

    # contrast_relation requires contrast_group_id
    with pytest.raises(ValidationError, match="contrast_relation requires"):
        _v1_rec(contrast_group_id=None, contrast_relation=ContrastRelation.NEGATION_FLIP)

    # Unannotated args on single_tool is distinct from missing_arguments
    r = _v1_rec(annotation_completeness=AnnotationCompleteness.UNANNOTATED_ARGS)
    assert r.label_type is LabelType.SINGLE_TOOL
    assert r.missing_arguments == ()


def test_connected_components_unify_group_contrast_and_parent_lineage() -> None:
    r1 = _v1_rec(example_id="ex_a", group_id="grp_1", contrast_group_id="cg_1")
    r2 = _v1_rec(
        example_id="ex_b",
        group_id="grp_2",
        contrast_group_id="cg_1",
        text="Refund order ORD-91823 for $40 because damaged.",
    )
    r3 = _v1_rec(
        example_id="ex_c",
        group_id="grp_3",
        parent_example_id="ex_b",
        text="Please reimburse $40 on order ORD-91823.",
    )
    r4 = _v1_rec(
        example_id="ex_d",
        group_id="grp_4",
        text="List all overdue invoices for Kestrel Robotics.",
        target_tool="finance.search_invoices",
        domain="finance",
    )
    comps = build_group_components([r1, r2, r3, r4])
    assert comps["ex_a"] == comps["ex_b"] == comps["ex_c"]
    assert comps["ex_d"] != comps["ex_a"]


def test_catalog_overlap_and_dataset_overlap_and_threshold_sweep() -> None:
    cat = load_catalog(CATALOG_PATH)
    pilot_recs = load_and_validate_dataset(PILOT_PATH, cat)
    cat_ov = audit_catalog_overlap(pilot_recs, cat)
    assert cat_ov["exact_match_count"] == 19
    assert cat_ov["near_match_count"] >= 40

    # Self-overlap catches exact match
    ov = audit_dataset_overlap(pilot_recs[:10], pilot_recs[:3])
    assert ov["exact_match_count"] == 3

    # Sweep runs single pass monotonically
    sw = sweep_near_duplicate_thresholds(pilot_recs[:100], thresholds=(0.50, 0.78))
    rows = sw["thresholds"]
    assert rows[0]["total_flagged"] >= rows[1]["total_flagged"]


def test_review_workflow_export_import_ledger_and_honest_kappa(tmp_path: Path) -> None:
    cat = load_catalog(CATALOG_PATH)
    records = [
        _v1_rec(
            example_id=f"ex_rev_{i:03d}",
            group_id=f"grp_rev_{i:03d}",
            text=f"Check order ORD-{10000 + i} shipment tracking status today.",
            target_tool="commerce.get_order_status",
            domain="commerce",
        )
        for i in range(10)
    ]
    split = create_five_way_splits(records, cat, seed=42)
    batch = export_review_batch(
        records,
        cat,
        split,
        batch_name="test_batch",
        batch_size=5,
        exclude_splits=("test",),
        output_dir=tmp_path,
    )
    assert batch["item_count"] <= 5
    test_ids = set(split.split_example_ids["test"])
    assert not ({item["example_id"] for item in batch["items"]} & test_ids)
    assert (tmp_path / "test_batch.md").is_file()

    # Automated reviewer CANNOT accept/approve/correct
    first = batch["items"][0]
    snap = ReviewLabelSnapshot.from_record(records[0])
    with pytest.raises(ValidationError, match="automated_audit"):
        ReviewEntry(
            review_id="rev_auto_bad_01",
            example_id=first["example_id"],
            dataset_version="dataset-v1.0-draft",
            dataset_hash=compute_dataset_hash(records),
            reviewer_id="agent_checker",
            reviewer_kind=ReviewerKind.AUTOMATED_AUDIT,
            round_name="test_batch",
            previous_status=ReviewStatus.UNREVIEWED,
            new_status=ReviewStatus.ACCEPTED,
            original_label=snap,
        )

    # Complete 2 human verdicts (1 accept, 1 correct) and import
    batch["items"][0]["verdict"] = "accept"
    batch["items"][0]["reviewer_id"] = "owner_rev"
    batch["items"][0]["reviewer_kind"] = "project_owner"

    batch["items"][1]["verdict"] = "correct"
    batch["items"][1]["reviewer_id"] = "owner_rev"
    batch["items"][1]["reviewer_kind"] = "project_owner"
    batch["items"][1]["corrected_label"] = {
        "label_type": "single_tool",
        "routing_decision": "route",
        "target_tool": "commerce.search_orders",
        "candidate_tools": [],
        "expected_arguments": None,
        "missing_arguments": [],
    }
    bpath = tmp_path / "test_batch_done.json"
    bpath.write_text(json.dumps(batch), encoding="utf-8")
    ledger_path = tmp_path / "ledger.jsonl"

    entries, errors = import_review_batch(bpath, records, cat, ledger_path=ledger_path)
    assert errors == []
    assert len(entries) == 2
    assert len(load_review_ledger(ledger_path)) == 2

    # Apply without mutating original records
    updated = apply_review_entries(records, entries)
    by_id = {r.example_id: r for r in updated}
    assert by_id[batch["items"][0]["example_id"]].review_status is ReviewStatus.ACCEPTED
    assert by_id[batch["items"][1]["example_id"]].review_status is ReviewStatus.CORRECTED
    assert by_id[batch["items"][1]["example_id"]].target_tool == "commerce.search_orders"
    orig_by_id = {r.example_id: r for r in records}
    assert orig_by_id[batch["items"][1]["example_id"]].target_tool == "commerce.get_order_status"

    # Single reviewer -> honest null kappa
    kappa_single = compute_cohens_kappa(entries)
    assert kappa_single["status"] == "insufficient_independent_annotators"
    assert kappa_single["kappa"] is None

    # Add second independent human reviewer overlapping same 2 items -> exact kappa computed
    e_second_1 = entries[0].model_copy(
        update={
            "review_id": "rev_ind_001",
            "reviewer_id": "human_r2",
            "reviewer_kind": ReviewerKind.INDEPENDENT_HUMAN,
        }
    )
    e_second_2 = entries[1].model_copy(
        update={
            "review_id": "rev_ind_002",
            "reviewer_id": "human_r2",
            "reviewer_kind": ReviewerKind.INDEPENDENT_HUMAN,
        }
    )
    kappa_two = compute_cohens_kappa([*entries, e_second_1, e_second_2])
    assert kappa_two["status"] == "computed"
    assert kappa_two["kappa"] == 1.0


def test_challenge_set_rejects_ai_and_same_validator_and_checks_overlap() -> None:
    cat = load_catalog(CATALOG_PATH)
    common = {
        "challenge_id": "ch_001",
        "catalog_id": cat.catalog_id,
        "catalog_version": cat.catalog_version,
        "catalog_hash": cat.content_hash(),
        "text": "Could you look up whether my parcel left the depot yet?",
        "label_type": "single_tool",
        "routing_decision": "route",
        "target_tool": "commerce.get_order_status",
        "domain": "commerce",
        "author_id": "contrib_a",
    }
    # AI substitution blocked
    with pytest.raises(ValidationError, match="independent_human"):
        ChallengeRecord.model_validate({**common, "author_kind": "ai_assisted_draft"})

    # Self-validation blocked
    with pytest.raises(ValidationError, match="validator_id != author_id"):
        ChallengeRecord.model_validate({**common, "validator_id": "contrib_a"})

    valid = ChallengeRecord.model_validate({**common, "validator_id": "contrib_b"})
    dev_ref = [_v1_rec(text=valid.text)]
    errs, summary = validate_challenge_dataset([valid], cat, dev_or_train_records=dev_ref)
    assert errs == []
    assert summary["overlap"]["exact_normalized_overlaps"] == 1

    # Neutral contributor brief must NOT include synthetic training example strings
    brief = export_contributor_brief(cat)
    assert "commerce.get_order_status" in brief
    assert "Bias guard" in brief
    assert "pilot_v0_1" not in brief

    # Manifest pending invariant
    m = ChallengeManifest(
        challenge_set_id="human-challenge-v1",
        status=ChallengeStatus.PENDING_HUMAN,
        catalog_id=cat.catalog_id,
        catalog_version=cat.catalog_version,
        catalog_hash=cat.content_hash(),
    )
    assert m.record_count == 0


def test_split_role_guards_block_misuse_and_log_authorized_eval(tmp_path: Path) -> None:
    cat = load_catalog(CATALOG_PATH)
    records = [
        _v1_rec(
            example_id=f"ex_g_{i:03d}",
            group_id=f"grp_g_{i:03d}",
            text=f"Find invoice INV-2027-{1000 + i} for Harborview Clinic.",
            target_tool="finance.search_invoices",
            domain="finance",
        )
        for i in range(10)
    ]
    manifest = create_five_way_splits(records, cat, seed=42)

    # Cannot fit model on dev/calibration/policy/test
    for bad_split in ("dev", "calibration", "policy", "test"):
        with pytest.raises(SplitRoleViolationError):
            guard_split_access([bad_split], "fit_model")

    # Cannot fit calibration on train/policy/test
    for bad_split in ("train", "policy", "test"):
        with pytest.raises(SplitRoleViolationError):
            guard_split_access([bad_split], "fit_calibration")

    # Cannot tune thresholds on calibration or test
    for bad_split in ("calibration", "test", "dev"):
        with pytest.raises(SplitRoleViolationError):
            guard_split_access([bad_split], "select_thresholds")

    # Cannot access test for final_evaluation without explicit flag + reason
    with pytest.raises(SplitRoleViolationError):
        guard_split_access(["test"], "final_evaluation")
    with pytest.raises(SplitRoleViolationError):
        guard_split_access(
            ["test"], "final_evaluation", allow_final_eval=True, authorization_reason="  "
        )

    # Authorized access logs entry cleanly
    log_file = tmp_path / "eval_access.jsonl"
    subset = load_verified_split_subset(
        records,
        manifest,
        cat,
        "test",
        "final_evaluation",
        allow_final_eval=True,
        authorization_reason="Unit test authorized final eval check",
        access_log_path=log_file,
    )
    assert len(subset) == len(manifest.split_example_ids["test"])
    log_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    assert json.loads(log_lines[0])["operation"] == "final_evaluation"

    # Tampered manifest hash rejected
    bad_manifest = manifest.model_copy(update={"dataset_hash": "0" * 64})
    assert any(
        "dataset_hash mismatch" in e for e in verify_split_manifest(bad_manifest, records, cat)
    )

    # select_split_records rejects test without allow_pilot_cv override
    with pytest.raises(SplitRoleViolationError):
        select_split_records(records, manifest, include_splits=("train", "test"))


def test_five_way_split_determinism_contrastive_and_exposure_isolation() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = [
        _v1_rec(
            example_id=f"ex_e_{i:03d}",
            group_id=f"grp_e_{i:03d}",
            text=f"Track order ORD-{20000 + i} for Meridian Foods.",
            target_tool="commerce.get_order_status",
            domain="commerce",
            evaluation_exposure=("pilot_v0_1:pilot_test",) if i < 2 else (),
        )
        for i in range(12)
    ]
    # Add a contrastive pair spanning two different group_ids
    records.append(
        _v1_rec(
            example_id="ex_ct_a",
            group_id="grp_ct_a",
            contrast_group_id="cg_demo",
            contrast_relation=ContrastRelation.NEGATION_FLIP,
            text="Write an email to ops@northstar-ops.io, do not send it.",
            target_tool="communication.draft_email",
            domain="communication",
        )
    )
    records.append(
        _v1_rec(
            example_id="ex_ct_b",
            group_id="grp_ct_b",
            contrast_group_id="cg_demo",
            contrast_relation=ContrastRelation.NEGATION_FLIP,
            text="Write an email to ops@northstar-ops.io, send it now.",
            target_tool="communication.send_email",
            domain="communication",
        )
    )
    m1 = create_five_way_splits(records, cat, seed=42)
    m2 = create_five_way_splits(records, cat, seed=42)
    assert m1.content_hash() == m2.content_hash()
    errs = verify_split_manifest(
        m1,
        records,
        cat,
        check_contrastive_isolation=True,
        check_exposure_isolation=True,
    )
    assert errs == []
    assert m1.summary["contrast_groups_spanning_splits"] == 0
    assert m1.summary["test_exposed_record_count"] == 0


def test_reproducible_builder_determinism_on_small_config(tmp_path: Path) -> None:
    cat = load_catalog(CATALOG_PATH)
    cfg_data: dict[str, Any] = load_dataset_build_config(
        REPO_ROOT / "configs" / "dataset_v1.yaml"
    ).model_dump()
    cfg_data["include_pilot"] = False
    cfg_data["supported_tool_targets"] = {tid: 4 for tid in cat.tool_ids}
    cfg_data["non_supported_targets"] = {
        "unsupported_near_ood": 6,
        "unsupported_far_ood": 4,
        "ambiguous": 4,
        "multi_intent": 4,
        "no_tool": 4,
    }
    cfg_data["adversarial_targets"] = {"supported_adversarial": 2, "unsupported_adversarial": 2}
    cfg_data["contrastive_pairs_per_boundary"] = 1
    cfg_data["missing_arguments_fraction"] = 0.25
    from toolselect.dataset_builder import DatasetBuildConfig

    cfg = DatasetBuildConfig.model_validate(cfg_data)
    r1, _ = build_expanded_dataset(cfg, cat)
    r2, _ = build_expanded_dataset(cfg, cat)
    assert compute_dataset_hash(r1) == compute_dataset_hash(r2)
    assert all(not r.human_authored for r in r1)
    assert all(r.review_status is ReviewStatus.UNREVIEWED for r in r1)


@pytest.mark.skipif(not V1_DATASET_PATH.is_file(), reason="Expanded draft dataset not built yet.")
def test_expanded_v1_draft_dataset_invariants() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(
        V1_DATASET_PATH,
        cat,
        expected_dataset_version="dataset-v1.0-draft",
        require_all_tools_covered=True,
    )
    stats = compute_dataset_stats(records, cat)
    assert stats["covered_tool_count"] == 30
    assert stats["human_authored_count"] == 0
    assert stats["review_status_counts"] == {"unreviewed": len(records)}
    assert stats["class_imbalance"]["max_to_min_ratio"] >= 3.0
    assert stats["class_imbalance"]["min_tool_support"] >= 60

    manifest = load_split_manifest(V1_SPLIT_PATH)
    errs = verify_split_manifest(
        manifest,
        records,
        cat,
        require_no_missing_labels=True,
        require_no_missing_tools=True,
        check_contrastive_isolation=True,
        check_exposure_isolation=True,
    )
    assert errs == []
    assert manifest.summary["contrast_groups_spanning_splits"] == 0
    assert manifest.summary["test_exposed_record_count"] == 0

    cat_ov = audit_catalog_overlap(records, cat)
    assert cat_ov["exact_match_count"] == 0


def test_phase5_cli_commands_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["export-challenge-brief"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Bias guard" in out
    if V1_DATASET_PATH.is_file():
        rc2 = main(["split-five-way", "--verify-only", "--json"])
        assert rc2 == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "verified"
        assert payload["verification_mode"] == "strict_five_way"
        assert payload["dataset_version"] == "dataset-v1.1-draft"
        assert payload["catalog_version"] == "2.0.0"
