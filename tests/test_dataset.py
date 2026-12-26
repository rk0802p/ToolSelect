"""Comprehensive tests for Phase 3 dataset schema, dedup, splitting, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from toolselect.catalog import load_bundled_catalog, load_catalog
from toolselect.cli import main
from toolselect.dataset import (
    LABEL_FIELDS,
    METADATA_FIELDS,
    MODEL_INPUT_FIELDS,
    DatasetError,
    DatasetRecord,
    ProvenanceSource,
    ReviewStatus,
    assert_record_fields_partitioned,
    compute_dataset_hash,
    compute_dataset_stats,
    extract_model_inputs,
    load_and_validate_dataset,
    load_dataset_jsonl,
    validate_dataset_records,
)
from toolselect.dedup import audit_duplicates, normalize_text, template_skeleton
from toolselect.splits import (
    SplitError,
    assign_group_kfold,
    create_group_splits,
    load_split_manifest,
    verify_split_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "catalog" / "tools_v1.json"
PILOT_PATH = REPO_ROOT / "data" / "pilot" / "pilot_v0_1.jsonl"
SPLIT_PATH = REPO_ROOT / "data" / "pilot" / "splits" / "pilot_v0_1_seed42.json"


def _make_record(
    *,
    example_id: str = "ex_test_001",
    text: str = "Cancel order ORD-4821 because the buyer picked the wrong size.",
    label_type: str = "single_tool",
    routing_decision: str = "route",
    target_tool: str | None = "commerce.cancel_order",
    candidate_tools: list[str] | None = None,
    expected_arguments: dict[str, Any] | None = None,
    missing_arguments: list[str] | None = None,
    domain: str = "commerce",
    difficulty: str = "standard",
    group_id: str = "grp_test_001",
    contrast_group_id: str | None = None,
    confusion_pair: list[str] | None = None,
    catalog_hash: str | None = None,
    catalog_version: str = "1.0.0",
    dataset_version: str = "pilot-v0.1",
    source: str = "ai_assisted_draft",
    review_status: str = "unreviewed",
) -> DatasetRecord:
    cat = load_catalog(CATALOG_PATH)
    return DatasetRecord.model_validate(
        {
            "example_id": example_id,
            "schema_version": "1.0.0",
            "dataset_version": dataset_version,
            "catalog_id": cat.catalog_id,
            "catalog_version": catalog_version,
            "catalog_hash": catalog_hash or cat.content_hash(),
            "text": text,
            "context": None,
            "label_type": label_type,
            "routing_decision": routing_decision,
            "target_tool": target_tool,
            "candidate_tools": candidate_tools or [],
            "expected_arguments": expected_arguments,
            "missing_arguments": missing_arguments or [],
            "domain": domain,
            "difficulty": difficulty,
            "slice_tags": [],
            "confusion_pair": confusion_pair,
            "contrast_group_id": contrast_group_id,
            "group_id": group_id,
            "source": source,
            "review_status": review_status,
            "annotator_confidence": "high",
            "notes": None,
        }
    )


def test_bundled_catalog_matches_repository_catalog() -> None:
    v1_repo_cat = load_catalog(CATALOG_PATH)
    v1_bundled_cat = load_bundled_catalog("tools_v1.json")
    assert v1_bundled_cat.content_hash() == v1_repo_cat.content_hash()
    assert v1_bundled_cat.tool_ids == v1_repo_cat.tool_ids

    v2_repo_cat = load_catalog(REPO_ROOT / "catalog" / "tools_v2.json")
    v2_bundled_cat = load_bundled_catalog()
    assert v2_bundled_cat.content_hash() == v2_repo_cat.content_hash()
    assert v2_bundled_cat.catalog_version == "2.0.0"


def test_field_partition_and_model_input_guard() -> None:
    assert_record_fields_partitioned()
    assert set(MODEL_INPUT_FIELDS) == {"text", "context"}
    assert "target_tool" in LABEL_FIELDS
    assert "group_id" in METADATA_FIELDS
    assert "source" in METADATA_FIELDS
    rec = _make_record()
    model_input = extract_model_inputs(rec)
    assert set(model_input) == {"text", "context"}
    assert model_input["text"] == rec.text
    assert model_input["context"] is None


def test_pilot_dataset_wide_invariants_and_honest_provenance() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(
        PILOT_PATH,
        cat,
        expected_dataset_version="pilot-v0.1",
        require_all_tools_covered=True,
    )
    assert len(records) == 900

    stats = compute_dataset_stats(records, cat)
    assert stats["covered_tool_count"] == 30
    assert stats["missing_tools"] == []
    assert stats["supported_tool_examples"] == 600
    assert all(count == 20 for count in stats["tool_counts"].values())
    assert stats["label_type_counts"] == {
        "ambiguous": 80,
        "missing_arguments": 100,
        "multi_intent": 60,
        "no_tool": 60,
        "single_tool": 500,
        "unsupported": 100,
    }
    assert stats["difficulty_counts"]["near_ood"] == 65
    assert stats["difficulty_counts"]["far_ood"] == 35

    # Honest provenance: no synthetic AI draft may claim human_authored or approved.
    assert set(stats["review_status_counts"]) == {ReviewStatus.UNREVIEWED.value}
    assert ProvenanceSource.HUMAN_AUTHORED.value not in stats["source_counts"]

    # Zero blocking duplicate issues.
    audit = audit_duplicates(records)
    assert audit.has_blocking_issues is False
    assert audit.exact_duplicates == ()
    assert audit.normalized_duplicates == ()
    assert audit.template_clusters == ()

    # Split manifest passes strict leakage & full coverage verification.
    manifest = load_split_manifest(SPLIT_PATH)
    errors = verify_split_manifest(
        manifest,
        records,
        cat,
        require_no_missing_labels=True,
        require_no_missing_tools=True,
    )
    assert errors == []
    assert manifest.summary["splits"]["train"]["example_count"] == 630
    assert manifest.summary["splits"]["dev"]["example_count"] == 135
    assert manifest.summary["splits"]["pilot_test"]["example_count"] == 135


def test_load_jsonl_rejects_malformed_lines(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"example_id": "ok"}\n{broken json\n["list"]\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        load_dataset_jsonl(bad_file)


def test_rejects_invalid_label_decision_combinations() -> None:
    # Execution outcomes are not valid dataset routing decisions.
    with pytest.raises(ValueError, match="Input should be"):
        _make_record(routing_decision="executed")

    # no_tool must not carry a target_tool.
    with pytest.raises(ValueError, match="must have target_tool=null"):
        _make_record(
            label_type="no_tool",
            routing_decision="no_tool",
            target_tool="commerce.cancel_order",
            domain="none",
        )

    # unsupported must not route to single_tool decision.
    with pytest.raises(ValueError, match="requires routing_decision='unsupported'"):
        _make_record(
            label_type="unsupported",
            routing_decision="route",
            target_tool=None,
            domain="out_of_domain",
            difficulty="far_ood",
        )

    # ambiguous cannot force target_tool.
    with pytest.raises(ValueError, match="must have target_tool=null"):
        _make_record(
            label_type="ambiguous",
            routing_decision="clarify",
            target_tool="commerce.cancel_order",
            candidate_tools=["commerce.cancel_order", "commerce.request_refund"],
        )

    # multi_intent requires >= 2 distinct tools.
    with pytest.raises(ValueError, match="at least 2 candidate_tools"):
        _make_record(
            label_type="multi_intent",
            routing_decision="multi_intent",
            target_tool=None,
            candidate_tools=["commerce.cancel_order"],
            domain="commerce",
        )

    # missing_arguments must declare at least one missing field.
    with pytest.raises(ValueError, match="at least one field name"):
        _make_record(
            label_type="missing_arguments",
            routing_decision="needs_arguments",
            missing_arguments=[],
        )

    # near_ood / far_ood only allowed for unsupported.
    with pytest.raises(ValueError, match="only valid for label_type='unsupported'"):
        _make_record(difficulty="near_ood")


def test_catalog_aware_validation_catches_bad_refs_versions_and_args() -> None:
    cat = load_catalog(CATALOG_PATH)

    bad_tool = _make_record(target_tool="commerce.ghost_tool")
    assert any("does not exist" in e for e in validate_dataset_records([bad_tool], cat))

    bad_ver = _make_record(catalog_version="2.0.0")
    assert any("catalog_version" in e for e in validate_dataset_records([bad_ver], cat))

    bad_hash = _make_record(catalog_hash="0" * 64)
    assert any("catalog_hash" in e for e in validate_dataset_records([bad_hash], cat))

    dup_id_a = _make_record(example_id="ex_dup_1", text="Cancel order ORD-1001 wrong item.")
    dup_id_b = _make_record(example_id="ex_dup_1", text="Cancel order ORD-1002 wrong size.")
    assert any(
        "duplicate example_id" in e for e in validate_dataset_records([dup_id_a, dup_id_b], cat)
    )

    bad_missing = _make_record(
        label_type="missing_arguments",
        routing_decision="needs_arguments",
        missing_arguments=["notify_customer"],  # optional, not required!
    )
    assert any("not required parameters" in e for e in validate_dataset_records([bad_missing], cat))

    unknown_arg = _make_record(expected_arguments={"order_id": "ORD-4821", "bogus": 123})
    assert any("unknown argument" in e for e in validate_dataset_records([unknown_arg], cat))

    bool_as_int = _make_record(
        target_tool="commerce.search_orders",
        expected_arguments={"limit": True},
    )
    assert any(
        "expected JSON type 'integer'" in e for e in validate_dataset_records([bool_as_int], cat)
    )

    bad_enum = _make_record(
        target_tool="commerce.search_orders",
        expected_arguments={"status": "teleported"},
    )
    assert any("not in allowed enum" in e for e in validate_dataset_records([bad_enum], cat))

    missing_conflict = _make_record(
        label_type="missing_arguments",
        routing_decision="needs_arguments",
        expected_arguments={"order_id": "ORD-4821"},
        missing_arguments=["order_id"],
    )
    assert any(
        "must be null or omitted" in e for e in validate_dataset_records([missing_conflict], cat)
    )

    mixed_versions = [
        _make_record(example_id="ex_v1", dataset_version="pilot-v0.1"),
        _make_record(example_id="ex_v2", dataset_version="pilot-v0.2"),
    ]
    assert any(
        "Multiple dataset_version" in e for e in validate_dataset_records(mixed_versions, cat)
    )

    missing_cov = validate_dataset_records([_make_record()], cat, require_all_tools_covered=True)
    assert any("missing from supported examples" in e for e in missing_cov)


def test_text_normalization_unicode_whitespace_and_negation() -> None:
    # NFKC + curly quotes + negation contraction expansion + whitespace collapse
    a = normalize_text("  Don\u2019t   send  that\u00a0email!  ")
    b = normalize_text("do not send that email")
    assert a == b
    assert "not" in a

    # Negation stays distinct from affirmative
    assert normalize_text("don't send email") != normalize_text("send email")

    # Entity IDs stay preserved during normalization, masked during skeletonization
    assert "ord-4821" in normalize_text("Cancel ORD-4821 now.")
    assert template_skeleton("Cancel ORD-4821 for buyer@acme.example!") == template_skeleton(
        "Cancel ORD-9910 for ops@globex.example."
    )


def test_dedup_distinguishes_exact_conflicting_contrastive_and_templates() -> None:
    recs = [
        # Exact conflicting duplicate
        _make_record(
            example_id="ex_c_1",
            text="Check INV-2026-014.",
            target_tool="finance.get_invoice_details",
            domain="finance",
            group_id="grp_a",
        ),
        _make_record(
            example_id="ex_c_2",
            text="check inv-2026-014",
            target_tool="finance.get_payment_status",
            domain="finance",
            group_id="grp_b",
        ),
        # Intentional contrastive pair (high overlap, shared contrast_group_id, different label)
        _make_record(
            example_id="ex_p_1",
            text=(
                "Draft an email to billing@acme.example with subject Late Fee "
                "saying we are checking—do not send it yet."
            ),
            target_tool="communication.draft_email",
            domain="communication",
            group_id="grp_p1",
            contrast_group_id="cg_email",
        ),
        _make_record(
            example_id="ex_p_2",
            text=(
                "Send an email to billing@acme.example with subject Late Fee "
                "saying we are checking right now."
            ),
            target_tool="communication.send_email",
            domain="communication",
            group_id="grp_p2",
            contrast_group_id="cg_email",
        ),
    ]
    report = audit_duplicates(recs, near_dup_threshold=0.65)
    assert report.has_blocking_issues is True
    assert len(report.normalized_duplicates) == 1
    assert report.normalized_duplicates[0].conflicting_labels is True
    assert len(report.intentional_contrastive_pairs) == 1
    assert report.intentional_contrastive_pairs[0].classification == "intentional_contrastive_pair"

    # Template cluster detection (4 records collapsing to same skeleton)
    tmpl = [
        _make_record(
            example_id=f"ex_t_{i}",
            text=f"Cancel order ORD-100{i} because of duplicate checkout.",
            group_id=f"grp_t_{i}",
        )
        for i in range(4)
    ]
    t_report = audit_duplicates(
        tmpl, near_dup_threshold=0.95, high_sim_threshold=0.98, template_min_size=4
    )
    assert len(t_report.template_clusters) == 1
    assert len(t_report.template_clusters[0].example_ids) == 4


def test_group_splitting_determinism_hash_and_leakage_detection() -> None:
    cat = load_catalog(CATALOG_PATH)
    records = load_and_validate_dataset(PILOT_PATH, cat)

    # Dataset hash is invariant to input record ordering.
    assert compute_dataset_hash(records) == compute_dataset_hash(list(reversed(records)))

    # Splitting is bit-for-bit reproducible for identical seed and inputs.
    m1 = create_group_splits(records, cat, seed=42)
    m2 = create_group_splits(list(reversed(records)), cat, seed=42)
    m3 = create_group_splits(records, cat, seed=99)
    assert m1.content_hash() == m2.content_hash()
    assert m1.content_hash() != m3.content_hash()

    # K-fold helper keeps groups atomic and covers every record exactly once.
    folds = assign_group_kfold(records, n_folds=5, seed=42)
    all_assigned = [eid for eids in folds.values() for eid in eids]
    assert len(all_assigned) == len(records)
    assert len(set(all_assigned)) == len(records)
    by_id = {r.example_id: r for r in records}
    group_to_fold: dict[str, int] = {}
    for fidx, eids in folds.items():
        for eid in eids:
            gid = by_id[eid].group_id
            if gid in group_to_fold:
                assert group_to_fold[gid] == fidx
            else:
                group_to_fold[gid] = fidx

    # Tampering a manifest to leak one group across splits MUST be caught!
    raw = m1.to_canonical_dict()
    leaked_id = raw["split_example_ids"]["dev"][0]
    raw["split_example_ids"]["train"].append(leaked_id)
    from toolselect.splits import SplitManifest

    bad_manifest = SplitManifest.model_validate(raw)
    leak_errors = verify_split_manifest(bad_manifest, records, cat)
    assert any("leakage" in err for err in leak_errors)

    # Invalid ratio sum rejected.
    with pytest.raises(SplitError, match=r"sum to 1\.0"):
        create_group_splits(records, cat, target_ratios={"train": 0.5, "dev": 0.2})


def test_cli_dataset_commands_and_bundled_catalog_default(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Default commands target current frozen dataset-v1.3-draft + catalog/tools_v2.json
    assert main(["validate-dataset", "--require-all-tools", "--json"]) == 0
    cur_out = json.loads(capsys.readouterr().out)
    assert cur_out["dataset_versions"] == ["dataset-v1.3-draft"]
    assert cur_out["catalog_version"] == "2.0.0"

    # Historical pilot requires explicit --catalog catalog/tools_v1.json
    assert (
        main(
            [
                "validate-dataset",
                "--dataset",
                str(PILOT_PATH),
                "--catalog",
                str(CATALOG_PATH),
                "--require-all-tools",
                "--json",
            ]
        )
        == 0
    )
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["status"] == "valid"
    assert v_out["record_count"] == 900
    assert v_out["covered_tool_count"] == 30

    assert (
        main(
            [
                "dataset-stats",
                "--dataset",
                str(PILOT_PATH),
                "--catalog",
                str(CATALOG_PATH),
                "--splits",
                str(SPLIT_PATH),
                "--json",
            ]
        )
        == 0
    )
    s_out = json.loads(capsys.readouterr().out)
    assert s_out["label_type_counts"]["single_tool"] == 500
    assert "split_summary" in s_out

    assert (
        main(
            [
                "audit-dataset",
                "--dataset",
                str(PILOT_PATH),
                "--catalog",
                str(CATALOG_PATH),
                "--json",
            ]
        )
        == 0
    )
    a_out = json.loads(capsys.readouterr().out)
    assert a_out["has_blocking_issues"] is False

    assert (
        main(
            [
                "split-dataset",
                "--dataset",
                str(PILOT_PATH),
                "--catalog",
                str(CATALOG_PATH),
                "--output",
                str(SPLIT_PATH),
                "--verify-only",
                "--require-full-coverage",
                "--json",
            ]
        )
        == 0
    )
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["status"] == "verified"
    assert sp_out["verification_mode"] == "basic_legacy_group_only"
    assert sp_out["contrast_groups_spanning_splits"] == 2

    missing_ds = tmp_path / "missing.jsonl"
    assert main(["--log-level", "ERROR", "validate-dataset", "--dataset", str(missing_ds)]) == 1
