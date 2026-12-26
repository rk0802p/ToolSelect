"""Regression tests for Phase 5.2 quality gate, defaults, review hardening, and dev eval."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from toolselect.catalog import load_catalog
from toolselect.challenge import export_contributor_brief
from toolselect.cli import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    main,
)
from toolselect.dataset import compute_dataset_hash, load_dataset_jsonl
from toolselect.experiments import run_cv_experiment
from toolselect.review import (
    ReviewError,
    convert_review_csv_to_batch,
    export_human_review_pack,
    import_review_batch_with_report,
    load_review_ledger,
)
from toolselect.splits import load_split_manifest, verify_split_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
CAT_V1_PATH = REPO_ROOT / "catalog" / "tools_v1.json"
CAT_V2_PATH = REPO_ROOT / "catalog" / "tools_v2.json"
PILOT_PATH = REPO_ROOT / "data" / "pilot" / "pilot_v0_1.jsonl"
PILOT_SPLIT_PATH = REPO_ROOT / "data" / "pilot" / "splits" / "pilot_v0_1_seed42.json"
V1_1_PATH = REPO_ROOT / "data" / "v1_1_draft" / "dataset_v1_1_draft.jsonl"
V1_1_SPLIT_PATH = (
    REPO_ROOT / "data" / "v1_1_draft" / "splits" / "dataset_v1_1_draft_5way_seed42.json"
)
V1_1_BATCH_PATH = REPO_ROOT / "data" / "v1_1_draft" / "review_batches" / "v1_1_dev_batch_01.json"


V1_2_PATH = REPO_ROOT / "data" / "v1_2_draft" / "dataset_v1_2_draft.jsonl"
V1_2_SPLIT_PATH = (
    REPO_ROOT / "data" / "v1_2_draft" / "splits" / "dataset_v1_2_draft_5way_seed42.json"
)


# ---------------------------------------------------------------------------
# Defaults & catalog compatibility regressions
# ---------------------------------------------------------------------------
def test_current_defaults_point_to_v1_2_and_v2_catalog(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert DEFAULT_DATASET_PATH.as_posix() == "data/v1_2_draft/dataset_v1_2_draft.jsonl"
    assert (
        DEFAULT_SPLIT_MANIFEST_PATH.as_posix()
        == "data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json"
    )
    assert main(["validate-catalog", "--json"]) == 0
    cat_out = json.loads(capsys.readouterr().out)
    assert cat_out["catalog_version"] == "2.0.0"

    # Loading historical pilot with default v2 catalog must fail explicitly
    rc = main(["--log-level", "ERROR", "validate-dataset", "--dataset", str(PILOT_PATH)])
    assert rc == 1

    # Loading historical v1.1 or current v1.2 with historical v1 catalog must fail explicitly
    rc2 = main(
        [
            "--log-level",
            "ERROR",
            "validate-dataset",
            "--dataset",
            str(V1_1_PATH),
            "--catalog",
            str(CAT_V1_PATH),
        ]
    )
    assert rc2 == 1
    rc3 = main(
        [
            "--log-level",
            "ERROR",
            "validate-dataset",
            "--dataset",
            str(V1_2_PATH),
            "--catalog",
            str(CAT_V1_PATH),
        ]
    )
    assert rc3 == 1

    # Cross-version mixing between v1.2 dataset and v1.1 split/batch must fail loudly
    rc_mix_split = main(
        [
            "--log-level",
            "ERROR",
            "audit-contamination",
            "--dataset",
            str(V1_2_PATH),
            "--splits",
            str(V1_1_SPLIT_PATH),
        ]
    )
    assert rc_mix_split == 1

    rc_mix_batch = main(
        [
            "--log-level",
            "ERROR",
            "export-human-review-pack",
            "--dataset",
            str(V1_2_PATH),
            "--splits",
            str(V1_2_SPLIT_PATH),
            "--batch",
            str(V1_1_BATCH_PATH),
        ]
    )
    assert rc_mix_batch == 1


# ---------------------------------------------------------------------------
# Historical pilot split verification discrepancy
# ---------------------------------------------------------------------------
def test_pilot_contrastive_crossing_discrepancy_is_explicit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cat1 = load_catalog(CAT_V1_PATH)
    pilot = load_dataset_jsonl(PILOT_PATH)
    manifest = load_split_manifest(PILOT_SPLIT_PATH)

    # Legacy basic verification passes (does not check contrastive isolation)
    assert verify_split_manifest(manifest, pilot, cat1) == []
    # Strict verification catches the 2 known historical contrastive crossings
    strict_errs = verify_split_manifest(
        manifest,
        pilot,
        cat1,
        check_contrastive_isolation=True,
    )
    assert len(strict_errs) == 1
    assert "contrast_email_01" in strict_errs[0]
    assert "contrast_inv_acme_02" in strict_errs[0]

    # CLI basic mode reports skipped checks and spanning count
    assert (
        main(
            [
                "split-dataset",
                "--dataset",
                str(PILOT_PATH),
                "--catalog",
                str(CAT_V1_PATH),
                "--output",
                str(PILOT_SPLIT_PATH),
                "--verify-only",
                "--json",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert "contrastive_isolation" in out["checks_skipped"]
    assert out["contrast_groups_spanning_splits"] == 2

    # CLI --strict mode rejects the historical pilot crossing
    rc_strict = main(
        [
            "--log-level",
            "ERROR",
            "split-dataset",
            "--dataset",
            str(PILOT_PATH),
            "--catalog",
            str(CAT_V1_PATH),
            "--output",
            str(PILOT_SPLIT_PATH),
            "--verify-only",
            "--strict",
        ]
    )
    assert rc_strict == 1


# ---------------------------------------------------------------------------
# Review ingestion hardening (idempotency, schema, bot guard, sealed guard)
# ---------------------------------------------------------------------------
def test_review_import_hardening_and_idempotency(tmp_path: Path) -> None:
    cat2 = load_catalog(CAT_V2_PATH)
    records = load_dataset_jsonl(V1_1_PATH)
    manifest = load_split_manifest(V1_1_SPLIT_PATH)
    dhash = compute_dataset_hash(records)
    chash = cat2.content_hash()
    shash = manifest.content_hash()

    train_id = manifest.split_example_ids["train"][0]
    test_id = manifest.split_example_ids["test"][0]
    by_id = {r.example_id: r for r in records}

    def _write_batch(
        name: str, items: list[dict], *, ds_ver: str = "dataset-v1.1-draft", sm_hash: str = shash
    ) -> Path:
        p = tmp_path / f"{name}.json"
        p.write_text(
            json.dumps(
                {
                    "batch_name": "unit_r1",
                    "dataset_version": ds_ver,
                    "dataset_hash": dhash,
                    "catalog_hash": chash,
                    "split_manifest_hash": sm_hash,
                    "items": items,
                }
            ),
            encoding="utf-8",
        )
        return p

    # 1. Version mismatch rejected
    bad_ver = _write_batch("bad_ver", [], ds_ver="dataset-v9.9-wrong")
    with pytest.raises(ReviewError, match="dataset_version"):
        import_review_batch_with_report(bad_ver, records, cat2)

    # 2. Split manifest hash mismatch rejected
    bad_sm = _write_batch("bad_sm", [], sm_hash="0" * 64)
    with pytest.raises(ReviewError, match="split_manifest_hash"):
        import_review_batch_with_report(bad_sm, records, cat2, split_manifest=manifest)

    # 3. Sealed test import blocked by default
    sealed_batch = _write_batch(
        "sealed",
        [
            {
                "example_id": test_id,
                "verdict": "accept",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
            }
        ],
    )
    entries, _, errs = import_review_batch_with_report(
        sealed_batch, records, cat2, sealed_ids={test_id}
    )
    assert entries == []
    assert any("sealed evaluation split" in e for e in errs)

    # 4. Bot-like reviewer_id rejected for human reviewer_kind
    bot_batch = _write_batch(
        "bot",
        [
            {
                "example_id": train_id,
                "verdict": "accept",
                "reviewer_id": "gpt_helper",
                "reviewer_kind": "project_owner",
            }
        ],
    )
    _, _, bot_errs = import_review_batch_with_report(bot_batch, records, cat2)
    assert any("automated/AI-generated" in e for e in bot_errs)

    # 5. Invalid JSON Schema expected_arguments rejected on correction
    bad_schema_batch = _write_batch(
        "bad_schema",
        [
            {
                "example_id": train_id,
                "verdict": "correct",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
                "corrected_label": {
                    "label_type": "single_tool",
                    "routing_decision": "route",
                    "target_tool": "commerce.cancel_order",
                    "candidate_tools": [],
                    "missing_arguments": [],
                    "expected_arguments": {"order_id": "BAD-FORMAT", "reason": "wrong"},
                },
            }
        ],
    )
    _, _, sch_errs = import_review_batch_with_report(bad_schema_batch, records, cat2)
    assert any("schema error" in e for e in sch_errs)

    # 6. Duplicate within same batch rejected
    dup_batch = _write_batch(
        "dup",
        [
            {
                "example_id": train_id,
                "verdict": "accept",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
            },
            {
                "example_id": train_id,
                "verdict": "accept",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
            },
        ],
    )
    _, _, dup_errs = import_review_batch_with_report(dup_batch, records, cat2)
    assert any("duplicate verdict" in e for e in dup_errs)

    # 7. Idempotent re-import skips identical verdict; conflicting verdict fails
    ledger = tmp_path / "ledger.jsonl"
    ok_batch = _write_batch(
        "ok",
        [
            {
                "example_id": train_id,
                "verdict": "accept",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
                "rationale": f"Verified {by_id[train_id].target_tool}",
            }
        ],
    )
    e1, skip1, err1 = import_review_batch_with_report(
        ok_batch, records, cat2, ledger_path=ledger, split_manifest=manifest, sealed_ids={test_id}
    )
    assert len(e1) == 1 and skip1 == 0 and err1 == []

    e2, skip2, err2 = import_review_batch_with_report(
        ok_batch, records, cat2, ledger_path=ledger, split_manifest=manifest, sealed_ids={test_id}
    )
    assert e2 == [] and skip2 == 1 and err2 == []
    assert len(load_review_ledger(ledger)) == 1

    conflict_batch = _write_batch(
        "conflict",
        [
            {
                "example_id": train_id,
                "verdict": "reject",
                "reviewer_id": "owner_p1",
                "reviewer_kind": "project_owner",
            }
        ],
    )
    _, _, c_errs = import_review_batch_with_report(
        conflict_batch, records, cat2, ledger_path=ledger
    )
    assert any("conflicting verdict" in e for e in c_errs)


# ---------------------------------------------------------------------------
# Human review pack export & CSV round-trip (no sealed test, no blind anchoring)
# ---------------------------------------------------------------------------
def test_human_review_pack_excludes_test_and_prevents_blind_anchoring(tmp_path: Path) -> None:
    cat2 = load_catalog(CAT_V2_PATH)
    records = load_dataset_jsonl(V1_1_PATH)
    manifest = load_split_manifest(V1_1_SPLIT_PATH)
    test_ids = set(manifest.split_example_ids["test"])

    summary = export_human_review_pack(
        records,
        cat2,
        manifest,
        existing_batch_path=V1_1_BATCH_PATH,
        output_dir=tmp_path,
    )
    assert summary["batch_01_non_test_count"] == 120
    assert summary["needs_review_non_test_count"] == 71
    assert len(summary["overlap_batch_and_needs_review"]) == 1
    assert summary["combined_non_test_review_count"] == 190
    assert summary["sealed_needs_review_count"] == 9
    assert summary["human_verdicts_recorded"] == 0

    blind_csv = Path(summary["files"]["first_pass_blind_csv"])
    with blind_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 190
    assert all(r["example_id"] not in test_ids for r in rows)
    assert "current_label_type" not in rows[0]
    assert "ai_audit_decision" not in rows[0]

    # Guide mentions aggregate count of sealed items without exposing any test ID
    guide_text = Path(summary["files"]["adjudication_guide_md"]).read_text(encoding="utf-8")
    assert "**9**" in guide_text
    assert all(tid not in guide_text for tid in list(test_ids)[:25])

    # Round-trip convert adjudication CSV (all pending -> 0 imported)
    adj_csv = Path(summary["files"]["adjudication_csv"])
    out_batch = tmp_path / "converted.json"
    conv = convert_review_csv_to_batch(
        adj_csv, records, cat2, manifest, batch_name="test_conv", output_path=out_batch
    )
    assert conv["item_count"] == 190
    entries, skipped, errs = import_review_batch_with_report(
        out_batch, records, cat2, split_manifest=manifest, sealed_ids=test_ids
    )
    assert entries == [] and skipped == 0 and errs == []


# ---------------------------------------------------------------------------
# Neutral challenge brief & v1.1 dev-holdout experiment runner
# ---------------------------------------------------------------------------
def test_neutral_challenge_brief_has_template_and_no_leaks() -> None:
    cat2 = load_catalog(CAT_V2_PATH)
    brief = export_contributor_brief(cat2)
    assert "Suggested Target Mix" in brief
    assert "Submission Format (UTF-8 JSONL)" in brief
    assert '"author_kind": "independent_human"' in brief
    assert "v1_000" not in brief
    assert "grp_fam_" not in brief


def test_experiment_runner_supports_heldout_dev_and_template_aware_cv(tmp_path: Path) -> None:
    cat2 = load_catalog(CAT_V2_PATH)
    records = load_dataset_jsonl(V1_1_PATH)
    manifest = load_split_manifest(V1_1_SPLIT_PATH)

    res = run_cv_experiment(
        experiment_id="unit_v1_1_kw",
        model_name="keyword_rules",
        model_family="keyword_rules",
        model_config=None,
        records=records,
        catalog=cat2,
        split_manifest=manifest,
        include_splits=("train",),
        eval_split="dev",
        sealed_splits=("calibration", "policy", "test"),
        include_needs_review=True,
        use_template_aware_kfold=True,
        n_folds=5,
        seed=42,
        output_dir=tmp_path,
        save_artifact=False,
        run_benchmark=False,
    )
    assert res["status"] == "provisional_synthetic_draft_unreviewed"
    assert res["dataset"]["version"] == "dataset-v1.1-draft"
    assert res["dataset"]["eval_split"] == "dev"
    assert res["dataset"]["sealed_splits_untouched"] == ["calibration", "policy", "test"]
    assert res["dataset"]["needs_review_handling"]["train_needs_review_total"] > 0
    assert res["cv_protocol"]["include_template_families"] is True
    assert res["dev_metrics"] is not None
    assert res["dev_non_supported_diagnostic_only"] is not None
