"""Regression tests for Phase 5.4 promotion, dataset-v1.3-draft freeze, and challenge set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from toolselect.catalog import load_catalog
from toolselect.dataset import compute_dataset_hash, load_dataset_jsonl, validate_dataset_records
from toolselect.feature_cache import validate_feature_cache
from toolselect.remediate_v1_3 import (
    DEFAULT_REMEDIATION_V1_3_CONFIG_PATH,
    RemediationV13Error,
    load_remediation_v1_3_config,
    run_remediation_v1_3,
)
from toolselect.splits import load_split_manifest, verify_split_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_2_DIR = REPO_ROOT / "data" / "v1_2_draft"
V1_2_PATH = V1_2_DIR / "dataset_v1_2_draft.jsonl"
V1_3_DIR = REPO_ROOT / "data" / "v1_3_draft"
V1_3_PATH = V1_3_DIR / "dataset_v1_3_draft.jsonl"
V1_3_SPLIT_PATH = V1_3_DIR / "splits" / "dataset_v1_3_draft_5way_seed42.json"
V1_3_MANIFEST_PATH = V1_3_DIR / "manifest.json"
V1_3_CORR_PATH = V1_3_DIR / "correction_log.jsonl"
V1_3_SIDECAR_PATH = V1_3_DIR / "sidecar_metadata.jsonl"
AI_CHALLENGE_MANIFEST_PATH = REPO_ROOT / "data" / "challenge" / "ai_authored_v1" / "manifest.json"
HUMAN_CHALLENGE_MANIFEST_PATH = REPO_ROOT / "data" / "challenge" / "manifest_v2.json"

EXPECTED_V1_2_HASH = "2ebb8a48b88ffd6cef0692abd5abaa706c4b8629ef65e9b702f6410a9a339a0d"
EXPECTED_V1_3_HASH = "708fb7509088ea619b79a49ba241416de02a801a6932023c3ca003ef41d82f1a"
EXPECTED_V1_3_SPLIT_HASH = "6a7217cbea15cf2495e92bdaf250089edeea7843c644730aad9d5abd5d897ea1"


def test_v1_2_preserved_unmodified() -> None:
    v1_2 = load_dataset_jsonl(V1_2_PATH)
    assert len(v1_2) == 6215
    assert compute_dataset_hash(v1_2) == EXPECTED_V1_2_HASH


def test_v1_3_manifest_hashes_and_freeze_status() -> None:
    catalog = load_catalog(REPO_ROOT / "catalog" / "tools_v2.json")
    v1_3 = load_dataset_jsonl(V1_3_PATH)
    v1_3_split = load_split_manifest(V1_3_SPLIT_PATH)
    manifest = json.loads(V1_3_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert len(v1_3) == 6215
    assert compute_dataset_hash(v1_3) == EXPECTED_V1_3_HASH
    assert manifest["dataset_hash"] == EXPECTED_V1_3_HASH
    assert manifest["split_manifest_hash"] == EXPECTED_V1_3_SPLIT_HASH
    assert v1_3_split.content_hash() == EXPECTED_V1_3_SPLIT_HASH
    assert manifest["status"] == "frozen_provisional_experimental_phases_7_to_10"
    raw_bytes = V1_3_PATH.read_bytes()
    # Git stores JSONL with LF in the index (i/lf) and checks out CRLF on Windows (w/crlf);
    # verify both the line-ending-normalized canonical hash and the CRLF manifest hash.
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    assert hashlib.sha256(lf_bytes).hexdigest() == EXPECTED_V1_3_HASH
    assert manifest["dataset_file_sha256"] == hashlib.sha256(crlf_bytes).hexdigest()
    assert validate_dataset_records(v1_3, catalog) == []
    assert (
        verify_split_manifest(
            v1_3_split,
            v1_3,
            catalog,
            require_no_missing_labels=True,
            require_no_missing_tools=True,
            check_contrastive_isolation=True,
            check_exposure_isolation=True,
            check_template_family_isolation=True,
        )
        == []
    )


def test_v1_3_exact_35_corrections_no_human_fabrication_no_test_mutation() -> None:
    v1_2 = {r.example_id: r for r in load_dataset_jsonl(V1_2_PATH)}
    v1_3 = {r.example_id: r for r in load_dataset_jsonl(V1_3_PATH)}
    split = load_split_manifest(V1_3_SPLIT_PATH)
    test_ids = set(split.split_example_ids["test"])

    assert set(v1_2) == set(v1_3)

    diffs: list[str] = []
    for eid, r12 in v1_2.items():
        r13 = v1_3[eid]
        assert r12.text == r13.text
        assert r12.context == r13.context
        assert r12.group_id == r13.group_id
        assert r12.template_family_id == r13.template_family_id
        assert r12.contrast_group_id == r13.contrast_group_id
        assert r13.human_authored is False
        assert r13.review_status.value in {"unreviewed", "needs_review"}
        d12 = r12.model_dump(mode="json")
        d13 = r13.model_dump(mode="json")
        d12.pop("dataset_version", None)
        d13.pop("dataset_version", None)
        if d12 != d13:
            assert eid not in test_ids
            diffs.append(eid)

    assert len(diffs) == 35
    assert "v1p_ex_000282" not in diffs
    assert "v1p_ex_000297" not in diffs

    corr_rows = [
        json.loads(line)
        for line in V1_3_CORR_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(corr_rows) == 35
    assert {r["example_id"] for r in corr_rows} == set(diffs)
    assert all(r["human_verified"] is False for r in corr_rows)
    assert all(r["example_id"] not in test_ids for r in corr_rows)

    sidecar_rows = [
        json.loads(line)
        for line in V1_3_SIDECAR_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sidecar_rows) == 357
    assert all(r["example_id"] not in test_ids for r in sidecar_rows)


def test_remediation_v1_3_config_self_contained_and_reproducible(tmp_path: Path) -> None:
    cfg = load_remediation_v1_3_config(REPO_ROOT / DEFAULT_REMEDIATION_V1_3_CONFIG_PATH)
    assert len(cfg.approved_amendments) == 35
    assert len(cfg.quarantine_candidate_ids_retained) == 84
    assert cfg.rejected_false_positive_ids == ["v1p_ex_000282", "v1p_ex_000297"]

    # Refuse sealed-test or rejected-FP mutations
    bad_fp = cfg.model_copy(
        update={
            "approved_amendments": [
                cfg.approved_amendments[0].model_copy(update={"example_id": "v1p_ex_000282"})
            ]
        }
    )
    bad_cfg_path = tmp_path / "bad_fp.yaml"
    import yaml

    bad_cfg_path.write_text(yaml.safe_dump(bad_fp.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(RemediationV13Error, match="rejected false positive"):
        run_remediation_v1_3(bad_cfg_path, output_dir_override=tmp_path / "out_bad")


def test_ai_challenge_manifest_isolated_and_human_challenge_zero() -> None:
    ai_m = json.loads(AI_CHALLENGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    hu_m = json.loads(HUMAN_CHALLENGE_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert ai_m["author_kind"] == "ai_authored_challenge"
    assert ai_m["human_authored_count"] == 0
    assert ai_m["record_count"] == 240
    assert ai_m["validation_error_count"] == 0
    assert ai_m["data_file_tracked"] is False
    assert ai_m["policy_exposure_disclosure"]["zero_policy_exposure"] is False

    assert hu_m["human_authored_count"] == 0
    assert hu_m["record_count"] == 0


def test_v1_3_embedding_caches_valid_and_equal_to_v1_2() -> None:
    emb_root = REPO_ROOT / "artifacts" / "embeddings"
    if not (emb_root / "minilm_l6_v2__dataset_v1_3_draft__train" / "embeddings.npy").is_file():
        pytest.skip("Local v1.3 embedding caches not present.")

    catalog = load_catalog(REPO_ROOT / "catalog" / "tools_v2.json")
    split = load_split_manifest(V1_3_SPLIT_PATH)
    for split_name in ("train", "dev"):
        d13 = emb_root / f"minilm_l6_v2__dataset_v1_3_draft__{split_name}"
        d12 = emb_root / f"minilm_l6_v2__dataset_v1_2_draft__{split_name}"
        validate_feature_cache(
            d13,
            expected_dataset_hash=EXPECTED_V1_3_HASH,
            expected_dataset_version="dataset-v1.3-draft",
            expected_catalog_hash=catalog.content_hash(),
            expected_split_manifest_hash=split.content_hash(),
            expected_split_name=split_name,
        )
        assert np.array_equal(
            np.load(d13 / "embeddings.npy"),
            np.load(d12 / "embeddings.npy"),
        )
