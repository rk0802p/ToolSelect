"""Phase 5.4 deterministic promotion & remediation pipeline (v1.2-draft -> v1.3-draft).

Reads the preserved ``data/v1_2_draft/dataset_v1_2_draft.jsonl``, its five-way
split manifest, ``catalog/tools_v2.json``, and the self-contained declarative config
(``configs/remediation_v1_3.yaml``) to produce the frozen provisional experimental
dataset ``dataset-v1.3-draft`` under ``data/v1_3_draft/`` without modifying any
historical artifact.

Honesty, freeze & safety invariants:
- Zero genuine human-authored or human-verified records exist in ``dataset-v1.3-draft``.
- The 35 approved non-test amendments carry ``provenance="multi_agent_review"``
  (single-session rubric review + separate-session AI cross-audit) and
  ``human_verified=False``. No record is promoted to ``accepted``, ``approved``,
  or ``corrected``.
- The 2 previously rejected false positives (``v1p_ex_000282``, ``v1p_ex_000297``)
  are explicitly guarded against modification.
- All 84 ``quarantine_candidate`` non-test records are retained unmodified with
  explicit uncertainty provenance in sidecar metadata (no retroactive reference-clock
  assumptions or speculative removals).
- Sealed ``test`` records are NEVER mutated semantically (only ``dataset_version``
  is aligned so the single-file invariant holds) and NEVER appear by ID or text in
  correction logs, sidecar metadata, or manifests (aggregate integer counts only).
- Request texts, contexts, IDs, groups, template families, exposure lineage, catalog
  hashes, and split memberships are preserved identically.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from toolselect.catalog import ToolCatalog, load_catalog
from toolselect.dataset import (
    AnnotationCompleteness,
    DatasetRecord,
    Difficulty,
    LabelType,
    ReviewStatus,
    RoutingDecision,
    compute_dataset_hash,
    compute_dataset_stats,
    compute_readiness_summary,
    load_dataset_jsonl,
    validate_dataset_records,
    write_dataset_jsonl,
)
from toolselect.dedup import audit_duplicates
from toolselect.splits import (
    SplitManifest,
    is_historically_exposed,
    load_split_manifest,
    save_split_manifest,
    verify_split_manifest,
)

DEFAULT_REMEDIATION_V1_3_CONFIG_PATH: Final[Path] = Path("configs/remediation_v1_3.yaml")
V1_3_DATASET_VERSION: Final[str] = "dataset-v1.3-draft"
V1_3_SCHEMA_VERSION: Final[str] = "1.1.0"
SIDECAR_SCHEMA_VERSION: Final[str] = "1.0.0"

_HUMAN_VERIFIED_STATUSES: Final[frozenset[ReviewStatus]] = frozenset(
    {ReviewStatus.ACCEPTED, ReviewStatus.APPROVED, ReviewStatus.CORRECTED}
)


class RemediationV13Error(RuntimeError):
    """Raised when Phase 5.4 remediation validation or invariants fail."""


class ApprovedAmendmentV13(BaseModel):
    """One owner-approved, cross-audited non-test annotation amendment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    split: str
    template_family_id: str | None = None
    request_sha256: str = Field(min_length=64, max_length=64)
    category: str
    confidence_category: str
    applied_policy: str
    provenance: str
    human_verified: bool = False
    separate_session_cross_audited: bool
    shared_rule_list_circular: bool
    relevant_evidence: str
    changed_fields: list[str]
    original_annotation: dict[str, Any]
    corrected_annotation: dict[str, Any]


class RemediationV13Config(BaseModel):
    """Validated declarative configuration for v1.2-draft -> v1.3-draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_dataset_path: str
    source_split_manifest_path: str
    source_sidecar_path: str
    catalog_path: str
    output_dir: str
    target_dataset_version: str = V1_3_DATASET_VERSION
    schema_version: str = V1_3_SCHEMA_VERSION
    freeze_status: str = "frozen_provisional_experimental_phases_7_to_10"
    sealed_test_policy: str = "preserve_unmodified"
    expected_source_dataset_hash: str
    expected_source_split_hash: str
    expected_catalog_hash: str
    rejected_false_positive_ids: list[str]
    quarantine_candidate_ids_retained: list[str]
    approved_amendments: list[ApprovedAmendmentV13]


def load_remediation_v1_3_config(
    config_path: str | Path = DEFAULT_REMEDIATION_V1_3_CONFIG_PATH,
) -> RemediationV13Config:
    """Load and validate ``configs/remediation_v1_3.yaml``."""
    path = Path(config_path)
    if not path.is_file():
        raise RemediationV13Error(f"Remediation v1.3 config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RemediationV13Error(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
    try:
        return RemediationV13Config.model_validate(raw)
    except ValidationError as exc:
        raise RemediationV13Error(f"Invalid remediation v1.3 config {path}:\n{exc}") from exc


def _snapshot_annotation(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "label_type": rec.label_type.value,
        "routing_decision": rec.routing_decision.value,
        "target_tool": rec.target_tool,
        "candidate_tools": list(rec.candidate_tools),
        "expected_arguments": rec.expected_arguments,
        "missing_arguments": list(rec.missing_arguments),
        "review_status": rec.review_status.value,
        "annotation_completeness": (
            rec.annotation_completeness.value if rec.annotation_completeness is not None else None
        ),
        "annotation_uncertainty": rec.annotation_uncertainty,
        "domain": rec.domain,
        "difficulty": rec.difficulty.value,
        "slice_tags": list(rec.slice_tags),
        "revision": rec.revision,
        "review_history_count": rec.review_history_count,
        "notes": rec.notes,
    }


def _apply_amendment(rec: DatasetRecord, amend: ApprovedAmendmentV13) -> DatasetRecord:
    if amend.human_verified:
        raise RemediationV13Error(
            f"Amendment {amend.example_id} cannot claim human_verified=True in automated pipeline."
        )
    req_sha = hashlib.sha256(rec.text.encode("utf-8")).hexdigest()
    if req_sha != amend.request_sha256:
        raise RemediationV13Error(
            f"Request SHA-256 mismatch for {amend.example_id}: "
            f"expected={amend.request_sha256}, actual={req_sha}."
        )
    actual_orig = _snapshot_annotation(rec)
    if actual_orig != amend.original_annotation:
        raise RemediationV13Error(
            f"Original annotation mismatch for {amend.example_id}; refusing blind overwrite."
        )
    corr = amend.corrected_annotation
    new_review_status = ReviewStatus(corr["review_status"])
    if new_review_status in _HUMAN_VERIFIED_STATUSES:
        raise RemediationV13Error(
            f"Amendment {amend.example_id} attempts to set human-verified status "
            f"{new_review_status.value!r}."
        )
    new_completeness = (
        AnnotationCompleteness(corr["annotation_completeness"])
        if corr.get("annotation_completeness") is not None
        else None
    )
    return rec.model_copy(
        update={
            "dataset_version": V1_3_DATASET_VERSION,
            "label_type": LabelType(corr["label_type"]),
            "routing_decision": RoutingDecision(corr["routing_decision"]),
            "target_tool": corr["target_tool"],
            "candidate_tools": tuple(corr["candidate_tools"]),
            "expected_arguments": corr["expected_arguments"],
            "missing_arguments": tuple(corr["missing_arguments"]),
            "review_status": new_review_status,
            "annotation_completeness": new_completeness,
            "annotation_uncertainty": corr["annotation_uncertainty"],
            "domain": corr["domain"],
            "difficulty": Difficulty(corr["difficulty"]),
            "slice_tags": tuple(corr["slice_tags"]),
            "revision": int(corr["revision"]),
            "review_history_count": int(corr["review_history_count"]),
            "notes": corr["notes"],
        }
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + ("\n" if rows else ""), encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _verify_source_hashes(
    source_records: list[DatasetRecord],
    source_split: SplitManifest,
    catalog: ToolCatalog,
    config: RemediationV13Config,
) -> tuple[str, str, str]:
    ds_hash = compute_dataset_hash(source_records)
    split_hash = source_split.content_hash()
    cat_hash = catalog.content_hash()
    if ds_hash != config.expected_source_dataset_hash:
        raise RemediationV13Error(
            f"Source dataset hash mismatch: expected={config.expected_source_dataset_hash}, "
            f"actual={ds_hash}."
        )
    if split_hash != config.expected_source_split_hash:
        raise RemediationV13Error(
            f"Source split manifest hash mismatch: expected={config.expected_source_split_hash}, "
            f"actual={split_hash}."
        )
    if cat_hash != config.expected_catalog_hash:
        raise RemediationV13Error(
            f"Catalog hash mismatch: expected={config.expected_catalog_hash}, actual={cat_hash}."
        )
    return ds_hash, split_hash, cat_hash


def run_remediation_v1_3(
    config_path: str | Path = DEFAULT_REMEDIATION_V1_3_CONFIG_PATH,
    *,
    output_dir_override: str | Path | None = None,
    extra_sidecar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute deterministic v1.2-draft -> v1.3-draft promotion and return manifest."""
    config = load_remediation_v1_3_config(config_path)
    source_records = load_dataset_jsonl(Path(config.source_dataset_path))
    source_split = load_split_manifest(Path(config.source_split_manifest_path))
    catalog = load_catalog(Path(config.catalog_path))
    src_ds_hash, src_split_hash, cat_hash = _verify_source_hashes(
        source_records, source_split, catalog, config
    )

    test_ids = set(source_split.split_example_ids["test"])
    id_to_split = {
        eid: split_name for split_name, ids in source_split.split_example_ids.items() for eid in ids
    }

    rejected_set = set(config.rejected_false_positive_ids)
    amend_by_id: dict[str, ApprovedAmendmentV13] = {}
    for amend in config.approved_amendments:
        if amend.example_id in amend_by_id:
            raise RemediationV13Error(f"Duplicate amendment for {amend.example_id}.")
        if amend.example_id in test_ids:
            raise RemediationV13Error(
                f"Refusing amendment targeting sealed test record {amend.example_id}."
            )
        if amend.example_id in rejected_set:
            raise RemediationV13Error(
                f"Refusing amendment targeting rejected false positive {amend.example_id}."
            )
        if id_to_split.get(amend.example_id) != amend.split:
            raise RemediationV13Error(
                f"Split mismatch for {amend.example_id}: config={amend.split}, "
                f"manifest={id_to_split.get(amend.example_id)}."
            )
        amend_by_id[amend.example_id] = amend

    q_set = set(config.quarantine_candidate_ids_retained)
    if q_set & test_ids:
        raise RemediationV13Error("Quarantine candidate list must not include sealed test IDs.")
    if q_set & set(amend_by_id):
        raise RemediationV13Error("Quarantine candidate records must not be amended speculatively.")

    output_records: list[DatasetRecord] = []
    correction_log: list[dict[str, Any]] = []
    before_labels: Counter[str] = Counter()
    after_labels: Counter[str] = Counter()
    modified_by_split: Counter[str] = Counter()
    transitions: Counter[str] = Counter()

    for rec in source_records:
        before_labels[rec.label_type.value] += 1
        if rec.example_id in amend_by_id:
            amend = amend_by_id[rec.example_id]
            updated = _apply_amendment(rec, amend)
            output_records.append(updated)
            modified_by_split[amend.split] += 1
            transitions[f"{rec.label_type.value} -> {updated.label_type.value}"] += 1
            correction_log.append(
                {
                    "example_id": amend.example_id,
                    "split": amend.split,
                    "template_family_id": amend.template_family_id,
                    "category": amend.category,
                    "original_annotation": amend.original_annotation,
                    "corrected_annotation": amend.corrected_annotation,
                    "changed_fields": amend.changed_fields,
                    "relevant_evidence": amend.relevant_evidence,
                    "separate_session_cross_audited": amend.separate_session_cross_audited,
                    "shared_rule_list_circular": amend.shared_rule_list_circular,
                    "confidence_category": amend.confidence_category,
                    "applied_policy": amend.applied_policy,
                    "provenance": amend.provenance,
                    "human_verified": False,
                }
            )
        else:
            output_records.append(
                rec.model_copy(update={"dataset_version": config.target_dataset_version})
            )
        after_labels[output_records[-1].label_type.value] += 1

    if len(correction_log) != len(config.approved_amendments):
        raise RemediationV13Error(
            f"Expected {len(config.approved_amendments)} applied corrections, "
            f"got {len(correction_log)}."
        )

    # Strict schema + catalog validation
    validation_errors = validate_dataset_records(output_records, catalog)
    if validation_errors:
        raise RemediationV13Error(
            f"Dataset v1.3 validation failed ({len(validation_errors)} errors): "
            f"{validation_errors[:5]}"
        )

    # Ensure zero human-verified records were fabricated
    bad_statuses = [
        r.example_id for r in output_records if r.review_status in _HUMAN_VERIFIED_STATUSES
    ]
    if bad_statuses:
        raise RemediationV13Error(f"Unexpected human-verified statuses on {bad_statuses[:5]}.")

    new_ds_hash = compute_dataset_hash(output_records)

    # Build new split manifest preserving exact split memberships
    new_split = source_split.model_copy(
        update={
            "dataset_version": config.target_dataset_version,
            "dataset_hash": new_ds_hash,
        }
    )
    split_errors = verify_split_manifest(
        new_split,
        output_records,
        catalog,
        require_no_missing_labels=True,
        require_no_missing_tools=True,
        check_contrastive_isolation=True,
        check_exposure_isolation=True,
        check_template_family_isolation=True,
    )
    if split_errors:
        raise RemediationV13Error(
            f"Split manifest verification failed ({len(split_errors)} errors): {split_errors[:5]}"
        )
    new_split_hash = new_split.content_hash()

    # Duplicate / leakage audit (aggregate counts only — zero sealed test IDs/texts exposed)
    dup_report = audit_duplicates(
        output_records, ngram_size=4, near_dup_threshold=0.78, high_sim_threshold=0.90
    )
    cross_split_same_label = sum(
        1
        for p in dup_report.review_cross_group_same_label
        if id_to_split[p.example_id_a] != id_to_split[p.example_id_b]
    )
    cross_split_conflicting_label = sum(
        1
        for p in dup_report.review_cross_group_conflicting_label
        if id_to_split[p.example_id_a] != id_to_split[p.example_id_b]
    )
    near_dup_summary = {
        "exact_duplicates": len(dup_report.exact_duplicates),
        "normalized_duplicates": len(dup_report.normalized_duplicates),
        "near_dup_078_cross_split_same_label": cross_split_same_label,
        "near_dup_078_cross_split_conflicting_label": cross_split_conflicting_label,
        "note": "Aggregate counts only; zero sealed test IDs or texts included.",
    }

    # Build sidecar metadata (strictly non-test)
    if extra_sidecar_path is not None:
        sidecar_rows = _load_jsonl(Path(extra_sidecar_path))
    else:
        sidecar_rows = _load_jsonl(Path(config.source_sidecar_path))
    sanitized_sidecar: list[dict[str, Any]] = []
    seen_sidecar: set[str] = set()
    for row in sidecar_rows:
        eid = row["example_id"]
        if eid in test_ids:
            raise RemediationV13Error(f"Sidecar must not reference sealed test record {eid}.")
        if eid in seen_sidecar:
            continue
        seen_sidecar.add(eid)
        updated_row = dict(row)
        updated_row["dataset_version"] = config.target_dataset_version
        sanitized_sidecar.append(updated_row)
    sanitized_sidecar.sort(key=lambda x: x["example_id"])

    out_dir = (
        Path(output_dir_override) if output_dir_override is not None else Path(config.output_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    ds_out_path = out_dir / "dataset_v1_3_draft.jsonl"
    split_out_path = splits_dir / "dataset_v1_3_draft_5way_seed42.json"
    corr_out_path = out_dir / "correction_log.jsonl"
    sidecar_out_path = out_dir / "sidecar_metadata.jsonl"
    dup_out_path = out_dir / "near_duplicate_audit.json"
    manifest_out_path = out_dir / "manifest.json"

    write_dataset_jsonl(ds_out_path, output_records)
    save_split_manifest(new_split, split_out_path)
    _write_jsonl(corr_out_path, correction_log)
    _write_jsonl(sidecar_out_path, sanitized_sidecar)
    dup_out_path.write_text(json.dumps(near_dup_summary, indent=2) + "\n", encoding="utf-8")

    ds_bytes = ds_out_path.stat().st_size
    ds_file_sha256 = hashlib.sha256(ds_out_path.read_bytes()).hexdigest()
    stats = compute_dataset_stats(output_records, catalog)
    readiness = compute_readiness_summary(output_records, catalog)

    manifest: dict[str, Any] = {
        "dataset_version": config.target_dataset_version,
        "schema_version": config.schema_version,
        "status": config.freeze_status,
        "parent_dataset_version": "dataset-v1.2-draft",
        "parent_dataset_hash": src_ds_hash,
        "parent_split_manifest_hash": src_split_hash,
        "dataset_hash": new_ds_hash,
        "dataset_file_sha256": ds_file_sha256,
        "dataset_bytes": ds_bytes,
        "split_manifest_hash": new_split_hash,
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "catalog_hash": cat_hash,
        "audit_summary": {
            "total_records": len(output_records),
            "non_test_audited": len(output_records) - len(test_ids),
            "sealed_test_excluded_and_unmodified": len(test_ids),
            "sealed_test_needs_review_quarantined": sum(
                1
                for r in output_records
                if r.example_id in test_ids and r.review_status == ReviewStatus.NEEDS_REVIEW
            ),
            "modified_records": len(correction_log),
            "rejected_false_positives_reverted": list(config.rejected_false_positive_ids),
            "quarantine_candidates_retained": len(config.quarantine_candidate_ids_retained),
            "modified_by_split": dict(sorted(modified_by_split.items())),
            "label_transitions": dict(sorted(transitions.items())),
            "sidecar_metadata_records": len(sanitized_sidecar),
            "review_coverage_disclosure": {
                "record_level_single_session_read_plus_deterministic": 1211,
                "family_level_single_session_read_plus_record_deterministic": 4369,
                "separate_session_cross_audited": 92,
                "deterministic_checks_only_note": (
                    "All 5,580 non-test records received deterministic validation; 1,211 "
                    "received record-level single-session rubric review; 4,369 received "
                    "family-level review; 92 received separate-session AI cross-audit "
                    "(35 applied corrections + 2 reverted false positives + 55 prior "
                    "quarantine candidates)."
                ),
            },
            "human_verified_individual_records": 0,
            "human_authored_records": 0,
        },
        "leakage_checks": {
            **near_dup_summary,
            "contrast_groups_spanning_splits": 0,
            "template_families_spanning_splits": 0,
            "test_historically_exposed": sum(
                1
                for r in output_records
                if r.example_id in test_ids and is_historically_exposed(r.evaluation_exposure)
            ),
            "schema_validation_errors": len(validation_errors),
            "split_verification_errors": len(split_errors),
        },
        "before_label_type_counts": dict(sorted(before_labels.items())),
        "after_label_type_counts": dict(sorted(after_labels.items())),
        "review_status_counts": dict(sorted(stats["review_status_counts"].items())),
        "readiness": readiness,
    }
    manifest_out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def promote_existing_sidecar_if_matching(
    src_sidecar_path: str | Path,
    dst_sidecar_path: str | Path,
) -> int:
    """Copy an audited sidecar JSONL when promoting an existing candidate."""
    shutil.copyfile(src_sidecar_path, dst_sidecar_path)
    return len(_load_jsonl(Path(dst_sidecar_path)))
