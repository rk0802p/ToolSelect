"""Deterministic stratified group-aware dataset splitting and leakage checks.

Guarantees:
- Every ``group_id`` stays atomically inside exactly one split.
- Identical records, ratios, and seed produce byte-identical manifests and hashes.
- Explicit verification checks example overlap, group overlap, exact/normalized
  duplicate text crossing splits, catalog/dataset hash match, and tool/label
  coverage.
- Supports both holdout manifests (``train`` / ``dev`` / ``pilot_test`` now,
  ``train`` / ``dev`` / ``calibration`` / ``policy`` / ``test`` in Phase 5) and
  group-aware K-fold assignment for small-pilot cross-validation.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, LabelType, compute_dataset_hash
from toolselect.dedup import build_group_components, exact_text_key, normalize_text

SUPPORTED_SPLIT_MANIFEST_VERSION: Final[str] = "1.0.0"
SPLIT_ALGORITHM_NAME: Final[str] = "greedy_stratified_group_assignment_v1"
FIVE_WAY_SPLIT_ALGORITHM_NAME: Final[str] = "greedy_stratified_component_5way_v1"
FIVE_WAY_SPLIT_V2_ALGORITHM_NAME: Final[str] = "greedy_stratified_component_5way_v2"
KFOLD_ALGORITHM_NAME: Final[str] = "greedy_stratified_group_kfold_v1"

HISTORICAL_EXPOSURE_MARKERS: Final[tuple[str, ...]] = (
    "pilot_v0_1:",
    "phase4:",
    "pilot_test",
    "review_sample",
    "cv_train",
    "cv_dev",
    "diagnostic_eval",
    "exposed",
    "historical_eval",
)


def is_historically_exposed(tags: Sequence[str]) -> bool:
    """Return True if any exposure tag indicates prior training, CV, review, or eval use."""
    return any(marker in tag for tag in tags for marker in HISTORICAL_EXPOSURE_MARKERS)


def propagate_historical_exposure(
    records: Sequence[DatasetRecord],
    *,
    external_parent_exposures: Mapping[str, Sequence[str]] | None = None,
) -> list[DatasetRecord]:
    """Propagate ``evaluation_exposure`` transitively through ``parent_example_id`` lineage.

    Returns new immutable ``DatasetRecord`` copies sorted by ``example_id``.
    """
    by_id: dict[str, DatasetRecord] = {r.example_id: r for r in records}
    ext = external_parent_exposures or {}
    resolved: dict[str, tuple[str, ...]] = {}

    def _resolve(eid: str, visiting: set[str]) -> tuple[str, ...]:
        if eid in resolved:
            return resolved[eid]
        if eid in visiting:
            return tuple(sorted(set(by_id[eid].evaluation_exposure)))
        visiting.add(eid)
        rec = by_id[eid]
        tags: set[str] = set(rec.evaluation_exposure)
        parent_id = rec.parent_example_id
        if parent_id is not None:
            if parent_id in ext:
                tags.update(ext[parent_id])
            if parent_id in by_id:
                tags.update(_resolve(parent_id, visiting))
        visiting.remove(eid)
        out = tuple(sorted(tags))
        resolved[eid] = out
        return out

    result: list[DatasetRecord] = []
    for rec in sorted(records, key=lambda r: r.example_id):
        merged = _resolve(rec.example_id, set())
        if merged != rec.evaluation_exposure:
            result.append(rec.model_copy(update={"evaluation_exposure": merged}))
        else:
            result.append(rec)
    return result


DEFAULT_FIVE_WAY_RATIOS: Final[dict[str, float]] = {
    "train": 0.60,
    "dev": 0.10,
    "calibration": 0.10,
    "policy": 0.10,
    "test": 0.10,
}


class SplitError(ValueError):
    """Raised when splitting fails or a split manifest fails verification."""


class SplitRoleViolationError(PermissionError):
    """Raised when code attempts to misuse a protected evaluation split."""


class SplitRole(StrEnum):
    """Authoritative purpose of each dataset partition."""

    TRAIN = "train"
    DEV = "dev"
    CALIBRATION = "calibration"
    POLICY = "policy"
    TEST = "test"
    PILOT_TEST = "pilot_test"
    CHALLENGE = "challenge"


# Explicit split-role access policy enforced in code (not documentation alone).
ALLOWED_SPLITS_BY_OPERATION: Final[dict[str, frozenset[str]]] = {
    "fit_model": frozenset({SplitRole.TRAIN.value}),
    "fit_preprocessor": frozenset({SplitRole.TRAIN.value}),
    "model_selection": frozenset({SplitRole.DEV.value}),
    "error_analysis": frozenset({SplitRole.DEV.value}),
    "fit_calibration": frozenset({SplitRole.CALIBRATION.value}),
    "select_thresholds": frozenset({SplitRole.POLICY.value}),
    "final_evaluation": frozenset({SplitRole.TEST.value, SplitRole.PILOT_TEST.value}),
    "challenge_audit": frozenset({SplitRole.CHALLENGE.value}),
}


def guard_split_access(
    split_names: Sequence[str],
    operation: str,
    *,
    manifest_hash: str | None = None,
    allow_pilot_cv: bool = False,
    allow_final_eval: bool = False,
    allow_challenge_eval: bool = False,
    authorization_reason: str | None = None,
    access_log_path: str | Path | None = None,
) -> None:
    """Enforce split-role isolation and log authorized final/challenge evaluations.

    Raises:
        SplitRoleViolationError: If any requested split is prohibited for ``operation``
            or required explicit authorization is missing.
    """
    if operation not in ALLOWED_SPLITS_BY_OPERATION:
        raise SplitRoleViolationError(f"Unknown split operation {operation!r}.")
    allowed = set(ALLOWED_SPLITS_BY_OPERATION[operation])

    # Explicit Phase 4 pilot CV compatibility: train+dev pool ONLY, never protected splits.
    if allow_pilot_cv and operation in ("fit_model", "fit_preprocessor", "model_selection"):
        allowed = {SplitRole.TRAIN.value, SplitRole.DEV.value}

    requested = list(dict.fromkeys(split_names))
    if not requested:
        raise SplitRoleViolationError(f"Operation {operation!r} requested zero splits.")

    disallowed = [s for s in requested if s not in allowed]
    if disallowed:
        raise SplitRoleViolationError(
            f"Split-role violation: operation {operation!r} is NOT permitted on split(s) "
            f"{disallowed}. Allowed: {sorted(allowed)}."
        )

    if operation == "final_evaluation" and (
        not allow_final_eval or not (authorization_reason and authorization_reason.strip())
    ):
        raise SplitRoleViolationError(
            "Final evaluation on 'test'/'pilot_test' requires allow_final_eval=True and "
            "a non-empty authorization_reason."
        )
    if operation == "challenge_audit" and (
        not allow_challenge_eval or not (authorization_reason and authorization_reason.strip())
    ):
        raise SplitRoleViolationError(
            "Challenge audit requires allow_challenge_eval=True and a non-empty "
            "authorization_reason."
        )

    if access_log_path is not None and operation in ("final_evaluation", "challenge_audit"):
        log_path = Path(access_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "operation": operation,
            "splits": requested,
            "manifest_hash": manifest_hash,
            "authorization_reason": authorization_reason.strip() if authorization_reason else None,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")


class SplitManifest(BaseModel):
    """Immutable, versioned manifest mapping dataset IDs and groups to splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = SUPPORTED_SPLIT_MANIFEST_VERSION
    dataset_version: str
    dataset_hash: str
    catalog_id: str
    catalog_version: str
    catalog_hash: str
    algorithm: str
    seed: int = Field(ge=0)
    target_ratios: dict[str, float]
    split_example_ids: dict[str, tuple[str, ...]]
    split_group_ids: dict[str, tuple[str, ...]]
    summary: dict[str, Any] = Field(default_factory=dict)

    @field_validator("manifest_version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        if value != SUPPORTED_SPLIT_MANIFEST_VERSION:
            raise ValueError(
                f"Unsupported split manifest_version {value!r}; "
                f"expected {SUPPORTED_SPLIT_MANIFEST_VERSION!r}."
            )
        return value

    @model_validator(mode="after")
    def _check_ratio_sum_and_keys(self) -> SplitManifest:
        if set(self.target_ratios) != set(self.split_example_ids):
            raise ValueError("target_ratios keys must match split_example_ids keys.")
        if set(self.split_group_ids) != set(self.split_example_ids):
            raise ValueError("split_group_ids keys must match split_example_ids keys.")
        total = sum(self.target_ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"target_ratios must sum to 1.0, got {total:.6f}.")
        if any(r <= 0.0 for r in self.target_ratios.values()):
            raise ValueError("All target_ratios must be > 0.")
        return self

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "catalog_id": self.catalog_id,
            "catalog_version": self.catalog_version,
            "catalog_hash": self.catalog_hash,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "target_ratios": {k: round(self.target_ratios[k], 6) for k in self.target_ratios},
            "split_example_ids": {
                k: list(self.split_example_ids[k]) for k in self.split_example_ids
            },
            "split_group_ids": {k: list(self.split_group_ids[k]) for k in self.split_group_ids},
            "summary": self.summary,
        }

    def content_hash(self) -> str:
        payload = json.dumps(
            self.to_canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _group_strata(records: list[DatasetRecord]) -> tuple[Counter[str], Counter[str], Counter[str]]:
    label_counts = Counter(r.label_type.value for r in records)
    tool_counts = Counter(
        r.target_tool
        for r in records
        if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
        and r.target_tool is not None
    )
    domain_counts = Counter(r.domain for r in records)
    return label_counts, tool_counts, domain_counts


def _build_split_summary(
    records: list[DatasetRecord],
    catalog: ToolCatalog,
    target_ratios: dict[str, float],
    split_example_ids: dict[str, tuple[str, ...]],
    split_group_ids: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    by_id = {r.example_id: r for r in records}
    total = len(records)
    per_split: dict[str, Any] = {}
    missing_labels: dict[str, list[str]] = {}
    missing_tools: dict[str, list[str]] = {}

    all_labels = sorted({r.label_type.value for r in records})
    all_tools = list(catalog.tool_ids)

    for split_name in target_ratios:
        subset = [by_id[eid] for eid in split_example_ids[split_name]]
        actual_ratio = len(subset) / total if total else 0.0
        labels = Counter(r.label_type.value for r in subset)
        domains = Counter(r.domain for r in subset)
        tools = Counter(
            r.target_tool
            for r in subset
            if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
            and r.target_tool is not None
        )
        m_labels = [lbl for lbl in all_labels if labels.get(lbl, 0) == 0]
        m_tools = [tid for tid in all_tools if tools.get(tid, 0) == 0]
        if m_labels:
            missing_labels[split_name] = m_labels
        if m_tools:
            missing_tools[split_name] = m_tools

        per_split[split_name] = {
            "example_count": len(subset),
            "group_count": len(split_group_ids[split_name]),
            "target_ratio": round(target_ratios[split_name], 6),
            "actual_ratio": round(actual_ratio, 6),
            "ratio_delta": round(actual_ratio - target_ratios[split_name], 6),
            "label_type_counts": dict(sorted(labels.items())),
            "domain_counts": dict(sorted(domains.items())),
            "covered_tool_count": len(all_tools) - len(m_tools),
            "missing_tools": m_tools,
            "missing_labels": m_labels,
        }

    # Count intentional contrastive groups and template families that span splits
    contrast_to_splits: dict[str, set[str]] = defaultdict(set)
    template_to_splits: dict[str, set[str]] = defaultdict(set)
    id_to_split = {eid: sname for sname, eids in split_example_ids.items() for eid in eids}
    for rec in records:
        if rec.contrast_group_id:
            contrast_to_splits[rec.contrast_group_id].add(id_to_split[rec.example_id])
        if rec.template_family_id:
            template_to_splits[rec.template_family_id].add(id_to_split[rec.example_id])

    return {
        "total_examples": total,
        "total_groups": len({r.group_id for r in records}),
        "splits": per_split,
        "missing_labels_by_split": missing_labels,
        "missing_tools_by_split": missing_tools,
        "contrast_groups_total": len(contrast_to_splits),
        "contrast_groups_spanning_splits": sum(
            1 for splits in contrast_to_splits.values() if len(splits) > 1
        ),
        "template_families_total": len(template_to_splits),
        "template_families_spanning_splits": sum(
            1 for splits in template_to_splits.values() if len(splits) > 1
        ),
    }


def _assign_groups_greedy(
    records: list[DatasetRecord],
    split_names: list[str],
    target_ratios: dict[str, float],
    seed: int,
    *,
    unit_map: Mapping[str, str] | None = None,
    exclude_unit_splits: Mapping[str, frozenset[str]] | None = None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Deterministically assign atomic units (groups or components) to splits."""
    grouped: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        unit_id = unit_map[rec.example_id] if unit_map is not None else rec.group_id
        grouped[unit_id].append(rec)

    rng = random.Random(seed)
    unit_ids = sorted(grouped)
    rng.shuffle(unit_ids)

    total_examples = len(records)
    total_labels = Counter(r.label_type.value for r in records)
    total_tools = Counter(
        r.target_tool
        for r in records
        if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
        and r.target_tool is not None
    )
    total_domains = Counter(r.domain for r in records)

    # Sort constrained units first, then rarest-tool / largest units.
    def _group_priority(uid: str) -> tuple[int, int, int]:
        g_recs = grouped[uid]
        _, g_tools, _ = _group_strata(g_recs)
        excluded_count = (
            len(exclude_unit_splits.get(uid, frozenset())) if exclude_unit_splits else 0
        )
        min_tool_freq = min((total_tools[t] for t in g_tools), default=total_examples)
        return (-excluded_count, min_tool_freq, -len(g_recs))

    ordered_groups = sorted(unit_ids, key=_group_priority)

    split_totals = dict.fromkeys(split_names, 0)
    split_labels: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_tools: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_domains: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_eids: dict[str, list[str]] = {s: [] for s in split_names}
    split_gids: dict[str, set[str]] = {s: set() for s in split_names}

    for uid in ordered_groups:
        g_recs = grouped[uid]
        g_size = len(g_recs)
        g_labels, g_tools, g_domains = _group_strata(g_recs)
        banned = exclude_unit_splits.get(uid, frozenset()) if exclude_unit_splits else frozenset()
        candidate_splits = [s for s in split_names if s not in banned]
        if not candidate_splits:
            raise SplitError(f"Atomic unit {uid!r} is excluded from all splits {split_names}.")

        best_split = candidate_splits[0]
        best_cost = float("inf")

        for sname in candidate_splits:
            ratio = target_ratios[sname]
            # 1. Global size deviation delta
            target_n = total_examples * ratio
            cur_n = split_totals[sname]
            new_n = cur_n + g_size
            cost = (
                2.0 * (((new_n - target_n) ** 2) - ((cur_n - target_n) ** 2)) / max(target_n, 1.0)
            )

            # 2. Label-type distribution balance
            for lbl, cnt in g_labels.items():
                t_lbl = max(total_labels[lbl] * ratio, 0.5)
                c_lbl = split_labels[sname][lbl]
                n_lbl = c_lbl + cnt
                cost += 3.0 * (((n_lbl - t_lbl) ** 2) - ((c_lbl - t_lbl) ** 2)) / t_lbl
                if c_lbl == 0 and total_labels[lbl] >= len(split_names):
                    cost -= 4.0  # encourage every label in every split

            # 3. Per-tool coverage & balance (strongest bonus when split lacks tool)
            for tool, cnt in g_tools.items():
                t_tool = max(total_tools[tool] * ratio, 0.5)
                c_tool = split_tools[sname][tool]
                n_tool = c_tool + cnt
                cost += 6.0 * (((n_tool - t_tool) ** 2) - ((c_tool - t_tool) ** 2)) / t_tool
                if c_tool == 0 and total_tools[tool] >= len(split_names):
                    cost -= 12.0  # strongly ensure every tool appears in every split

            # 4. Domain balance
            for dom, cnt in g_domains.items():
                t_dom = max(total_domains[dom] * ratio, 0.5)
                c_dom = split_domains[sname][dom]
                n_dom = c_dom + cnt
                cost += 1.5 * (((n_dom - t_dom) ** 2) - ((c_dom - t_dom) ** 2)) / t_dom

            if cost < best_cost:
                best_cost = cost
                best_split = sname

        split_totals[best_split] += g_size
        split_labels[best_split].update(g_labels)
        split_tools[best_split].update(g_tools)
        split_domains[best_split].update(g_domains)
        split_gids[best_split].update(r.group_id for r in g_recs)
        split_eids[best_split].extend(r.example_id for r in g_recs)

    return (
        {s: tuple(sorted(split_eids[s])) for s in split_names},
        {s: tuple(sorted(split_gids[s])) for s in split_names},
    )


def create_group_splits(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
    *,
    target_ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> SplitManifest:
    """Create a deterministic stratified group-aware holdout split manifest."""
    if not records:
        raise SplitError("Cannot split an empty dataset.")
    ratios = (
        dict(target_ratios)
        if target_ratios is not None
        else {"train": 0.70, "dev": 0.15, "pilot_test": 0.15}
    )
    if len(ratios) < 2:
        raise SplitError("Splitting requires at least 2 named splits.")
    if any(r <= 0.0 for r in ratios.values()):
        raise SplitError("All split ratios must be positive.")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SplitError(f"Split ratios must sum to 1.0, got {sum(ratios.values()):.6f}.")

    ordered_records = sorted(records, key=lambda r: r.example_id)
    dataset_versions = {r.dataset_version for r in ordered_records}
    if len(dataset_versions) != 1:
        raise SplitError(f"Dataset must have one dataset_version, got {sorted(dataset_versions)}.")
    dataset_version = next(iter(dataset_versions))

    split_names = list(ratios)
    unique_groups = {r.group_id for r in ordered_records}
    if len(unique_groups) < len(split_names):
        raise SplitError(
            f"Dataset has only {len(unique_groups)} group(s), fewer than "
            f"{len(split_names)} requested splits."
        )

    split_eids, split_gids = _assign_groups_greedy(ordered_records, split_names, ratios, seed)
    summary = _build_split_summary(ordered_records, catalog, ratios, split_eids, split_gids)

    return SplitManifest(
        dataset_version=dataset_version,
        dataset_hash=compute_dataset_hash(ordered_records),
        catalog_id=catalog.catalog_id,
        catalog_version=catalog.catalog_version,
        catalog_hash=catalog.content_hash(),
        algorithm=SPLIT_ALGORITHM_NAME,
        seed=seed,
        target_ratios=ratios,
        split_example_ids=split_eids,
        split_group_ids=split_gids,
        summary=summary,
    )


def create_five_way_splits(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
    *,
    target_ratios: dict[str, float] | None = None,
    seed: int = 42,
    exclude_exposed_from_test: bool = True,
    include_template_families: bool = False,
    extra_pair_links: Sequence[tuple[str, str]] | None = None,
    algorithm_name: str | None = None,
) -> SplitManifest:
    """Create deterministic 5-way component-aware splits (train/dev/cal/policy/test).

    Unifies connected components over ``group_id``, ``contrast_group_id``,
    ``parent_example_id``, and (optionally) ``template_family_id`` and confirmed
    paraphrase/near-duplicate ``extra_pair_links`` so no related scenarios or
    contrastive pairs cross split boundaries. Records historically exposed in
    prior training, CV, diagnostics, review samples, or ``pilot_test`` (and any
    connected component containing them) are hard-excluded from ``test``.
    """
    if not records:
        raise SplitError("Cannot split an empty dataset.")
    ratios = dict(target_ratios) if target_ratios is not None else dict(DEFAULT_FIVE_WAY_RATIOS)
    expected_keys = {"train", "dev", "calibration", "policy", "test"}
    if set(ratios) != expected_keys:
        raise SplitError(
            f"Five-way splits require keys {sorted(expected_keys)}, got {sorted(ratios)}."
        )
    if any(r <= 0.0 for r in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SplitError("Five-way split ratios must be positive and sum to 1.0.")

    ordered_records = sorted(records, key=lambda r: r.example_id)
    dataset_versions = {r.dataset_version for r in ordered_records}
    if len(dataset_versions) != 1:
        raise SplitError(f"Dataset must have one dataset_version, got {sorted(dataset_versions)}.")
    dataset_version = next(iter(dataset_versions))

    comp_map = build_group_components(
        ordered_records,
        include_contrast_groups=True,
        include_parent_lineage=True,
        include_template_families=include_template_families,
        extra_pair_links=extra_pair_links,
    )
    exclude_map: dict[str, set[str]] = defaultdict(set)
    if exclude_exposed_from_test:
        for rec in ordered_records:
            if is_historically_exposed(rec.evaluation_exposure):
                exclude_map[comp_map[rec.example_id]].add("test")
    frozen_exclude = {k: frozenset(v) for k, v in exclude_map.items()}

    unique_components = set(comp_map.values())
    if len(unique_components) < 5:
        raise SplitError(
            f"Dataset has only {len(unique_components)} connected component(s) for 5 splits."
        )

    split_names = list(ratios)
    split_eids, split_gids = _assign_groups_greedy(
        ordered_records,
        split_names,
        ratios,
        seed,
        unit_map=comp_map,
        exclude_unit_splits=frozen_exclude,
    )
    summary = _build_split_summary(ordered_records, catalog, ratios, split_eids, split_gids)
    summary["connected_component_count"] = len(unique_components)
    summary["exposed_units_excluded_from_test"] = sum(
        1 for banned in frozen_exclude.values() if "test" in banned
    )
    summary["exposure_excluded_record_count"] = sum(
        1 for r in ordered_records if "test" in frozen_exclude.get(comp_map[r.example_id], ())
    )
    summary["test_exposed_record_count"] = sum(
        1
        for r in ordered_records
        if r.example_id in set(split_eids["test"])
        and is_historically_exposed(r.evaluation_exposure)
    )
    summary["include_template_families"] = include_template_families
    summary["extra_pair_links_count"] = len(extra_pair_links) if extra_pair_links else 0

    algo = algorithm_name or (
        FIVE_WAY_SPLIT_V2_ALGORITHM_NAME
        if (include_template_families or extra_pair_links)
        else FIVE_WAY_SPLIT_ALGORITHM_NAME
    )

    return SplitManifest(
        dataset_version=dataset_version,
        dataset_hash=compute_dataset_hash(ordered_records),
        catalog_id=catalog.catalog_id,
        catalog_version=catalog.catalog_version,
        catalog_hash=catalog.content_hash(),
        algorithm=algo,
        seed=seed,
        target_ratios=ratios,
        split_example_ids=split_eids,
        split_group_ids=split_gids,
        summary=summary,
    )


def load_verified_split_subset(
    records: Sequence[DatasetRecord],
    manifest: SplitManifest,
    catalog: ToolCatalog,
    split_name: str,
    operation: str,
    *,
    allow_pilot_cv: bool = False,
    allow_final_eval: bool = False,
    allow_challenge_eval: bool = False,
    authorization_reason: str | None = None,
    access_log_path: str | Path | None = None,
) -> list[DatasetRecord]:
    """Verify manifest integrity, enforce split role, and return split records."""
    guard_split_access(
        [split_name],
        operation,
        manifest_hash=manifest.content_hash(),
        allow_pilot_cv=allow_pilot_cv,
        allow_final_eval=allow_final_eval,
        allow_challenge_eval=allow_challenge_eval,
        authorization_reason=authorization_reason,
        access_log_path=access_log_path,
    )
    errors = verify_split_manifest(manifest, records, catalog)
    if errors:
        raise SplitError("Split manifest verification failed:\n  " + "\n  ".join(errors))
    if split_name not in manifest.split_example_ids:
        raise SplitError(f"Split {split_name!r} not present in manifest.")
    wanted = set(manifest.split_example_ids[split_name])
    return sorted((r for r in records if r.example_id in wanted), key=lambda r: r.example_id)


def assign_group_kfold(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    *,
    n_folds: int = 5,
    seed: int = 42,
    include_template_families: bool = False,
) -> dict[int, tuple[str, ...]]:
    """Assign records to ``n_folds`` deterministic group-aware folds."""
    if n_folds < 2:
        raise SplitError("n_folds must be >= 2.")
    ordered = sorted(records, key=lambda r: r.example_id)
    unit_map = (
        build_group_components(
            ordered,
            include_contrast_groups=True,
            include_parent_lineage=True,
            include_template_families=True,
        )
        if include_template_families
        else None
    )
    unique_units = set(unit_map.values()) if unit_map is not None else {r.group_id for r in ordered}
    if len(unique_units) < n_folds:
        raise SplitError(
            f"Dataset has only {len(unique_units)} atomic unit(s) for {n_folds} folds."
        )
    names = [f"fold_{i}" for i in range(n_folds)]
    ratios = dict.fromkeys(names, 1.0 / n_folds)
    split_eids, _ = _assign_groups_greedy(ordered, names, ratios, seed, unit_map=unit_map)
    return {i: split_eids[f"fold_{i}"] for i in range(n_folds)}


def verify_split_manifest(
    manifest: SplitManifest,
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
    *,
    require_no_missing_labels: bool = False,
    require_no_missing_tools: bool = False,
    check_contrastive_isolation: bool = False,
    check_exposure_isolation: bool = False,
    check_template_family_isolation: bool = False,
) -> list[str]:
    """Verify hash alignment, exhaustiveness, zero group/text leakage, and coverage."""
    errors: list[str] = []
    expected_dataset_hash = compute_dataset_hash(records)
    expected_catalog_hash = catalog.content_hash()

    if manifest.catalog_id != catalog.catalog_id:
        errors.append(
            f"catalog_id mismatch: manifest={manifest.catalog_id!r}, "
            f"catalog={catalog.catalog_id!r}."
        )
    if manifest.catalog_version != catalog.catalog_version:
        errors.append(
            f"catalog_version mismatch: manifest={manifest.catalog_version!r}, "
            f"catalog={catalog.catalog_version!r}."
        )
    if manifest.catalog_hash != expected_catalog_hash:
        errors.append("catalog_hash mismatch between manifest and loaded catalog.")
    if manifest.dataset_hash != expected_dataset_hash:
        errors.append("dataset_hash mismatch between manifest and loaded dataset.")

    by_id = {r.example_id: r for r in records}
    id_to_split: dict[str, str] = {}
    group_to_split: dict[str, str] = {}
    exact_to_split: dict[str, tuple[str, str]] = {}
    norm_to_split: dict[str, tuple[str, str]] = {}

    for split_name, eids in manifest.split_example_ids.items():
        declared_groups = set(manifest.split_group_ids[split_name])
        actual_groups: set[str] = set()
        for eid in eids:
            if eid not in by_id:
                errors.append(f"split {split_name!r}: references unknown example_id {eid!r}.")
                continue
            if eid in id_to_split:
                errors.append(
                    f"example_id leakage: {eid!r} appears in both "
                    f"{id_to_split[eid]!r} and {split_name!r}."
                )
                continue
            id_to_split[eid] = split_name
            rec = by_id[eid]
            actual_groups.add(rec.group_id)

            prev_g_split = group_to_split.get(rec.group_id)
            if prev_g_split is not None and prev_g_split != split_name:
                errors.append(
                    f"group_id leakage: {rec.group_id!r} crosses "
                    f"{prev_g_split!r} and {split_name!r}."
                )
            else:
                group_to_split[rec.group_id] = split_name

            ekey = exact_text_key(rec.text)
            prev_e = exact_to_split.get(ekey)
            if prev_e is not None and prev_e[0] != split_name:
                errors.append(
                    f"exact duplicate text crosses splits: {prev_e[1]!r} ({prev_e[0]}) and "
                    f"{eid!r} ({split_name})."
                )
            elif prev_e is None:
                exact_to_split[ekey] = (split_name, eid)

            nkey = normalize_text(rec.text)
            prev_n = norm_to_split.get(nkey)
            if prev_n is not None and prev_n[0] != split_name:
                errors.append(
                    f"normalized duplicate text crosses splits: {prev_n[1]!r} ({prev_n[0]}) and "
                    f"{eid!r} ({split_name})."
                )
            elif prev_n is None:
                norm_to_split[nkey] = (split_name, eid)

        if declared_groups != actual_groups:
            errors.append(
                f"split {split_name!r}: split_group_ids does not match groups of its examples."
            )

    missing_ids = sorted(set(by_id) - set(id_to_split))
    if missing_ids:
        errors.append(f"Unassigned example_ids missing from manifest: {missing_ids[:10]}.")

    if require_no_missing_labels:
        missing_labels = manifest.summary.get("missing_labels_by_split", {})
        if missing_labels:
            errors.append(f"Splits missing label_type(s): {missing_labels}.")

    if require_no_missing_tools:
        missing_tools = manifest.summary.get("missing_tools_by_split", {})
        if missing_tools:
            errors.append(f"Splits missing supported tool(s): {missing_tools}.")

    if check_contrastive_isolation:
        contrast_splits: dict[str, set[str]] = defaultdict(set)
        for rec in records:
            if rec.contrast_group_id and rec.example_id in id_to_split:
                contrast_splits[rec.contrast_group_id].add(id_to_split[rec.example_id])
        spanning = {cid: sorted(sp) for cid, sp in contrast_splits.items() if len(sp) > 1}
        if spanning:
            errors.append(
                f"Contrastive group(s) span multiple splits: {dict(sorted(spanning.items()))}."
            )

    if check_exposure_isolation and "test" in manifest.split_example_ids:
        test_ids = set(manifest.split_example_ids["test"])
        exposed_in_test = [
            r.example_id
            for r in records
            if r.example_id in test_ids and is_historically_exposed(r.evaluation_exposure)
        ]
        if exposed_in_test:
            errors.append(
                f"Historically exposed record(s) leaked into 'test' split: {exposed_in_test[:10]}."
            )

    if check_template_family_isolation:
        tf_splits: dict[str, set[str]] = defaultdict(set)
        for rec in records:
            if rec.template_family_id and rec.example_id in id_to_split:
                tf_splits[rec.template_family_id].add(id_to_split[rec.example_id])
        spanning_tf = {tf: sorted(sp) for tf, sp in tf_splits.items() if len(sp) > 1}
        if spanning_tf:
            sample = dict(sorted(spanning_tf.items())[:10])
            errors.append(
                f"Template family(s) span multiple splits ({len(spanning_tf)} total): {sample}."
            )

    return errors


def save_split_manifest(manifest: SplitManifest, path: str | Path) -> None:
    """Save a split manifest as deterministic pretty-printed UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest.to_canonical_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_split_manifest(path: str | Path) -> SplitManifest:
    """Load and validate a versioned split manifest JSON file."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise SplitError(f"Split manifest file not found: {manifest_path}")
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitError(f"Failed to read split manifest {manifest_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SplitError(f"Split manifest root must be a JSON object in {manifest_path}.")
    try:
        return SplitManifest.model_validate(parsed)
    except ValidationError as exc:
        raise SplitError(f"Split manifest validation failed for {manifest_path}:\n{exc}") from exc
