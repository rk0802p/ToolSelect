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
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord, LabelType, compute_dataset_hash
from toolselect.dedup import exact_text_key, normalize_text

SUPPORTED_SPLIT_MANIFEST_VERSION: Final[str] = "1.0.0"
SPLIT_ALGORITHM_NAME: Final[str] = "greedy_stratified_group_assignment_v1"
KFOLD_ALGORITHM_NAME: Final[str] = "greedy_stratified_group_kfold_v1"


class SplitError(ValueError):
    """Raised when splitting fails or a split manifest fails verification."""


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

    # Count intentional contrastive groups that span splits vs stay together
    contrast_to_splits: dict[str, set[str]] = defaultdict(set)
    id_to_split = {eid: sname for sname, eids in split_example_ids.items() for eid in eids}
    for rec in records:
        if rec.contrast_group_id:
            contrast_to_splits[rec.contrast_group_id].add(id_to_split[rec.example_id])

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
    }


def _assign_groups_greedy(
    records: list[DatasetRecord],
    split_names: list[str],
    target_ratios: dict[str, float],
    seed: int,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Deterministically assign groups to splits minimizing stratified deviation."""
    grouped: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.group_id].append(rec)

    rng = random.Random(seed)
    group_ids = sorted(grouped)
    rng.shuffle(group_ids)

    total_examples = len(records)
    total_labels = Counter(r.label_type.value for r in records)
    total_tools = Counter(
        r.target_tool
        for r in records
        if r.label_type in (LabelType.SINGLE_TOOL, LabelType.MISSING_ARGUMENTS)
        and r.target_tool is not None
    )
    total_domains = Counter(r.domain for r in records)

    # Sort rarest-tool / largest groups first while keeping seeded tie-break order.
    def _group_priority(gid: str) -> tuple[int, int]:
        g_recs = grouped[gid]
        _, g_tools, _ = _group_strata(g_recs)
        min_tool_freq = min((total_tools[t] for t in g_tools), default=total_examples)
        return (min_tool_freq, -len(g_recs))

    ordered_groups = sorted(group_ids, key=_group_priority)

    split_totals = dict.fromkeys(split_names, 0)
    split_labels: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_tools: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_domains: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    split_eids: dict[str, list[str]] = {s: [] for s in split_names}
    split_gids: dict[str, list[str]] = {s: [] for s in split_names}

    for gid in ordered_groups:
        g_recs = grouped[gid]
        g_size = len(g_recs)
        g_labels, g_tools, g_domains = _group_strata(g_recs)

        best_split = split_names[0]
        best_cost = float("inf")

        for sname in split_names:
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
        split_gids[best_split].append(gid)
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


def assign_group_kfold(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[int, tuple[str, ...]]:
    """Assign records to ``n_folds`` deterministic group-aware folds."""
    if n_folds < 2:
        raise SplitError("n_folds must be >= 2.")
    ordered = sorted(records, key=lambda r: r.example_id)
    unique_groups = {r.group_id for r in ordered}
    if len(unique_groups) < n_folds:
        raise SplitError(f"Dataset has only {len(unique_groups)} group(s) for {n_folds} folds.")
    names = [f"fold_{i}" for i in range(n_folds)]
    ratios = dict.fromkeys(names, 1.0 / n_folds)
    split_eids, _ = _assign_groups_greedy(ordered, names, ratios, seed)
    return {i: split_eids[f"fold_{i}"] for i in range(n_folds)}


def verify_split_manifest(
    manifest: SplitManifest,
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    catalog: ToolCatalog,
    *,
    require_no_missing_labels: bool = False,
    require_no_missing_tools: bool = False,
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
