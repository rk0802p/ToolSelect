"""Command-line interface for ToolSelect (Phases 1-8 on frozen dataset-v1.3-draft).

Only real, implemented commands are exposed here. OOD, retrieval, sandbox, API,
and ONNX model export commands will be added in their respective phases.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from toolselect import __version__
from toolselect.catalog import (
    AvailabilityStatus,
    CatalogError,
    ConfirmationPolicy,
    RiskLevel,
    ToolCatalog,
    ToolOperation,
    load_catalog,
    resolve_default_catalog_path,
)
from toolselect.challenge import (
    ChallengeError,
    export_contributor_brief,
    load_challenge_jsonl,
    validate_challenge_dataset,
)
from toolselect.config import ConfigError, load_config
from toolselect.dataset import (
    DatasetError,
    compute_dataset_hash,
    compute_dataset_stats,
    compute_readiness_summary,
    load_and_validate_dataset,
)
from toolselect.dataset_builder import run_build_and_save
from toolselect.dedup import (
    audit_catalog_overlap,
    audit_dataset_overlap,
    audit_duplicates,
    sweep_near_duplicate_thresholds,
)
from toolselect.embeddings import (
    DEFAULT_EMBEDDING_CONFIG_PATH,
    EncoderError,
    FrozenMiniLMEncoder,
    benchmark_encoder,
    compute_illustrative_similarity_checks,
    get_embedding_dependency_versions,
    load_embedding_config,
    resolve_model_artifacts,
)
from toolselect.experiments import (
    benchmark_router,
    load_experiment_suite_config,
    load_experiments,
    load_model_artifact,
    run_cv_experiment,
)
from toolselect.feature_cache import (
    FeatureCacheError,
    default_cache_dir_name,
    enforce_split_policy,
    extract_and_cache_split_embeddings,
    validate_feature_cache,
)
from toolselect.logging_utils import VALID_LOG_LEVELS, configure_logging
from toolselect.review import (
    ReviewError,
    compute_cohens_kappa,
    convert_review_csv_to_batch,
    export_human_review_pack,
    export_review_batch,
    import_review_batch_with_report,
    load_review_ledger,
)
from toolselect.splits import (
    SplitError,
    create_five_way_splits,
    create_group_splits,
    load_split_manifest,
    save_split_manifest,
    verify_split_manifest,
)

DEFAULT_CONFIG_PATH = Path("configs/project.yaml")
DEFAULT_DATASET_BUILD_CONFIG_PATH = Path("configs/dataset_v1.yaml")

# Current authoritative defaults (Phase 5.4 frozen provisional v1.3 + catalog v2)
DEFAULT_BASELINE_CONFIG_PATH = Path("configs/baselines_v1_3.yaml")
DEFAULT_DATASET_PATH = Path("data/v1_3_draft/dataset_v1_3_draft.jsonl")
DEFAULT_SPLIT_MANIFEST_PATH = Path("data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json")
DEFAULT_REVIEW_BATCH_DIR = Path("data/v1_3_draft/review_batches")
DEFAULT_REVIEW_LEDGER_PATH = Path("data/v1_3_draft/review_ledger.jsonl")
DEFAULT_EXPERIMENTS_DIR = Path("artifacts/experiments_v1_3")
DEFAULT_EMBEDDINGS_DIR = Path("artifacts/embeddings")

# Preserved historical artifact paths (explicitly separated from current defaults)
DEFAULT_HISTORICAL_PILOT_DATASET_PATH = Path("data/pilot/pilot_v0_1.jsonl")
DEFAULT_HISTORICAL_PILOT_SPLIT_PATH = Path("data/pilot/splits/pilot_v0_1_seed42.json")
DEFAULT_HISTORICAL_V1_0_DATASET_PATH = Path("data/v1_draft/dataset_v1_0_draft.jsonl")
DEFAULT_HISTORICAL_V1_0_SPLIT_PATH = Path(
    "data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json"
)
DEFAULT_HISTORICAL_V1_1_BASELINE_CONFIG_PATH = Path("configs/baselines_v1_1.yaml")
DEFAULT_HISTORICAL_V1_1_DATASET_PATH = Path("data/v1_1_draft/dataset_v1_1_draft.jsonl")
DEFAULT_HISTORICAL_V1_1_SPLIT_PATH = Path(
    "data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json"
)
DEFAULT_HISTORICAL_V1_1_REVIEW_BATCH_PATH = Path(
    "data/v1_1_draft/review_batches/v1_1_dev_batch_01.json"
)
DEFAULT_HISTORICAL_V1_1_EXPERIMENTS_DIR = Path("artifacts/experiments_v1_1")
DEFAULT_HISTORICAL_V1_2_BASELINE_CONFIG_PATH = Path("configs/baselines_v1_2.yaml")
DEFAULT_HISTORICAL_V1_2_DATASET_PATH = Path("data/v1_2_draft/dataset_v1_2_draft.jsonl")
DEFAULT_HISTORICAL_V1_2_SPLIT_PATH = Path(
    "data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json"
)
DEFAULT_HISTORICAL_V1_2_EXPERIMENTS_DIR = Path("artifacts/experiments_v1_2")
DEFAULT_HISTORICAL_PILOT_EXPERIMENTS_DIR = Path("artifacts/experiments")

# Backward-compatible aliases (prefer explicit constants above)
DEFAULT_SPLIT_OUTPUT_PATH = DEFAULT_HISTORICAL_PILOT_SPLIT_PATH
DEFAULT_V1_DATASET_PATH = DEFAULT_DATASET_PATH
DEFAULT_V1_SPLIT_PATH = DEFAULT_SPLIT_MANIFEST_PATH


@contextmanager
def _load_cli_catalog(catalog_arg: str | None) -> Iterator[tuple[ToolCatalog, str, str]]:
    """Load either an explicit --catalog path or the default/bundled catalog."""
    if catalog_arg is not None:
        cpath = Path(catalog_arg)
        yield load_catalog(cpath), str(cpath), "explicit_path"
        return
    with resolve_default_catalog_path() as (resolved_path, source_label):
        yield load_catalog(resolved_path), str(resolved_path), source_label


def _verify_dataset_split_catalog_alignment(
    records: Sequence[Any],
    split_manifest: Any,
    catalog: ToolCatalog,
) -> tuple[str, str]:
    """Fail loudly if dataset, split manifest, and catalog versions/hashes diverge."""
    versions = sorted({r.dataset_version for r in records})
    if len(versions) != 1:
        raise SplitError(f"Dataset must have exactly one dataset_version, got {versions}.")
    ds_version = versions[0]
    ds_hash = compute_dataset_hash(list(records))
    if split_manifest.dataset_version != ds_version:
        raise SplitError(
            f"Version mismatch between dataset ({ds_version!r}) and split manifest "
            f"({split_manifest.dataset_version!r}). Refusing to mix artifacts."
        )
    if split_manifest.dataset_hash != ds_hash:
        raise SplitError(
            f"Dataset hash mismatch against split manifest: dataset={ds_hash}, "
            f"split_manifest={split_manifest.dataset_hash}. Refusing to mix artifacts."
        )
    if (
        split_manifest.catalog_id != catalog.catalog_id
        or split_manifest.catalog_version != catalog.catalog_version
        or split_manifest.catalog_hash != catalog.content_hash()
    ):
        raise SplitError(
            f"Catalog mismatch against split manifest: catalog={catalog.catalog_id} "
            f"v{catalog.catalog_version} ({catalog.content_hash()[:12]}...), "
            f"split_manifest={split_manifest.catalog_id} v{split_manifest.catalog_version} "
            f"({split_manifest.catalog_hash[:12]}...)."
        )
    return ds_version, ds_hash


def collect_runtime_info() -> dict[str, Any]:
    """Gather lightweight, non-sensitive local environment information."""
    return {
        "package": "toolselect",
        "version": __version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "current_catalog": "catalog/tools_v2.json",
        "current_dataset": (
            "dataset-v1.3-draft (frozen provisional, autonomous verification closed)"
        ),
        "current_split_manifest": "data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json",
        "current_baselines_config": "configs/baselines_v1_3.yaml",
        "current_embeddings_config": "configs/embeddings_minilm_l6_v2.yaml",
        "phase_status": (
            "Phases 0-15 complete on frozen dataset-v1.3-draft + catalog/tools_v2.json "
            "(autonomous dataset verification closed; human verification optional future "
            "enhancement; retrieval, extraction, synthetic SQLite sandbox, FastAPI service, "
            "ONNX/pruning optimization, and frozen final evaluation complete)"
        ),
    }


def _cmd_info(args: argparse.Namespace) -> int:
    info = collect_runtime_info()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"ToolSelect v{info['version']}")
        print(f"Status:   {info['phase_status']}")
        print(f"Python:   {info['python_implementation']} {info['python_version']}")
        print(f"Platform: {info['platform']} ({info['machine']})")
        print(f"CPUs:     {info['cpu_count_logical']} logical")
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    config_path = Path(args.config)
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "status": "valid",
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Configuration valid: {config_path}")
        print(f"Project:  {config.project.name} ({config.project.stage})")
        print(f"Device:   {config.runtime.device} | Threads: {config.runtime.num_threads}")
        print(
            f"Seed:     {config.runtime.seed} | Dry-run default: {config.runtime.dry_run_default}"
        )
        print(
            f"Paths:    catalog={config.paths.catalog_file}, "
            f"pilot_dataset={config.paths.pilot_dataset_file}, "
            f"artifacts={config.paths.artifacts_dir}"
        )
    return 0


def _cmd_validate_catalog(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, display_path, source_label):
            digest = catalog.content_hash()
            payload = {
                "status": "valid",
                "catalog_path": display_path,
                "catalog_source": source_label,
                "catalog_id": catalog.catalog_id,
                "catalog_version": catalog.catalog_version,
                "schema_version": catalog.schema_version,
                "tool_count": len(catalog.tools),
                "domain_counts": catalog.domain_counts(),
                "risk_counts": catalog.risk_counts(),
                "content_hash": digest,
            }
    except CatalogError as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Catalog valid: {payload['catalog_path']} ({payload['catalog_source']})")
        print(f"Catalog ID:      {payload['catalog_id']} v{payload['catalog_version']}")
        print(f"Schema version:  {payload['schema_version']}")
        print(
            f"Tools:           {payload['tool_count']} across "
            f"{len(payload['domain_counts'])} domains"
        )
        print(
            f"Domains:         {', '.join(f'{k}={v}' for k, v in payload['domain_counts'].items())}"
        )
        print(
            f"Risk tiers:      {', '.join(f'{k}={v}' for k, v in payload['risk_counts'].items())}"
        )
        print(f"SHA-256 hash:    {payload['content_hash']}")
    return 0


def _cmd_list_tools(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            tools = catalog.filter_tools(
                domain=args.domain,
                risk_level=args.risk,
                availability=args.availability,
                operation=args.operation,
                confirmation_policy=args.confirmation,
                permission=args.permission,
            )
    except (CatalogError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        payload = [
            {
                "tool_id": tool.tool_id,
                "name": tool.name,
                "domain": tool.domain,
                "operation": tool.operation.value,
                "risk_level": tool.risk_level.value,
                "confirmation_policy": tool.confirmation_policy.value,
                "availability": tool.availability.value,
                "version": tool.version,
                "required_permissions": list(tool.required_permissions),
            }
            for tool in tools
        ]
        print(json.dumps(payload, indent=2))
    else:
        if not tools:
            print("No tools matched the specified filters.")
            return 0
        print(f"{'TOOL ID':<34} {'RISK':<7} {'OP':<6} {'CONFIRM':<9} {'STATUS':<10} NAME")
        for tool in tools:
            print(
                f"{tool.tool_id:<34} {tool.risk_level.value:<7} {tool.operation.value:<6} "
                f"{tool.confirmation_policy.value:<9} {tool.availability.value:<10} {tool.name}"
            )
    return 0


def _cmd_show_tool(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            tool = catalog.get_tool(args.tool_id)
    except (CatalogError, KeyError) as exc:
        logger.error("%s", exc)
        return 1

    if args.mcp:
        print(json.dumps(tool.to_mcp_tool(), indent=2))
    elif args.json:
        print(json.dumps(tool.to_canonical_dict(), indent=2))
    else:
        print(f"{tool.tool_id} — {tool.name} (v{tool.version})")
        print(f"Domain:       {tool.domain}")
        print(
            f"Policy:       op={tool.operation.value} | risk={tool.risk_level.value} | "
            f"confirm={tool.confirmation_policy.value} | status={tool.availability.value}"
        )
        print(f"Permissions:  {', '.join(tool.required_permissions)}")
        print(f"Description:  {tool.description}")
        print(f"Required:     {', '.join(tool.required_parameters) or '(none)'}")
        print(f"Optional:     {', '.join(tool.optional_parameters) or '(none)'}")
        print(f"Confused w/:  {', '.join(tool.confused_with) or '(none)'}")
        print("Capabilities:")
        for item in tool.capabilities:
            print(f"  - {item}")
        print("Limitations:")
        for item in tool.limitations:
            print(f"  - {item}")
    return 0


def _cmd_validate_dataset(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    dataset_path = Path(args.dataset)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, catalog_path, _):
            records = load_and_validate_dataset(
                dataset_path,
                catalog,
                expected_dataset_version=args.expected_version,
                require_all_tools_covered=args.require_all_tools,
            )
            stats = compute_dataset_stats(records, catalog)
    except (CatalogError, DatasetError) as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "status": "valid",
        "dataset_path": str(dataset_path),
        "catalog_path": catalog_path,
        "catalog_version": catalog.catalog_version,
        "dataset_versions": stats["dataset_versions"],
        "dataset_hash": stats["dataset_hash"],
        "catalog_hash": stats["catalog_hash"],
        "record_count": stats["record_count"],
        "covered_tool_count": stats["covered_tool_count"],
        "label_type_counts": stats["label_type_counts"],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Dataset valid: {dataset_path}")
        print(f"Versions:        {', '.join(stats['dataset_versions'])}")
        print(f"Catalog:         {catalog.catalog_id} v{catalog.catalog_version} ({catalog_path})")
        print(f"Records:         {stats['record_count']} ({stats['unique_group_count']} groups)")
        print(f"Tools covered:   {stats['covered_tool_count']}/{len(catalog.tools)}")
        print(
            "Labels:          "
            + ", ".join(f"{k}={v}" for k, v in stats["label_type_counts"].items())
        )
        print(f"Dataset SHA-256: {stats['dataset_hash']}")
        print(f"Catalog SHA-256: {stats['catalog_hash']}")
    return 0


def _cmd_dataset_stats(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    dataset_path = Path(args.dataset)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(dataset_path, catalog)
            stats = compute_dataset_stats(records, catalog)
            if args.readiness:
                stats["readiness"] = compute_readiness_summary(records, catalog)
            if args.splits:
                manifest = load_split_manifest(args.splits)
                split_errors = verify_split_manifest(manifest, records, catalog)
                if split_errors:
                    raise SplitError(
                        "Split manifest verification failed:\n  " + "\n  ".join(split_errors)
                    )
                stats["split_manifest_hash"] = manifest.content_hash()
                stats["split_summary"] = manifest.summary
    except (CatalogError, DatasetError, SplitError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(f"Dataset Stats: {dataset_path}")
        print(f"Records:       {stats['record_count']} | Groups: {stats['unique_group_count']}")
        print(
            f"Supported:     {stats['supported_tool_examples']} | "
            f"Tools: {stats['covered_tool_count']}/30"
        )
        print(
            f"Labels:        {', '.join(f'{k}={v}' for k, v in stats['label_type_counts'].items())}"
        )
        print(f"Domains:       {', '.join(f'{k}={v}' for k, v in stats['domain_counts'].items())}")
        print(
            f"Difficulty:    {', '.join(f'{k}={v}' for k, v in stats['difficulty_counts'].items())}"
        )
        print(f"Provenance:    {', '.join(f'{k}={v}' for k, v in stats['source_counts'].items())}")
        review_str = ", ".join(f"{k}={v}" for k, v in stats["review_status_counts"].items())
        print(f"Review state:  {review_str}")
        wl = stats["word_length"]
        print(
            f"Word lengths:  min={wl['min']} med={wl['median']} "
            f"mean={wl['mean']} p95={wl['p95']} max={wl['max']}"
        )
        print(f"Dataset hash:  {stats['dataset_hash']}")
        if "readiness" in stats:
            rr = stats["readiness"]["routing_readiness"]
            ar = stats["readiness"]["argument_extraction_readiness"]
            print(
                f"Routing ready: {rr['status']} (supported={rr['supported_records']}, "
                f"reviewed={rr['human_reviewed_records']}, "
                f"needs_review={rr['needs_review_records']})"
            )
            print(
                f"Arg readiness: complete={ar['complete']} partial={ar['partial_args']} "
                f"unannotated={ar['unannotated_args']} n/a={ar['not_applicable']} "
                f"schema_errors={ar['argument_schema_error_count']}"
            )
        if "split_summary" in stats:
            print(f"Split hash:    {stats['split_manifest_hash']}")
            for sname, sinfo in stats["split_summary"]["splits"].items():
                print(
                    f"  {sname:<10} n={sinfo['example_count']:>3} "
                    f"({sinfo['actual_ratio']:.4f}, delta={sinfo['ratio_delta']:+.4f}) "
                    f"groups={sinfo['group_count']:>3} tools={sinfo['covered_tool_count']}/30"
                )
    return 0


def _cmd_audit_dataset(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    dataset_path = Path(args.dataset)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(dataset_path, catalog)
            report = audit_duplicates(
                records,
                ngram_size=args.ngram_size,
                near_dup_threshold=args.near_dup_threshold,
                high_sim_threshold=args.high_sim_threshold,
                template_min_size=args.template_min_size,
            )
    except (CatalogError, DatasetError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    payload = report.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Duplicate Audit: {dataset_path} ({report.record_count} records)")
        print(
            f"Settings:        ngram={report.ngram_size} near_thr={report.near_dup_threshold} "
            f"high_thr={report.high_sim_threshold} template_min={report.template_min_size}"
        )
        print(f"Pairs scored:    {report.candidate_pairs_scored}")
        print(f"Blocking issues: {report.has_blocking_issues}")
        print(f"Exact dups:      {payload['exact_duplicate_count']}")
        print(f"Norm dups:       {payload['normalized_duplicate_count']}")
        print(f"Same-grp near:   {payload['near_duplicate_same_group_count']}")
        print(f"Contrast pairs:  {payload['intentional_contrastive_pair_count']}")
        print(f"Review (same):   {payload['review_cross_group_same_label_count']}")
        print(f"Review (diff):   {payload['review_cross_group_conflicting_label_count']}")
        print(f"Templates:       {payload['template_cluster_count']}")

    return 1 if report.has_blocking_issues else 0


def _cmd_split_dataset(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    dataset_path = Path(args.dataset)
    output_path = Path(args.output)
    strict = bool(args.strict)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(dataset_path, catalog)
            if args.verify_only:
                manifest = load_split_manifest(output_path)
            else:
                manifest = create_group_splits(
                    records,
                    catalog,
                    target_ratios={
                        "train": args.train_ratio,
                        "dev": args.dev_ratio,
                        "pilot_test": args.test_ratio,
                    },
                    seed=args.seed,
                )
            errors = verify_split_manifest(
                manifest,
                records,
                catalog,
                require_no_missing_labels=args.require_full_coverage or strict,
                require_no_missing_tools=args.require_full_coverage or strict,
                check_contrastive_isolation=strict,
                check_exposure_isolation=strict,
                check_template_family_isolation=strict,
            )
            if errors:
                logger.error("Split verification failed:\n  %s", "\n  ".join(errors))
                return 1
            if not args.verify_only:
                save_split_manifest(manifest, output_path)
    except (CatalogError, DatasetError, SplitError) as exc:
        logger.error("%s", exc)
        return 1

    contrast_spanning = manifest.summary.get("contrast_groups_spanning_splits", 0)
    tf_spanning = manifest.summary.get("template_families_spanning_splits", 0)
    checks_skipped = (
        []
        if strict
        else [
            "contrastive_isolation",
            "exposure_isolation",
            "template_family_isolation",
        ]
    )
    payload = {
        "status": "verified" if args.verify_only else "written",
        "verification_mode": "strict" if strict else "basic_legacy_group_only",
        "checks_skipped": checks_skipped,
        "dataset_version": manifest.dataset_version,
        "catalog_version": manifest.catalog_version,
        "manifest_path": str(output_path),
        "manifest_hash": manifest.content_hash(),
        "seed": manifest.seed,
        "algorithm": manifest.algorithm,
        "contrast_groups_spanning_splits": contrast_spanning,
        "template_families_spanning_splits": tf_spanning,
        "summary": manifest.summary,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        verb = "Verified" if args.verify_only else "Wrote"
        print(
            f"{verb} split manifest ({payload['verification_mode']}): {output_path} "
            f"[dataset={manifest.dataset_version}, catalog={manifest.catalog_version}]"
        )
        print(f"Algorithm:     {manifest.algorithm} (seed={manifest.seed})")
        print(f"Manifest hash: {payload['manifest_hash']}")
        if checks_skipped:
            print(
                f"NOTE: Basic check skipped {checks_skipped}. "
                f"Summary reports contrast_groups_spanning_splits={contrast_spanning}, "
                f"template_families_spanning_splits={tf_spanning}. Pass --strict for full audit."
            )
        for sname, sinfo in manifest.summary["splits"].items():
            print(
                f"  {sname:<10} n={sinfo['example_count']:>3} "
                f"({sinfo['actual_ratio']:.4f}, delta={sinfo['ratio_delta']:+.4f}) "
                f"groups={sinfo['group_count']:>3} tools={sinfo['covered_tool_count']}/30 "
                f"missing_tools={sinfo['missing_tools']} missing_labels={sinfo['missing_labels']}"
            )
    return 0


def _cmd_train_baselines(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        suite = load_experiment_suite_config(args.config)
        n_folds = args.n_folds if args.n_folds is not None else suite.n_folds
        seed = args.seed if args.seed is not None else suite.seed
        num_threads = args.threads if args.threads is not None else suite.num_threads
        output_dir = Path(args.output_dir)
        selected_names = set(args.model) if args.model else None

        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            manifest = load_split_manifest(args.splits)
            split_errors = verify_split_manifest(manifest, records, catalog)
            if split_errors:
                raise SplitError(
                    "Split manifest verification failed:\n  " + "\n  ".join(split_errors)
                )

            runs: list[dict[str, Any]] = []
            if suite.include_keyword_baseline and (
                selected_names is None or "keyword_rules" in selected_names
            ):
                logger.info(
                    "Running Model 0: keyword_rules (%d-fold CV, sealed=%s)",
                    n_folds,
                    list(suite.sealed_splits),
                )
                runs.append(
                    run_cv_experiment(
                        experiment_id=f"{suite.suite_name}__keyword_rules",
                        model_name="keyword_rules",
                        model_family="keyword_rules",
                        model_config=None,
                        records=records,
                        catalog=catalog,
                        split_manifest=manifest,
                        include_splits=suite.include_splits,
                        eval_split=suite.eval_split,
                        sealed_splits=suite.sealed_splits,
                        include_needs_review=suite.include_needs_review,
                        use_template_aware_kfold=suite.use_template_aware_kfold,
                        n_folds=n_folds,
                        seed=seed,
                        num_threads=num_threads,
                        top_k=suite.top_k,
                        output_dir=output_dir,
                        save_artifact=False,
                        run_benchmark=not args.skip_benchmark,
                    )
                )

            for mcfg in suite.models:
                if selected_names is not None and mcfg.name not in selected_names:
                    continue
                logger.info(
                    "Running %s (%s, %d-fold CV)",
                    mcfg.name,
                    mcfg.model_family,
                    n_folds,
                )
                runs.append(
                    run_cv_experiment(
                        experiment_id=f"{suite.suite_name}__{mcfg.name}",
                        model_name=mcfg.name,
                        model_family=mcfg.model_family,
                        model_config=mcfg,
                        records=records,
                        catalog=catalog,
                        split_manifest=manifest,
                        include_splits=suite.include_splits,
                        eval_split=suite.eval_split,
                        sealed_splits=suite.sealed_splits,
                        include_needs_review=suite.include_needs_review,
                        use_template_aware_kfold=suite.use_template_aware_kfold,
                        n_folds=n_folds,
                        seed=seed,
                        num_threads=num_threads,
                        top_k=suite.top_k,
                        output_dir=output_dir,
                        save_artifact=not args.no_save_artifacts,
                        run_benchmark=not args.skip_benchmark,
                    )
                )

            if not runs:
                logger.error("No models matched --model filter.")
                return 1
    except (CatalogError, DatasetError, SplitError, ValueError, ImportError) as exc:
        logger.error("%s", exc)
        return 1

    rows = [
        {
            "experiment_id": r["experiment_id"],
            "model_name": r["model_name"],
            "model_family": r["model_family"],
            "score_kind": r["score_kind"],
            "dataset_version": r["dataset"]["version"],
            "catalog_version": r["catalog"]["version"],
            "oof_macro_f1": r["oof_metrics"]["macro_f1"],
            "oof_accuracy": r["oof_metrics"]["accuracy"],
            "cv_macro_f1_mean": r["fold_summary"]["metrics"]["macro_f1"]["mean"],
            "cv_macro_f1_std": r["fold_summary"]["metrics"]["macro_f1"]["std"],
            "dev_macro_f1": r["dev_metrics"]["macro_f1"] if r.get("dev_metrics") else None,
            "recall_at_3": r["oof_metrics"]["top_k_recall"]["recall_at_3"],
            "mrr": r["oof_metrics"]["mrr"],
            "conv_warnings": r["convergence_warnings_total"],
            "warm_p50_ms": r["benchmark"]["latency_ms"]["p50"] if r.get("benchmark") else None,
        }
        for r in runs
    ]
    rows.sort(
        key=lambda item: (
            -(item["dev_macro_f1"] if item["dev_macro_f1"] is not None else item["oof_macro_f1"]),
            -item["oof_macro_f1"],
            item["model_name"],
        )
    )

    if args.json:
        print(json.dumps({"experiments_dir": str(output_dir), "results": rows}, indent=2))
    else:
        print(
            f"Completed {len(runs)} provisional baseline experiment(s) "
            f"[dataset={rows[0]['dataset_version']}, catalog={rows[0]['catalog_version']}, "
            f"sealed={list(suite.sealed_splits)}] -> {output_dir}"
        )
        print(
            f"{'MODEL':<24} {'FAMILY':<20} {'OOF F1':>7} {'DEV F1':>7} {'CV F1±STD':>14} "
            f"{'R@3':>7} {'MRR':>7} {'WARN':>4} {'P50ms':>7}"
        )
        for row in rows:
            p50 = f"{row['warm_p50_ms']:.3f}" if row["warm_p50_ms"] is not None else "-"
            df1 = f"{row['dev_macro_f1']:.4f}" if row["dev_macro_f1"] is not None else "-"
            print(
                f"{row['model_name']:<24} {row['model_family']:<20} "
                f"{row['oof_macro_f1']:>7.4f} {df1:>7} "
                f"{row['cv_macro_f1_mean']:>6.4f}±{row['cv_macro_f1_std']:<6.4f} "
                f"{row['recall_at_3']:>7.4f} {row['mrr']:>7.4f} "
                f"{row['conv_warnings']:>4} {p50:>7}"
            )
    return 0


def _cmd_compare_experiments(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    exps = load_experiments(args.experiments_dir)
    if not exps:
        logger.error("No experiment.json files found in %s", args.experiments_dir)
        return 1
    rows = [
        {
            "experiment_id": r["experiment_id"],
            "model_name": r["model_name"],
            "model_family": r["model_family"],
            "score_kind": r["score_kind"],
            "n_oof": r["oof_metrics"]["n_samples"],
            "oof_macro_f1": r["oof_metrics"]["macro_f1"],
            "cv_macro_f1_mean": r["fold_summary"]["metrics"]["macro_f1"]["mean"],
            "cv_macro_f1_std": r["fold_summary"]["metrics"]["macro_f1"]["std"],
            "oof_accuracy": r["oof_metrics"]["accuracy"],
            "recall_at_3": r["oof_metrics"]["top_k_recall"]["recall_at_3"],
            "recall_at_5": r["oof_metrics"]["top_k_recall"]["recall_at_5"],
            "mrr": r["oof_metrics"]["mrr"],
            "vocab_size": r.get("model_dimensions", {}).get("vocabulary_size", 0),
            "artifact_bytes": r["artifact"]["artifact_bytes"] if r.get("artifact") else None,
            "warm_p50_ms": r["benchmark"]["latency_ms"]["p50"] if r.get("benchmark") else None,
            "warm_p95_ms": r["benchmark"]["latency_ms"]["p95"] if r.get("benchmark") else None,
            "conv_warnings": r["convergence_warnings_total"],
        }
        for r in exps
    ]
    rows.sort(key=lambda item: (-item["oof_macro_f1"], -item["mrr"], item["model_name"]))
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"Compared {len(rows)} experiment(s) from {args.experiments_dir}:")
        print(
            f"{'MODEL':<24} {'FAMILY':<20} {'F1':>7} {'CV MEAN±STD':>14} "
            f"{'R@3':>7} {'R@5':>7} {'MRR':>7} {'VOCAB':>6} {'KB':>7} {'P50ms':>7}"
        )
        for row in rows:
            kb = f"{row['artifact_bytes'] / 1024:.1f}" if row["artifact_bytes"] else "-"
            p50 = f"{row['warm_p50_ms']:.3f}" if row["warm_p50_ms"] is not None else "-"
            print(
                f"{row['model_name']:<24} {row['model_family']:<20} "
                f"{row['oof_macro_f1']:>7.4f} "
                f"{row['cv_macro_f1_mean']:>6.4f}±{row['cv_macro_f1_std']:<6.4f} "
                f"{row['recall_at_3']:>7.4f} {row['recall_at_5']:>7.4f} "
                f"{row['mrr']:>7.4f} {row['vocab_size']:>6} {kb:>7} {p50:>7}"
            )
    return 0


def _cmd_evaluate_baselines(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    exp_path = Path(args.experiment)
    if exp_path.is_dir():
        exp_path = exp_path / "experiment.json"
    if not exp_path.is_file():
        logger.error("Experiment manifest not found: %s", exp_path)
        return 1
    data = json.loads(exp_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        om = data["oof_metrics"]
        fs = data["fold_summary"]["metrics"]
        print(f"Experiment: {data['experiment_id']} ({data['status']})")
        print(
            f"Model:      {data['model_name']} ({data['model_family']}) | "
            f"score_kind={data['score_kind']} ({data['score_calibration_status']})"
        )
        print(
            f"Protocol:   {data['cv_protocol']['n_folds']}-fold group CV "
            f"(n={om['n_samples']}, pilot_test_touched={data['cv_protocol']['pilot_test_touched']})"
        )
        print(
            f"OOF:        acc={om['accuracy']:.4f} macro_f1={om['macro_f1']:.4f} "
            f"weighted_f1={om['weighted_f1']:.4f} mrr={om['mrr']:.4f} "
            f"R@3={om['top_k_recall']['recall_at_3']:.4f} "
            f"R@5={om['top_k_recall']['recall_at_5']:.4f}"
        )
        print(
            f"CV mean±sd: acc={fs['accuracy']['mean']:.4f}±{fs['accuracy']['std']:.4f} "
            f"macro_f1={fs['macro_f1']['mean']:.4f}±{fs['macro_f1']['std']:.4f}"
        )
        print("Slices (label_type):")
        for sname, sinfo in data["slice_metrics"]["label_type"].items():
            print(
                f"  {sname:<20} n={sinfo['n_samples']:>3} acc={sinfo['accuracy']:.4f} "
                f"R@3={sinfo['top_k_recall']['recall_at_3']:.4f}"
            )
        print("Top confusions:")
        for c in data["top_confusions"][:8]:
            print(f"  {c['true_tool']} -> {c['predicted_tool']}: {c['count']}")
    return 0


def _cmd_predict_tool(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            if args.artifact:
                model, meta = load_model_artifact(
                    args.artifact,
                    expected_catalog_hash=catalog.content_hash(),
                    expected_artifact_sha256=args.expected_sha256,
                )
                pred = model.predict_texts(
                    [args.text], example_ids=["cli_query"], top_k=args.top_k
                )[0]
                payload = {
                    "query": args.text,
                    "experiment_id": meta["experiment_id"],
                    "model_family": meta["model_family"],
                    "score_kind": pred.score_kind.value,
                    "calibration_status": "uncalibrated",
                    "catalog_id": meta["catalog_id"],
                    "catalog_version": meta["catalog_version"],
                    "dataset_version": meta["dataset_version"],
                    "predicted_tool": pred.predicted_tool,
                    "no_match": pred.no_match,
                    "candidates": [
                        {"rank": c.rank, "tool_id": c.tool_id, "score": round(c.score, 6)}
                        for c in pred.candidates
                    ],
                }
            elif args.keyword:
                from toolselect.baselines import KeywordToolRouter

                router = KeywordToolRouter(allowed_tools=catalog.tool_ids)
                pred = router.predict_texts(
                    [args.text], example_ids=["cli_query"], top_k=args.top_k
                )[0]
                payload = {
                    "query": args.text,
                    "experiment_id": "keyword_rules",
                    "model_family": "keyword_rules",
                    "score_kind": pred.score_kind.value,
                    "calibration_status": "uncalibrated_heuristic",
                    "catalog_id": catalog.catalog_id,
                    "catalog_version": catalog.catalog_version,
                    "dataset_version": None,
                    "predicted_tool": pred.predicted_tool,
                    "no_match": pred.no_match,
                    "candidates": [
                        {"rank": c.rank, "tool_id": c.tool_id, "score": round(c.score, 6)}
                        for c in pred.candidates
                    ],
                }
            else:
                logger.error("Provide either --artifact <model.joblib> or --keyword.")
                return 1
    except (CatalogError, FileNotFoundError, ValueError, ImportError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Query:      {payload['query']}")
        print(
            f"Model:      {payload['experiment_id']} ({payload['model_family']}) | "
            f"{payload['score_kind']} [{payload['calibration_status']}]"
        )
        print(f"Predicted:  {payload['predicted_tool'] or '<no_match>'}")
        for cand in payload["candidates"]:
            print(f"  #{cand['rank']} {cand['tool_id']:<36} score={cand['score']:.6f}")
    return 0


def _cmd_benchmark_baselines(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            if args.artifact:
                model, meta = load_model_artifact(
                    args.artifact, expected_catalog_hash=catalog.content_hash()
                )
                bench = benchmark_router(
                    model,
                    artifact_path=Path(args.artifact),
                    warmup_runs=args.warmup,
                    measure_repeats=args.repeats,
                    top_k=args.top_k,
                    num_threads=args.threads,
                )
                payload = {
                    "experiment_id": meta["experiment_id"],
                    "model_family": meta["model_family"],
                    "benchmark": bench,
                }
            elif args.keyword:
                from toolselect.baselines import KeywordToolRouter

                router = KeywordToolRouter(allowed_tools=catalog.tool_ids)
                bench = benchmark_router(
                    router,
                    warmup_runs=args.warmup,
                    measure_repeats=args.repeats,
                    top_k=args.top_k,
                    num_threads=args.threads,
                )
                payload = {
                    "experiment_id": "keyword_rules",
                    "model_family": "keyword_rules",
                    "benchmark": bench,
                }
            else:
                logger.error("Provide either --artifact <model.joblib> or --keyword.")
                return 1
    except (CatalogError, FileNotFoundError, ValueError, ImportError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        b = payload["benchmark"]
        lat = b["latency_ms"]
        mem = b["memory_mib"]
        print(f"Benchmark: {payload['experiment_id']} ({payload['model_family']})")
        print(
            f"Latency:   p50={lat['p50']:.4f}ms p95={lat['p95']:.4f}ms "
            f"mean={lat['mean']:.4f}ms ({b['throughput_qps']:.1f} qps, {b['measured_calls']} calls)"
        )
        print(
            f"Memory:    rss={mem['rss_after']} MiB peak={mem['peak_wset_or_rss']} MiB "
            f"({mem['method']})"
        )
        if b["cold_load_ms"] is not None:
            print(
                f"Artifact:  {b['artifact_bytes']} bytes | cold_load={b['cold_load_ms']:.3f}ms "
                f"| vocab={b['vocabulary_size']}"
            )
    return 0


def _cmd_build_dataset(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            manifest = run_build_and_save(args.config, catalog)
    except (CatalogError, DatasetError, SplitError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        st = manifest["stats"]
        imb = st["class_imbalance"]
        print(f"Built {manifest['dataset_version']} ({manifest['status']})")
        print(f"Dataset file:    {manifest['dataset_file']} ({manifest['dataset_bytes']} bytes)")
        print(f"Dataset SHA-256: {manifest['dataset_hash']}")
        print(f"Split SHA-256:   {manifest['split_manifest_hash']}")
        print(
            f"Records:         {st['record_count']} | Supported: {st['supported_tool_examples']} "
            f"| Tools: {st['covered_tool_count']}/{len(catalog.tools)}"
        )
        print(
            f"Imbalance:       min={imb['min_tool_support']} max={imb['max_tool_support']} "
            f"ratio={imb['max_to_min_ratio']}"
        )
        print(
            f"Provenance:      human_authored={st['human_authored_count']} "
            f"review={st['review_status_counts']}"
        )
        for sname, sinfo in manifest["split_summary"]["splits"].items():
            print(
                f"  {sname:<12} n={sinfo['example_count']:>4} ({sinfo['actual_ratio']:.4f}) "
                f"groups={sinfo['group_count']:>4} tools={sinfo['covered_tool_count']}/30"
            )
    return 0


def _cmd_audit_contamination(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            id_to_split = None
            if args.splits:
                manifest = load_split_manifest(args.splits)
                _verify_dataset_split_catalog_alignment(records, manifest, catalog)
                id_to_split = {
                    eid: sname for sname, eids in manifest.split_example_ids.items() for eid in eids
                }
            cat_ov = audit_catalog_overlap(
                records,
                catalog,
                ngram_size=args.ngram_size,
                char_threshold=args.catalog_char_threshold,
                token_threshold=args.catalog_token_threshold,
                id_to_split=id_to_split,
            )
            payload: dict[str, Any] = {
                "dataset_path": str(args.dataset),
                "record_count": len(records),
                "catalog_overlap": cat_ov,
            }
            if args.reference_dataset:
                ref_recs = load_and_validate_dataset(args.reference_dataset, catalog)
                payload["reference_overlap"] = audit_dataset_overlap(
                    ref_recs,
                    records,
                    ngram_size=args.ngram_size,
                    near_dup_threshold=args.near_dup_threshold,
                )
            if args.sweep:
                payload["threshold_sweep"] = sweep_near_duplicate_thresholds(
                    records, ngram_size=args.ngram_size
                )
    except (CatalogError, DatasetError, SplitError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Contamination Audit: {args.dataset} ({payload['record_count']} records)")
        print(
            f"Catalog overlap: exact={cat_ov['exact_match_count']} "
            f"near={cat_ov['near_match_count']}"
        )
        if "reference_overlap" in payload:
            ro = payload["reference_overlap"]
            print(
                f"Ref overlap:     exact={ro['exact_match_count']} "
                f"norm={ro['normalized_match_count']} near={ro['near_duplicate_count']}"
            )
        if "threshold_sweep" in payload:
            for row in payload["threshold_sweep"]["thresholds"]:
                print(
                    f"  thr={row['threshold']:.2f} total={row['total_flagged']} "
                    f"contrast={row['intentional_contrastive']} "
                    f"cross_same={row['cross_group_same_label']} "
                    f"cross_diff={row['cross_group_conflicting_label']}"
                )
    return 0


def _cmd_split_five_way(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            output_path = Path(args.output)
            if args.verify_only:
                manifest = load_split_manifest(output_path)
            else:
                manifest = create_five_way_splits(
                    records,
                    catalog,
                    target_ratios={
                        "train": args.train_ratio,
                        "dev": args.dev_ratio,
                        "calibration": args.cal_ratio,
                        "policy": args.policy_ratio,
                        "test": args.test_ratio,
                    },
                    seed=args.seed,
                )
            errors = verify_split_manifest(
                manifest,
                records,
                catalog,
                require_no_missing_labels=True,
                require_no_missing_tools=True,
                check_contrastive_isolation=True,
                check_exposure_isolation=True,
                check_template_family_isolation=True,
            )
            if errors:
                logger.error("Five-way split verification failed:\n  %s", "\n  ".join(errors))
                return 1
            if not args.verify_only:
                save_split_manifest(manifest, output_path)
    except (CatalogError, DatasetError, SplitError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "status": "verified" if args.verify_only else "written",
        "verification_mode": "strict_five_way",
        "dataset_version": manifest.dataset_version,
        "catalog_version": manifest.catalog_version,
        "manifest_path": str(args.output),
        "manifest_hash": manifest.content_hash(),
        "algorithm": manifest.algorithm,
        "summary": manifest.summary,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Five-way split ({payload['status']}, {payload['verification_mode']}): {args.output} "
            f"[dataset={manifest.dataset_version}, catalog={manifest.catalog_version}]"
        )
        print(f"Manifest hash: {payload['manifest_hash']}")
        for sname, sinfo in manifest.summary["splits"].items():
            print(
                f"  {sname:<12} n={sinfo['example_count']:>4} ({sinfo['actual_ratio']:.4f}) "
                f"groups={sinfo['group_count']:>4} tools={sinfo['covered_tool_count']}/30"
            )
        print(
            f"Contrastive spanning: {manifest.summary.get('contrast_groups_spanning_splits')} | "
            f"Template spanning: {manifest.summary.get('template_families_spanning_splits')} | "
            f"Exposed in test: {manifest.summary.get('test_exposed_record_count')}"
        )
    return 0


def _cmd_export_review_batch(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            manifest = load_split_manifest(args.splits)
            _verify_dataset_split_catalog_alignment(records, manifest, catalog)
            batch = export_review_batch(
                records,
                catalog,
                manifest,
                batch_name=args.batch_name,
                batch_size=args.batch_size,
                seed=args.seed,
                exclude_splits=tuple(args.exclude_split),
                output_dir=args.output_dir,
            )
    except (CatalogError, DatasetError, SplitError, ReviewError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(batch, indent=2))
    else:
        print(f"Exported review batch '{batch['batch_name']}' -> {args.output_dir}")
        print(
            f"Items: {batch['item_count']} | Excluded: {batch['excluded_splits']} | "
            f"Splits: {batch['split_counts']}"
        )
        print(f"Reasons: {batch['reason_counts']}")
    return 0


def _cmd_import_review_batch(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            manifest = None
            sealed_ids: set[str] = set()
            if args.splits:
                manifest = load_split_manifest(args.splits)
                _verify_dataset_split_catalog_alignment(records, manifest, catalog)
                for sname in ("test", "pilot_test"):
                    sealed_ids.update(manifest.split_example_ids.get(sname, ()))
            entries, skipped_identical, errors = import_review_batch_with_report(
                args.batch,
                records,
                catalog,
                ledger_path=args.ledger,
                sealed_ids=sealed_ids,
                split_manifest=manifest,
                allow_sealed_import=args.allow_sealed,
            )
            if errors:
                logger.error("Review import validation failed:\n  %s", "\n  ".join(errors[:20]))
                return 1
            all_ledger = load_review_ledger(args.ledger)
            kappa_info = compute_cohens_kappa(all_ledger)
    except (CatalogError, DatasetError, SplitError, ReviewError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    dataset_version = sorted({r.dataset_version for r in records})[0]
    payload = {
        "imported_count": len(entries),
        "skipped_identical_count": skipped_identical,
        "ledger_total": len(all_ledger),
        "ledger_path": str(args.ledger),
        "dataset_version": dataset_version,
        "catalog_version": catalog.catalog_version,
        "cohens_kappa": kappa_info,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Imported {len(entries)} review verdict(s) "
            f"(skipped_identical={skipped_identical}) into {args.ledger} "
            f"[dataset={dataset_version}, catalog={catalog.catalog_version}]"
        )
        print(f"Ledger total: {len(all_ledger)} | Kappa status: {kappa_info['status']}")
    return 0


def _cmd_export_human_review_pack(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            manifest = load_split_manifest(args.splits)
            _verify_dataset_split_catalog_alignment(records, manifest, catalog)
            summary = export_human_review_pack(
                records,
                catalog,
                manifest,
                existing_batch_path=args.batch,
                automated_decisions_path=args.automated_decisions,
                output_dir=args.output_dir,
                exclude_splits=tuple(args.exclude_split),
            )
    except (CatalogError, DatasetError, SplitError, ReviewError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Exported human review pack -> {args.output_dir}")
        print(
            f"Non-test items: {summary['combined_non_test_review_count']} "
            f"(batch01={summary['batch_01_non_test_count']}, "
            f"extra_needs_review={summary['extra_needs_review_added']}, "
            f"overlap={len(summary['overlap_batch_and_needs_review'])})"
        )
        print(
            f"AI amend refs: {summary['automated_amendment_references']} | "
            f"Sealed needs_review withheld: {summary['sealed_needs_review_count']}"
        )
    return 0


def _cmd_convert_review_csv(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            manifest = load_split_manifest(args.splits)
            _verify_dataset_split_catalog_alignment(records, manifest, catalog)
            batch = convert_review_csv_to_batch(
                args.csv,
                records,
                catalog,
                manifest,
                batch_name=args.batch_name,
                output_path=args.output,
            )
    except (CatalogError, DatasetError, SplitError, ReviewError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "status": "converted",
                    "output_path": str(args.output),
                    "batch_name": batch["batch_name"],
                    "item_count": batch["item_count"],
                },
                indent=2,
            )
        )
    else:
        print(
            f"Converted {batch['item_count']} CSV rows -> {args.output} "
            f"(batch={batch['batch_name']})"
        )
    return 0


def _cmd_validate_challenge(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            crecords = load_challenge_jsonl(args.challenge)
            dev_records = (
                load_and_validate_dataset(args.dev_dataset, catalog) if args.dev_dataset else None
            )
            errors, summary = validate_challenge_dataset(
                crecords,
                catalog,
                dev_or_train_records=dev_records,
                near_dup_threshold=args.near_dup_threshold,
            )
    except (CatalogError, DatasetError, ChallengeError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if errors:
        logger.error("Challenge validation failed:\n  %s", "\n  ".join(errors[:20]))
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Challenge valid: {args.challenge} ({summary['record_count']} human records)")
        print(
            f"Human authored: {summary['human_authored_count']} | "
            f"Double validated: {summary['double_validated_count']}"
        )
        print(f"Overlap: {summary['overlap']}")
    return 0


def _cmd_export_challenge_brief(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            brief = export_contributor_brief(catalog)
    except CatalogError as exc:
        logger.error("%s", exc)
        return 1

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(brief, encoding="utf-8")
        print(f"Wrote neutral contributor brief -> {out_path}")
    else:
        print(brief)
    return 0


def _cmd_encoder_info(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        config = load_embedding_config(args.config)
        artifacts_info: dict[str, Any] | None = None
        if args.resolve_artifacts:
            resolved = resolve_model_artifacts(config)
            artifacts_info = {
                "source": resolved.source,
                "model_path": str(resolved.model_path),
                "tokenizer_path": str(resolved.tokenizer_path),
                "model_bytes": resolved.model_bytes,
                "tokenizer_bytes": resolved.tokenizer_bytes,
                "model_sha256": resolved.model_sha256,
                "tokenizer_sha256": resolved.tokenizer_sha256,
            }
        payload = {
            "config_path": str(args.config),
            "spec_hash": config.spec_hash(),
            "config": config.model_dump(mode="json"),
            "dependencies": get_embedding_dependency_versions(),
            "artifacts": artifacts_info,
        }
    except EncoderError as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Encoder:      {config.model_id}@{config.revision}")
        print(f"License:      {config.license} | Runtime: {config.runtime} ({config.provider})")
        print(
            f"Spec:         dim={config.embedding_dim}, max_seq_len={config.max_seq_length}, "
            f"pooling={config.pooling}, normalize={config.normalize_embeddings}, "
            f"dtype={config.dtype}"
        )
        print(f"Execution:    batch_size={config.batch_size}, num_threads={config.num_threads}")
        print(f"Spec SHA-256: {payload['spec_hash']}")
        if artifacts_info:
            print(
                f"Artifacts:    model={artifacts_info['model_bytes']:,} B "
                f"(sha={artifacts_info['model_sha256'][:12]}...), "
                f"tok={artifacts_info['tokenizer_bytes']:,} B"
            )
    return 0


def _cmd_extract_embeddings(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        config = load_embedding_config(args.config)
        overrides: dict[str, Any] = {}
        if args.batch_size is not None:
            overrides["batch_size"] = args.batch_size
        if args.num_threads is not None:
            overrides["num_threads"] = args.num_threads
        if args.max_seq_length is not None:
            overrides["max_seq_length"] = args.max_seq_length
        if args.local_files_only:
            overrides["local_files_only"] = True
        if overrides:
            config = config.model_copy(update=overrides)

        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records = load_and_validate_dataset(args.dataset, catalog)
            split_manifest = load_split_manifest(args.splits)
            _verify_dataset_split_catalog_alignment(records, split_manifest, catalog)
            splits = list(dict.fromkeys(args.split or ["train", "dev"]))
            for split_name in splits:
                enforce_split_policy(
                    split_name,
                    allow_sealed_splits=args.allow_sealed,
                    authorization_reason=args.authorization_reason,
                )
            out_root = Path(args.output_dir)

            encoder: FrozenMiniLMEncoder | None = None
            results: list[dict[str, Any]] = []
            for split_name in splits:
                dir_name = default_cache_dir_name(
                    split_manifest.dataset_version, "minilm_l6_v2", split_name
                )
                cache_dir = out_root / dir_name
                # Lazily instantiate encoder only if needed (allows pure cache-reuse checks).
                if encoder is None:
                    encoder = FrozenMiniLMEncoder(config)
                manifest, reused = extract_and_cache_split_embeddings(
                    encoder=encoder,
                    config=config,
                    records=records,
                    catalog=catalog,
                    split_manifest=split_manifest,
                    split_manifest_path=args.splits,
                    split_name=split_name,
                    cache_dir=cache_dir,
                    overwrite=args.overwrite,
                    allow_sealed_splits=args.allow_sealed,
                    authorization_reason=args.authorization_reason,
                )
                results.append(
                    {
                        "split": split_name,
                        "cache_dir": str(cache_dir).replace("\\", "/"),
                        "reused": reused,
                        "matrix_shape": manifest["matrix_shape"],
                        "dtype": manifest["dtype"],
                        "truncated_count": manifest["token_length_stats"]["truncated_count"],
                        "duration_ms": manifest["extraction"]["duration_ms"],
                        "embeddings_sha256": manifest["checksums"]["embeddings_npy_sha256"],
                        "spec_hash": manifest["encoder"]["spec_hash"],
                    }
                )
    except (CatalogError, DatasetError, SplitError, EncoderError, FeatureCacheError) as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "dataset": str(args.dataset).replace("\\", "/"),
        "dataset_version": split_manifest.dataset_version,
        "catalog_version": catalog.catalog_version,
        "encoder": f"{config.model_id}@{config.revision}",
        "spec_hash": config.spec_hash(),
        "results": results,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Embeddings ready | dataset={payload['dataset_version']} "
            f"| catalog={payload['catalog_version']} | encoder={payload['encoder']}"
        )
        for item in results:
            state = "REUSED" if item["reused"] else f"EXTRACTED ({item['duration_ms']:.1f} ms)"
            print(
                f"  {item['split']:<11} {state:<22} shape={item['matrix_shape']} "
                f"dtype={item['dtype']} truncated={item['truncated_count']} -> {item['cache_dir']}"
            )
    return 0


def _cmd_validate_embeddings(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        expected_ds_hash = None
        expected_ds_ver = None
        expected_cat_hash = None
        expected_split_hash = None
        expected_spec_hash = None
        expected_ids = None

        if args.config:
            expected_spec_hash = load_embedding_config(args.config).spec_hash()
        if args.catalog or args.dataset or args.splits:
            with _load_cli_catalog(args.catalog) as (catalog, _, _):
                expected_cat_hash = catalog.content_hash()
                if args.dataset:
                    records = load_and_validate_dataset(args.dataset, catalog)
                    expected_ds_hash = compute_dataset_hash(records)
                    versions = sorted({r.dataset_version for r in records})
                    if len(versions) == 1:
                        expected_ds_ver = versions[0]
                if args.splits:
                    split_manifest = load_split_manifest(args.splits)
                    if args.dataset:
                        _verify_dataset_split_catalog_alignment(records, split_manifest, catalog)
                    expected_split_hash = split_manifest.content_hash()
                    if args.split_name:
                        expected_ids = sorted(split_manifest.split_example_ids[args.split_name])

        manifest = validate_feature_cache(
            args.cache_dir,
            expected_dataset_hash=expected_ds_hash,
            expected_dataset_version=expected_ds_ver,
            expected_catalog_hash=expected_cat_hash,
            expected_split_manifest_hash=expected_split_hash,
            expected_split_name=args.split_name,
            expected_spec_hash=expected_spec_hash,
            expected_example_ids=expected_ids,
        )
    except (
        CatalogError,
        DatasetError,
        SplitError,
        EncoderError,
        FeatureCacheError,
        KeyError,
    ) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(
            json.dumps(
                {"status": "valid", "cache_dir": str(args.cache_dir), "manifest": manifest},
                indent=2,
            )
        )
    else:
        print(f"Feature cache valid: {args.cache_dir}")
        print(
            f"  split={manifest['split_name']} dataset={manifest['dataset_version']} "
            f"catalog={manifest['catalog_version']}"
        )
        print(
            f"  encoder={manifest['encoder']['model_id']}@{manifest['encoder']['revision'][:12]} "
            f"shape={manifest['matrix_shape']} dtype={manifest['dtype']}"
        )
        print(
            f"  l2_norm={manifest['matrix_stats']['l2_norm']} "
            f"truncated={manifest['token_length_stats']['truncated_count']}"
        )
    return 0


def _cmd_inspect_embeddings(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        manifest = validate_feature_cache(args.cache_dir)
    except FeatureCacheError as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        enc = manifest["encoder"]
        sizes = manifest["file_sizes_bytes"]
        print(f"Cache:        {args.cache_dir}")
        print(
            f"Dataset:      {manifest['dataset_version']} (hash={manifest['dataset_hash'][:12]}...)"
        )
        print(
            f"Catalog:      {manifest['catalog_id']} v{manifest['catalog_version']} "
            f"(hash={manifest['catalog_hash'][:12]}...)"
        )
        print(
            f"Split:        {manifest['split_name']} "
            f"(manifest_hash={manifest['split_manifest_hash'][:12]}...)"
        )
        print(f"Encoder:      {enc['model_id']}@{enc['revision']} ({enc['license']})")
        print(
            f"Spec:         dim={enc['embedding_dim']} max_seq={enc['max_seq_length']} "
            f"pooling={enc['pooling']} norm={enc['normalize_embeddings']} "
            f"spec={enc['spec_hash'][:12]}..."
        )
        print(
            f"Matrix:       shape={manifest['matrix_shape']} dtype={manifest['dtype']} "
            f"npy_bytes={sizes['embeddings.npy']:,}"
        )
        print(
            f"Tokens:       min={manifest['token_length_stats']['min_tokens']} "
            f"p50={manifest['token_length_stats']['p50_tokens']} "
            f"p95={manifest['token_length_stats']['p95_tokens']} "
            f"max={manifest['token_length_stats']['max_tokens']} "
            f"truncated={manifest['token_length_stats']['truncated_count']}"
        )
        print(
            f"Extraction:   {manifest['extraction']['duration_ms']:.1f} ms "
            f"({manifest['extraction']['throughput_rps']:.1f} req/s, "
            f"bs={manifest['extraction']['batch_size']}, "
            f"threads={manifest['extraction']['num_threads']})"
        )
    return 0


def _cmd_benchmark_encoder(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    try:
        config = load_embedding_config(args.config)
        updates: dict[str, Any] = {}
        if args.num_threads is not None:
            updates["num_threads"] = args.num_threads
        if args.max_seq_length is not None:
            updates["max_seq_length"] = args.max_seq_length
        if args.local_files_only:
            updates["local_files_only"] = True
        if updates:
            config = config.model_copy(update=updates)

        batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        if args.dataset:
            with _load_cli_catalog(args.catalog) as (catalog, _, _):
                records = load_and_validate_dataset(args.dataset, catalog)
                split_manifest = load_split_manifest(args.splits)
                _verify_dataset_split_catalog_alignment(records, split_manifest, catalog)
                if args.split not in ("train", "dev"):
                    raise FeatureCacheError(
                        "Benchmarking only permits 'train' or 'dev' in Phase 6, "
                        f"got {args.split!r}."
                    )
                target_ids = set(split_manifest.split_example_ids[args.split])
                selected = sorted(
                    (r for r in records if r.example_id in target_ids),
                    key=lambda r: r.example_id,
                )[: args.sample_size]
                from toolselect.baselines import prepare_text_input
                from toolselect.dataset import extract_model_inputs

                texts = [
                    prepare_text_input(inp["text"] or "", inp["context"])
                    for inp in (extract_model_inputs(r) for r in selected)
                ]
        else:
            from toolselect.experiments import DEFAULT_BENCHMARK_QUERIES

            texts = list(DEFAULT_BENCHMARK_QUERIES)

        result = benchmark_encoder(
            config,
            texts,
            batch_sizes=batch_sizes,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        if args.illustrative_similarity:
            enc = FrozenMiniLMEncoder(config)
            result["illustrative_similarity_checks"] = compute_illustrative_similarity_checks(enc)
    except (
        CatalogError,
        DatasetError,
        SplitError,
        EncoderError,
        FeatureCacheError,
        ValueError,
    ) as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Benchmark: {result['model_id']}@{result['revision'][:12]} "
            f"| threads={result['num_threads']} | n={result['sample_size']}"
        )
        print(f"  Cold load:      {result['cold_load_ms']:.1f} ms")
        sl = result["single_latency_ms"]
        print(
            f"  Warm single:    p50={sl['p50']:.2f} ms | p95={sl['p95']:.2f} ms | "
            f"mean={sl['mean']:.2f} ms ({sl['throughput_rps']:.1f} req/s)"
        )
        for br in result["batch_benchmarks"]:
            print(
                f"  Batch bs={br['batch_size']:<3}    {br['median_duration_ms']:.1f} ms total | "
                f"{br['median_ms_per_text']:.2f} ms/text | {br['throughput_rps']:.1f} req/s"
            )
        mb = result["memory_mib"]["after_benchmark"]
        print(f"  Memory:         RSS={mb['rss_mib']} MiB | Peak WSet={mb['peak_wset_mib']} MiB")
    return 0


DEFAULT_DENSE_CONFIG_PATH = Path("configs/dense_baselines_v1_3.yaml")
DEFAULT_NEURAL_CONFIG_PATH = Path("configs/neural_v1_3.yaml")
DEFAULT_PHASE7_EXPERIMENTS_DIR = Path("artifacts/experiments_phase7")
DEFAULT_CALIBRATION_CONFIG_PATH = Path("configs/calibration_v1_3.yaml")
DEFAULT_CALIBRATION_OUTPUT_DIR = Path("artifacts/calibration_phase8")
DEFAULT_PHASE9_CONFIG_PATH = Path("configs/ood_policy_v1_3.yaml")
DEFAULT_PHASE9_OUTPUT_DIR = Path("artifacts/ood_policy_phase9")
DEFAULT_PHASE10_CONFIG_PATH = Path("configs/retrieval_v1_3.yaml")
DEFAULT_PHASE10_OUTPUT_DIR = Path("artifacts/retrieval_phase10")
DEFAULT_PHASE10_INDEX_DIR = Path("artifacts/retrieval_phase10/index_v2_full")


def _cmd_train_dense(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import (
        load_dense_suite_config,
        load_v1_3_phase7_inputs,
        run_dense_experiment,
    )

    logger = configure_logging(args.log_level)
    try:
        suite = load_dense_suite_config(args.config)
        emb_cfg = load_embedding_config(args.embedding_config)
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records, split_manifest, train_f, dev_f = load_v1_3_phase7_inputs(
                dataset_path=Path(args.dataset),
                splits_path=Path(args.splits),
                catalog=catalog,
                embedding_config=emb_cfg,
                embeddings_dir=Path(args.embeddings_dir),
            )
            models = suite.models
            if args.model:
                selected = set(args.model)
                models = tuple(m for m in suite.models if m.name in selected)
                if not models:
                    raise ValueError(f"No dense model matched --model {sorted(selected)}.")
            results = []
            for mc in models:
                logger.info("Training dense model %s (%s)...", mc.name, mc.model_family)
                res = run_dense_experiment(
                    mc,
                    suite,
                    train_features=train_f,
                    dev_features=dev_f,
                    catalog=catalog,
                    split_manifest=split_manifest,
                    dataset_records=records,
                    embedding_config=emb_cfg,
                    output_dir=Path(args.output_dir),
                )
                results.append(res)
                logger.info(
                    "  %s: OOF F1=%.4f | Dev F1=%.4f | Acc=%.4f | MRR=%.4f | Params=%d",
                    mc.name,
                    res["oof_metrics"]["macro_f1"],
                    res["dev_metrics"]["macro_f1"],
                    res["dev_metrics"]["accuracy"],
                    res["dev_metrics"]["mrr"],
                    res["parameter_count"],
                )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "suite": suite.suite_name,
                    "count": len(results),
                    "runs": [
                        {
                            "run_id": r["run_id"],
                            "model_name": r["model_name"],
                            "oof_macro_f1": r["oof_metrics"]["macro_f1"],
                            "dev_macro_f1": r["dev_metrics"]["macro_f1"],
                            "dev_accuracy": r["dev_metrics"]["accuracy"],
                            "parameter_count": r["parameter_count"],
                        }
                        for r in results
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"Completed {len(results)} dense experiment(s) in {args.output_dir}")
    return 0


def _cmd_train_neural(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import (
        load_neural_suite_config,
        load_v1_3_phase7_inputs,
        run_neural_experiment,
    )

    logger = configure_logging(args.log_level)
    try:
        suite = load_neural_suite_config(args.config)
        emb_cfg = load_embedding_config(args.embedding_config)
        with _load_cli_catalog(args.catalog) as (catalog, _, _):
            records, split_manifest, train_f, dev_f = load_v1_3_phase7_inputs(
                dataset_path=Path(args.dataset),
                splits_path=Path(args.splits),
                catalog=catalog,
                embedding_config=emb_cfg,
                embeddings_dir=Path(args.embeddings_dir),
            )
            models = suite.models
            if args.model:
                selected = set(args.model)
                models = tuple(m for m in suite.models if m.name in selected)
                if not models:
                    raise ValueError(f"No neural model matched --model {sorted(selected)}.")
            seeds = tuple(int(s) for s in args.seed) if args.seed else suite.seeds
            results = []
            for mc in models:
                for seed in seeds:
                    logger.info(
                        "Training neural model %s (%s, seed=%d)...",
                        mc.name,
                        mc.architecture,
                        seed,
                    )
                    res = run_neural_experiment(
                        mc,
                        suite,
                        train_features=train_f,
                        dev_features=dev_f,
                        catalog=catalog,
                        split_manifest=split_manifest,
                        dataset_records=records,
                        embedding_config=emb_cfg,
                        seed=seed,
                        output_dir=Path(args.output_dir),
                    )
                    results.append(res)
                    logger.info(
                        "  %s (seed=%d): OOF F1=%.4f | Dev F1=%.4f | Acc=%.4f | "
                        "Params=%d | BestEp=%s | dW=%.3f",
                        mc.name,
                        seed,
                        res["oof_metrics"]["macro_f1"],
                        res["dev_metrics"]["macro_f1"],
                        res["dev_metrics"]["accuracy"],
                        res["parameter_count"],
                        res["training"]["full_best_epoch"],
                        res["training"]["full_weight_update_l2_norm"],
                    )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "suite": suite.suite_name,
                    "count": len(results),
                    "runs": [
                        {
                            "run_id": r["run_id"],
                            "model_name": r["model_name"],
                            "seed": r["seed"],
                            "oof_macro_f1": r["oof_metrics"]["macro_f1"],
                            "dev_macro_f1": r["dev_metrics"]["macro_f1"],
                            "dev_accuracy": r["dev_metrics"]["accuracy"],
                            "parameter_count": r["parameter_count"],
                            "weight_update_l2_norm": r["training"]["full_weight_update_l2_norm"],
                        }
                        for r in results
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"Completed {len(results)} neural run(s) in {args.output_dir}")
    return 0


def _cmd_compare_phase7(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import (
        compare_with_classical_baselines,
        load_phase7_experiments,
    )

    logger = configure_logging(args.log_level)
    try:
        exps = load_phase7_experiments(args.experiments_dir)
        summary = compare_with_classical_baselines(exps, args.classical_dir)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Comparing {summary['n_total']} models (sorted by Dev Macro F1):")
        print(f"{'Model':<34} {'Suite':<20} {'OOF F1':>8} {'Dev F1':>8} {'Acc':>8} {'MRR':>8}")
        for r in summary["models"][: args.top]:
            print(
                f"{r['model_name']:<34} {r['suite']!s:<20} "
                f"{(r['oof_macro_f1'] or 0):.4f}   {(r['dev_macro_f1'] or 0):.4f}   "
                f"{(r['dev_accuracy'] or 0):.4f}   {(r['dev_mrr'] or 0):.4f}"
            )
    return 0


def _cmd_predict_phase7(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import load_verified_phase7_model

    logger = configure_logging(args.log_level)
    try:
        model, exp = load_verified_phase7_model(args.model_dir)
        emb_cfg = load_embedding_config(args.embedding_config)
        if args.local_files_only:
            emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
        encoder = FrozenMiniLMEncoder(emb_cfg)
        emb = encoder.encode_texts([args.text])
        preds = model.predict_features(emb, ["cli_query"], top_k=args.top_k)
        pred = preds[0]
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "model_run_id": exp["run_id"],
        "score_kind": pred.score_kind.value,
        "text": args.text,
        "predicted_tool": pred.predicted_tool,
        "candidates": [
            {"rank": c.rank, "tool_id": c.tool_id, "score": round(c.score, 6)}
            for c in pred.candidates
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Model: {exp['run_id']} ({pred.score_kind.value})")
        for c in payload["candidates"]:
            print(f"  #{c['rank']} {c['tool_id']:<34} {c['score']:>10.6f}")
    return 0


def _cmd_inspect_phase7_model(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import load_verified_phase7_model

    logger = configure_logging(args.log_level)
    try:
        _, exp = load_verified_phase7_model(args.model_dir)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(exp, indent=2))
    else:
        print(f"Run ID:        {exp['run_id']}")
        print(f"Family:        {exp['model_family']} ({exp['kind']})")
        print(f"Score kind:    {exp['score_kind']}")
        print(f"Dataset hash:  {exp['dataset']['hash'][:16]}...")
        print(f"Parameters:    {exp['parameter_count']}")
        print(f"OOF Macro F1:  {exp['oof_metrics']['macro_f1']:.4f}")
        print(f"Dev Macro F1:  {exp['dev_metrics']['macro_f1']:.4f}")
        print(f"Dev Accuracy:  {exp['dev_metrics']['accuracy']:.4f}")
        print(f"Dev MRR:       {exp['dev_metrics']['mrr']:.4f}")
        print(f"Artifact B:    {exp['artifact']['bytes']}")
        if exp["kind"] == "pytorch_neural":
            tr = exp["training"]
            print(
                f"Training:      best_epoch={tr['full_best_epoch']} "
                f"val_loss={tr['full_best_val_loss']} dW_l2={tr['full_weight_update_l2_norm']}"
            )
    return 0


def _cmd_benchmark_phase7(args: argparse.Namespace) -> int:
    from toolselect.phase7_experiments import (
        benchmark_end_to_end_live,
        load_verified_phase7_model,
    )

    logger = configure_logging(args.log_level)
    try:
        model, exp = load_verified_phase7_model(args.model_dir)
        emb_cfg = load_embedding_config(args.embedding_config)
        if args.local_files_only:
            emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
        encoder = FrozenMiniLMEncoder(emb_cfg)
        live = benchmark_end_to_end_live(
            encoder,
            lambda xb, ids: model.predict_features(xb, ids, top_k=args.top_k),
            warmup_runs=args.warmup,
            measure_repeats=args.repeats,
            num_threads=args.num_threads,
        )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    out = {"run_id": exp["run_id"], "cached": exp.get("benchmark_cached"), "live": live}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Benchmark: {exp['run_id']}")
        print(
            f"  End-to-end mean={live['total_latency_ms']['mean']:.3f} ms "
            f"(encoder={live['encoder_latency_ms']['mean']:.3f} ms, "
            f"classifier={live['classifier_latency_ms']['mean']:.3f} ms, "
            f"p95={live['total_latency_ms']['p95']:.3f} ms)"
        )
    return 0


def _cmd_calibrate_fit(args: argparse.Namespace) -> int:
    from toolselect.calibration import CalibrationError
    from toolselect.phase8_experiments import (
        load_calibration_suite_config,
        run_phase8_calibration_suite,
    )

    try:
        cfg = load_calibration_suite_config(args.config)
        report = run_phase8_calibration_suite(
            cfg,
            allow_calibration=bool(args.allow_calibration),
            authorization_reason=args.authorization_reason,
        )
    except (CalibrationError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    cc = report["calibration_counts"]
    print(
        f"Calibration suite complete: {report['suite_name']} | "
        f"total={cc['total']} supported={cc['supported']} non_supported={cc['non_supported']}"
    )
    for c in report["candidates"]:
        ref = c["methods"][c["reference_method"]]["oof_metrics"]
        sel = c["methods"][c["selected_method"]]["oof_metrics"]
        print(
            f"  {c['id']:28s} ({c['score_kind']:24s}) | "
            f"{c['selected_method']:24s} | "
            f"NLL {ref['nll']:.4f} -> {sel['nll']:.4f} | "
            f"ECE {ref['ece_uniform']['ece']:.4f} -> {sel['ece_uniform']['ece']:.4f}"
        )
    return 0


def _cmd_calibrate_compare(args: argparse.Namespace) -> int:
    summary_path = Path(args.output_dir) / "phase8_comparison.json"
    if not summary_path.is_file():
        print(f"ERROR: Calibration comparison file not found: {summary_path}", file=sys.stderr)
        return 1
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"Phase 8 Calibration Comparison — {report['suite_name']}")
    print(
        f"Dataset: {report['dataset']['version']} ({report['dataset']['hash'][:12]}...) | "
        f"Calibration: {report['calibration_counts']['supported']} supported / "
        f"{report['calibration_counts']['non_supported']} non-supported"
    )
    print(
        f"{'Model':30s} {'Method':25s} {'NLL (ref->cal)':18s} "
        f"{'Brier (ref->cal)':18s} {'ECE-u (ref->cal)':18s} {'Acc':6s}"
    )
    for c in report["candidates"]:
        ref = c["methods"][c["reference_method"]]["oof_metrics"]
        sel = c["methods"][c["selected_method"]]["oof_metrics"]
        tag = f"{c['id']}*" if c["exploratory_seed_selected"] else c["id"]
        print(
            f"{tag:30s} {c['selected_method']:25s} "
            f"{ref['nll']:.4f}->{sel['nll']:.4f}   "
            f"{ref['brier_score']:.4f}->{sel['brier_score']:.4f}   "
            f"{ref['ece_uniform']['ece']:.4f}->{sel['ece_uniform']['ece']:.4f}   "
            f"{sel['classification']['accuracy']:.4f}"
        )
    return 0


def _cmd_calibrate_inspect(args: argparse.Namespace) -> int:
    from toolselect.calibration import CalibrationError, load_calibrator_artifact

    try:
        cal, labels, meta = load_calibrator_artifact(args.artifact)
    except CalibrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = {
        "artifact": str(args.artifact),
        "checksum_verified": True,
        "calibrator": cal.to_dict(),
        "label_count": len(labels),
        "metadata": meta,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Calibrator artifact valid: {args.artifact}")
    print(f"  candidate_id:  {meta.get('candidate_id')}")
    print(f"  score_kind:    {cal.score_kind.value}")
    print(f"  method:        {cal.method.value} | params={cal.params}")
    print(f"  classes:       {len(labels)}")
    print(f"  OOF NLL:       {meta.get('oof_nll_reference')} -> {meta.get('oof_nll_selected')}")
    print(
        f"  OOF ECE (u):   {meta.get('oof_ece_uniform_reference')} -> "
        f"{meta.get('oof_ece_uniform_selected')}"
    )
    print(f"  base_hash:     {str(meta.get('base_model_artifact_hash'))[:16]}...")
    return 0


def _cmd_calibrate_predict(args: argparse.Namespace) -> int:
    import numpy as np

    from toolselect.calibration import (
        CalibrationError,
        load_calibrator_artifact,
        stable_softmax,
        transform_scores,
    )
    from toolselect.dense import DenseSklearnClassifier
    from toolselect.evaluation import ScoreKind, rank_scores
    from toolselect.neural import NeuralToolClassifier
    from toolselect.phase8_experiments import _base_model_artifact_hash

    try:
        cal, labels, meta = load_calibrator_artifact(args.artifact)
        model_kind = str(meta.get("model_kind"))
        base_dir = Path(args.model_dir or meta.get("base_model_artifact_dir", ""))
        base_hash, _ = _base_model_artifact_hash(base_dir, model_kind)
        if base_hash != meta.get("base_model_artifact_hash"):
            raise CalibrationError("Base model artifact hash does not match calibrator metadata.")

        if model_kind == "classical_sklearn":
            model, _ = load_model_artifact(base_dir / "model.joblib")
            if model.score_kind != cal.score_kind:
                raise CalibrationError("Base model score_kind mismatch.")
            if cal.score_kind == ScoreKind.DECISION_FUNCTION:
                raw_vec = np.asarray(
                    model.pipeline.decision_function([args.text]), dtype=np.float64
                )
            else:
                raw_vec = np.asarray(model.pipeline.predict_proba([args.text]), dtype=np.float64)
        else:
            emb_cfg = load_embedding_config(args.embedding_config)
            encoder = FrozenMiniLMEncoder(
                emb_cfg,
                local_files_only=bool(args.local_files_only),
            )
            emb = encoder.encode_texts([args.text])
            if model_kind == "dense_sklearn":
                clf = DenseSklearnClassifier.load(base_dir / "model.joblib")
                out = clf.score_matrix(emb)
                raw_vec = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float64)
            else:
                nn_clf = NeuralToolClassifier.load(base_dir / "model")
                raw_vec = np.asarray(nn_clf.predict_logits(emb), dtype=np.float64)

        cal_probs = transform_scores(raw_vec, cal)[0]
        if cal.score_kind == ScoreKind.PROBABILITY_UNCALIBRATED:
            uncal_probs = raw_vec[0]
        else:
            uncal_probs = stable_softmax(raw_vec, temperature=1.0)[0]
        ranked_cal = rank_scores(labels, cal_probs.tolist(), top_k=args.top_k)
        ranked_raw = rank_scores(labels, raw_vec[0].tolist(), top_k=args.top_k)
    except (CalibrationError, EncoderError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = {
        "text": args.text,
        "candidate_id": meta.get("candidate_id"),
        "raw_score_kind": cal.score_kind.value,
        "calibrator_method": cal.method.value,
        "note": (
            "Closed-set calibrated P(Y=k | x, supported). "
            "NOT an OOD decision, NOT authorization, and NO tool executed."
        ),
        "rankings": [
            {
                "rank": cand.rank,
                "tool_id": cand.tool_id,
                "calibrated_probability": round(cand.score, 6),
                "uncalibrated_reference_prob": round(
                    float(uncal_probs[labels.index(cand.tool_id)]), 6
                ),
                "raw_score": round(float(raw_vec[0, labels.index(cand.tool_id)]), 6),
            }
            for cand in ranked_cal
        ],
        "top1_raw_tool": ranked_raw[0].tool_id,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Calibrated prediction ({meta.get('candidate_id')} | {cal.method.value})")
    print(f"  raw_score_kind: {cal.score_kind.value} (NO tool executed; NOT authorization)")
    for row in payload["rankings"]:
        print(
            f"  #{row['rank']} {row['tool_id']:32s} "
            f"cal_p={row['calibrated_probability']:.4f} | "
            f"ref_p={row['uncalibrated_reference_prob']:.4f} | "
            f"raw={row['raw_score']:.4f}"
        )
    return 0


def _cmd_calibrate_benchmark(args: argparse.Namespace) -> int:
    import numpy as np

    from toolselect.calibration import CalibrationError, load_calibrator_artifact
    from toolselect.phase8_experiments import _benchmark_transform_latency

    try:
        cal, labels, meta = load_calibrator_artifact(args.artifact)
        rng = np.random.default_rng(42)
        dummy = rng.normal(size=(args.batch_size, len(labels))).astype(np.float64)
        if cal.score_kind.value == "probability_uncalibrated":
            e = np.exp(dummy - np.max(dummy, axis=1, keepdims=True))
            dummy = e / np.sum(e, axis=1, keepdims=True)
        bench = _benchmark_transform_latency(dummy, cal, repeats=args.repeats)
    except (CalibrationError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = {
        "artifact": str(args.artifact),
        "artifact_size_bytes": Path(args.artifact).stat().st_size,
        "candidate_id": meta.get("candidate_id"),
        "method": cal.method.value,
        "benchmark": bench,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(
        f"Calibration overhead: {meta.get('candidate_id')} ({cal.method.value}) | "
        f"size={payload['artifact_size_bytes']} B"
    )
    print(f"  single: mean={bench['single_mean_ms']:.4f} ms | p95={bench['single_p95_ms']:.4f} ms")
    print(
        f"  batch({int(bench['batch_size'])}): mean={bench['batch_mean_ms']:.4f} ms | "
        f"p95={bench['batch_p95_ms']:.4f} ms"
    )
    return 0


def _cmd_ood_fit(args: argparse.Namespace) -> int:
    from toolselect.phase9_experiments import run_phase9_suite
    from toolselect.policy import PolicyError

    try:
        summary = run_phase9_suite(
            args.config,
            allow_policy=bool(args.allow_policy),
            authorization_reason=args.authorization_reason,
        )
    except (PolicyError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(f"Phase 9 OOD & Policy Suite Complete — {summary['suite_name']}")
    pol_counts = summary["split_counts"]["policy"]
    print(
        f"Dataset: {summary['dataset_version']} ({summary['dataset_hash'][:12]}...) | "
        f"Policy split: {pol_counts['supported']} supported / "
        f"{pol_counts['total'] - pol_counts['supported']} non-supported"
    )
    for c in summary["candidates"]:
        print(
            f"  {c['id']:28s} | sig={c['selected_primary_ood_signal']:24s} | "
            f"dev AUROC={c['dev_auroc']:.4f} | pol AUROC={c['policy_auroc']:.4f} | "
            f"FPR95={c['policy_fpr95']:.4f} | CF cov={c['cross_fit_supported_coverage']:.3f} "
            f"FAR={c['cross_fit_far']:.3f}"
        )
    return 0


def _cmd_ood_compare(args: argparse.Namespace) -> int:
    summary_path = Path(args.output_dir) / "phase9_comparison.json"
    if not summary_path.is_file():
        print(f"ERROR: Phase 9 comparison file not found: {summary_path}", file=sys.stderr)
        return 1
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"Phase 9 OOD & Selective Prediction Comparison — {report['suite_name']}")
    print(
        f"{'Model':28s} {'Signal':24s} {'polAUROC':8s} {'FPR95':7s} "
        f"{'AURC':7s} {'CF_Cov':7s} {'CF_Acc':7s} {'CF_FAR':7s}"
    )
    for c in report["candidates"]:
        print(
            f"{c['id']:28s} {c['selected_primary_ood_signal']:24s} "
            f"{c['policy_auroc']:.4f}   {c['policy_fpr95']:.4f}  "
            f"{c['aurc_primary']:.4f}  {c['cross_fit_supported_coverage']:.4f}  "
            f"{c['cross_fit_selective_accuracy']:.4f}  {c['cross_fit_far']:.4f}"
        )
    return 0


def _cmd_policy_inspect(args: argparse.Namespace) -> int:
    from toolselect.policy import PolicyError, load_policy_artifact

    try:
        meta, thresholds, _bundle, _ref_idx = load_policy_artifact(args.artifact)
    except PolicyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = {
        "artifact": str(args.artifact),
        "checksum_verified": True,
        "candidate_id": meta.get("candidate_id"),
        "selected_primary_ood_signal": meta.get("selected_primary_ood_signal"),
        "thresholds": thresholds.to_dict(),
        "policy_cross_fit_metrics": meta.get("policy_cross_fit_metrics"),
        "policy_tuned_metrics": meta.get("policy_tuned_metrics"),
        "risk_coverage_primary": meta.get("risk_coverage_primary"),
        "nonsup_subtype_diagnostic": meta.get("nonsup_subtype_diagnostic"),
        "dataset_hash": meta.get("dataset_hash"),
        "calibrator_sha256": meta.get("calibrator_sha256"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Policy artifact valid: {args.artifact}")
    print(f"  candidate_id:    {meta.get('candidate_id')}")
    print(f"  primary signal:  {meta.get('selected_primary_ood_signal')}")
    print(f"  thresholds:      {thresholds.to_dict()}")
    cf = meta.get("policy_cross_fit_metrics") or {}
    print(
        f"  cross-fit (5f):  cov={cf.get('supported_coverage')} | "
        f"sel_acc={cf.get('selective_accuracy')} | FAR={cf.get('unsupported_acceptance_rate_far')}"
    )
    return 0


def _cmd_policy_predict(args: argparse.Namespace) -> int:
    from toolselect.phase9_experiments import predict_with_policy
    from toolselect.policy import PolicyError

    try:
        decision = predict_with_policy(
            policy_artifact=args.artifact,
            text=args.text,
            embeddings_config_path=args.embedding_config,
            local_files_only=bool(args.local_files_only),
            top_k=args.top_k,
        )
    except (PolicyError, EncoderError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(decision.model_dump_json(indent=2))
        return 0
    print(f"Decision: {decision.decision_type.value} | tool={decision.selected_tool}")
    print(f"  reason:      {decision.reason_code} — {decision.reason_detail}")
    print(
        f"  confidence:  {decision.calibrated_confidence:.4f} "
        f"(margin={decision.top1_top2_margin:.4f}, raw_kind={decision.raw_score_kind})"
    )
    print(f"  authorized:  {decision.execution_authorized} (NO tool executed)")
    for c in decision.candidate_tools:
        print(f"  #{c['rank']} {c['tool_id']:32s} cal_p={c['calibrated_prob']:.4f}")
    return 0


def _cmd_policy_benchmark(args: argparse.Namespace) -> int:
    from toolselect.phase9_experiments import benchmark_policy
    from toolselect.policy import PolicyError

    try:
        result = benchmark_policy(
            policy_artifact=args.artifact,
            sample_text=args.text,
            embeddings_config_path=args.embedding_config,
            local_files_only=bool(args.local_files_only),
            n_warmup=args.warmup,
            n_runs=args.runs,
        )
    except (PolicyError, EncoderError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"Policy benchmark: {result['candidate_id']} ({result['selected_primary_ood_signal']})")
    print(
        f"  mean={result['latency_mean_ms']:.2f} ms | p50={result['latency_p50_ms']:.2f} ms | "
        f"p95={result['latency_p95_ms']:.2f} ms"
    )
    print(
        f"  artifact_bytes={result['artifact_dir_bytes']:,} B | "
        f"rss={result['process_rss_mib']:.2f} MiB | uses_encoder={result['uses_minilm_encoder']}"
    )
    return 0


def _cmd_retrieval_build_index(args: argparse.Namespace) -> int:
    from toolselect.retrieval import (
        RetrievalError,
        build_retrieval_index,
        build_tool_documents,
        save_retrieval_index,
    )

    try:
        catalog = load_catalog(args.catalog)
        emb = None
        spec_hash = None
        model_id = None
        revision = None
        if not args.lexical_only:
            import numpy as np

            emb_cfg = load_embedding_config(args.embedding_config).model_copy(
                update={"local_files_only": args.local_files_only}
            )
            encoder = FrozenMiniLMEncoder(emb_cfg)
            _tids, docs = build_tool_documents(
                catalog, args.strategy, active_only=not args.include_inactive
            )
            enc_res = encoder.encode_texts(docs)
            emb = np.asarray(enc_res, dtype=np.float32)
            spec_hash = emb_cfg.spec_hash()
            model_id = emb_cfg.model_id
            revision = emb_cfg.revision
        idx = build_retrieval_index(
            catalog,
            strategy=args.strategy,
            tool_embeddings=emb,
            encoder_spec_hash=spec_hash,
            encoder_model_id=model_id,
            encoder_revision=revision,
            active_only=not args.include_inactive,
        )
        manifest = save_retrieval_index(idx, args.out_dir)
    except (CatalogError, EncoderError, RetrievalError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            f"Built retrieval index at {args.out_dir} "
            f"(tools={manifest['tool_count']}, strategy={manifest['representation_strategy']}, "
            f"has_embeddings={manifest['has_embeddings']}, "
            f"checksum={manifest['manifest_checksum'][:12]}...)"
        )
    return 0


def _cmd_retrieval_inspect_index(args: argparse.Namespace) -> int:
    from toolselect.retrieval import RetrievalError, load_retrieval_index

    try:
        idx = load_retrieval_index(args.index_dir)
    except RetrievalError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "schema_version": idx.schema_version,
        "catalog_id": idx.catalog_id,
        "catalog_version": idx.catalog_version,
        "catalog_hash": idx.catalog_hash,
        "representation_strategy": idx.representation_strategy,
        "tool_count": len(idx.tool_ids),
        "active_only": idx.active_only,
        "has_embeddings": idx.tool_embeddings is not None,
        "embedding_dim": int(idx.tool_embeddings.shape[1])
        if idx.tool_embeddings is not None
        else None,
        "encoder_spec_hash": idx.encoder_spec_hash,
        "is_overlay": idx.is_overlay,
        "scores_are_probabilities": False,
        "execution_authorized": False,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        for k, v in summary.items():
            print(f"{k}: {v}")
    return 0


def _cmd_retrieval_search(args: argparse.Namespace) -> int:
    from toolselect.phase10_experiments import predict_with_retrieval_pipeline
    from toolselect.retrieval import RetrievalError

    try:
        result = predict_with_retrieval_pipeline(
            args.text,
            index_dir=args.index_dir,
            catalog_path=args.catalog,
            embeddings_config_path=args.embedding_config,
            method=args.method,
            top_k=args.top_k,
            local_files_only=args.local_files_only,
            overlay_path=args.overlay,
        )
    except (CatalogError, EncoderError, RetrievalError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Pipeline: {result['pipeline']} (execution_authorized=False)")
        for item in result["candidates"]:
            print(f"  {item['rank']:>2}. {item['tool_id']:<34} score={item['score']:.4f}")
    return 0


def _cmd_retrieval_train_ranker(args: argparse.Namespace) -> int:
    from toolselect.phase10_experiments import load_phase10_config, run_phase10_experiments
    from toolselect.retrieval import RetrievalError

    try:
        cfg = load_phase10_config(args.config)
        comp = run_phase10_experiments(cfg, local_files_only=args.local_files_only)
    except (CatalogError, DatasetError, EncoderError, FeatureCacheError, RetrievalError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(comp, indent=2, sort_keys=True))
    else:
        print(
            f"Completed Phase 10 suite '{comp['suite_name']}' in {comp['duration_seconds']:.2f}s "
            f"(RSS={comp['rss_mib']:.1f} MiB). Saved to {cfg.output_dir}/phase10_comparison.json"
        )
    return 0


def _cmd_retrieval_compare(args: argparse.Namespace) -> int:
    comp_path = Path(args.output_dir) / "phase10_comparison.json"
    if not comp_path.is_file():
        print(f"Error: Phase 10 comparison file not found: {comp_path}", file=sys.stderr)
        return 1
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(comp, indent=2, sort_keys=True))
        return 0

    print(f"=== Phase 10 Retrieval Comparison ({comp['dataset_version']}) ===")
    print(f"{'Method':<26} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'R@10':>7} {'MRR':>7} {'nDCG@5':>7}")
    for m, d in comp["retrieval_baselines_dev"].items():
        ov = d["overall"]
        print(
            f"{m:<26} {ov['recall_at_1']:>7.4f} {ov['recall_at_3']:>7.4f} "
            f"{ov['recall_at_5']:>7.4f} {ov['recall_at_10']:>7.4f} "
            f"{ov['mrr']:>7.4f} {ov['ndcg_at_5']:>7.4f}"
        )
    print("\n=== Learned Rankers (dev, top-10 candidate reranking) ===")
    print(f"{'Ranker':<26} {'CV MRR':>7} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR':>7} {'nDCG@5':>7}")
    for name, info in comp["learned_rankers"].items():
        ov = info["dev"]
        print(
            f"{name:<26} {info['training']['cv_mrr_mean']:>7.4f} "
            f"{ov['recall_at_1']:>7.4f} {ov['recall_at_3']:>7.4f} "
            f"{ov['recall_at_5']:>7.4f} {ov['mrr']:>7.4f} {ov['ndcg_at_5']:>7.4f}"
        )
    print("\n=== Unseen-Tool 5-Fold Holdout (zero-shot / desc-only) ===")
    for name, ov in comp["unseen_tool_holdout_5fold"]["summary"].items():
        print(
            f"{name:<26} R@1={ov['recall_at_1']:.4f} R@3={ov['recall_at_3']:.4f} "
            f"R@5={ov['recall_at_5']:.4f} MRR={ov['mrr']:.4f}"
        )
    return 0


def _cmd_retrieval_catalog_overlay(args: argparse.Namespace) -> int:
    from toolselect.retrieval import (
        DynamicCatalogRegistry,
        RetrievalError,
        load_retrieval_index,
        save_retrieval_index,
    )

    try:
        base_cat = load_catalog(args.catalog)
        ov_path = Path(args.overlay)
        if ov_path.is_file():
            registry = DynamicCatalogRegistry.load_overlay(base_cat, ov_path)
        else:
            registry = DynamicCatalogRegistry(base_cat)

        if args.action == "register":
            if not args.tool_json:
                raise RetrievalError("--tool-json is required for action=register.")
            data = json.loads(Path(args.tool_json).read_text(encoding="utf-8"))
            registry.register_tool(data)
        elif args.action == "update":
            if not args.tool_id or not args.tool_json:
                raise RetrievalError("--tool-id and --tool-json are required for action=update.")
            updates = json.loads(Path(args.tool_json).read_text(encoding="utf-8"))
            registry.update_tool(args.tool_id, updates)
        elif args.action == "disable":
            if not args.tool_id:
                raise RetrievalError("--tool-id is required for action=disable.")
            registry.disable_tool(args.tool_id, reason=args.reason or "disabled_via_cli")
        elif args.action == "enable":
            if not args.tool_id:
                raise RetrievalError("--tool-id is required for action=enable.")
            registry.enable_tool(args.tool_id)
        elif args.action == "remove":
            if not args.tool_id:
                raise RetrievalError("--tool-id is required for action=remove.")
            registry.remove_tool(args.tool_id)
        else:
            raise RetrievalError(f"Unsupported overlay action: {args.action!r}")

        registry.save_overlay(ov_path)
        stats: dict[str, Any] = {
            "action": args.action,
            "overlay_path": str(ov_path),
            "overlay_hash": registry.overlay_hash(),
            "added_tools": sorted(registry.overlay.added_tools),
            "updated_tools": sorted(registry.overlay.updated_tools),
            "disabled_tools": sorted(registry.overlay.disabled_tools),
            "removed_tools": list(registry.overlay.removed_tools),
            "execution_authorized": False,
        }
        if args.index_dir and args.out_index_dir:
            prev_idx = load_retrieval_index(args.index_dir)
            encode_fn = None
            if prev_idx.tool_embeddings is not None:
                import numpy as np

                emb_cfg = load_embedding_config(args.embedding_config).model_copy(
                    update={"local_files_only": args.local_files_only}
                )
                encoder = FrozenMiniLMEncoder(emb_cfg)

                def encode_fn(docs: list[str]) -> Any:
                    return np.asarray(encoder.encode_texts(list(docs)), dtype=np.float32)

            updated_idx, inc_stats = registry.incremental_update_index(
                prev_idx, encode_fn=encode_fn
            )
            save_retrieval_index(updated_idx, args.out_index_dir)
            stats["index_update"] = inc_stats
    except (CatalogError, EncoderError, RetrievalError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def _cmd_retrieval_predict(args: argparse.Namespace) -> int:
    from toolselect.phase10_experiments import predict_with_retrieval_pipeline
    from toolselect.retrieval import RetrievalError

    try:
        result = predict_with_retrieval_pipeline(
            args.text,
            index_dir=args.index_dir,
            catalog_path=args.catalog,
            embeddings_config_path=args.embedding_config,
            ranker_dir=args.ranker_dir,
            method=args.method,
            top_k=args.top_k,
            local_files_only=args.local_files_only,
            overlay_path=args.overlay,
        )
    except (CatalogError, EncoderError, RetrievalError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"Pipeline: {result['pipeline']} | scores_are_probabilities=False | "
            "execution_authorized=False"
        )
        for item in result["candidates"]:
            print(f"  {item['rank']:>2}. {item['tool_id']:<34} score={item['score']:.4f}")
    return 0


def _cmd_retrieval_benchmark(args: argparse.Namespace) -> int:
    from toolselect.phase10_experiments import benchmark_retrieval_pipeline
    from toolselect.retrieval import RetrievalError

    try:
        report = benchmark_retrieval_pipeline(
            index_dir=args.index_dir,
            catalog_path=args.catalog,
            embeddings_config_path=args.embedding_config,
            ranker_dir=args.ranker_dir,
            method=args.method,
            runs=args.runs,
            warmup=args.warmup,
            local_files_only=args.local_files_only,
        )
    except (CatalogError, EncoderError, RetrievalError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Phase 11 — Structured Argument Extraction & Schema Validation CLI
# ---------------------------------------------------------------------------

DEFAULT_PHASE11_OUT_DIR = Path("artifacts/extraction_phase11")
DEFAULT_PHASE11_TAGGER_DIR = Path("artifacts/extraction_phase11/slot_tagger")
DEFAULT_PHASE9_POLICY_FILE = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")


def _parse_reference_datetime(raw: str | None) -> Any:
    if not raw:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid --reference-datetime {raw!r}: {exc}") from exc


def _cmd_extract_args(args: argparse.Namespace) -> int:
    from toolselect.extraction import extract_and_normalize_arguments
    from toolselect.slot_tagger import WeakSlotTagger

    try:
        catalog = load_catalog(args.catalog)
        tool = catalog.get_tool(args.tool_id)
        ref_dt = _parse_reference_datetime(args.reference_datetime)
        if args.tagger_dir:
            tagger = WeakSlotTagger.load(args.tagger_dir)
            result = tagger.extract(args.text, tool)
        else:
            result = extract_and_normalize_arguments(
                args.text,
                tool,
                reference_datetime=ref_dt,
            )
    except (CatalogError, KeyError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(
            f"Tool: {result.tool_id} | method={result.extraction_method} | "
            f"status={result.status.value} | execution_authorized={result.execution_authorized}"
        )
        print(f"Normalized arguments: {json.dumps(result.normalized_arguments, sort_keys=True)}")
        if result.missing_fields:
            print(f"Missing required: {', '.join(result.missing_fields)}")
        if result.missing_any_of:
            print(f"Missing anyOf: {result.missing_any_of}")
        if result.conflicts:
            print(f"Conflicts: {[c.model_dump() for c in result.conflicts]}")
        if result.unsupported_mentions:
            print(f"Unsupported mentions: {[u.model_dump() for u in result.unsupported_mentions]}")
        for q in result.clarification_questions:
            print(f"  ? {q}")
    return 0


def _cmd_validate_args(args: argparse.Namespace) -> int:
    from toolselect.validation import validate_arguments_against_schema

    try:
        catalog = load_catalog(args.catalog)
        tool = catalog.get_tool(args.tool_id)
        payload = json.loads(args.arguments_json)
        if not isinstance(payload, dict):
            raise ValueError("--arguments-json must decode to a JSON object.")
        res = validate_arguments_against_schema(tool, payload)
    except (CatalogError, KeyError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(
            f"Tool: {res.tool_id} | is_valid={res.is_valid} | "
            f"is_execution_ready={res.is_execution_ready} | "
            f"execution_authorized={res.execution_authorized}"
        )
        for iss in res.issues:
            print(f"  - [{iss.code}] {iss.path}: {iss.message}")
    return 0 if res.is_valid else 2


def _cmd_inspect_tool_requirements(args: argparse.Namespace) -> int:
    from toolselect.validation import inspect_tool_requirements

    try:
        catalog = load_catalog(args.catalog)
        tool = catalog.get_tool(args.tool_id)
        info = inspect_tool_requirements(tool)
    except (CatalogError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(info, indent=2, sort_keys=True))
    else:
        print(
            f"{info['tool_id']} ({info['name']}) | domain={info['domain']} | "
            f"risk={info['risk_level']} | confirmation={info['confirmation_policy']}"
        )
        print(f"Required: {info['required']} | anyOf: {info['any_of']}")
        for f in info["fields"]:
            req_tag = "REQUIRED" if f["required"] else "optional"
            extra = []
            if f["format"]:
                extra.append(f"format={f['format']}")
            if f["pattern"]:
                extra.append(f"pattern={f['pattern']}")
            if f["enum"]:
                extra.append(f"enum={f['enum']}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            print(f"  - {f['name']}: {f['type']} [{req_tag}]{suffix}")
    return 0


def _cmd_train_extractor(args: argparse.Namespace) -> int:
    from toolselect.phase11_experiments import run_phase11_suite

    try:
        comp = run_phase11_suite(
            dataset_path=args.dataset,
            catalog_path=args.catalog,
            split_manifest_path=args.splits,
            policy_path=args.policy_artifact,
            out_dir=args.out_dir,
        )
    except (CatalogError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(comp, indent=2, sort_keys=True))
    else:
        out_file = Path(args.out_dir) / "phase11_comparison.json"
        print(
            f"Completed Phase 11 suite in {comp['duration_seconds']:.2f}s "
            f"(RSS={comp['rss_mib']:.1f} MiB). Saved to {out_file}"
        )
    return 0


def _cmd_evaluate_extractor(args: argparse.Namespace) -> int:
    comp_path = Path(args.out_dir) / "phase11_comparison.json"
    if not comp_path.is_file():
        print(f"Error: Phase 11 comparison file not found: {comp_path}", file=sys.stderr)
        return 1
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    key = args.method
    oracle = comp.get("oracle_tool_dev", {}).get(key)
    e2e = comp.get("end_to_end_dev_phase9_policy", {}).get(key)
    if oracle is None:
        print(f"Error: Method {key!r} not found in {comp_path}", file=sys.stderr)
        return 1
    payload = {"method": key, "oracle_tool_dev": oracle, "end_to_end_dev_phase9_policy": e2e}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"=== {key} (oracle-tool dev) ===")
        for k in (
            "precision",
            "recall",
            "f1",
            "complete_arg_set_exact_match",
            "required_arg_recovery_rate",
            "missing_arg_detection_accuracy",
            "schema_validation_success_rate",
            "unsupported_or_fabricated_arg_rate",
            "incorrectly_accepted_missing_arg_sets",
            "clarification_accuracy",
        ):
            print(f"  {k}: {oracle[k]}")
    return 0


def _cmd_compare_extractors(args: argparse.Namespace) -> int:
    comp_path = Path(args.out_dir) / "phase11_comparison.json"
    if not comp_path.is_file():
        print(f"Error: Phase 11 comparison file not found: {comp_path}", file=sys.stderr)
        return 1
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(comp, indent=2, sort_keys=True))
        return 0
    print("=== Phase 11 Oracle-Tool Comparison (dataset-v1.3-draft dev) ===")
    print(f"{'Method':<26} {'P':>7} {'R':>7} {'F1':>7} {'EM':>7} {'MissAcc':>8} {'ValOK':>7}")
    for m, st in sorted(comp.get("oracle_tool_dev", {}).items()):
        print(
            f"{m:<26} {st['precision']:>7.4f} {st['recall']:>7.4f} {st['f1']:>7.4f} "
            f"{st['complete_arg_set_exact_match']:>7.4f} "
            f"{st['missing_arg_detection_accuracy']:>8.4f} "
            f"{st['schema_validation_success_rate']:>7.4f}"
        )
    return 0


def _cmd_predict_proposal(args: argparse.Namespace) -> int:
    from toolselect.pipeline import predict_unified_proposal

    try:
        catalog = load_catalog(args.catalog)
        ref_dt = _parse_reference_datetime(args.reference_datetime)
        proposal = predict_unified_proposal(
            args.text,
            policy_artifact_path=args.policy_artifact,
            catalog=catalog,
            reference_datetime=ref_dt,
            slot_tagger_dir=args.tagger_dir,
            local_files_only=args.local_files_only,
        )
    except (CatalogError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(proposal.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(
            f"Decision: {proposal.decision_type.value} | tool={proposal.selected_tool} | "
            f"status={proposal.proposal_status} | "
            f"extraction_performed={proposal.extraction_performed} | "
            f"execution_authorized={proposal.execution_authorized}"
        )
        print(f"Routing reason: [{proposal.routing_reason_code}] {proposal.routing_reason_detail}")
        if proposal.extraction is not None:
            args_str = json.dumps(proposal.extraction.normalized_arguments, sort_keys=True)
            print(f"Extracted args: {args_str}")
        for q in proposal.clarification_questions:
            print(f"  ? {q}")
    return 0


def _cmd_benchmark_extractor(args: argparse.Namespace) -> int:
    from toolselect.phase11_experiments import benchmark_extractors
    from toolselect.slot_tagger import WeakSlotTagger

    try:
        catalog = load_catalog(args.catalog)
        tagger = WeakSlotTagger.load(args.tagger_dir) if args.tagger_dir else None
        report = benchmark_extractors(catalog, tagger, runs=args.runs)
    except (CatalogError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Phase 12 — Synthetic Enterprise Sandbox, Auth, Confirmation & Audit CLI
# ---------------------------------------------------------------------------


def _cmd_sandbox_init(args: argparse.Namespace) -> int:
    from toolselect.sandbox_db import check_db_integrity, initialize_sandbox

    try:
        db, counts = initialize_sandbox(args.db, seed=not args.no_seed)
        integrity = check_db_integrity(db)
        db.close()
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "db_path": str(args.db),
        "schema_version": integrity["schema_version"],
        "integrity_ok": integrity["integrity_ok"],
        "foreign_keys_ok": integrity["foreign_keys_ok"],
        "table_counts": counts,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Initialized sandbox DB at {args.db} "
            f"(schema_v={payload['schema_version']}, "
            f"integrity_ok={payload['integrity_ok']}, "
            f"orders={counts.get('orders', 0)}, invoices={counts.get('invoices', 0)}, "
            f"tickets={counts.get('tickets', 0)})"
        )
    return 0


def _cmd_sandbox_reset(args: argparse.Namespace) -> int:
    from toolselect.sandbox_db import initialize_sandbox

    if not args.confirm_reset:
        print(
            "Error: destructive sandbox reset requires explicit --confirm-reset flag.",
            file=sys.stderr,
        )
        return 1
    try:
        db, counts = initialize_sandbox(
            args.db, seed=not args.no_seed, reset=True, confirm_reset=True
        )
        db.close()
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {"db_path": str(args.db), "reset": True, "table_counts": counts}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Reset and re-seeded sandbox DB at {args.db}.")
    return 0


def _cmd_sandbox_inspect(args: argparse.Namespace) -> int:
    from toolselect.sandbox_db import (
        SandboxDatabase,
        check_db_integrity,
        list_sandbox_entities,
    )

    try:
        with SandboxDatabase(args.db) as db:
            if args.entity:
                rows = list_sandbox_entities(
                    db, args.entity, sandbox_id=args.sandbox_id, limit=args.limit
                )
                payload: dict[str, Any] = {
                    "sandbox_id": args.sandbox_id,
                    "entity": args.entity,
                    "count": len(rows),
                    "rows": rows,
                }
            else:
                payload = {
                    "db_path": str(args.db),
                    "integrity": check_db_integrity(db),
                    "table_counts": db.table_counts(),
                }
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif args.entity:
        print(f"{args.entity} in {args.sandbox_id} ({payload['count']} rows):")
        for row in payload["rows"]:
            print(f"  {json.dumps(row, sort_keys=True)}")
    else:
        print(f"Sandbox DB: {args.db} (schema_v={payload['integrity']['schema_version']})")
        for tbl, cnt in sorted(payload["table_counts"].items()):
            print(f"  {tbl:<26} {cnt}")
    return 0


def _cmd_sandbox_plan(args: argparse.Namespace) -> int:
    from toolselect.execution_types import ActorContext
    from toolselect.sandbox_db import initialize_sandbox
    from toolselect.sandbox_executor import SandboxExecutor

    try:
        parsed_args = json.loads(args.arguments_json)
        catalog = load_catalog(args.catalog)
        actor = ActorContext.for_role(args.actor_id, args.role, sandbox_id=args.sandbox_id)
        db, _ = initialize_sandbox(args.db, seed=True)
        try:
            executor = SandboxExecutor(db, catalog)
            plan = executor.create_execution_plan(args.tool_id, parsed_args, actor)
        finally:
            db.close()
    except (CatalogError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(
            f"Plan {plan.correlation_id}: tool={plan.tool_id} | "
            f"eligible={plan.eligible_for_execution} | "
            f"confirm_required={plan.confirmation_required} | "
            f"auth={plan.auth.reason_code}"
        )
        print(f"  payload_hash: {plan.payload_hash}")
        for eff in plan.expected_side_effects:
            print(f"  side_effect: {eff}")
    return 0


def _cmd_sandbox_execute(args: argparse.Namespace) -> int:
    from toolselect.execution_types import ActorContext
    from toolselect.sandbox_db import initialize_sandbox
    from toolselect.sandbox_executor import SandboxExecutor

    try:
        parsed_args = json.loads(args.arguments_json)
        catalog = load_catalog(args.catalog)
        actor = ActorContext.for_role(args.actor_id, args.role, sandbox_id=args.sandbox_id)
        db, _ = initialize_sandbox(args.db, seed=True)
        try:
            executor = SandboxExecutor(db, catalog)
            result = executor.execute_tool(
                args.tool_id,
                parsed_args,
                actor,
                dry_run=args.dry_run,
                confirmation_id=args.confirmation_id,
                idempotency_key=args.idempotency_key,
            )
        finally:
            db.close()
    except (CatalogError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(
            f"[{result.status.value}] tool={result.tool_id} | dry_run={result.dry_run} | "
            f"replay={result.idempotent_replay} | auth={result.permission_decision} | "
            f"confirm={result.confirmation_status} | ms={result.duration_ms:.2f}"
        )
        print(f"  {result.message}")
        if result.confirmation_request is not None:
            print(f"  confirmation_id: {result.confirmation_request.confirmation_id}")
            print(f"  expires_at:      {result.confirmation_request.expires_at}")
    return 0


def _cmd_sandbox_audit(args: argparse.Namespace) -> int:
    from toolselect.sandbox_db import SandboxDatabase
    from toolselect.sandbox_executor import query_audit_log

    try:
        with SandboxDatabase(args.db) as db:
            records = query_audit_log(
                db,
                sandbox_id=args.sandbox_id,
                actor_id=args.actor_id,
                tool_id=args.tool_id,
                execution_status=args.status,
                limit=args.limit,
            )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                [r.model_dump(mode="json") for r in records],
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(f"Audit log ({len(records)} records):")
        for r in records:
            print(
                f"  {r.created_at} | {r.execution_status:<24} | {r.actor_id:<10} | "
                f"{r.tool_id!s:<32} | dry={r.dry_run} | replay={r.idempotent_replay} | "
                f"{r.duration_ms:.2f}ms"
            )
    return 0


def _cmd_sandbox_benchmark(args: argparse.Namespace) -> int:
    from toolselect.execution_types import ActorContext
    from toolselect.sandbox_db import initialize_sandbox
    from toolselect.sandbox_executor import SandboxExecutor, benchmark_execution

    try:
        catalog = load_catalog(args.catalog)
        actor = ActorContext.for_role("bench_admin", "admin", sandbox_id=args.sandbox_id)
        db, _ = initialize_sandbox(args.db, seed=True)
        try:
            executor = SandboxExecutor(db, catalog)
            report = benchmark_execution(executor, actor=actor, runs=args.runs, warmup=args.warmup)
        finally:
            db.close()
    except (CatalogError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_execute_request(args: argparse.Namespace) -> int:
    from toolselect.execution_types import ActorContext
    from toolselect.pipeline import predict_unified_proposal
    from toolselect.sandbox_db import initialize_sandbox
    from toolselect.sandbox_executor import SandboxExecutor

    try:
        catalog = load_catalog(args.catalog)
        ref_dt = _parse_reference_datetime(args.reference_datetime)
        proposal = predict_unified_proposal(
            args.text,
            policy_artifact_path=args.policy_artifact,
            catalog=catalog,
            reference_datetime=ref_dt,
            slot_tagger_dir=args.tagger_dir,
            local_files_only=args.local_files_only,
        )
        actor = ActorContext.for_role(args.actor_id, args.role, sandbox_id=args.sandbox_id)
        db, _ = initialize_sandbox(args.db, seed=True)
        try:
            executor = SandboxExecutor(db, catalog)
            result = executor.execute_proposal(
                proposal,
                actor,
                dry_run=args.dry_run,
                confirmation_id=args.confirmation_id,
                idempotency_key=args.idempotency_key,
            )
        finally:
            db.close()
    except (CatalogError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "proposal": proposal.model_dump(mode="json"),
        "execution": result.model_dump(mode="json"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Proposal: {proposal.decision_type.value} | tool={proposal.selected_tool} | "
            f"status={proposal.proposal_status}"
        )
        print(
            f"Execution: {result.status.value} | dry_run={result.dry_run} | "
            f"auth={result.permission_decision} | confirm={result.confirmation_status}"
        )
        print(f"  {result.message}")
        if result.confirmation_request is not None:
            print(f"  confirmation_id: {result.confirmation_request.confirmation_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolselect",
        description=(
            "ToolSelect — CPU-first, trainable tool selection and routing engine "
            "(Phases 0-15: catalog v2, frozen dataset-v1.3-draft, baselines, "
            "frozen embeddings, dense/neural models, calibration, OOD policy, "
            "retrieval, argument extraction, SQLite synthetic sandbox, FastAPI service, "
            "runtime optimization & frozen final evaluation)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"toolselect {__version__}",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("TOOLSELECT_LOG_LEVEL", "INFO").strip().upper(),
        type=str.upper,
        choices=VALID_LOG_LEVELS,
        help="Logging verbosity (default: %(default)s or $TOOLSELECT_LOG_LEVEL).",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    info_parser = subparsers.add_parser(
        "info",
        help="Display package version, phase status, and basic runtime details.",
    )
    info_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    info_parser.set_defaults(handler=_cmd_info)

    check_parser = subparsers.add_parser(
        "check-config",
        help="Load and validate a ToolSelect YAML configuration file.",
    )
    check_parser.add_argument(
        "--config",
        default=os.environ.get("TOOLSELECT_CONFIG_PATH", str(DEFAULT_CONFIG_PATH)),
        help="Path to YAML config file (default: %(default)s or $TOOLSELECT_CONFIG_PATH).",
    )
    check_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    check_parser.set_defaults(handler=_cmd_check_config)

    validate_catalog_parser = subparsers.add_parser(
        "validate-catalog",
        help="Load, validate, and hash a ToolSelect JSON tool catalog.",
    )
    validate_catalog_parser.add_argument(
        "--catalog",
        default=None,
        help="Path to JSON tool catalog (default: repo catalog/tools_v2.json or bundled copy).",
    )
    validate_catalog_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    validate_catalog_parser.set_defaults(handler=_cmd_validate_catalog)

    list_tools_parser = subparsers.add_parser(
        "list-tools",
        help="List tools in a catalog with optional metadata filters.",
    )
    list_tools_parser.add_argument(
        "--catalog",
        default=None,
        help="Path to JSON tool catalog (default: repo catalog/tools_v2.json or bundled copy).",
    )
    list_tools_parser.add_argument("--domain", help="Filter by domain identifier.")
    list_tools_parser.add_argument("--risk", choices=[level.value for level in RiskLevel])
    list_tools_parser.add_argument(
        "--availability", choices=[status.value for status in AvailabilityStatus]
    )
    list_tools_parser.add_argument("--operation", choices=[op.value for op in ToolOperation])
    list_tools_parser.add_argument(
        "--confirmation", choices=[policy.value for policy in ConfirmationPolicy]
    )
    list_tools_parser.add_argument("--permission", help="Filter by exact required permission.")
    list_tools_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    list_tools_parser.set_defaults(handler=_cmd_list_tools)

    show_tool_parser = subparsers.add_parser(
        "show-tool",
        help="Inspect a single tool definition and its canonical schema.",
    )
    show_tool_parser.add_argument(
        "tool_id", help="Exact tool identifier (e.g. finance.search_invoices)."
    )
    show_tool_parser.add_argument(
        "--catalog",
        default=None,
        help="Path to JSON tool catalog (default: repo catalog/tools_v2.json or bundled copy).",
    )
    output_group = show_tool_parser.add_mutually_exclusive_group()
    output_group.add_argument("--json", action="store_true", help="Emit full canonical JSON.")
    output_group.add_argument("--mcp", action="store_true", help="Emit MCP descriptor JSON.")
    show_tool_parser.set_defaults(handler=_cmd_show_tool)

    val_ds_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate a JSONL dataset against schema rules and the tool catalog.",
    )
    val_ds_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    val_ds_parser.add_argument("--catalog", default=None)
    val_ds_parser.add_argument("--expected-version", default=None)
    val_ds_parser.add_argument("--require-all-tools", action="store_true")
    val_ds_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    val_ds_parser.set_defaults(handler=_cmd_validate_dataset)

    stats_parser = subparsers.add_parser(
        "dataset-stats",
        help="Compute reproducible distribution statistics for a validated dataset.",
    )
    stats_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    stats_parser.add_argument("--catalog", default=None)
    stats_parser.add_argument("--splits", default=None, help="Optional split manifest to verify.")
    stats_parser.add_argument(
        "--readiness",
        action="store_true",
        help="Report routing readiness and argument-extraction readiness separately.",
    )
    stats_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    stats_parser.set_defaults(handler=_cmd_dataset_stats)

    audit_parser = subparsers.add_parser(
        "audit-dataset",
        help="Run exact, normalized, near-duplicate, and template-cluster auditing.",
    )
    audit_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    audit_parser.add_argument("--catalog", default=None)
    audit_parser.add_argument("--ngram-size", type=int, default=4)
    audit_parser.add_argument("--near-dup-threshold", type=float, default=0.78)
    audit_parser.add_argument("--high-sim-threshold", type=float, default=0.90)
    audit_parser.add_argument("--template-min-size", type=int, default=4)
    audit_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    audit_parser.set_defaults(handler=_cmd_audit_dataset)

    split_parser = subparsers.add_parser(
        "split-dataset",
        help="Create or verify a 3-way group-aware split manifest (historical pilot).",
    )
    split_parser.add_argument("--dataset", default=str(DEFAULT_HISTORICAL_PILOT_DATASET_PATH))
    split_parser.add_argument("--catalog", default=None)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--train-ratio", type=float, default=0.70)
    split_parser.add_argument("--dev-ratio", type=float, default=0.15)
    split_parser.add_argument("--test-ratio", type=float, default=0.15)
    split_parser.add_argument("--output", default=str(DEFAULT_HISTORICAL_PILOT_SPLIT_PATH))
    split_parser.add_argument("--verify-only", action="store_true")
    split_parser.add_argument("--require-full-coverage", action="store_true")
    split_parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce coverage, contrastive, exposure, and template-family isolation checks.",
    )
    split_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    split_parser.set_defaults(handler=_cmd_split_dataset)

    train_parser = subparsers.add_parser(
        "train-baselines",
        help="Run leakage-safe group-aware CV classical baseline experiments.",
    )
    train_parser.add_argument("--config", default=str(DEFAULT_BASELINE_CONFIG_PATH))
    train_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    train_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    train_parser.add_argument("--catalog", default=None)
    train_parser.add_argument("--output-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    train_parser.add_argument("--model", action="append", help="Optional model name filter.")
    train_parser.add_argument("--n-folds", type=int, default=None)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument("--threads", type=int, default=None)
    train_parser.add_argument("--no-save-artifacts", action="store_true")
    train_parser.add_argument("--skip-benchmark", action="store_true")
    train_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    train_parser.set_defaults(handler=_cmd_train_baselines)

    eval_parser = subparsers.add_parser(
        "evaluate-baselines",
        help="Display detailed metrics, slices, and confusions for one experiment.",
    )
    eval_parser.add_argument("--experiment", required=True, help="Path to experiment dir or JSON.")
    eval_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    eval_parser.set_defaults(handler=_cmd_evaluate_baselines)

    cmp_parser = subparsers.add_parser(
        "compare-experiments",
        help="Compare saved baseline experiment manifests side-by-side.",
    )
    cmp_parser.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    cmp_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    cmp_parser.set_defaults(handler=_cmd_compare_experiments)

    pred_parser = subparsers.add_parser(
        "predict-tool",
        help="Run single-query inference using a trusted artifact or keyword baseline.",
    )
    pred_parser.add_argument("text", help="Natural-language user request.")
    pred_src = pred_parser.add_mutually_exclusive_group(required=True)
    pred_src.add_argument("--artifact", help="Path to trusted local model.joblib artifact.")
    pred_src.add_argument("--keyword", action="store_true", help="Use Model 0 keyword router.")
    pred_parser.add_argument("--catalog", default=None)
    pred_parser.add_argument("--expected-sha256", default=None)
    pred_parser.add_argument("--top-k", type=int, default=5)
    pred_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    pred_parser.set_defaults(handler=_cmd_predict_tool)

    bench_parser = subparsers.add_parser(
        "benchmark-baselines",
        help="Measure cold load, warm end-to-end latency, and process RSS memory.",
    )
    bench_src = bench_parser.add_mutually_exclusive_group(required=True)
    bench_src.add_argument("--artifact", help="Path to trusted local model.joblib artifact.")
    bench_src.add_argument("--keyword", action="store_true", help="Benchmark Model 0.")
    bench_parser.add_argument("--catalog", default=None)
    bench_parser.add_argument("--warmup", type=int, default=20)
    bench_parser.add_argument("--repeats", type=int, default=5)
    bench_parser.add_argument("--top-k", type=int, default=5)
    bench_parser.add_argument("--threads", type=int, default=6)
    bench_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    bench_parser.set_defaults(handler=_cmd_benchmark_baselines)

    build_ds_parser = subparsers.add_parser(
        "build-dataset",
        help="Build the reproducible expanded dataset, 5-way split, and audit manifest.",
    )
    build_ds_parser.add_argument("--config", default=str(DEFAULT_DATASET_BUILD_CONFIG_PATH))
    build_ds_parser.add_argument("--catalog", default=None)
    build_ds_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    build_ds_parser.set_defaults(handler=_cmd_build_dataset)

    contam_parser = subparsers.add_parser(
        "audit-contamination",
        help="Audit catalog overlap, cross-dataset overlap, and near-dup thresholds.",
    )
    contam_parser.add_argument("--dataset", default=str(DEFAULT_V1_DATASET_PATH))
    contam_parser.add_argument("--catalog", default=None)
    contam_parser.add_argument("--splits", default=None)
    contam_parser.add_argument("--reference-dataset", default=None)
    contam_parser.add_argument("--ngram-size", type=int, default=4)
    contam_parser.add_argument("--near-dup-threshold", type=float, default=0.78)
    contam_parser.add_argument("--catalog-char-threshold", type=float, default=0.50)
    contam_parser.add_argument("--catalog-token-threshold", type=float, default=0.60)
    contam_parser.add_argument("--sweep", action="store_true")
    contam_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    contam_parser.set_defaults(handler=_cmd_audit_contamination)

    split5_parser = subparsers.add_parser(
        "split-five-way",
        help="Create or verify a 5-way component-aware split manifest.",
    )
    split5_parser.add_argument("--dataset", default=str(DEFAULT_V1_DATASET_PATH))
    split5_parser.add_argument("--catalog", default=None)
    split5_parser.add_argument("--seed", type=int, default=42)
    split5_parser.add_argument("--train-ratio", type=float, default=0.60)
    split5_parser.add_argument("--dev-ratio", type=float, default=0.10)
    split5_parser.add_argument("--cal-ratio", type=float, default=0.10)
    split5_parser.add_argument("--policy-ratio", type=float, default=0.10)
    split5_parser.add_argument("--test-ratio", type=float, default=0.10)
    split5_parser.add_argument("--output", default=str(DEFAULT_V1_SPLIT_PATH))
    split5_parser.add_argument("--verify-only", action="store_true")
    split5_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    split5_parser.set_defaults(handler=_cmd_split_five_way)

    exp_rev_parser = subparsers.add_parser(
        "export-review-batch",
        help="Export a stratified, risk-prioritized human review queue (JSON + Markdown).",
    )
    exp_rev_parser.add_argument("--dataset", default=str(DEFAULT_V1_DATASET_PATH))
    exp_rev_parser.add_argument("--splits", default=str(DEFAULT_V1_SPLIT_PATH))
    exp_rev_parser.add_argument("--catalog", default=None)
    exp_rev_parser.add_argument("--batch-name", default="v1_2_dev_batch_01")
    exp_rev_parser.add_argument("--batch-size", type=int, default=120)
    exp_rev_parser.add_argument("--seed", type=int, default=42)
    exp_rev_parser.add_argument("--exclude-split", action="append", default=["test", "pilot_test"])
    exp_rev_parser.add_argument("--output-dir", default=str(DEFAULT_REVIEW_BATCH_DIR))
    exp_rev_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    exp_rev_parser.set_defaults(handler=_cmd_export_review_batch)

    imp_rev_parser = subparsers.add_parser(
        "import-review-batch",
        help="Validate and append completed human review verdicts to an immutable ledger.",
    )
    imp_rev_parser.add_argument("--batch", required=True)
    imp_rev_parser.add_argument("--ledger", default=str(DEFAULT_REVIEW_LEDGER_PATH))
    imp_rev_parser.add_argument("--dataset", default=str(DEFAULT_V1_DATASET_PATH))
    imp_rev_parser.add_argument("--splits", default=str(DEFAULT_V1_SPLIT_PATH))
    imp_rev_parser.add_argument("--catalog", default=None)
    imp_rev_parser.add_argument(
        "--allow-sealed",
        action="store_true",
        help="Allow importing verdicts for sealed test/pilot_test items (independent adjudicator).",
    )
    imp_rev_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    imp_rev_parser.set_defaults(handler=_cmd_import_review_batch)

    pack_parser = subparsers.add_parser(
        "export-human-review-pack",
        help="Export blind first-pass CSV, adjudication CSV, and Markdown guide (no sealed test).",
    )
    pack_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    pack_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    pack_parser.add_argument("--catalog", default=None)
    pack_parser.add_argument(
        "--batch",
        default=None,
        help="Optional existing version-matched review batch JSON to merge (default: none).",
    )
    pack_parser.add_argument("--automated-decisions", default=None)
    pack_parser.add_argument("--exclude-split", action="append", default=["test", "pilot_test"])
    pack_parser.add_argument("--output-dir", default="artifacts/tmp/phase5_3_human_review")
    pack_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    pack_parser.set_defaults(handler=_cmd_export_human_review_pack)

    csv_conv_parser = subparsers.add_parser(
        "convert-review-csv",
        help="Convert a human-completed adjudication CSV into a validated review batch JSON.",
    )
    csv_conv_parser.add_argument("--csv", required=True)
    csv_conv_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    csv_conv_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    csv_conv_parser.add_argument("--catalog", default=None)
    csv_conv_parser.add_argument("--batch-name", default="v1_2_phase5_3_owner_pass")
    csv_conv_parser.add_argument("--output", required=True)
    csv_conv_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    csv_conv_parser.set_defaults(handler=_cmd_convert_review_csv)

    val_ch_parser = subparsers.add_parser(
        "validate-challenge",
        help="Validate an independently human-authored challenge JSONL and check overlap.",
    )
    val_ch_parser.add_argument("--challenge", required=True)
    val_ch_parser.add_argument("--dev-dataset", default=None)
    val_ch_parser.add_argument("--catalog", default=None)
    val_ch_parser.add_argument("--near-dup-threshold", type=float, default=0.78)
    val_ch_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    val_ch_parser.set_defaults(handler=_cmd_validate_challenge)

    brief_parser = subparsers.add_parser(
        "export-challenge-brief",
        help="Generate neutral challenge-set contributor instructions (no training examples).",
    )
    brief_parser.add_argument("--catalog", default=None)
    brief_parser.add_argument("--output", default=None)
    brief_parser.set_defaults(handler=_cmd_export_challenge_brief)

    enc_info_parser = subparsers.add_parser(
        "encoder-info",
        help="Inspect pinned frozen embedding encoder configuration and dependencies.",
    )
    enc_info_parser.add_argument("--config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    enc_info_parser.add_argument("--resolve-artifacts", action="store_true")
    enc_info_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    enc_info_parser.set_defaults(handler=_cmd_encoder_info)

    ext_emb_parser = subparsers.add_parser(
        "extract-embeddings",
        help="Extract or reuse cached float32 embeddings for allowed splits (train, dev).",
    )
    ext_emb_parser.add_argument("--config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ext_emb_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    ext_emb_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    ext_emb_parser.add_argument("--catalog", default=None)
    ext_emb_parser.add_argument(
        "--split", action="append", default=None, help="Split to extract (default: train and dev)."
    )
    ext_emb_parser.add_argument("--output-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    ext_emb_parser.add_argument("--batch-size", type=int, default=None)
    ext_emb_parser.add_argument("--num-threads", type=int, default=None)
    ext_emb_parser.add_argument("--max-seq-length", type=int, default=None)
    ext_emb_parser.add_argument("--local-files-only", action="store_true")
    ext_emb_parser.add_argument("--overwrite", action="store_true")
    ext_emb_parser.add_argument("--allow-sealed", action="store_true")
    ext_emb_parser.add_argument("--authorization-reason", default=None)
    ext_emb_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    ext_emb_parser.set_defaults(handler=_cmd_extract_embeddings)

    val_emb_parser = subparsers.add_parser(
        "validate-embeddings",
        help="Validate feature cache integrity, checksums, alignment, and compatibility.",
    )
    val_emb_parser.add_argument("--cache-dir", required=True)
    val_emb_parser.add_argument("--config", default=None)
    val_emb_parser.add_argument("--dataset", default=None)
    val_emb_parser.add_argument("--splits", default=None)
    val_emb_parser.add_argument("--split-name", default=None)
    val_emb_parser.add_argument("--catalog", default=None)
    val_emb_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    val_emb_parser.set_defaults(handler=_cmd_validate_embeddings)

    insp_emb_parser = subparsers.add_parser(
        "inspect-embeddings",
        help="Inspect metadata, shapes, norm stats, and checksums of a cached split.",
    )
    insp_emb_parser.add_argument("--cache-dir", required=True)
    insp_emb_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    insp_emb_parser.set_defaults(handler=_cmd_inspect_embeddings)

    bench_enc_parser = subparsers.add_parser(
        "benchmark-encoder",
        help="Benchmark CPU cold load, single latency, batch throughput, and peak memory.",
    )
    bench_enc_parser.add_argument("--config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    bench_enc_parser.add_argument("--dataset", default=None)
    bench_enc_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    bench_enc_parser.add_argument("--split", default="dev")
    bench_enc_parser.add_argument("--catalog", default=None)
    bench_enc_parser.add_argument("--sample-size", type=int, default=128)
    bench_enc_parser.add_argument("--batch-sizes", default="4,8")
    bench_enc_parser.add_argument("--warmup", type=int, default=3)
    bench_enc_parser.add_argument("--repeats", type=int, default=3)
    bench_enc_parser.add_argument("--num-threads", type=int, default=None)
    bench_enc_parser.add_argument("--max-seq-length", type=int, default=None)
    bench_enc_parser.add_argument("--local-files-only", action="store_true")
    bench_enc_parser.add_argument("--illustrative-similarity", action="store_true")
    bench_enc_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    bench_enc_parser.set_defaults(handler=_cmd_benchmark_encoder)

    td_parser = subparsers.add_parser(
        "train-dense",
        help="Train dense-feature classical classifiers on verified MiniLM caches (Phase 7).",
    )
    td_parser.add_argument("--config", default=str(DEFAULT_DENSE_CONFIG_PATH))
    td_parser.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    td_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    td_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    td_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    td_parser.add_argument("--catalog", default=None)
    td_parser.add_argument("--output-dir", default=str(DEFAULT_PHASE7_EXPERIMENTS_DIR))
    td_parser.add_argument("--model", action="append", default=None)
    td_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    td_parser.set_defaults(handler=_cmd_train_dense)

    tn_parser = subparsers.add_parser(
        "train-neural",
        help="Train CPU-only PyTorch neural classifiers on verified MiniLM caches (Phase 7).",
    )
    tn_parser.add_argument("--config", default=str(DEFAULT_NEURAL_CONFIG_PATH))
    tn_parser.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    tn_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    tn_parser.add_argument("--splits", default=str(DEFAULT_SPLIT_MANIFEST_PATH))
    tn_parser.add_argument("--embeddings-dir", default=str(DEFAULT_EMBEDDINGS_DIR))
    tn_parser.add_argument("--catalog", default=None)
    tn_parser.add_argument("--output-dir", default=str(DEFAULT_PHASE7_EXPERIMENTS_DIR))
    tn_parser.add_argument("--model", action="append", default=None)
    tn_parser.add_argument("--seed", action="append", default=None)
    tn_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    tn_parser.set_defaults(handler=_cmd_train_neural)

    cmp_p7 = subparsers.add_parser(
        "compare-phase7",
        help="Compare Phase 7 dense/neural models alongside v1.3 classical baselines.",
    )
    cmp_p7.add_argument("--experiments-dir", default=str(DEFAULT_PHASE7_EXPERIMENTS_DIR))
    cmp_p7.add_argument("--classical-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    cmp_p7.add_argument("--top", type=int, default=30)
    cmp_p7.add_argument("--json", action="store_true", help="Emit JSON output.")
    cmp_p7.set_defaults(handler=_cmd_compare_phase7)

    pred_p7 = subparsers.add_parser(
        "predict-phase7",
        help="Run live text -> ONNX MiniLM -> Phase 7 classifier prediction.",
    )
    pred_p7.add_argument("--model-dir", required=True)
    pred_p7.add_argument("--text", required=True)
    pred_p7.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    pred_p7.add_argument("--top-k", type=int, default=5)
    pred_p7.add_argument("--local-files-only", action="store_true")
    pred_p7.add_argument("--json", action="store_true", help="Emit JSON output.")
    pred_p7.set_defaults(handler=_cmd_predict_phase7)

    insp_p7 = subparsers.add_parser(
        "inspect-phase7-model",
        help="Verify checksum and inspect metadata of a saved Phase 7 model run.",
    )
    insp_p7.add_argument("--model-dir", required=True)
    insp_p7.add_argument("--json", action="store_true", help="Emit JSON output.")
    insp_p7.set_defaults(handler=_cmd_inspect_phase7_model)

    bench_p7 = subparsers.add_parser(
        "benchmark-phase7",
        help="Benchmark live end-to-end encoder + classifier latency for a Phase 7 run.",
    )
    bench_p7.add_argument("--model-dir", required=True)
    bench_p7.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    bench_p7.add_argument("--warmup", type=int, default=3)
    bench_p7.add_argument("--repeats", type=int, default=2)
    bench_p7.add_argument("--num-threads", type=int, default=4)
    bench_p7.add_argument("--top-k", type=int, default=5)
    bench_p7.add_argument("--local-files-only", action="store_true")
    bench_p7.add_argument("--json", action="store_true", help="Emit JSON output.")
    bench_p7.set_defaults(handler=_cmd_benchmark_phase7)

    cal_fit = subparsers.add_parser(
        "calibrate-fit",
        help="Fit and cross-fit Phase 8 confidence calibrators on the calibration split.",
    )
    cal_fit.add_argument("--config", default=str(DEFAULT_CALIBRATION_CONFIG_PATH))
    cal_fit.add_argument("--allow-calibration", action="store_true")
    cal_fit.add_argument("--authorization-reason", default=None)
    cal_fit.add_argument("--json", action="store_true", help="Emit JSON output.")
    cal_fit.set_defaults(handler=_cmd_calibrate_fit)

    cal_cmp = subparsers.add_parser(
        "calibrate-compare",
        help="Display Phase 8 out-of-fold calibration comparison table.",
    )
    cal_cmp.add_argument("--output-dir", default=str(DEFAULT_CALIBRATION_OUTPUT_DIR))
    cal_cmp.add_argument("--json", action="store_true", help="Emit JSON output.")
    cal_cmp.set_defaults(handler=_cmd_calibrate_compare)

    cal_insp = subparsers.add_parser(
        "calibrate-inspect",
        help="Verify checksum and inspect a saved Phase 8 calibrator artifact.",
    )
    cal_insp.add_argument("--artifact", required=True)
    cal_insp.add_argument("--json", action="store_true", help="Emit JSON output.")
    cal_insp.set_defaults(handler=_cmd_calibrate_inspect)

    cal_pred = subparsers.add_parser(
        "calibrate-predict",
        help="Generate calibrated closed-set tool probabilities (no tool execution).",
    )
    cal_pred.add_argument("--artifact", required=True)
    cal_pred.add_argument("--model-dir", default=None)
    cal_pred.add_argument("--text", required=True)
    cal_pred.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    cal_pred.add_argument("--top-k", type=int, default=5)
    cal_pred.add_argument("--local-files-only", action="store_true")
    cal_pred.add_argument("--json", action="store_true", help="Emit JSON output.")
    cal_pred.set_defaults(handler=_cmd_calibrate_predict)

    cal_bench = subparsers.add_parser(
        "calibrate-benchmark",
        help="Benchmark transformation latency and size of a saved calibrator artifact.",
    )
    cal_bench.add_argument("--artifact", required=True)
    cal_bench.add_argument("--batch-size", type=int, default=454)
    cal_bench.add_argument("--repeats", type=int, default=200)
    cal_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    cal_bench.set_defaults(handler=_cmd_calibrate_benchmark)

    ood_fit = subparsers.add_parser(
        "ood-fit",
        help="Fit Phase 9 OOD detectors and decision policies (requires --allow-policy).",
    )
    ood_fit.add_argument("--config", default=str(DEFAULT_PHASE9_CONFIG_PATH))
    ood_fit.add_argument("--allow-policy", action="store_true")
    ood_fit.add_argument("--authorization-reason", default=None)
    ood_fit.add_argument("--json", action="store_true", help="Emit JSON output.")
    ood_fit.set_defaults(handler=_cmd_ood_fit)

    ood_cmp = subparsers.add_parser(
        "ood-compare",
        help="Display Phase 9 OOD detection and selective prediction comparison.",
    )
    ood_cmp.add_argument("--output-dir", default=str(DEFAULT_PHASE9_OUTPUT_DIR))
    ood_cmp.add_argument("--json", action="store_true", help="Emit JSON output.")
    ood_cmp.set_defaults(handler=_cmd_ood_compare)

    pol_insp = subparsers.add_parser(
        "policy-inspect",
        help="Verify checksum and inspect a saved Phase 9 policy artifact.",
    )
    pol_insp.add_argument("--artifact", required=True)
    pol_insp.add_argument("--json", action="store_true", help="Emit JSON output.")
    pol_insp.set_defaults(handler=_cmd_policy_inspect)

    pol_pred = subparsers.add_parser(
        "policy-predict",
        help="Run end-to-end calibrated OOD + abstention policy inference on text.",
    )
    pol_pred.add_argument("--artifact", required=True)
    pol_pred.add_argument("--text", required=True)
    pol_pred.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    pol_pred.add_argument("--top-k", type=int, default=3)
    pol_pred.add_argument("--local-files-only", action="store_true")
    pol_pred.add_argument("--json", action="store_true", help="Emit JSON output.")
    pol_pred.set_defaults(handler=_cmd_policy_predict)

    pol_bench = subparsers.add_parser(
        "policy-benchmark",
        help="Benchmark live single-request latency and artifact size of a Phase 9 policy.",
    )
    pol_bench.add_argument("--artifact", required=True)
    pol_bench.add_argument("--text", default="Find all overdue invoices for Acme Corp")
    pol_bench.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    pol_bench.add_argument("--warmup", type=int, default=5)
    pol_bench.add_argument("--runs", type=int, default=30)
    pol_bench.add_argument("--local-files-only", action="store_true")
    pol_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    pol_bench.set_defaults(handler=_cmd_policy_benchmark)

    ret_build = subparsers.add_parser(
        "retrieval-build-index",
        help="Build and save a versioned, checksum-verified Phase 10 tool retrieval index.",
    )
    ret_build.add_argument("--catalog", default="catalog/tools_v2.json")
    ret_build.add_argument("--out-dir", default=str(DEFAULT_PHASE10_INDEX_DIR))
    ret_build.add_argument(
        "--strategy",
        default="full_catalog",
        choices=["id_name_desc", "structured_core", "full_catalog", "full_with_examples"],
    )
    ret_build.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ret_build.add_argument("--lexical-only", action="store_true")
    ret_build.add_argument("--include-inactive", action="store_true")
    ret_build.add_argument("--local-files-only", action="store_true")
    ret_build.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_build.set_defaults(handler=_cmd_retrieval_build_index)

    ret_insp = subparsers.add_parser(
        "retrieval-inspect-index",
        help="Verify checksums and inspect a saved Phase 10 retrieval index.",
    )
    ret_insp.add_argument("--index-dir", default=str(DEFAULT_PHASE10_INDEX_DIR))
    ret_insp.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_insp.set_defaults(handler=_cmd_retrieval_inspect_index)

    ret_search = subparsers.add_parser(
        "retrieval-search",
        help="Run lexical, semantic, or hybrid tool retrieval for a text query.",
    )
    ret_search.add_argument("--text", required=True)
    ret_search.add_argument("--index-dir", default=str(DEFAULT_PHASE10_INDEX_DIR))
    ret_search.add_argument("--catalog", default="catalog/tools_v2.json")
    ret_search.add_argument("--overlay", default=None)
    ret_search.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ret_search.add_argument(
        "--method",
        default="rrf_lexical_semantic",
        choices=[
            "keyword",
            "tfidf_word",
            "tfidf_char",
            "tfidf_wordchar",
            "bm25",
            "minilm_dense",
            "hybrid_linear",
            "rrf_lexical_semantic",
        ],
    )
    ret_search.add_argument("--top-k", type=int, default=5)
    ret_search.add_argument("--local-files-only", action="store_true")
    ret_search.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_search.set_defaults(handler=_cmd_retrieval_search)

    ret_train = subparsers.add_parser(
        "retrieval-train-ranker",
        help="Run the reproducible Phase 10 retrieval, ranking, unseen-tool & overlay suite.",
    )
    ret_train.add_argument("--config", default=str(DEFAULT_PHASE10_CONFIG_PATH))
    ret_train.add_argument("--local-files-only", action="store_true")
    ret_train.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_train.set_defaults(handler=_cmd_retrieval_train_ranker)

    ret_cmp = subparsers.add_parser(
        "retrieval-compare",
        help="Display Phase 10 retrieval, ranker, and unseen-tool comparison tables.",
    )
    ret_cmp.add_argument("--output-dir", default=str(DEFAULT_PHASE10_OUTPUT_DIR))
    ret_cmp.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_cmp.set_defaults(handler=_cmd_retrieval_compare)

    ret_ov = subparsers.add_parser(
        "retrieval-catalog-overlay",
        help="Register, update, disable, enable, or remove tools in an isolated overlay.",
    )
    ret_ov.add_argument(
        "--action",
        required=True,
        choices=["register", "update", "disable", "enable", "remove"],
    )
    ret_ov.add_argument("--catalog", default="catalog/tools_v2.json")
    ret_ov.add_argument("--overlay", required=True)
    ret_ov.add_argument("--tool-id", default=None)
    ret_ov.add_argument("--tool-json", default=None)
    ret_ov.add_argument("--reason", default=None)
    ret_ov.add_argument("--index-dir", default=None)
    ret_ov.add_argument("--out-index-dir", default=None)
    ret_ov.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ret_ov.add_argument("--local-files-only", action="store_true")
    ret_ov.set_defaults(handler=_cmd_retrieval_catalog_overlay)

    ret_pred = subparsers.add_parser(
        "retrieval-predict",
        help="Run combined retrieval and optional description-only learned ranking on text.",
    )
    ret_pred.add_argument("--text", required=True)
    ret_pred.add_argument("--index-dir", default=str(DEFAULT_PHASE10_INDEX_DIR))
    ret_pred.add_argument("--ranker-dir", default=None)
    ret_pred.add_argument("--catalog", default="catalog/tools_v2.json")
    ret_pred.add_argument("--overlay", default=None)
    ret_pred.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ret_pred.add_argument("--method", default="rrf_lexical_semantic")
    ret_pred.add_argument("--top-k", type=int, default=5)
    ret_pred.add_argument("--local-files-only", action="store_true")
    ret_pred.add_argument("--json", action="store_true", help="Emit JSON output.")
    ret_pred.set_defaults(handler=_cmd_retrieval_predict)

    ret_bench = subparsers.add_parser(
        "retrieval-benchmark",
        help="Benchmark warm in-memory retrieval/rerank latency and artifact sizes.",
    )
    ret_bench.add_argument("--index-dir", default=str(DEFAULT_PHASE10_INDEX_DIR))
    ret_bench.add_argument("--ranker-dir", default=None)
    ret_bench.add_argument("--catalog", default="catalog/tools_v2.json")
    ret_bench.add_argument("--embedding-config", default=str(DEFAULT_EMBEDDING_CONFIG_PATH))
    ret_bench.add_argument("--method", default="rrf_lexical_semantic")
    ret_bench.add_argument("--runs", type=int, default=20)
    ret_bench.add_argument("--warmup", type=int, default=3)
    ret_bench.add_argument("--local-files-only", action="store_true")
    ret_bench.set_defaults(handler=_cmd_retrieval_benchmark)

    # Phase 11 subcommands
    ext_p = subparsers.add_parser(
        "extract-args",
        help="Extract, normalize, and validate structured arguments for a known tool.",
    )
    ext_p.add_argument("--tool-id", required=True)
    ext_p.add_argument("--text", required=True)
    ext_p.add_argument("--catalog", default="catalog/tools_v2.json")
    ext_p.add_argument("--reference-datetime", default=None)
    ext_p.add_argument("--tagger-dir", default=None)
    ext_p.add_argument("--json", action="store_true", help="Emit JSON output.")
    ext_p.set_defaults(handler=_cmd_extract_args)

    val_p = subparsers.add_parser(
        "validate-args",
        help="Validate a JSON argument object strictly against a tool schema.",
    )
    val_p.add_argument("--tool-id", required=True)
    val_p.add_argument("--arguments-json", required=True)
    val_p.add_argument("--catalog", default="catalog/tools_v2.json")
    val_p.add_argument("--json", action="store_true", help="Emit JSON output.")
    val_p.set_defaults(handler=_cmd_validate_args)

    req_p = subparsers.add_parser(
        "inspect-tool-requirements",
        help="Inspect required, conditional (anyOf), and optional schema constraints.",
    )
    req_p.add_argument("--tool-id", required=True)
    req_p.add_argument("--catalog", default="catalog/tools_v2.json")
    req_p.add_argument("--json", action="store_true", help="Emit JSON output.")
    req_p.set_defaults(handler=_cmd_inspect_tool_requirements)

    tr_ext = subparsers.add_parser(
        "train-extractor",
        help="Train the weak BIO slot tagger and run full Phase 11 evaluation suite.",
    )
    tr_ext.add_argument("--dataset", default="data/v1_3_draft/dataset_v1_3_draft.jsonl")
    tr_ext.add_argument("--catalog", default="catalog/tools_v2.json")
    tr_ext.add_argument(
        "--splits", default="data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json"
    )
    tr_ext.add_argument("--policy-artifact", default=str(DEFAULT_PHASE9_POLICY_FILE))
    tr_ext.add_argument("--out-dir", default=str(DEFAULT_PHASE11_OUT_DIR))
    tr_ext.add_argument("--json", action="store_true", help="Emit JSON output.")
    tr_ext.set_defaults(handler=_cmd_train_extractor)

    ev_ext = subparsers.add_parser(
        "evaluate-extractor",
        help="Display saved Phase 11 evaluation metrics for one extraction method.",
    )
    ev_ext.add_argument(
        "--method",
        default="deterministic_schema_v1",
        choices=["deterministic_schema_v1", "weak_bio_logreg"],
    )
    ev_ext.add_argument("--out-dir", default=str(DEFAULT_PHASE11_OUT_DIR))
    ev_ext.add_argument("--json", action="store_true", help="Emit JSON output.")
    ev_ext.set_defaults(handler=_cmd_evaluate_extractor)

    cmp_ext = subparsers.add_parser(
        "compare-extractors",
        help="Compare deterministic and learned argument extraction methods.",
    )
    cmp_ext.add_argument("--out-dir", default=str(DEFAULT_PHASE11_OUT_DIR))
    cmp_ext.add_argument("--json", action="store_true", help="Emit JSON output.")
    cmp_ext.set_defaults(handler=_cmd_compare_extractors)

    prop_p = subparsers.add_parser(
        "predict-proposal",
        help="Run unified Phases 9-11 routing + extraction + validation proposal pipeline.",
    )
    prop_p.add_argument("--text", required=True)
    prop_p.add_argument("--policy-artifact", default=str(DEFAULT_PHASE9_POLICY_FILE))
    prop_p.add_argument("--catalog", default="catalog/tools_v2.json")
    prop_p.add_argument("--reference-datetime", default=None)
    prop_p.add_argument("--tagger-dir", default=None)
    prop_p.add_argument("--local-files-only", action="store_true")
    prop_p.add_argument("--json", action="store_true", help="Emit JSON output.")
    prop_p.set_defaults(handler=_cmd_predict_proposal)

    bench_ext = subparsers.add_parser(
        "benchmark-extractor",
        help="Benchmark warm CPU latency of argument extraction methods.",
    )
    bench_ext.add_argument("--catalog", default="catalog/tools_v2.json")
    bench_ext.add_argument("--tagger-dir", default=None)
    bench_ext.add_argument("--runs", type=int, default=100)
    bench_ext.set_defaults(handler=_cmd_benchmark_extractor)

    # Phase 12 — Synthetic Enterprise Sandbox
    sb_default = "artifacts/sandbox/toolselect_sandbox.sqlite3"
    sb_init = subparsers.add_parser(
        "sandbox-init", help="Initialize and seed the SQLite synthetic enterprise sandbox."
    )
    sb_init.add_argument("--db", default=sb_default)
    sb_init.add_argument("--no-seed", action="store_true")
    sb_init.add_argument("--json", action="store_true")
    sb_init.set_defaults(handler=_cmd_sandbox_init)

    sb_reset = subparsers.add_parser(
        "sandbox-reset", help="Reset and re-seed the sandbox DB (requires --confirm-reset)."
    )
    sb_reset.add_argument("--db", default=sb_default)
    sb_reset.add_argument("--confirm-reset", action="store_true")
    sb_reset.add_argument("--no-seed", action="store_true")
    sb_reset.add_argument("--json", action="store_true")
    sb_reset.set_defaults(handler=_cmd_sandbox_reset)

    sb_insp = subparsers.add_parser(
        "sandbox-inspect", help="Inspect sandbox table counts or entities in a tenant."
    )
    sb_insp.add_argument("--db", default=sb_default)
    sb_insp.add_argument("--sandbox-id", default="sandbox_acme")
    sb_insp.add_argument("--entity", default=None)
    sb_insp.add_argument("--limit", type=int, default=25)
    sb_insp.add_argument("--json", action="store_true")
    sb_insp.set_defaults(handler=_cmd_sandbox_inspect)

    sb_plan = subparsers.add_parser(
        "sandbox-plan", help="Create a validated, authorization-checked execution plan."
    )
    sb_plan.add_argument("--db", default=sb_default)
    sb_plan.add_argument("--catalog", default="catalog/tools_v2.json")
    sb_plan.add_argument("--tool-id", required=True)
    sb_plan.add_argument("--arguments-json", required=True)
    sb_plan.add_argument("--actor-id", default="admin_01")
    sb_plan.add_argument("--role", default="admin")
    sb_plan.add_argument("--sandbox-id", default="sandbox_acme")
    sb_plan.add_argument("--json", action="store_true")
    sb_plan.set_defaults(handler=_cmd_sandbox_plan)

    sb_exec = subparsers.add_parser(
        "sandbox-execute", help="Execute or dry-run a tool call inside the SQLite sandbox."
    )
    sb_exec.add_argument("--db", default=sb_default)
    sb_exec.add_argument("--catalog", default="catalog/tools_v2.json")
    sb_exec.add_argument("--tool-id", required=True)
    sb_exec.add_argument("--arguments-json", required=True)
    sb_exec.add_argument("--actor-id", default="admin_01")
    sb_exec.add_argument("--role", default="admin")
    sb_exec.add_argument("--sandbox-id", default="sandbox_acme")
    sb_exec.add_argument("--dry-run", action="store_true")
    sb_exec.add_argument("--confirmation-id", default=None)
    sb_exec.add_argument("--idempotency-key", default=None)
    sb_exec.add_argument("--json", action="store_true")
    sb_exec.set_defaults(handler=_cmd_sandbox_execute)

    sb_audit = subparsers.add_parser(
        "sandbox-audit", help="Inspect and filter the persistent sandbox execution audit log."
    )
    sb_audit.add_argument("--db", default=sb_default)
    sb_audit.add_argument("--sandbox-id", default=None)
    sb_audit.add_argument("--actor-id", default=None)
    sb_audit.add_argument("--tool-id", default=None)
    sb_audit.add_argument("--status", default=None)
    sb_audit.add_argument("--limit", type=int, default=50)
    sb_audit.add_argument("--json", action="store_true")
    sb_audit.set_defaults(handler=_cmd_sandbox_audit)

    sb_bench = subparsers.add_parser(
        "sandbox-benchmark", help="Benchmark SQLite sandbox execution latency."
    )
    sb_bench.add_argument("--db", default=sb_default)
    sb_bench.add_argument("--catalog", default="catalog/tools_v2.json")
    sb_bench.add_argument("--sandbox-id", default="sandbox_acme")
    sb_bench.add_argument("--runs", type=int, default=30)
    sb_bench.add_argument("--warmup", type=int, default=5)
    sb_bench.set_defaults(handler=_cmd_sandbox_benchmark)

    exec_req = subparsers.add_parser(
        "execute-request",
        help="Run full Phases 9-12 pipeline from natural-language request to audited execution.",
    )
    exec_req.add_argument("--text", required=True)
    exec_req.add_argument("--db", default=sb_default)
    exec_req.add_argument("--catalog", default="catalog/tools_v2.json")
    exec_req.add_argument("--policy-artifact", default=str(DEFAULT_PHASE9_POLICY_FILE))
    exec_req.add_argument("--reference-datetime", default=None)
    exec_req.add_argument("--tagger-dir", default=None)
    exec_req.add_argument("--actor-id", default="admin_01")
    exec_req.add_argument("--role", default="admin")
    exec_req.add_argument("--sandbox-id", default="sandbox_acme")
    exec_req.add_argument("--dry-run", action="store_true")
    exec_req.add_argument("--confirmation-id", default=None)
    exec_req.add_argument("--idempotency-key", default=None)
    exec_req.add_argument("--local-files-only", action="store_true")
    exec_req.add_argument("--json", action="store_true")
    exec_req.set_defaults(handler=_cmd_execute_request)

    mcp_insp = subparsers.add_parser(
        "mcp-inspect",
        help="Inspect deterministic MCP tool names, schemas, and capability metadata.",
    )
    mcp_insp.add_argument("--catalog", default="catalog/tools_v2.json")
    mcp_insp.add_argument("--allow-execution", action="store_true")
    mcp_insp.add_argument("--json", action="store_true")
    mcp_insp.set_defaults(handler=_cmd_mcp_inspect)

    mcp_serve = subparsers.add_parser(
        "mcp-serve",
        help="Run the optional local ToolSelect MCP stdio server (requires [mcp] extra).",
    )
    mcp_serve.set_defaults(handler=_cmd_mcp_serve)

    return parser


def _cmd_mcp_inspect(args: argparse.Namespace) -> int:
    from toolselect.mcp_naming import (
        build_mcp_tool_descriptor,
        build_meta_tool_descriptors,
        get_mcp_status_metadata,
    )

    catalog = load_catalog(args.catalog)
    status = get_mcp_status_metadata(
        catalog_version=catalog.catalog_version,
        tool_count=len(catalog.tools),
        allow_sandbox_execution=bool(args.allow_execution),
    )
    meta_tools = build_meta_tool_descriptors(allow_sandbox_execution=bool(args.allow_execution))
    cat_tools = [build_mcp_tool_descriptor(t) for t in catalog.tools]
    if args.json:
        print(
            json.dumps(
                {
                    "status": status,
                    "meta_tools": meta_tools,
                    "catalog_tools": cat_tools,
                },
                indent=2,
            )
        )
    else:
        print(f"MCP SDK installed: {status['sdk_installed']}")
        print(f"Supported transport: {status['transport']}")
        print(f"Catalog version: {catalog.catalog_version} ({len(cat_tools)} tools)")
        print(f"Meta-tools ({len(meta_tools)}): {', '.join(t['name'] for t in meta_tools)}")
        print(f"Allow sandbox execution: {bool(args.allow_execution)}")
    return 0


def _cmd_mcp_serve(_args: argparse.Namespace) -> int:
    from toolselect.mcp_server import serve_stdio_sync

    serve_stdio_sync()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stdout)
        return 0
    return int(args.handler(args))
