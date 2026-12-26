"""Command-line interface for ToolSelect (Phase 5.2 quality gate & provisional v1.1 baselines).

Only real, implemented commands are exposed here. Embedding, neural head,
calibration, OOD, retrieval, sandbox, API, and ONNX commands will be added in
their respective phases.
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
from toolselect.experiments import (
    benchmark_router,
    load_experiment_suite_config,
    load_experiments,
    load_model_artifact,
    run_cv_experiment,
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

# Current authoritative defaults (Phase 5.2: catalog v2 + dataset-v1.1-draft)
DEFAULT_BASELINE_CONFIG_PATH = Path("configs/baselines_v1_1.yaml")
DEFAULT_DATASET_PATH = Path("data/v1_1_draft/dataset_v1_1_draft.jsonl")
DEFAULT_SPLIT_MANIFEST_PATH = Path("data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json")
DEFAULT_REVIEW_BATCH_DIR = Path("data/v1_1_draft/review_batches")
DEFAULT_REVIEW_LEDGER_PATH = Path("data/v1_1_draft/review_ledger.jsonl")
DEFAULT_EXPERIMENTS_DIR = Path("artifacts/experiments_v1_1")

# Preserved historical artifact paths (explicitly separated from current defaults)
DEFAULT_HISTORICAL_PILOT_DATASET_PATH = Path("data/pilot/pilot_v0_1.jsonl")
DEFAULT_HISTORICAL_PILOT_SPLIT_PATH = Path("data/pilot/splits/pilot_v0_1_seed42.json")
DEFAULT_HISTORICAL_V1_0_DATASET_PATH = Path("data/v1_draft/dataset_v1_0_draft.jsonl")
DEFAULT_HISTORICAL_V1_0_SPLIT_PATH = Path(
    "data/v1_draft/splits/dataset_v1_0_draft_5way_seed42.json"
)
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
        "current_dataset": "dataset-v1.1-draft (unreviewed)",
        "phase_status": (
            "Phase 5.2 quality gate (dataset-v1.1-draft + catalog/tools_v2.json, "
            "human review pending, provisional v1.1 classical baselines)"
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


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolselect",
        description=(
            "ToolSelect — CPU-first, trainable tool selection and routing engine "
            "(Phase 5.2 quality gate: catalog v2, dataset-v1.1-draft, review pack & baselines)."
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
    exp_rev_parser.add_argument("--batch-name", default="v1_1_dev_batch_01")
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
        "--batch", default=str(DEFAULT_REVIEW_BATCH_DIR / "v1_1_dev_batch_01.json")
    )
    pack_parser.add_argument("--automated-decisions", default=None)
    pack_parser.add_argument("--exclude-split", action="append", default=["test", "pilot_test"])
    pack_parser.add_argument("--output-dir", default="artifacts/tmp/phase5_2_human_review")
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
    csv_conv_parser.add_argument("--batch-name", default="v1_1_phase5_2_owner_pass")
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stdout)
        return 0
    return int(args.handler(args))
