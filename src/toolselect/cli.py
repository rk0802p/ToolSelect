"""Command-line interface for ToolSelect (Phase 3 pilot dataset foundation).

Only real, implemented commands are exposed here. Training, embedding,
evaluation, retrieval, routing, and serving commands will be added in their
respective phases.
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
from toolselect.config import ConfigError, load_config
from toolselect.dataset import (
    DatasetError,
    compute_dataset_stats,
    load_and_validate_dataset,
)
from toolselect.dedup import audit_duplicates
from toolselect.logging_utils import VALID_LOG_LEVELS, configure_logging
from toolselect.splits import (
    SplitError,
    create_group_splits,
    load_split_manifest,
    save_split_manifest,
    verify_split_manifest,
)

DEFAULT_CONFIG_PATH = Path("configs/project.yaml")
DEFAULT_DATASET_PATH = Path("data/pilot/pilot_v0_1.jsonl")
DEFAULT_SPLIT_OUTPUT_PATH = Path("data/pilot/splits/pilot_v0_1_seed42.json")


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
        "phase_status": "Phase 3 pilot dataset & leakage prevention (no trained model yet)",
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
                require_no_missing_labels=args.require_full_coverage,
                require_no_missing_tools=args.require_full_coverage,
            )
            if errors:
                logger.error("Split verification failed:\n  %s", "\n  ".join(errors))
                return 1
            if not args.verify_only:
                save_split_manifest(manifest, output_path)
    except (CatalogError, DatasetError, SplitError) as exc:
        logger.error("%s", exc)
        return 1

    payload = {
        "status": "verified" if args.verify_only else "written",
        "manifest_path": str(output_path),
        "manifest_hash": manifest.content_hash(),
        "seed": manifest.seed,
        "algorithm": manifest.algorithm,
        "summary": manifest.summary,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        verb = "Verified" if args.verify_only else "Wrote"
        print(f"{verb} split manifest: {output_path}")
        print(f"Algorithm:     {manifest.algorithm} (seed={manifest.seed})")
        print(f"Manifest hash: {payload['manifest_hash']}")
        for sname, sinfo in manifest.summary["splits"].items():
            print(
                f"  {sname:<10} n={sinfo['example_count']:>3} "
                f"({sinfo['actual_ratio']:.4f}, delta={sinfo['ratio_delta']:+.4f}) "
                f"groups={sinfo['group_count']:>3} tools={sinfo['covered_tool_count']}/30 "
                f"missing_tools={sinfo['missing_tools']} missing_labels={sinfo['missing_labels']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolselect",
        description=(
            "ToolSelect — CPU-first, trainable tool selection and routing engine "
            "(Phase 3 pilot dataset & leakage prevention; no trained model yet)."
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
        help="Path to JSON tool catalog (default: repo catalog/tools_v1.json or bundled copy).",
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
        help="Path to JSON tool catalog (default: repo catalog/tools_v1.json or bundled copy).",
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
        help="Path to JSON tool catalog (default: repo catalog/tools_v1.json or bundled copy).",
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
        help="Create or verify a deterministic group-aware split manifest.",
    )
    split_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    split_parser.add_argument("--catalog", default=None)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--train-ratio", type=float, default=0.70)
    split_parser.add_argument("--dev-ratio", type=float, default=0.15)
    split_parser.add_argument("--test-ratio", type=float, default=0.15)
    split_parser.add_argument("--output", default=str(DEFAULT_SPLIT_OUTPUT_PATH))
    split_parser.add_argument("--verify-only", action="store_true")
    split_parser.add_argument("--require-full-coverage", action="store_true")
    split_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    split_parser.set_defaults(handler=_cmd_split_dataset)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stdout)
        return 0
    return int(args.handler(args))
