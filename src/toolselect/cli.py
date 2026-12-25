"""Command-line interface for ToolSelect (Phase 2 catalog foundation).

Only real, implemented commands are exposed here. Training, evaluation,
retrieval, routing, and serving commands will be added in their respective
phases.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from toolselect import __version__
from toolselect.catalog import (
    AvailabilityStatus,
    CatalogError,
    ConfirmationPolicy,
    RiskLevel,
    ToolOperation,
    load_catalog,
)
from toolselect.config import ConfigError, load_config
from toolselect.logging_utils import VALID_LOG_LEVELS, configure_logging

DEFAULT_CONFIG_PATH = Path("configs/project.yaml")
DEFAULT_CATALOG_PATH = Path("catalog/tools_v1.json")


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
        "phase_status": "Phase 2 catalog & labeling foundation (no dataset or trained model yet)",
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
            f"Paths:    catalog={config.paths.catalog_file}, data={config.paths.data_dir}, "
            f"artifacts={config.paths.artifacts_dir}"
        )
    return 0


def _cmd_validate_catalog(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    catalog_path = Path(args.catalog)
    try:
        catalog = load_catalog(catalog_path)
    except CatalogError as exc:
        logger.error("%s", exc)
        return 1

    digest = catalog.content_hash()
    payload = {
        "status": "valid",
        "catalog_path": str(catalog_path),
        "catalog_id": catalog.catalog_id,
        "catalog_version": catalog.catalog_version,
        "schema_version": catalog.schema_version,
        "tool_count": len(catalog.tools),
        "domain_counts": catalog.domain_counts(),
        "risk_counts": catalog.risk_counts(),
        "content_hash": digest,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Catalog valid: {catalog_path}")
        print(f"Catalog ID:      {catalog.catalog_id} v{catalog.catalog_version}")
        print(f"Schema version:  {catalog.schema_version}")
        print(f"Tools:           {len(catalog.tools)} across {len(catalog.domains)} domains")
        print(
            f"Domains:         {', '.join(f'{k}={v}' for k, v in payload['domain_counts'].items())}"
        )
        print(
            f"Risk tiers:      {', '.join(f'{k}={v}' for k, v in payload['risk_counts'].items())}"
        )
        print(f"SHA-256 hash:    {digest}")
    return 0


def _cmd_list_tools(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_level)
    catalog_path = Path(args.catalog)
    try:
        catalog = load_catalog(catalog_path)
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
    catalog_path = Path(args.catalog)
    try:
        catalog = load_catalog(catalog_path)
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


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolselect",
        description=(
            "ToolSelect — CPU-first, trainable tool selection and routing engine "
            "(Phase 2 catalog & labeling foundation; no dataset or trained model yet)."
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
    info_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit runtime information as formatted JSON.",
    )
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
    check_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit validated configuration summary as formatted JSON.",
    )
    check_parser.set_defaults(handler=_cmd_check_config)

    validate_catalog_parser = subparsers.add_parser(
        "validate-catalog",
        help="Load, validate, and hash a ToolSelect JSON tool catalog.",
    )
    validate_catalog_parser.add_argument(
        "--catalog",
        default=str(DEFAULT_CATALOG_PATH),
        help="Path to canonical JSON tool catalog (default: %(default)s).",
    )
    validate_catalog_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit catalog validation summary and SHA-256 hash as JSON.",
    )
    validate_catalog_parser.set_defaults(handler=_cmd_validate_catalog)

    list_tools_parser = subparsers.add_parser(
        "list-tools",
        help="List tools in a catalog with optional metadata filters.",
    )
    list_tools_parser.add_argument(
        "--catalog",
        default=str(DEFAULT_CATALOG_PATH),
        help="Path to canonical JSON tool catalog (default: %(default)s).",
    )
    list_tools_parser.add_argument("--domain", help="Filter by domain identifier.")
    list_tools_parser.add_argument(
        "--risk",
        choices=[level.value for level in RiskLevel],
        help="Filter by risk level.",
    )
    list_tools_parser.add_argument(
        "--availability",
        choices=[status.value for status in AvailabilityStatus],
        help="Filter by availability status.",
    )
    list_tools_parser.add_argument(
        "--operation",
        choices=[op.value for op in ToolOperation],
        help="Filter by read/write operation type.",
    )
    list_tools_parser.add_argument(
        "--confirmation",
        choices=[policy.value for policy in ConfirmationPolicy],
        help="Filter by confirmation policy.",
    )
    list_tools_parser.add_argument("--permission", help="Filter by exact required permission.")
    list_tools_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit matching tools as formatted JSON.",
    )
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
        default=str(DEFAULT_CATALOG_PATH),
        help="Path to canonical JSON tool catalog (default: %(default)s).",
    )
    output_group = show_tool_parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Emit full canonical tool definition as JSON.",
    )
    output_group.add_argument(
        "--mcp",
        action="store_true",
        help="Emit MCP-compatible {name, description, inputSchema} descriptor as JSON.",
    )
    show_tool_parser.set_defaults(handler=_cmd_show_tool)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stdout)
        return 0
    return int(args.handler(args))
