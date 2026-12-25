"""Minimal command-line interface for ToolSelect (Phase 1 foundation).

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
from toolselect.config import ConfigError, load_config
from toolselect.logging_utils import VALID_LOG_LEVELS, configure_logging

DEFAULT_CONFIG_PATH = Path("configs/project.yaml")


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
        "phase_status": "Phase 1 foundation only (no trained router or model installed)",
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
            f"Paths:    catalog={config.paths.catalog_dir}, data={config.paths.data_dir}, "
            f"artifacts={config.paths.artifacts_dir}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="toolselect",
        description=(
            "ToolSelect — CPU-first, trainable tool selection and routing engine "
            "(Phase 1 foundation; no trained model exists yet)."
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stdout)
        return 0
    return int(args.handler(args))
