"""Lightweight logging configuration for ToolSelect."""

from __future__ import annotations

import logging
import sys
from typing import Final

VALID_LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"


def normalize_log_level(level: str) -> str:
    """Validate and uppercase a log level name."""
    normalized = level.strip().upper()
    if normalized not in VALID_LOG_LEVELS:
        allowed = ", ".join(VALID_LOG_LEVELS)
        raise ValueError(f"Invalid log level {level!r}. Expected one of: {allowed}.")
    return normalized


def configure_logging(level: str = "INFO", *, logger_name: str = "toolselect") -> logging.Logger:
    """Configure a scoped package logger without mutating the root logger.

    Keeping handler attachment scoped to ``logger_name`` prevents duplicate
    log lines in tests and avoids side effects when ToolSelect is imported as
    a library.
    """
    normalized = normalize_log_level(level)
    logger = logging.getLogger(logger_name)
    logger.setLevel(normalized)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)

    for handler in logger.handlers:
        handler.setLevel(normalized)

    return logger
