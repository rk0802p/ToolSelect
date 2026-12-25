"""Smoke tests verifying package import, metadata, and logging helper."""

from __future__ import annotations

import logging
from importlib.metadata import version

import pytest

import toolselect
from toolselect.logging_utils import configure_logging, normalize_log_level


def test_package_version_matches_metadata() -> None:
    assert toolselect.__version__ == "0.1.0"
    assert version("toolselect") == toolselect.__version__


def test_normalize_log_level_accepts_case_and_whitespace() -> None:
    assert normalize_log_level(" info ") == "INFO"
    assert normalize_log_level("debug") == "DEBUG"


def test_normalize_log_level_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        normalize_log_level("verbose")


def test_configure_logging_is_scoped_and_idempotent() -> None:
    logger_name = "toolselect._test_scoped_logger"
    logger = configure_logging("WARNING", logger_name=logger_name)
    try:
        assert logger.level == logging.WARNING
        assert logger.propagate is False
        initial_handler_count = len(logger.handlers)
        assert initial_handler_count == 1

        logger_again = configure_logging("DEBUG", logger_name=logger_name)
        assert logger_again is logger
        assert len(logger_again.handlers) == initial_handler_count
        assert logger_again.level == logging.DEBUG
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
