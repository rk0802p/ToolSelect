"""Tests for the minimal ToolSelect CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import toolselect
from toolselect.cli import main

REPO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "project.yaml"


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"toolselect {toolselect.__version__}" in captured.out


def test_cli_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "usage: toolselect" in captured.out
    assert "info" in captured.out
    assert "check-config" in captured.out
    assert "validate-catalog" in captured.out
    assert "list-tools" in captured.out
    assert "show-tool" in captured.out
    assert "validate-dataset" in captured.out
    assert "dataset-stats" in captured.out
    assert "audit-dataset" in captured.out
    assert "split-dataset" in captured.out
    assert "train-baselines" in captured.out
    assert "evaluate-baselines" in captured.out
    assert "compare-experiments" in captured.out
    assert "predict-tool" in captured.out
    assert "benchmark-baselines" in captured.out


def test_cli_info_json(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["info", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "toolselect"
    assert payload["version"] == toolselect.__version__
    assert "phases 0-15" in payload["phase_status"].lower()
    assert "autonomous dataset verification closed" in payload["phase_status"].lower()
    assert "optional future enhancement" in payload["phase_status"].lower()
    assert payload["current_catalog"] == "catalog/tools_v2.json"
    assert (
        payload["current_dataset"]
        == "dataset-v1.3-draft (frozen provisional, autonomous verification closed)"
    )
    assert (
        payload["current_split_manifest"]
        == "data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json"
    )
    assert payload["current_baselines_config"] == "configs/baselines_v1_3.yaml"
    assert payload["current_embeddings_config"] == "configs/embeddings_minilm_l6_v2.yaml"


def test_cli_check_config_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["check-config", "--config", str(REPO_CONFIG), "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "valid"
    assert payload["config"]["runtime"]["device"] == "cpu"


def test_cli_check_config_missing_file_returns_nonzero(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    exit_code = main(["--log-level", "ERROR", "check-config", "--config", str(missing)])
    assert exit_code == 1


def test_module_entrypoint_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "toolselect", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "ToolSelect" in result.stdout
