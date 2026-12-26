"""Tests for YAML project configuration loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolselect.config import ConfigError, load_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "project.yaml"


def test_load_repository_project_config() -> None:
    config = load_config(REPO_CONFIG)
    assert config.project.name == "ToolSelect"
    assert config.paths.catalog_file == "catalog/tools_v2.json"
    assert config.paths.historical_v1_catalog_file == "catalog/tools_v1.json"
    assert config.paths.current_dataset_file == "data/v1_3_draft/dataset_v1_3_draft.jsonl"
    assert (
        config.paths.current_split_manifest
        == "data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json"
    )
    assert config.paths.current_baselines_config_file == "configs/baselines_v1_3.yaml"
    assert config.paths.experiments_dir == "artifacts/experiments_v1_3"
    assert config.paths.historical_v1_2_dataset_file == "data/v1_2_draft/dataset_v1_2_draft.jsonl"
    assert (
        config.paths.historical_v1_2_split_manifest
        == "data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json"
    )
    assert config.paths.historical_v1_2_experiments_dir == "artifacts/experiments_v1_2"
    assert config.paths.historical_v1_1_dataset_file == "data/v1_1_draft/dataset_v1_1_draft.jsonl"
    assert (
        config.paths.historical_v1_1_split_manifest
        == "data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json"
    )
    assert config.paths.historical_v1_1_experiments_dir == "artifacts/experiments_v1_1"
    assert config.paths.historical_pilot_experiments_dir == "artifacts/experiments"
    assert config.runtime.device == "cpu"
    assert config.runtime.num_threads == 6
    assert config.runtime.seed == 42
    assert config.runtime.dry_run_default is True
    assert config.runtime.log_level == "INFO"


def test_load_config_missing_file_raises_config_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing)


def test_load_config_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("project: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(bad_yaml)


def test_load_config_non_mapping_root_raises_config_error(tmp_path: Path) -> None:
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML mapping"):
        load_config(list_yaml)


def test_load_config_rejects_unknown_field(tmp_path: Path) -> None:
    extra_field = tmp_path / "extra.yaml"
    extra_field.write_text(
        "project:\n  name: ToolSelect\n  stage: test\n  description: desc\n  unexpected: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Configuration validation failed"):
        load_config(extra_field)


@pytest.mark.parametrize(
    "bad_path",
    [
        "/etc/passwd",
        "C:\\Windows\\System32",
        "../outside",
        "data/../../secret",
        "   ",
    ],
)
def test_load_config_rejects_non_portable_paths(tmp_path: Path, bad_path: str) -> None:
    bad_cfg = tmp_path / "bad_path.yaml"
    bad_cfg.write_text(
        "project:\n"
        "  name: ToolSelect\n"
        "  stage: test\n"
        "  description: desc\n"
        "paths:\n"
        f"  data_dir: {json.dumps(bad_path)}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Configuration validation failed"):
        load_config(bad_cfg)


def test_load_config_rejects_invalid_device_and_threads(tmp_path: Path) -> None:
    gpu_cfg = tmp_path / "gpu.yaml"
    gpu_cfg.write_text(
        "project:\n"
        "  name: ToolSelect\n"
        "  stage: test\n"
        "  description: desc\n"
        "runtime:\n"
        "  device: cuda\n"
        "  num_threads: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Configuration validation failed"):
        load_config(gpu_cfg)
