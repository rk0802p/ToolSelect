"""Validated project configuration loader for ToolSelect.

Phase 1 intentionally keeps configuration minimal: project metadata, relative
workspace paths, and CPU-first runtime defaults. Future ML phases can extend
these schemas when actual experiment fields are consumed.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from toolselect.logging_utils import normalize_log_level


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or fails validation."""


def _validate_relative_path(value: str) -> str:
    """Require non-empty, portable relative paths without parent traversal."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Path must not be empty.")
    if PurePosixPath(cleaned).is_absolute() or PureWindowsPath(cleaned).is_absolute():
        raise ValueError(f"Path {value!r} must be relative to the repository root, not absolute.")
    parts = cleaned.replace("\\", "/").split("/")
    if ".." in parts:
        raise ValueError(f"Path {value!r} must not contain parent traversal ('..').")
    return cleaned


class ProjectMetadata(BaseModel):
    """Identity metadata for the project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    description: str = Field(min_length=1)


class PathsConfig(BaseModel):
    """Portable, repo-relative directory layout for current and historical artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_dir: str = Field(default="catalog")
    catalog_file: str = Field(default="catalog/tools_v2.json")
    historical_v1_catalog_file: str = Field(default="catalog/tools_v1.json")
    data_dir: str = Field(default="data")
    current_dataset_file: str = Field(default="data/v1_3_draft/dataset_v1_3_draft.jsonl")
    current_splits_dir: str = Field(default="data/v1_3_draft/splits")
    current_split_manifest: str = Field(
        default="data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json"
    )
    current_baselines_config_file: str = Field(default="configs/baselines_v1_3.yaml")
    historical_v1_2_dataset_file: str = Field(default="data/v1_2_draft/dataset_v1_2_draft.jsonl")
    historical_v1_2_split_manifest: str = Field(
        default="data/v1_2_draft/splits/dataset_v1_2_draft_5way_seed42.json"
    )
    historical_v1_2_experiments_dir: str = Field(default="artifacts/experiments_v1_2")
    historical_v1_1_dataset_file: str = Field(default="data/v1_1_draft/dataset_v1_1_draft.jsonl")
    historical_v1_1_split_manifest: str = Field(
        default="data/v1_1_draft/splits/dataset_v1_1_draft_5way_seed42.json"
    )
    historical_v1_1_experiments_dir: str = Field(default="artifacts/experiments_v1_1")
    pilot_dataset_file: str = Field(default="data/pilot/pilot_v0_1.jsonl")
    pilot_splits_dir: str = Field(default="data/pilot/splits")
    artifacts_dir: str = Field(default="artifacts")
    experiments_dir: str = Field(default="artifacts/experiments_v1_3")
    historical_pilot_experiments_dir: str = Field(default="artifacts/experiments")
    embeddings_dir: str = Field(default="artifacts/embeddings")
    embeddings_config_file: str = Field(default="configs/embeddings_minilm_l6_v2.yaml")

    @field_validator(
        "catalog_dir",
        "catalog_file",
        "historical_v1_catalog_file",
        "data_dir",
        "current_dataset_file",
        "current_splits_dir",
        "current_split_manifest",
        "current_baselines_config_file",
        "historical_v1_2_dataset_file",
        "historical_v1_2_split_manifest",
        "historical_v1_2_experiments_dir",
        "historical_v1_1_dataset_file",
        "historical_v1_1_split_manifest",
        "historical_v1_1_experiments_dir",
        "pilot_dataset_file",
        "pilot_splits_dir",
        "artifacts_dir",
        "experiments_dir",
        "historical_pilot_experiments_dir",
        "embeddings_dir",
        "embeddings_config_file",
    )
    @classmethod
    def _check_relative(cls, value: str) -> str:
        return _validate_relative_path(value)


class RuntimeConfig(BaseModel):
    """CPU-first runtime settings consumed by tooling and future ML phases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: Literal["cpu"] = "cpu"
    num_threads: int = Field(default=6, ge=1, le=128)
    seed: int = Field(default=42, ge=0)
    dry_run_default: bool = True
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, value: str) -> str:
        return normalize_log_level(value)


class ToolSelectConfig(BaseModel):
    """Top-level validated configuration object."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project: ProjectMetadata
    paths: PathsConfig = Field(default_factory=PathsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_config(path: str | Path) -> ToolSelectConfig:
    """Load and strictly validate a YAML project configuration file.

    Raises:
        ConfigError: If the file is missing, unreadable, invalid YAML, not a
            mapping at the top level, or fails Pydantic schema validation.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read configuration file {config_path}: {exc}") from exc

    try:
        parsed: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ConfigError(
            f"Configuration root in {config_path} must be a YAML mapping, "
            f"got {type(parsed).__name__}."
        )

    try:
        return ToolSelectConfig.model_validate(parsed)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}:\n{exc}") from exc
