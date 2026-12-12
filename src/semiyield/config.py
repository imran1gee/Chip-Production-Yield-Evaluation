"""Typed dataset configuration loaded from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class DatasetSource(BaseModel):
    """One raw file that belongs to a dataset."""

    model_config = ConfigDict(frozen=True)

    name: str
    filename: str
    url: str | None = None
    extract: bool = False
    sha256: str | None = None
    manual_instructions: str | None = None


class DatasetConfig(BaseModel):
    """Configuration for one dataset. Expected values are optional contract checks."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    seed: int = 42
    raw_dir: Path
    processed_dir: Path
    expected_rows: int | None = None
    expected_features: int | None = None
    expected_fails: int | None = None
    sources: list[DatasetSource]


def load_config(path: str | Path) -> DatasetConfig:
    """Read a YAML file and validate it against DatasetConfig."""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a mapping at the top level")
    return DatasetConfig.model_validate(raw)
