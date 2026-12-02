"""Configuration loader for data contracts and model/serving parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def load_data_contract(config_path: Path | None = None) -> dict[str, Any]:
    """Load `config/data_contract.yaml`."""
    return load_yaml(config_path or (CONFIG_DIR / "data_contract.yaml"))


def load_model_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load `config/model_config.yaml`."""
    return load_yaml(config_path or (CONFIG_DIR / "model_config.yaml"))


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
