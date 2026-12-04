"""Configuration loading: default.yaml -> profile yaml -> local.yaml (each overrides the previous)."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where `override` is recursively merged into `base`."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at top level")
    return data


def load_config(profile: str | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    """Load the merged configuration.

    Args:
        profile: "laptop", "pi", ... (file config/<profile>.yaml). Defaults to env TRYON_PROFILE.
        config_dir: override the config directory (used by tests).
    """
    cfg_dir = config_dir or CONFIG_DIR
    profile = profile or os.environ.get("TRYON_PROFILE") or None
    cfg = _read_yaml(cfg_dir / "default.yaml")
    if profile and profile != "default":
        profile_path = cfg_dir / f"{profile}.yaml"
        if not profile_path.exists():
            raise FileNotFoundError(f"Unknown config profile '{profile}': {profile_path} not found")
        cfg = _deep_merge(cfg, _read_yaml(profile_path))
    cfg = _deep_merge(cfg, _read_yaml(cfg_dir / "local.yaml"))
    return cfg
