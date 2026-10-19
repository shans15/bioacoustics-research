"""YAML config loading and resolved-config dumping.

Config over constants (CLAUDE.md section 2.5): all paths, sample rates, window
lengths, class lists and hyperparameters live in ``configs/*.yaml``. This module
loads them into plain dictionaries, resolves a ``defaults:`` include block, and can
dump the fully-resolved config next to a run's outputs for reproducibility.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a single YAML file into a dict.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed mapping (empty dict if the file is empty).

    Raises:
        FileNotFoundError: If the file does not exist.
        TypeError: If the top-level YAML value is not a mapping.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: str | Path, base_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a config, resolving a top-level ``defaults:`` include block.

    A ``defaults:`` mapping lists other YAML files (relative to ``base_dir`` or the
    repo cwd) to merge *under* the current file — the current file wins on conflict.

    Args:
        path: Path to the config YAML.
        base_dir: Directory that ``defaults:`` paths are resolved against. Defaults
            to the current working directory (so ``configs/...`` paths work).

    Returns:
        The fully-merged config dict, with ``defaults`` removed.
    """
    path = Path(path)
    cfg = load_yaml(path)
    defaults = cfg.pop("defaults", None)
    if not defaults:
        return cfg

    root = Path(base_dir) if base_dir is not None else Path.cwd()
    merged: dict[str, Any] = {}
    for _name, rel in defaults.items():
        merged = _deep_merge(merged, load_yaml(root / rel))
    return _deep_merge(merged, cfg)


def config_hash(cfg: dict[str, Any]) -> str:
    """Return a short stable hash of a resolved config (for embedding metadata)."""
    import hashlib
    import json

    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def dump_resolved(cfg: dict[str, Any], out_path: str | Path) -> Path:
    """Write a resolved config to ``out_path`` as YAML and return the path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=True, default_flow_style=False)
    return out_path
