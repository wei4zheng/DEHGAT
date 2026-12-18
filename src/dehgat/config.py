from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _resolve_data_path(raw_value: str, repo_root: Path) -> str:
    """Resolve relative dataset paths against DEHGAT_DATA_DIR (if set) or repo root."""
    p = Path(raw_value)
    if p.is_absolute():
        return str(p)
    data_dir_env = os.environ.get("DEHGAT_DATA_DIR")
    if data_dir_env:
        parts = p.parts
        rel = Path(*parts[1:]) if parts and parts[0] == "data" else p
        return str((Path(data_dir_env).expanduser().resolve() / rel))
    return str((repo_root / p).resolve())


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and resolve relative dataset/cache paths."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")

    repo_root = Path(__file__).resolve().parents[2]
    ds = config.get("dataset")
    if isinstance(ds, dict):
        for key in ("raw_path", "raw_dir", "processed_dir"):
            if isinstance(ds.get(key), str):
                ds[key] = _resolve_data_path(ds[key], repo_root)
    graph = config.get("graph")
    if isinstance(graph, dict) and isinstance(graph.get("stats_cache_dir"), str):
        graph["stats_cache_dir"] = _resolve_data_path(graph["stats_cache_dir"], repo_root)
    return config
