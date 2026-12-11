"""Config loading: YAML defaults, dotted CLI overrides, resolved dump."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def resolve_path(p: str | Path) -> Path:
    """Resolve a config path: absolute stays, relative is taken from the project root."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load a YAML config and apply ``key.sub=value`` overrides."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return apply_overrides(cfg, overrides or [])


def parse_value(text: str) -> Any:
    """Parse an override value with YAML rules: 1 -> int, 0.5 -> float, true -> bool."""
    return yaml.safe_load(text) if text != "" else ""


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Return a copy of ``cfg`` with each ``a.b.c=value`` applied.

    Unknown keys raise ``KeyError`` so typos do not pass silently.
    """
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        node = cfg
        for p in parts[:-1]:
            if not isinstance(node, dict) or p not in node:
                raise KeyError(f"unknown config key {key!r}")
            node = node[p]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"unknown config key {key!r}")
        node[parts[-1]] = parse_value(raw)
    return cfg


def dump_config(cfg: dict, path: str | Path) -> Path:
    """Write the resolved config next to a run's outputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return path


def config_hash(cfg: dict) -> str:
    """Short stable hash of a resolved config (for results.csv)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def add_config_args(parser) -> None:
    """Add ``--config`` and trailing ``key.sub=value`` overrides to an argparse parser."""
    parser.add_argument(
        "--config", default=None, help="YAML config (default: configs/default.yaml)"
    )
    parser.add_argument("overrides", nargs="*", help="key.sub=value overrides")
