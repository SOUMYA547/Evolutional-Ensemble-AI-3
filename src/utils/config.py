"""YAML configuration loading with profile merging."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    return ROOT


def resolve_path(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_yaml(path) -> Dict[str, Any]:
    with open(resolve_path(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def deep_update(base: Dict[str, Any], upd: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursive dict merge (lists and scalars in ``upd`` replace those in ``base``)."""
    out = copy.deepcopy(base)
    for key, val in (upd or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def config_hash(cfg: Dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:10]


def load_experiment_config(profile: Optional[str] = None,
                           overrides: Optional[Dict[str, Any]] = None,
                           path: str = "configs/experiment.yaml") -> Dict[str, Any]:
    raw = load_yaml(path)
    name = profile or raw.get("default_profile", "quick")
    profiles = raw.get("profiles", {})
    if name not in profiles:
        raise ValueError(f"Unknown profile '{name}'. Available: {sorted(profiles)}")
    cfg = deep_update(raw.get("defaults", {}), profiles[name])
    cfg = deep_update(cfg, overrides or {})
    cfg["profile"] = name
    cfg["config_hash"] = config_hash(cfg)
    return cfg


def load_datasets_config(path: str = "configs/datasets.yaml") -> Dict[str, Any]:
    return load_yaml(path)
