from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class AttackConfig:
    model: Dict[str, Any]
    data: Dict[str, Any]
    attack: Dict[str, Any]
    output_dir: str = "outputs/default"
    device: str = "cuda:0"
    seed: int = 0
    smoke: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def model_name(self) -> str:
        return str(self.model["name"]).lower()


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> AttackConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    raw = _expand_paths(raw)
    if overrides:
        raw = _deep_update(raw, overrides)
    known = {k: raw.get(k) for k in ("model", "data", "attack", "output_dir", "device", "seed", "smoke")}
    extras = {k: v for k, v in raw.items() if k not in known}
    known["extras"] = extras
    return AttackConfig(**known)


def _deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def _expand_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_paths(v) for v in value]
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value
