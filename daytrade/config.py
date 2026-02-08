from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class Config:
    raw: Dict[str, Any]
    path: Path

    def get(self, key: str, default: Any = None) -> Any:
        parts = key.split(".")
        current: Any = self.raw
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current

    def set(self, key: str, value: Any) -> None:
        parts = key.split(".")
        current: Any = self.raw
        for part in parts[:-1]:
            if part not in current or not isinstance(current[part], dict):
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value


ENV_OVERRIDES = {
    "DAYTRADE_CONFIG": "config.path",
    "DAYTRADE_PROVIDER_MODE": "app.provider_mode",
    "DAYTRADE_ACCOUNT_SIZE": "risk.account_size",
    "DAYTRADE_MAX_RISK": "risk.max_risk_per_trade",
    "DAYTRADE_MIN_RR": "risk.min_rr",
}


def load_config(path: Optional[str] = None) -> Config:
    cfg_path = Path(path or os.environ.get("DAYTRADE_CONFIG", "config.yaml")).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = Path.cwd() / cfg_path
    raw = yaml.safe_load(cfg_path.read_text())
    config = Config(raw=raw, path=cfg_path)
    apply_env_overrides(config)
    resolve_paths(config)
    return config


def apply_env_overrides(config: Config) -> None:
    for env_key, config_key in ENV_OVERRIDES.items():
        if env_key in os.environ:
            value = os.environ[env_key]
            config.set(config_key, value)


def resolve_paths(config: Config) -> None:
    base_dir = config.path.parent
    output_dir = config.get("app.output_dir")
    if output_dir:
        path = Path(output_dir).expanduser()
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        config.set("app.output_dir", str(path))

    universe_source = config.get("universe.source")
    if universe_source:
        source_text = str(universe_source)
        if source_text.lower() == "groww":
            return
        if source_text.startswith("http://") or source_text.startswith("https://"):
            return
        path = Path(source_text).expanduser()
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        config.set("universe.source", str(path))
