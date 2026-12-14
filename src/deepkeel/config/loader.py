"""Load a YAML experiment, apply command-line overrides, validate, and import project modules."""

from __future__ import annotations

import copy
import importlib
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from deepkeel.config.schema import ExperimentConfig


class ConfigError(ValueError):
    """A config that cannot be used. The message says what to fix."""


def set_nested(d: dict[str, Any], keys: list[str], value: Any) -> None:
    for key in keys[:-1]:
        node = d.get(key)
        if node is None:
            node = d[key] = {}
        elif not isinstance(node, dict):
            raise ConfigError(f"Cannot set '{'.'.join(keys)}': '{key}' is not a section")
        d = node
    d[keys[-1]] = value


def apply_overrides(raw: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides. Values are parsed as YAML, so ``1e-4``, ``true``, ``[a, b]`` work."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override '{item}' must look like key.path=value")
        key, value = item.split("=", 1)
        set_nested(raw, key.strip().split("."), yaml.safe_load(value))
    return raw


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``extra`` onto ``base``. Lists, scalars and empty dicts replace; a dict with
    ``_replace: true`` replaces the whole section instead of merging into it."""
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: vv for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and v and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file. A top-level ``extends: other.yaml`` merges this file on top of another.

    Use ``_replace: true`` inside a section to replace it rather than merge, for example to swap a
    backbone-and-head model for a registered custom model.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    parent = raw.pop("extends", None)
    if parent:
        raw = _merge(read_yaml(path.parent / parent), raw)
    return raw


def import_modules(modules: Iterable[str], search_path: Path | None = None) -> None:
    """Import project modules so their ``@REGISTRY.register`` decorators run."""
    if search_path is not None and str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError as err:
            raise ConfigError(f"Could not import '{module}' listed under imports: {err}") from err


def load_config(
    source: str | Path | dict[str, Any], overrides: Iterable[str] = (), import_project: bool = True
) -> ExperimentConfig:
    """Load and validate an experiment config from a YAML path or a dict."""
    raw = copy.deepcopy(source) if isinstance(source, dict) else read_yaml(source)  # overrides must not leak back
    raw = apply_overrides(raw, overrides)
    try:
        cfg = ExperimentConfig.model_validate(raw)
    except ValidationError as err:
        lines = [f"  {'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        raise ConfigError("Invalid config:\n" + "\n".join(lines)) from None
    if import_project and cfg.imports:
        import_modules(cfg.imports, search_path=Path.cwd())
    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
