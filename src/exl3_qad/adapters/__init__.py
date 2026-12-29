"""Model adapter registry and auto-detection for unified EXL3 PTQ + QAD."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .base import ModelAdapter, ModelArchSummary, load_raw_model_config
from .mistral5 import Mistral5Adapter
from .muse_glimmer import MuseGlimmerAdapter, MuseGlimmerArchConfig
from .qwen38 import Qwen38Adapter

_REGISTRY: dict[str, ModelAdapter] = {}
_ALIASES: dict[str, str] = {}


def register_adapter(adapter: ModelAdapter, *, overwrite: bool = False) -> None:
    """Register a ``ModelAdapter`` instance by canonical name and aliases."""
    canonical = adapter.name.strip().lower()
    if not canonical:
        raise ValueError("adapter.name must be non-empty")
    if canonical in _REGISTRY and not overwrite:
        raise ValueError(f"adapter {canonical!r} is already registered")
    _REGISTRY[canonical] = adapter
    _ALIASES[canonical] = canonical
    for alias in getattr(adapter, "aliases", ()):
        a = str(alias).strip().lower()
        if a:
            _ALIASES[a] = canonical


def get_adapter(name: str) -> ModelAdapter:
    """Resolve an adapter by canonical name or alias."""
    key = name.strip().lower()
    canonical = _ALIASES.get(key)
    if canonical is None or canonical not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown model adapter {name!r}; registered: {available}")
    return _REGISTRY[canonical]


def list_adapters() -> list[str]:
    """Return sorted canonical names of all registered adapters."""
    return sorted(_REGISTRY)


def auto_detect_adapter(model_dir_or_config: str | Path | Mapping[str, Any]) -> ModelAdapter:
    """Auto-detect the matching ``ModelAdapter`` from a model directory or config dict."""
    if isinstance(model_dir_or_config, Mapping):
        raw = model_dir_or_config
    else:
        raw = load_raw_model_config(model_dir_or_config)
    matches = [adapter for adapter in _REGISTRY.values() if adapter.matches_config(raw)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = [m.name for m in matches]
        raise ValueError(f"ambiguous model config matched multiple adapters: {names}")
    model_type = raw.get("model_type") or raw.get("text_config", {}).get("model_type")
    raise ValueError(
        f"no registered adapter matched config (model_type={model_type!r}); "
        f"registered: {list_adapters()}"
    )


# Register built-in adapters
register_adapter(Mistral5Adapter())
register_adapter(MuseGlimmerAdapter())
register_adapter(Qwen38Adapter())

__all__ = [
    "ModelAdapter",
    "ModelArchSummary",
    "Mistral5Adapter",
    "MuseGlimmerAdapter",
    "MuseGlimmerArchConfig",
    "Qwen38Adapter",
    "register_adapter",
    "get_adapter",
    "list_adapters",
    "auto_detect_adapter",
]
