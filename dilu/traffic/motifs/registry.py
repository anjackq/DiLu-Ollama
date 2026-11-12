"""Motif registry and factory."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .base import Motif

MOTIFS: dict[str, type] = {}


def register_motif(name: str) -> Callable[[type], type]:
    def decorator(cls: type) -> type:
        if name in MOTIFS:
            raise ValueError(f"Motif {name!r} is already registered.")
        cls.kind = name
        MOTIFS[name] = cls
        return cls

    return decorator


def build_motif(spec: Mapping[str, Any]) -> Motif:
    """``{"type": <registered name>, "params": {...}}`` -> motif instance."""
    name = spec["type"]
    if name not in MOTIFS:
        raise KeyError(f"Unknown motif type: {name!r}.")
    return MOTIFS[name](**dict(spec.get("params") or {}))


__all__ = ["MOTIFS", "build_motif", "register_motif"]
