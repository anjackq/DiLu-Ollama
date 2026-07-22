"""Gym-free loading for deterministic Stress V3 candidate inputs."""

from __future__ import annotations

import json
from pathlib import Path

from ..path_utils import read_json_object_strict
from .generator import candidate_bundle_bytes, generate_candidate_pairs
from .schema import CounterfactualPair, load_pair_document


def load_candidate_pairs(path: Path) -> tuple[CounterfactualPair, ...]:
    document = read_json_object_strict(path, artifact_name="Stress V3 candidate bundle")
    values = document.get("pairs")
    if not isinstance(values, list):
        raise ValueError("Candidate bundle requires a pair list.")
    pairs = tuple(load_pair_document(item) for item in values)
    expected = json.loads(candidate_bundle_bytes(generate_candidate_pairs()))
    if document != expected:
        raise ValueError(
            "Candidate bundle did not verify by deterministic regeneration."
        )
    return pairs


__all__ = ["load_candidate_pairs"]
