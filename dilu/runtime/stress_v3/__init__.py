"""Counterfactual Stress V3 benchmark contracts."""

from .schema import (
    CounterfactualCase,
    CounterfactualPair,
    DecisionSnapshotKey,
    DecisionWindow,
    IntentLabel,
    build_benchmark_document,
    load_pair_document,
    pair_document,
)
from .snapshots import (
    ScenarioDifference,
    canonical_scenario_diff,
    capture_observable_snapshot,
    nuisance_state_hash,
    shared_prefix_hash,
)

__all__ = [
    "CounterfactualCase",
    "CounterfactualPair",
    "DecisionSnapshotKey",
    "DecisionWindow",
    "IntentLabel",
    "ScenarioDifference",
    "build_benchmark_document",
    "canonical_scenario_diff",
    "capture_observable_snapshot",
    "load_pair_document",
    "nuisance_state_hash",
    "pair_document",
    "shared_prefix_hash",
]
