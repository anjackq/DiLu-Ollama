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
from .generator import (
    CANDIDATE_ROLE_ORDER,
    CATEGORY_CONTRACTS,
    GENERATOR_VERSION,
    candidate_bundle_bytes,
    generate_candidate_pairs,
)

__all__ = [
    "CANDIDATE_ROLE_ORDER",
    "CATEGORY_CONTRACTS",
    "CounterfactualCase",
    "CounterfactualPair",
    "DecisionSnapshotKey",
    "DecisionWindow",
    "IntentLabel",
    "GENERATOR_VERSION",
    "ScenarioDifference",
    "build_benchmark_document",
    "candidate_bundle_bytes",
    "canonical_scenario_diff",
    "capture_observable_snapshot",
    "generate_candidate_pairs",
    "load_pair_document",
    "nuisance_state_hash",
    "pair_document",
    "shared_prefix_hash",
]
