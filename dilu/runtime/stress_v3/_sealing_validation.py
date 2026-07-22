from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from ..protocol_locks import document_sha256
from ._sealing_recompute import (
    recompute_candidate_outcomes,
    recompute_shortcut_outcomes,
)
from .schema import CounterfactualPair
from .validation import CandidateValidationOutcome, ShortcutMatrixOutcome


def validate_candidate_trajectories(
    pairs: tuple[CounterfactualPair, ...],
    schedule: Sequence[object],
    outcomes: tuple[CandidateValidationOutcome, ...],
    trajectories: tuple[Mapping[str, object], ...],
) -> tuple[CandidateValidationOutcome, ...]:
    recomputed = recompute_candidate_outcomes(pairs, schedule, trajectories)
    _require_recomputed_match("candidate", outcomes, recomputed)
    return recomputed


def validate_shortcut_trajectories(
    pairs: tuple[CounterfactualPair, ...],
    schedule: Sequence[object],
    outcomes: tuple[ShortcutMatrixOutcome, ...],
    trajectories: tuple[Mapping[str, object], ...],
) -> tuple[ShortcutMatrixOutcome, ...]:
    recomputed = recompute_shortcut_outcomes(pairs, schedule, trajectories)
    _require_recomputed_match("shortcut", outcomes, recomputed)
    return recomputed


def _require_recomputed_match(
    label: str,
    claimed: Sequence[object],
    recomputed: Sequence[object],
) -> None:
    if tuple(claimed) == tuple(recomputed):
        return
    claimed_by_id = {item.work_id: item for item in claimed}
    for expected in recomputed:
        if claimed_by_id.get(expected.work_id) != expected:
            raise ValueError(
                f"{label} outcome does not match independently recomputed evidence: "
                f"{expected.work_id}"
            )
    raise ValueError(f"{label} outcome coverage drifted from recomputed evidence.")


def validate_split(
    development_pairs: tuple[CounterfactualPair, ...],
    sealed_pairs: tuple[CounterfactualPair, ...],
) -> None:
    if len(development_pairs) != 20 or len(sealed_pairs) != 60:
        raise ValueError("Stress V3 split requires 20 development and 60 sealed pairs.")
    development_ids = {pair.pair_id for pair in development_pairs}
    sealed_ids = {pair.pair_id for pair in sealed_pairs}
    if development_ids & sealed_ids:
        raise ValueError("Development and sealed pair IDs must be disjoint.")
    development_seeds = {_scenario_seed(pair) for pair in development_pairs}
    sealed_seeds = {_scenario_seed(pair) for pair in sealed_pairs}
    if development_seeds & sealed_seeds:
        raise ValueError("Development and sealed scenario seeds must be disjoint.")
    if _parameter_hashes(development_pairs) & _parameter_hashes(sealed_pairs):
        raise ValueError("Development and sealed scenario parameters must be disjoint.")
    for category in {pair.category for pair in (*development_pairs, *sealed_pairs)}:
        development = tuple(
            pair for pair in development_pairs if pair.category == category
        )
        sealed = tuple(pair for pair in sealed_pairs if pair.category == category)
        partitions = Counter(
            pair.case_a.scenario_parameters["coverage_partition"] for pair in sealed
        )
        if len(development) != 2 or partitions != {
            "heldout_nuisance": 2,
            "mirrored": 2,
            "heldout_event": 2,
        }:
            raise ValueError("Stress V3 category split quotas drifted.")


def _scenario_seed(pair: CounterfactualPair) -> int:
    return int(pair.case_a.scenario_parameters["scenario_seed"])


def _parameter_hashes(pairs: tuple[CounterfactualPair, ...]) -> set[str]:
    return {
        document_sha256(dict(case.scenario_parameters))
        for pair in pairs
        for case in (pair.case_a, pair.case_b)
    }


__all__ = [
    "validate_candidate_trajectories",
    "validate_shortcut_trajectories",
    "validate_split",
]
