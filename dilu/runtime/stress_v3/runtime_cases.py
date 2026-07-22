"""Compile causal Stress V3 cases into simulator-owned runtime bundles."""

from __future__ import annotations

from dataclasses import dataclass
import json

from ..protocol_locks import document_sha256
from ._runtime_templates import (
    build_scenario_spec,
    evidence_sources,
    instruction_for,
    predicate_mapping,
)
from .predicates import StressV3PredicateSpec
from .runtime_evidence import MarkerProgram, build_marker_program
from .schema import CounterfactualCase, CounterfactualPair


RUNTIME_ADAPTER_VERSION = "stress_v3_runtime_adapter_v1"


@dataclass(frozen=True)
class EvidenceProducer:
    evidence_id: str
    source: str

    def __post_init__(self) -> None:
        if not self.evidence_id or self.evidence_id != self.evidence_id.strip():
            raise ValueError("Evidence producer requires a canonical ID.")
        allowed = {
            "scheduled_event",
            "state_transition",
            "vehicle_pass",
            "window_constraint",
            "progress_state",
            "derived_marker",
        }
        if self.source not in allowed:
            raise ValueError("Evidence producer source is not supported.")


@dataclass(frozen=True)
class PolicyCaseView:
    episode_id: str

    def __post_init__(self) -> None:
        if not self.episode_id or self.episode_id != self.episode_id.strip():
            raise ValueError("Policy view requires an opaque episode ID.")

    def to_dict(self) -> dict[str, str]:
        return {"episode_id": self.episode_id}


@dataclass(frozen=True)
class RuntimeCaseLineage:
    adapter_version: str
    source_pair_fingerprint: str
    runtime_case_sha256: str
    simulator_seed: int


@dataclass(frozen=True)
class SimulatorCase:
    case_id: str
    category: str
    seed: int
    canonical_json: str

    def to_dict(self) -> dict[str, object]:
        value = json.loads(self.canonical_json)
        if not isinstance(value, dict):
            raise ValueError("Simulator case payload must be a JSON object.")
        return value


@dataclass(frozen=True)
class StressV3RuntimeBundle:
    simulator_case: SimulatorCase
    policy_view: PolicyCaseView
    evaluator_spec: StressV3PredicateSpec
    evidence_producers: tuple[EvidenceProducer, ...]
    marker_program: MarkerProgram
    lineage: RuntimeCaseLineage


def compile_runtime_case(
    pair: CounterfactualPair,
    case: CounterfactualCase,
) -> StressV3RuntimeBundle:
    _validate_pair_case(pair, case)
    source_pairs = evidence_sources(case)
    producers = tuple(EvidenceProducer(*item) for item in source_pairs)
    predicate = predicate_mapping(pair, case, source_pairs)
    evaluator_spec = StressV3PredicateSpec.from_mapping(predicate)
    payload = _runtime_payload(pair, case, predicate=predicate)
    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    simulator_case = SimulatorCase(
        case_id=case.case_id,
        category=case.category,
        seed=int(case.scenario_parameters["scenario_seed"]),
        canonical_json=canonical_json,
    )
    return StressV3RuntimeBundle(
        simulator_case=simulator_case,
        policy_view=PolicyCaseView(episode_id=case.case_id),
        evaluator_spec=evaluator_spec,
        evidence_producers=producers,
        marker_program=build_marker_program(payload),
        lineage=RuntimeCaseLineage(
            adapter_version=RUNTIME_ADAPTER_VERSION,
            source_pair_fingerprint=pair.pair_fingerprint(),
            runtime_case_sha256=document_sha256(payload),
            simulator_seed=int(case.scenario_parameters["scenario_seed"]),
        ),
    )


def compile_runtime_cases(
    pairs: tuple[CounterfactualPair, ...],
) -> tuple[StressV3RuntimeBundle, ...]:
    if not isinstance(pairs, tuple) or not pairs:
        raise ValueError("Runtime compilation requires immutable candidate pairs.")
    if not all(isinstance(pair, CounterfactualPair) for pair in pairs):
        raise ValueError("Runtime compilation received an invalid pair.")
    bundles = tuple(
        compile_runtime_case(pair, case)
        for pair in pairs
        for case in (pair.case_a, pair.case_b)
    )
    hashes = tuple(item.lineage.runtime_case_sha256 for item in bundles)
    if len(hashes) != len(set(hashes)):
        raise ValueError("Compiled runtime case hashes must be unique.")
    return bundles


def _runtime_payload(
    pair: CounterfactualPair,
    case: CounterfactualCase,
    *,
    predicate: dict[str, object],
) -> dict[str, object]:
    lane_count = int(case.scenario_parameters["lane_count"])
    return {
        "case_id": case.case_id,
        "pair_id": pair.pair_id,
        "category": case.category,
        "instruction": instruction_for(case.category),
        "seed": int(case.scenario_parameters["scenario_seed"]),
        "time_limit_sec": 12.0,
        "difficulty": "hard",
        "case_group": pair.pair_id,
        "tags": ["stress_v3", "causal_pair", "failure_analysis_only"],
        "env_overrides": {"lanes_count": lane_count},
        "success_criteria": {},
        "scenario_spec": build_scenario_spec(case),
        "stress_v3": {
            "artifact_type": "stress_v3_case_v1",
            "schema_version": 1,
            "adapter_version": RUNTIME_ADAPTER_VERSION,
            "pair_id": pair.pair_id,
            "template_id": pair.template_id,
            "member": case.member,
            "decision_snapshot_key": case.snapshot_key.to_dict(),
            "valid_action_ids": list(case.valid_action_ids),
            "valid_semantic_labels": [
                item.value for item in case.valid_semantic_labels
            ],
            "evidence_contract": [
                {"evidence_id": evidence_id, "source": source}
                for evidence_id, source in evidence_sources(case)
            ],
            "predicate": predicate,
        },
    }


def _validate_pair_case(
    pair: CounterfactualPair,
    case: CounterfactualCase,
) -> None:
    if not isinstance(pair, CounterfactualPair):
        raise ValueError("Runtime compiler requires a CounterfactualPair.")
    if not isinstance(case, CounterfactualCase):
        raise ValueError("Runtime compiler requires a CounterfactualCase.")
    if case not in (pair.case_a, pair.case_b):
        raise ValueError("Runtime case does not belong to the supplied pair.")


__all__ = [
    "RUNTIME_ADAPTER_VERSION",
    "EvidenceProducer",
    "PolicyCaseView",
    "RuntimeCaseLineage",
    "SimulatorCase",
    "StressV3RuntimeBundle",
    "compile_runtime_case",
    "compile_runtime_cases",
]
