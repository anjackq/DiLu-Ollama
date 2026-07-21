from __future__ import annotations

import hashlib
import json
from typing import Mapping

from ..protocol_locks import document_sha256
from ._category_contracts import CATEGORY_CONTRACTS, CategoryContract
from .schema import (
    CounterfactualCase,
    CounterfactualPair,
    DecisionSnapshotKey,
    DecisionWindow,
    IntentLabel,
    build_benchmark_document,
)


GENERATOR_VERSION = "stress_v3_generator_v1"
DEFAULT_MASTER_SEED = 20270713
CANDIDATE_ROLE_ORDER = (
    "dev_1",
    "dev_2",
    "nuisance_1",
    "nuisance_2",
    "mirror_1",
    "mirror_2",
    "event_1",
    "event_2",
    "dev_reserve",
    "nuisance_reserve",
    "mirror_reserve",
    "event_reserve",
)
_ROLE_PARTITIONS = {
    "dev": "development",
    "nuisance": "heldout_nuisance",
    "mirror": "mirrored",
    "event": "heldout_event",
}


def generate_candidate_pairs(
    *,
    master_seed: int = DEFAULT_MASTER_SEED,
) -> tuple[CounterfactualPair, ...]:
    _require_uint32("master_seed", master_seed)
    pairs = tuple(
        _build_pair(contract, role, master_seed=master_seed)
        for contract in CATEGORY_CONTRACTS
        for role in CANDIDATE_ROLE_ORDER
    )
    seeds = [pair.case_a.scenario_parameters["scenario_seed"] for pair in pairs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Stress V3 candidate scenario seeds collided.")
    return pairs


def candidate_bundle_bytes(
    pairs: tuple[CounterfactualPair, ...],
) -> bytes:
    _validate_candidate_ledger(pairs)
    document = build_benchmark_document(
        pairs,
        benchmark_version="stress_v3_0_candidates",
    )
    document.pop("benchmark_fingerprint")
    master_seeds = {
        pair.case_a.scenario_parameters["generator_master_seed"] for pair in pairs
    }
    if len(master_seeds) != 1:
        raise ValueError("Stress V3 candidate ledger mixes generator master seeds.")
    document["generator_version"] = GENERATOR_VERSION
    document["generator_master_seed"] = master_seeds.pop()
    document["candidate_role_order"] = list(CANDIDATE_ROLE_ORDER)
    document["benchmark_fingerprint"] = document_sha256(document)
    return (
        json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _build_pair(
    contract: CategoryContract,
    role: str,
    *,
    master_seed: int,
) -> CounterfactualPair:
    partition = _partition_for_role(role)
    scenario_seed = _derived_seed(master_seed, contract.category, role)
    pair_id = f"sv3-{contract.category}-{role}"
    base = _base_parameters(
        contract,
        role,
        partition,
        scenario_seed,
        master_seed=master_seed,
    )
    parameters_a = {**base, contract.intervention_field: contract.value_a}
    parameters_b = {**base, contract.intervention_field: contract.value_b}
    nuisance_hash = document_sha256({"scenario_parameters": base})
    prefix_hash = document_sha256(
        {
            "generator_version": GENERATOR_VERSION,
            "pair_id": pair_id,
            "scenario_seed": scenario_seed,
            "nuisance_state_hash": nuisance_hash,
        }
    )
    snapshot = DecisionSnapshotKey(
        pair_id=pair_id,
        decision_snapshot_id=f"snapshot-{pair_id}",
        nuisance_state_hash=nuisance_hash,
        shared_prefix_hash=prefix_hash,
    )
    common: dict[str, object] = {
        "pair_id": pair_id,
        "template_id": contract.category,
        "category": contract.category,
        "intervention_field": contract.intervention_field,
        "snapshot_key": snapshot,
    }
    case_a = _case(
        case_id=f"{pair_id}-a",
        member="A",
        intervention_value=contract.value_a,
        scenario_parameters=parameters_a,
        valid_action_ids=contract.valid_action_set_a,
        valid_semantic_labels=contract.valid_semantic_set_a,
        required_event_ids=contract.required_events_a,
        endpoint_predicate=_endpoint_predicate(contract, member="A"),
        common=common,
    )
    case_b = _case(
        case_id=f"{pair_id}-b",
        member="B",
        intervention_value=contract.value_b,
        scenario_parameters=parameters_b,
        valid_action_ids=contract.valid_action_set_b,
        valid_semantic_labels=contract.valid_semantic_set_b,
        required_event_ids=contract.required_events_b,
        endpoint_predicate=_endpoint_predicate(contract, member="B"),
        common=common,
    )
    return CounterfactualPair(
        pair_id=pair_id,
        template_id=contract.category,
        category=contract.category,
        intervention_field=contract.intervention_field,
        value_a=contract.value_a,
        value_b=contract.value_b,
        nuisance_state_hash=nuisance_hash,
        shared_prefix_hash=prefix_hash,
        decision_snapshot_key=snapshot,
        eligible_decision_window=DecisionWindow(
            start_index=0,
            end_index=_decision_window_end(contract.transform_family),
        ),
        case_a=case_a,
        case_b=case_b,
    )


def _case(
    *,
    case_id: str,
    member: str,
    intervention_value: object,
    scenario_parameters: Mapping[str, object],
    valid_action_ids: tuple[int, ...],
    valid_semantic_labels: tuple[IntentLabel, ...],
    required_event_ids: tuple[str, ...],
    endpoint_predicate: Mapping[str, object],
    common: Mapping[str, object],
) -> CounterfactualCase:
    return CounterfactualCase(
        case_id=case_id,
        member=member,
        intervention_value=intervention_value,
        scenario_parameters=scenario_parameters,
        valid_action_ids=valid_action_ids,
        valid_semantic_labels=valid_semantic_labels,
        required_event_ids=required_event_ids,
        endpoint_predicate=endpoint_predicate,
        **common,
    )


def _base_parameters(
    contract: CategoryContract,
    role: str,
    partition: str,
    scenario_seed: int,
    *,
    master_seed: int,
) -> dict[str, object]:
    role_index = CANDIDATE_ROLE_ORDER.index(role)
    category_index = CATEGORY_CONTRACTS.index(contract)
    return {
        "category_index": category_index,
        "coverage_partition": partition,
        "coverage_role": role,
        "ego_lane_rank": 1 + category_index % 2,
        "ego_speed_mps": 20.0 + (role_index % 3),
        "event_composition_id": f"event-{partition}-{role_index % 3}",
        "generator_master_seed": master_seed,
        "lane_count": 4,
        "lead_gap_m": 20.0 + 2.0 * (role_index % 4),
        "lead_speed_mps": 14.0 + float(category_index % 5),
        "nuisance_profile_id": f"nuisance-{partition}-{role_index % 2}",
        "role_index": role_index,
        "scenario_seed": scenario_seed,
        "shortcut_policy_id": contract.adversarial_shortcut_policy,
    }


def _endpoint_predicate(
    contract: CategoryContract,
    *,
    member: str,
) -> dict[str, object]:
    semantics = (
        contract.valid_semantic_set_a
        if member == "A"
        else contract.valid_semantic_set_b
    )
    return {
        "predicate_id": contract.endpoint_predicate_id,
        "expected_primary_intent": semantics[0].value,
        "member": member,
        "target_identity": contract.target_identity,
    }


def _partition_for_role(role: str) -> str:
    prefix = role.split("_", 1)[0]
    try:
        return _ROLE_PARTITIONS[prefix]
    except KeyError as error:
        raise ValueError(f"Unknown Stress V3 coverage role: {role}") from error


def _decision_window_end(transform_family: str) -> int:
    return 4 if transform_family in {"maneuver_wait", "true_false_opening"} else 2


def _derived_seed(master_seed: int, category: str, role: str) -> int:
    payload = f"{GENERATOR_VERSION}|{master_seed}|{category}|{role}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big", signed=False)


def _validate_candidate_ledger(pairs: tuple[CounterfactualPair, ...]) -> None:
    if not isinstance(pairs, tuple) or len(pairs) != 120:
        raise ValueError("Stress V3 candidate ledger requires exactly 120 pairs.")
    expected = tuple(
        (contract.category, role)
        for contract in CATEGORY_CONTRACTS
        for role in CANDIDATE_ROLE_ORDER
    )
    observed = tuple(
        (pair.category, pair.case_a.scenario_parameters["coverage_role"])
        for pair in pairs
    )
    if observed != expected:
        raise ValueError("Stress V3 candidate ledger order drifted.")


def _require_uint32(name: str, value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > 0xFFFFFFFF
    ):
        raise ValueError(f"{name} must be a uint32 integer.")


__all__ = [
    "CANDIDATE_ROLE_ORDER",
    "CATEGORY_CONTRACTS",
    "DEFAULT_MASTER_SEED",
    "GENERATOR_VERSION",
    "CategoryContract",
    "candidate_bundle_bytes",
    "generate_candidate_pairs",
]
