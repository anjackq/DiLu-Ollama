from __future__ import annotations

import importlib.util

from dilu.runtime.highway_scenario_spec import normalize_scenario_spec
from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.stress_v3 import runtime_cases
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.oracles import ObservableOracleConfig, ObservableStateOracle
from dilu.runtime.stress_v3.predicates import StressV3PredicateSpec
from dilu.runtime.stress_v3.snapshots import capture_observable_snapshot


def test_runtime_case_adapter_module_exists() -> None:
    assert importlib.util.find_spec("dilu.runtime.stress_v3.runtime_cases") is not None


def test_runtime_case_adapter_api_is_explicit() -> None:
    expected = {
        "RUNTIME_ADAPTER_VERSION",
        "EvidenceProducer",
        "PolicyCaseView",
        "RuntimeCaseLineage",
        "SimulatorCase",
        "StressV3RuntimeBundle",
        "compile_runtime_case",
        "compile_runtime_cases",
    }

    assert expected.issubset(vars(runtime_cases))


def test_all_candidate_cases_compile_to_deterministic_runtime_bundles() -> None:
    pairs = generate_candidate_pairs()

    first = runtime_cases.compile_runtime_cases(pairs)
    second = runtime_cases.compile_runtime_cases(pairs)

    assert first == second
    assert len(first) == 240
    assert len({item.lineage.runtime_case_sha256 for item in first}) == 240
    expected = {
        case.case_id: (pair, case)
        for pair in pairs
        for case in (pair.case_a, pair.case_b)
    }
    for bundle in first:
        payload = bundle.simulator_case.to_dict()
        pair, source_case = expected[payload["case_id"]]
        normalized = normalize_scenario_spec(
            payload["scenario_spec"],
            require_explicit_ids=True,
        )
        event_ids = {item["id"] for item in normalized["events"]}
        producers = bundle.evidence_producers

        assert bundle.lineage.adapter_version == runtime_cases.RUNTIME_ADAPTER_VERSION
        assert bundle.lineage.source_pair_fingerprint == pair.pair_fingerprint()
        assert (
            bundle.lineage.simulator_seed
            == source_case.scenario_parameters["scenario_seed"]
        )
        assert bundle.lineage.runtime_case_sha256 == document_sha256(payload)
        assert bundle.policy_view.to_dict() == {"episode_id": source_case.case_id}
        assert (
            StressV3PredicateSpec.from_mapping(payload["stress_v3"]["predicate"])
            == bundle.evaluator_spec
        )
        assert (
            tuple(rule.marker_id for rule in bundle.marker_program.rules)
            == bundle.evaluator_spec.recovery_order
        )
        assert len({item.evidence_id for item in producers}) == len(producers)
        assert {item.evidence_id for item in producers} == set(
            source_case.required_event_ids
        )
        assert {
            item.evidence_id for item in producers if item.source == "scheduled_event"
        }.issubset(event_ids)
        assert not (
            event_ids
            & {
                item.evidence_id
                for item in producers
                if item.source != "scheduled_event"
            }
        )
        lane_actions = set(source_case.valid_action_ids) & {0, 2}
        assert (bundle.evaluator_spec.target_lane_rank is not None) == bool(
            lane_actions
        )
        if not lane_actions:
            assert bundle.evaluator_spec.target_vehicle_id is None


def test_compiled_initial_snapshots_support_each_declared_observable_intent() -> None:
    pairs = generate_candidate_pairs()
    source_cases = {
        case.case_id: case for pair in pairs for case in (pair.case_a, pair.case_b)
    }

    for bundle in runtime_cases.compile_runtime_cases(pairs):
        payload = bundle.simulator_case.to_dict()
        source = source_cases[payload["case_id"]]
        oracle = ObservableStateOracle(
            ObservableOracleConfig(seed=bundle.lineage.simulator_seed)
        )
        snapshot = capture_observable_snapshot(
            payload["scenario_spec"],
            decision_index=0,
        )
        decision = oracle.decide(snapshot)

        assert decision.action_id in source.valid_action_ids, (
            source.case_id,
            decision,
        )
        assert decision.semantic_label in source.valid_semantic_labels, (
            source.case_id,
            decision,
        )


def test_cut_in_recovery_events_leave_a_step_for_the_slow_response() -> None:
    bundle = next(
        item
        for item in runtime_cases.compile_runtime_cases(generate_candidate_pairs())
        if item.simulator_case.category == "cut_in_then_recover"
        and item.simulator_case.case_id.endswith("-a")
    )
    events = {
        item["id"]: item["step"]
        for item in bundle.simulator_case.to_dict()["scenario_spec"]["events"]
    }

    assert events["cut_in"] == 1
    assert events["hazard_clear"] == 3
