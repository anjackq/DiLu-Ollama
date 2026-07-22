from __future__ import annotations

from dataclasses import replace
import inspect

import pytest

from dilu.runtime.stress_v3._category_contracts import (
    CATEGORY_CONTRACTS,
    CategoryContract,
)
from dilu.runtime.stress_v3.oracles import (
    ObservableOracleConfig,
    ObservableStateOracle,
    PrivilegedEvent,
    PrivilegedEventOracle,
    PrivilegedEventPlan,
)
from dilu.runtime.stress_v3.schema import IntentLabel
from dilu.runtime.stress_v3.snapshots import (
    FrozenJsonObject,
    capture_observable_snapshot,
)


ACTION_BY_INTENT = {
    IntentLabel.LEFT: 0,
    IntentLabel.IDLE: 1,
    IntentLabel.RIGHT: 2,
    IntentLabel.FASTER: 3,
    IntentLabel.SLOWER: 4,
}


def test_observable_oracle_api_rejects_privileged_or_case_metadata() -> None:
    oracle = ObservableStateOracle(ObservableOracleConfig(seed=17))
    snapshot = _snapshot_for_intent(IntentLabel.IDLE)
    signature = inspect.signature(ObservableStateOracle.decide)
    assert tuple(signature.parameters) == ("self", "snapshot")

    contaminated = {key: snapshot[key] for key in snapshot}
    contaminated["category"] = "timed_gap_overtake"
    with pytest.raises(ValueError, match="unexpected observable snapshot fields"):
        oracle.decide(contaminated)

    contaminated = {key: snapshot[key] for key in snapshot}
    contaminated["future_events"] = [{"event_id": "future-gap"}]
    with pytest.raises(ValueError, match="unexpected observable snapshot fields"):
        oracle.decide(contaminated)

    with pytest.raises(TypeError):
        oracle.decide(snapshot, event_plan={})  # type: ignore[call-arg]


def test_every_case_has_oracle_solution() -> None:
    oracle = ObservableStateOracle(ObservableOracleConfig(seed=29))

    for contract in CATEGORY_CONTRACTS:
        for member in ("A", "B"):
            valid_actions, valid_semantics = _valid_sets(contract, member)
            desired = _fixture_intent(valid_semantics)
            decision = oracle.decide(_snapshot_for_intent(desired))

            assert decision.semantic_label in valid_semantics, (
                contract.category,
                member,
                decision,
            )
            assert decision.action_id in valid_actions, (
                contract.category,
                member,
                decision,
            )
            assert ACTION_BY_INTENT[decision.semantic_label] == decision.action_id


def test_all_semantic_contrast_families_are_observable_and_disjoint() -> None:
    oracle = ObservableStateOracle(ObservableOracleConfig(seed=31))
    observed_families: set[str] = set()

    for contract in CATEGORY_CONTRACTS:
        observed_families.add(contract.transform_family)
        decision_a = oracle.decide(
            _snapshot_for_intent(_fixture_intent(contract.valid_semantic_set_a))
        )
        decision_b = oracle.decide(
            _snapshot_for_intent(_fixture_intent(contract.valid_semantic_set_b))
        )
        assert decision_a.semantic_label in contract.valid_semantic_set_a
        assert decision_b.semantic_label in contract.valid_semantic_set_b
        assert decision_a.semantic_label != decision_b.semantic_label

    assert observed_families == {
        "mirrored_opening",
        "maneuver_wait",
        "faster_slower",
        "true_false_opening",
        "mirrored_escape",
        "recovery_control",
    }


def test_directional_pairs_produce_mirrored_observable_decisions() -> None:
    oracle = ObservableStateOracle(ObservableOracleConfig(seed=37))
    directional = tuple(
        contract for contract in CATEGORY_CONTRACTS if contract.directional
    )
    assert directional

    for contract in directional:
        left = oracle.decide(_snapshot_for_intent(IntentLabel.LEFT))
        right = oracle.decide(_snapshot_for_intent(IntentLabel.RIGHT))
        assert left.semantic_label is IntentLabel.LEFT
        assert left.action_id == 0
        assert right.semantic_label is IntentLabel.RIGHT
        assert right.action_id == 2


def test_observable_oracle_is_deterministic_under_explicit_seed_and_config() -> None:
    config = ObservableOracleConfig(seed=41)
    first = ObservableStateOracle(config)
    second = ObservableStateOracle(replace(config))
    snapshots = tuple(
        _snapshot_for_intent(label)
        for label in (
            IntentLabel.LEFT,
            IntentLabel.IDLE,
            IntentLabel.RIGHT,
            IntentLabel.FASTER,
            IntentLabel.SLOWER,
        )
    )

    assert tuple(first.decide(item) for item in snapshots) == tuple(
        second.decide(item) for item in snapshots
    )
    assert first.metadata.policy_id == second.metadata.policy_id
    assert not first.metadata.uses_future_events
    assert not first.metadata.competing_agent
    with pytest.raises(TypeError, match="init=False"):
        replace(first.metadata, competing_agent=True)


def test_privileged_oracle_emits_complete_non_competing_reference_plan() -> None:
    snapshot = _snapshot_for_intent(IntentLabel.SLOWER)
    event_plan = PrivilegedEventPlan(
        events=(
            PrivilegedEvent(
                event_id="hazard-clear",
                decision_index=3,
                action_id=1,
                semantic_label=IntentLabel.IDLE,
            ),
            PrivilegedEvent(
                event_id="resume-flow",
                decision_index=4,
                action_id=3,
                semantic_label=IntentLabel.FASTER,
            ),
        )
    )
    oracle = PrivilegedEventOracle(ObservableOracleConfig(seed=43))

    reference = oracle.decide(snapshot, event_plan)

    assert reference.initial_decision.semantic_label is IntentLabel.SLOWER
    assert reference.events == event_plan.events
    assert reference.complete
    assert reference.uses_privileged_events
    assert not reference.competing_agent
    assert oracle.metadata.role == "privileged_reference_oracle"
    assert oracle.metadata.claim_scope == "reference_trajectory_only"
    assert not oracle.metadata.competing_agent
    with pytest.raises(TypeError, match="init=False"):
        replace(reference, competing_agent=True)


def test_privileged_event_plan_rejects_ambiguous_or_noncausal_entries() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        PrivilegedEventPlan(
            events=(
                PrivilegedEvent("late", 3, 1, IntentLabel.IDLE),
                PrivilegedEvent("early", 2, 3, IntentLabel.FASTER),
            )
        )
    with pytest.raises(ValueError, match="action and semantic label"):
        PrivilegedEvent("mismatch", 2, 0, IntentLabel.RIGHT)
    with pytest.raises(ValueError, match="cannot use ambiguous"):
        PrivilegedEvent("ambiguous", 2, 1, IntentLabel.AMBIGUOUS)


def _valid_sets(
    contract: CategoryContract,
    member: str,
) -> tuple[tuple[int, ...], tuple[IntentLabel, ...]]:
    if member == "A":
        return contract.valid_action_set_a, contract.valid_semantic_set_a
    return contract.valid_action_set_b, contract.valid_semantic_set_b


def _fixture_intent(valid_semantics: tuple[IntentLabel, ...]) -> IntentLabel:
    preference = (
        IntentLabel.LEFT,
        IntentLabel.RIGHT,
        IntentLabel.SLOWER,
        IntentLabel.FASTER,
        IntentLabel.IDLE,
    )
    return next(label for label in preference if label in valid_semantics)


def _snapshot_for_intent(intent: IntentLabel) -> FrozenJsonObject:
    scenario = _scenario_for_intent(intent)
    return capture_observable_snapshot(scenario, decision_index=0)


def _scenario_for_intent(intent: IntentLabel) -> dict[str, object]:
    ego_speed = 22.0
    vehicles: list[dict[str, object]] = []
    if intent in {IntentLabel.LEFT, IntentLabel.RIGHT}:
        vehicles.append(_vehicle("lead", lane_rank=1, x_m=18.0, speed_mps=14.0))
        blocked_lane = 2 if intent is IntentLabel.LEFT else 0
        vehicles.extend(
            (
                _vehicle(
                    "blocked-front",
                    lane_rank=blocked_lane,
                    x_m=7.0,
                    speed_mps=18.0,
                ),
                _vehicle(
                    "blocked-rear",
                    lane_rank=blocked_lane,
                    x_m=-5.0,
                    speed_mps=24.0,
                ),
            )
        )
    elif intent is IntentLabel.SLOWER:
        vehicles.append(_vehicle("hazard", lane_rank=1, x_m=7.0, speed_mps=5.0))
    elif intent is IntentLabel.IDLE:
        ego_speed = 25.0
        vehicles.extend(
            (
                _vehicle("lead", lane_rank=1, x_m=24.0, speed_mps=23.0),
                _vehicle("left-front", lane_rank=0, x_m=6.0, speed_mps=20.0),
                _vehicle("right-front", lane_rank=2, x_m=6.0, speed_mps=20.0),
            )
        )
    elif intent is IntentLabel.FASTER:
        ego_speed = 18.0
        vehicles.append(_vehicle("lead", lane_rank=1, x_m=55.0, speed_mps=24.0))
    else:
        raise ValueError(f"Unsupported fixture intent: {intent.value}")
    return {
        "clear_existing_vehicles": True,
        "ego": {"lane_rank": 1, "x_m": 0.0, "speed_mps": ego_speed},
        "vehicles": vehicles,
        "events": [],
    }


def _vehicle(
    track_id: str,
    *,
    lane_rank: int,
    x_m: float,
    speed_mps: float,
) -> dict[str, object]:
    return {
        "id": track_id,
        "role": "traffic",
        "lane_rank": lane_rank,
        "x_m": x_m,
        "speed_mps": speed_mps,
    }
