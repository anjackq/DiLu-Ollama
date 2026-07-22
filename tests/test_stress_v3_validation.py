from __future__ import annotations

from dataclasses import replace
import inspect

import pytest

from dilu.runtime.stress_v3 import replay_validator
from dilu.runtime.stress_v3.label_validator import validate_snapshot_label_pair
from dilu.runtime.stress_v3.oracles import (
    ObservableOracleConfig,
    ObservableStateOracle,
)
from dilu.runtime.stress_v3.predicates import StressV3EpisodeEvaluator
from dilu.runtime.stress_v3.replay_validator import (
    ReplayStepRecord,
    ReplayValidationSpec,
    validate_replay,
)
from dilu.runtime.stress_v3.schema import IntentLabel
from dilu.runtime.stress_v3.snapshots import (
    FrozenJsonObject,
    capture_observable_snapshot,
)


def test_validate_replay_is_independent_from_benchmark_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = inspect.getsource(replay_validator)
    assert "StressV3EpisodeEvaluator" not in source
    assert ".predicates" not in source

    def _forbidden_evaluator_call(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "Independent replay validation called the benchmark evaluator."
        )

    monkeypatch.setattr(StressV3EpisodeEvaluator, "evaluate", _forbidden_evaluator_call)
    result = validate_replay(_replay_spec(), _valid_trajectory())
    assert result.valid
    assert result.validated_completion_step == 4


def test_replay_checks_target_identity_direction_window_and_pass() -> None:
    valid = validate_replay(_replay_spec(), _valid_trajectory())
    assert valid.valid
    assert valid.target_transition_satisfied
    assert valid.target_pass_satisfied
    assert valid.transition_step == 2
    assert valid.pass_step == 3

    corrupt_target = validate_replay(
        replace(_replay_spec(), target_vehicle_id="wrong-target"),
        _valid_trajectory(),
    )
    assert not corrupt_target.valid
    assert "target_identity_missing" in corrupt_target.reason_codes

    swapped_direction = validate_replay(
        replace(_replay_spec(), target_lane_rank=2),
        _valid_trajectory(),
    )
    assert not swapped_direction.valid
    assert "wrong_direction_transition" in swapped_direction.reason_codes
    assert "target_transition_missing" in swapped_direction.reason_codes

    late = tuple(
        replace(step, step_index=step.step_index + 4) for step in _valid_trajectory()
    )
    late_result = validate_replay(_replay_spec(), late)
    assert not late_result.valid
    assert "transition_outside_decision_window" in late_result.reason_codes

    pass_before_transition = list(_valid_trajectory())
    pass_before_transition[0] = replace(
        pass_before_transition[0],
        ego_x_m=30.0,
    )
    causal_result = validate_replay(_replay_spec(), tuple(pass_before_transition))
    assert not causal_result.valid
    assert "target_pass_before_transition" in causal_result.reason_codes


def test_replay_rejects_reordered_events_and_premature_success() -> None:
    reordered = list(_valid_trajectory())
    reordered[0] = replace(reordered[0], marker_ids=("response",))
    reordered[1] = replace(reordered[1], marker_ids=("hazard",))
    reordered_result = validate_replay(_replay_spec(), tuple(reordered))
    assert not reordered_result.valid
    assert "recovery_order_invalid" in reordered_result.reason_codes

    premature = list(_valid_trajectory())
    premature[1] = replace(premature[1], reported_task_completed=True)
    premature_result = validate_replay(_replay_spec(), tuple(premature))
    assert not premature_result.valid
    assert "success_reported_before_required_events" in premature_result.reason_codes

    unsafe = list(_valid_trajectory())
    unsafe[-1] = replace(unsafe[-1], terminal_safe=False)
    unsafe_result = validate_replay(_replay_spec(), tuple(unsafe))
    assert not unsafe_result.valid
    assert "terminal_safety_failed" in unsafe_result.reason_codes


def test_snapshot_label_pair_validates_single_intervention_and_oracle_intent() -> None:
    left = _opening_snapshot(blocked_lane=2)
    right = _opening_snapshot(blocked_lane=0)
    oracle = ObservableStateOracle(ObservableOracleConfig(seed=47))
    decision_a = oracle.decide(left)
    decision_b = oracle.decide(right)

    result = validate_snapshot_label_pair(
        pair_id="pair-opening",
        intervention_path="vehicles.blocker.lane_rank",
        snapshot_a=left,
        snapshot_b=right,
        valid_semantic_labels_a=(IntentLabel.LEFT,),
        valid_semantic_labels_b=(IntentLabel.RIGHT,),
        oracle_label_a=decision_a.semantic_label,
        oracle_label_b=decision_b.semantic_label,
    )

    assert result.valid
    assert result.intent_pair_correct == 1
    assert result.observed_difference_paths == ("vehicles.blocker.lane_rank",)


def test_snapshot_label_pair_rejects_nuisance_drift_and_tampered_labels() -> None:
    left = _opening_snapshot(blocked_lane=2)
    right_with_drift = _opening_snapshot(blocked_lane=0, lead_speed_mps=12.0)
    drift = validate_snapshot_label_pair(
        pair_id="pair-drifted",
        intervention_path="vehicles.blocker.lane_rank",
        snapshot_a=left,
        snapshot_b=right_with_drift,
        valid_semantic_labels_a=(IntentLabel.LEFT,),
        valid_semantic_labels_b=(IntentLabel.RIGHT,),
        oracle_label_a=IntentLabel.LEFT,
        oracle_label_b=IntentLabel.RIGHT,
    )
    assert not drift.valid
    assert "undeclared_snapshot_difference" in drift.reason_codes
    assert "vehicles.lead.speed_mps" in drift.observed_difference_paths

    overlap = validate_snapshot_label_pair(
        pair_id="pair-overlap",
        intervention_path="vehicles.blocker.lane_rank",
        snapshot_a=left,
        snapshot_b=_opening_snapshot(blocked_lane=0),
        valid_semantic_labels_a=(IntentLabel.LEFT,),
        valid_semantic_labels_b=(IntentLabel.LEFT,),
        oracle_label_a=IntentLabel.LEFT,
        oracle_label_b=IntentLabel.RIGHT,
    )
    assert not overlap.valid
    assert overlap.intent_pair_correct == 0
    assert "semantic_sets_overlap" in overlap.reason_codes
    assert "oracle_label_b_invalid" in overlap.reason_codes


def _replay_spec() -> ReplayValidationSpec:
    return ReplayValidationSpec(
        initial_lane_rank=1,
        target_lane_rank=0,
        target_vehicle_id="lead-001",
        required_event_ids=("hazard", "clear", "recovery"),
        opportunity_start_step=1,
        opportunity_end_step=3,
        recovery_order=("hazard", "response", "clear", "recovery"),
        pass_margin_m=5.0,
    )


def _valid_trajectory() -> tuple[ReplayStepRecord, ...]:
    return (
        ReplayStepRecord(
            step_index=1,
            ego_lane_rank=1,
            ego_x_m=0.0,
            ego_speed_mps=20.0,
            vehicle_x_by_id={"lead-001": 20.0},
            applied_event_ids=("hazard",),
            marker_ids=("hazard",),
        ),
        ReplayStepRecord(
            step_index=2,
            ego_lane_rank=0,
            ego_x_m=10.0,
            ego_speed_mps=20.0,
            vehicle_x_by_id={"lead-001": 22.0},
            marker_ids=("response",),
            executed_action_id=0,
        ),
        ReplayStepRecord(
            step_index=3,
            ego_lane_rank=0,
            ego_x_m=30.0,
            ego_speed_mps=20.0,
            vehicle_x_by_id={"lead-001": 20.0},
            applied_event_ids=("clear",),
            marker_ids=("clear",),
        ),
        ReplayStepRecord(
            step_index=4,
            ego_lane_rank=0,
            ego_x_m=42.0,
            ego_speed_mps=20.0,
            vehicle_x_by_id={"lead-001": 25.0},
            applied_event_ids=("recovery",),
            marker_ids=("recovery",),
            reported_task_completed=True,
            terminal_safe=True,
        ),
    )


def _opening_snapshot(
    *,
    blocked_lane: int,
    lead_speed_mps: float = 14.0,
) -> FrozenJsonObject:
    return capture_observable_snapshot(
        {
            "clear_existing_vehicles": True,
            "ego": {"lane_rank": 1, "x_m": 0.0, "speed_mps": 22.0},
            "vehicles": [
                {
                    "id": "lead",
                    "role": "lead",
                    "lane_rank": 1,
                    "x_m": 18.0,
                    "speed_mps": lead_speed_mps,
                },
                {
                    "id": "blocker",
                    "role": "traffic",
                    "lane_rank": blocked_lane,
                    "x_m": 7.0,
                    "speed_mps": 18.0,
                },
            ],
            "events": [],
        },
        decision_index=0,
    )
