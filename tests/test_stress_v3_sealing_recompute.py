from __future__ import annotations

from copy import deepcopy

import pytest

from dilu.runtime.stress_v3._sealing_recompute import (
    _replay_spec,
    recompute_candidate_outcomes,
)
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.runtime_cases import compile_runtime_case
from dilu.runtime.stress_v3.validation import build_candidate_validation_schedule
from tests.stress_v3_sealing_support import sealing_fixture


def test_recomputation_does_not_mark_an_invalid_replay_as_valid() -> None:
    fixture = sealing_fixture(build_bundle=False)
    schedule = build_candidate_validation_schedule(fixture["pairs"])
    trajectories = deepcopy(list(fixture["candidate_trajectories"]))
    trajectories[0]["trace"]["terminal_safe"] = False
    trajectories[0]["replay_steps"][-1]["terminal_safe"] = False

    outcomes = recompute_candidate_outcomes(
        fixture["pairs"],
        schedule,
        tuple(trajectories),
    )

    assert outcomes[0].completed is False
    assert outcomes[0].replay_valid is False
    assert outcomes[0].terminal_safe is False


def test_replay_spec_uses_compiled_event_and_marker_contracts() -> None:
    pair = next(
        item
        for item in generate_candidate_pairs()
        if item.category == "cut_in_then_recover"
    )
    bundle = compile_runtime_case(pair, pair.case_a)

    replay_spec = _replay_spec(pair, pair.case_a)

    assert replay_spec.required_event_ids == bundle.evaluator_spec.required_event_ids
    assert replay_spec.recovery_order == bundle.evaluator_spec.recovery_order
    assert replay_spec.opportunity_start_step == (
        bundle.evaluator_spec.opportunity_start_step
    )
    assert (
        replay_spec.opportunity_end_step == bundle.evaluator_spec.opportunity_end_step
    )


def test_recomputation_rejects_forged_scenario_event_payload() -> None:
    fixture = sealing_fixture(build_bundle=False)
    schedule = build_candidate_validation_schedule(fixture["pairs"])
    trajectories = deepcopy(list(fixture["candidate_trajectories"]))
    trajectory = next(
        item for item in trajectories if item["trace"]["steps"][0]["events"]
    )
    trajectory["trace"]["steps"][0]["events"][0]["event"][
        "forged_field"
    ] = "accepted_by_id_only"

    with pytest.raises(ValueError, match="event.*frozen|payload|scenario"):
        recompute_candidate_outcomes(
            fixture["pairs"],
            schedule,
            tuple(trajectories),
        )


def test_recomputation_rejects_forged_runtime_marker() -> None:
    fixture = sealing_fixture(build_bundle=False)
    schedule = build_candidate_validation_schedule(fixture["pairs"])
    trajectories = deepcopy(list(fixture["candidate_trajectories"]))
    trajectory = next(
        item
        for item in trajectories
        if not any(step["marker_ids"] for step in item["replay_steps"])
    )
    trajectory["replay_steps"][0]["marker_ids"] = ["forged_recovery"]

    with pytest.raises(ValueError, match="marker.*derived|marker.*drift"):
        recompute_candidate_outcomes(
            fixture["pairs"],
            schedule,
            tuple(trajectories),
        )


def test_recomputation_rejects_self_consistent_event_at_wrong_step() -> None:
    fixture = sealing_fixture(build_bundle=False)
    schedule = build_candidate_validation_schedule(fixture["pairs"])
    trajectories = deepcopy(list(fixture["candidate_trajectories"]))
    trajectory = next(
        item
        for item in trajectories
        if len(item["trace"]["steps"]) >= 2
        and item["trace"]["steps"][0]["events"]
        and not item["trace"]["steps"][1]["events"]
    )
    event = trajectory["trace"]["steps"][0]["events"].pop(0)
    event["applied_step"] = 2
    trajectory["trace"]["steps"][1]["events"].append(event)
    event_id = trajectory["replay_steps"][0]["applied_event_ids"].pop(0)
    trajectory["replay_steps"][1]["applied_event_ids"].append(event_id)

    with pytest.raises(ValueError, match="event.*frozen|payload|scenario"):
        recompute_candidate_outcomes(
            fixture["pairs"],
            schedule,
            tuple(trajectories),
        )
