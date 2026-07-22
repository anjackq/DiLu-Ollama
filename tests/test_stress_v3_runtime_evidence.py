from __future__ import annotations

import importlib.util

from dilu.runtime.stress_v3 import runtime_evidence
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.runtime_cases import compile_runtime_cases


def test_runtime_marker_module_exists() -> None:
    assert (
        importlib.util.find_spec("dilu.runtime.stress_v3.runtime_evidence") is not None
    )


def test_runtime_marker_api_is_explicit() -> None:
    expected = {
        "MarkerProgram",
        "MarkerRule",
        "MarkerState",
        "MarkerTransition",
        "SimulatorSnapshot",
        "StressV3RuntimeEvidenceAdapter",
        "advance_marker_program",
        "build_marker_program",
        "initial_marker_state",
        "simulator_snapshot_from_env",
    }

    assert expected.issubset(vars(runtime_evidence))


def test_runtime_evidence_adapter_emits_joined_trace_and_replay() -> None:
    adapter = runtime_evidence.StressV3RuntimeEvidenceAdapter(
        case_id="case-a",
        policy_id="observable-oracle",
        execution_mode="unshielded_operational",
    )
    adapter.record_step(
        step_index=1,
        proposed_action_id=4,
        executed_action_id=4,
        event_records=({"id": "cut_in", "type": "reposition_vehicle"},),
        event_ids=("cut_in",),
        marker_ids=("cut_in_observed",),
        after=runtime_evidence.SimulatorSnapshot(1, 104.0, 16.0),
        vehicle_x_by_id={"cut_in_vehicle": 112.0},
        crashed=False,
    )

    wrapper = adapter.finalize(
        work_id="candidate|observable|case-a",
        reported_task_completed=False,
        terminal_safe=True,
        error=None,
    )

    assert set(wrapper) == {"work_id", "trace", "replay_steps"}
    assert wrapper["trace"]["steps"][0]["executed_action_id"] == 4
    assert wrapper["replay_steps"][0]["marker_ids"] == ["cut_in_observed"]
    assert wrapper["replay_steps"][0]["ego_speed_mps"] == 16.0
    assert wrapper["replay_steps"][0]["applied_event_ids"] == ["cut_in"]
    assert wrapper["replay_steps"][0]["vehicle_x_by_id"] == {"cut_in_vehicle": 112.0}


def test_recovery_markers_are_derived_from_ordered_runtime_observations() -> None:
    bundle = next(
        item
        for item in compile_runtime_cases(generate_candidate_pairs())
        if item.simulator_case.category == "cut_in_then_recover"
        and item.simulator_case.case_id.endswith("-a")
    )
    program = runtime_evidence.build_marker_program(bundle.simulator_case.to_dict())
    assert tuple(rule.marker_id for rule in program.rules) == (
        "cut_in_observed",
        "slow_response",
        "hazard_clear_observed",
        "recovery_progress",
    )
    before = runtime_evidence.SimulatorSnapshot(1, 100.0, 20.0)
    state = runtime_evidence.initial_marker_state(before)

    first = runtime_evidence.advance_marker_program(
        program,
        state,
        step_index=1,
        before=before,
        after=runtime_evidence.SimulatorSnapshot(1, 102.0, 16.0),
        applied_event_ids=("cut_in",),
        executed_action_id=4,
    )
    assert first.marker_ids == ("cut_in_observed",)
    second = runtime_evidence.advance_marker_program(
        program,
        first.state,
        step_index=2,
        before=runtime_evidence.SimulatorSnapshot(1, 102.0, 16.0),
        after=runtime_evidence.SimulatorSnapshot(1, 108.0, 12.0),
        applied_event_ids=(),
        executed_action_id=4,
    )
    assert second.marker_ids == ("slow_response",)
    third = runtime_evidence.advance_marker_program(
        program,
        second.state,
        step_index=3,
        before=runtime_evidence.SimulatorSnapshot(1, 108.0, 12.0),
        after=runtime_evidence.SimulatorSnapshot(1, 116.0, 16.0),
        applied_event_ids=("hazard_clear",),
        executed_action_id=1,
    )
    assert third.marker_ids == ("hazard_clear_observed",)
    fourth = runtime_evidence.advance_marker_program(
        program,
        third.state,
        step_index=4,
        before=runtime_evidence.SimulatorSnapshot(1, 116.0, 16.0),
        after=runtime_evidence.SimulatorSnapshot(1, 132.0, 21.0),
        applied_event_ids=(),
        executed_action_id=3,
    )
    assert fourth.marker_ids == ("recovery_progress",)


def test_marker_program_rejects_time_reversal_and_unobserved_claims() -> None:
    bundle = next(
        item
        for item in compile_runtime_cases(generate_candidate_pairs())
        if item.simulator_case.category == "cut_in_then_recover"
        and item.simulator_case.case_id.endswith("-a")
    )
    program = runtime_evidence.build_marker_program(bundle.simulator_case.to_dict())
    snapshot = runtime_evidence.SimulatorSnapshot(1, 100.0, 20.0)
    state = runtime_evidence.initial_marker_state(snapshot)
    no_claim = runtime_evidence.advance_marker_program(
        program,
        state,
        step_index=1,
        before=snapshot,
        after=runtime_evidence.SimulatorSnapshot(1, 102.0, 20.0),
        applied_event_ids=(),
        executed_action_id=4,
    )
    assert no_claim.marker_ids == ()

    try:
        runtime_evidence.advance_marker_program(
            program,
            no_claim.state,
            step_index=1,
            before=snapshot,
            after=snapshot,
            applied_event_ids=(),
            executed_action_id=1,
        )
    except ValueError as error:
        assert "strictly increase" in str(error)
    else:
        raise AssertionError("Marker runtime must reject repeated simulator steps.")
