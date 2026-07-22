"""Validate recorded Stress V3 evidence against the compiled runtime case."""

from __future__ import annotations

from typing import Mapping

from .replay_validator import ReplayStepRecord
from .runtime_cases import StressV3RuntimeBundle
from .runtime_evidence import (
    SimulatorSnapshot,
    advance_marker_program,
    initial_marker_state,
)


def validate_compiled_runtime_evidence(
    bundle: StressV3RuntimeBundle,
    trace: Mapping[str, object],
    replay: tuple[ReplayStepRecord, ...],
) -> None:
    if not isinstance(bundle, StressV3RuntimeBundle):
        raise ValueError("Runtime evidence validation requires a compiled case.")
    _validate_frozen_events(bundle, trace)
    _validate_derived_markers(bundle, replay)


def _validate_frozen_events(
    bundle: StressV3RuntimeBundle,
    trace: Mapping[str, object],
) -> None:
    payload = bundle.simulator_case.to_dict()
    scenario_spec = payload.get("scenario_spec")
    if not isinstance(scenario_spec, Mapping):
        raise ValueError("Compiled runtime case requires a scenario specification.")
    events = scenario_spec.get("events")
    if not isinstance(events, list):
        raise ValueError("Compiled scenario events must be a list.")
    expected_by_step: dict[int, list[dict[str, object]]] = {}
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("Compiled scenario event must be a mapping.")
        step_index = int(event["step"])
        expected_by_step.setdefault(step_index, []).append(
            {
                "event_id": event["id"],
                "applied_step": step_index,
                "event": _expected_applied_event(event),
            }
        )
    steps = trace.get("steps")
    if not isinstance(steps, list):
        raise ValueError("Runtime trace steps must be a list.")
    for step in steps:
        if not isinstance(step, Mapping):
            raise ValueError("Runtime trace step must be a mapping.")
        step_index = int(step["step_index"])
        observed = step.get("events")
        expected = expected_by_step.get(step_index, [])
        if observed != expected:
            raise ValueError(
                "Recorded event payload drifted from the frozen scenario specification."
            )


def _expected_applied_event(event: Mapping[str, object]) -> dict[str, object]:
    expected = dict(event)
    event_type = expected.get("type")
    if event_type == "reposition_vehicle" and "lane_rank" in expected:
        expected["resolved_lane_rank"] = int(expected["lane_rank"])
    elif event_type == "spawn_vehicle":
        vehicle = expected.get("vehicle")
        if isinstance(vehicle, Mapping) and "lane_rank" in vehicle:
            expected["resolved_lane_rank"] = int(vehicle["lane_rank"])
    if "lane_offset" in expected:
        raise ValueError("Stress V3 sealing does not accept relative-lane events.")
    return expected


def _validate_derived_markers(
    bundle: StressV3RuntimeBundle,
    replay: tuple[ReplayStepRecord, ...],
) -> None:
    payload = bundle.simulator_case.to_dict()
    ego = payload["scenario_spec"]["ego"]
    before = SimulatorSnapshot(
        lane_rank=int(ego["lane_rank"]),
        x_m=float(ego["x_m"]),
        speed_mps=float(ego["speed_mps"]),
    )
    state = initial_marker_state(before)
    for record in replay:
        after = SimulatorSnapshot(
            lane_rank=record.ego_lane_rank,
            x_m=record.ego_x_m,
            speed_mps=record.ego_speed_mps,
            crashed=record.crashed,
        )
        transition = advance_marker_program(
            bundle.marker_program,
            state,
            step_index=record.step_index,
            before=before,
            after=after,
            applied_event_ids=record.applied_event_ids,
            executed_action_id=int(record.executed_action_id),
        )
        if record.marker_ids != transition.marker_ids:
            raise ValueError(
                "Runtime marker evidence drifted from the derived program."
            )
        state = transition.state
        before = after


__all__ = ["validate_compiled_runtime_evidence"]
