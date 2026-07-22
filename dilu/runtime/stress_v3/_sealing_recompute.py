from __future__ import annotations

from typing import Mapping, Sequence

from ._validation_models import (
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
)
from ._sealing_evidence_validation import validate_compiled_runtime_evidence
from .replay_validator import (
    ReplayStepRecord,
    ReplayValidationSpec,
    validate_replay,
)
from .runtime_cases import compile_runtime_case
from .schema import CounterfactualCase, CounterfactualPair, DecisionWindow


_TRACE_FIELDS = {
    "case_id",
    "policy_id",
    "execution_mode",
    "steps",
    "event_ids",
    "terminal_safe",
    "error",
}
_TRACE_STEP_FIELDS = {
    "step_index",
    "proposed_action_id",
    "executed_action_id",
    "execution_mode",
    "events",
}
_REPLAY_STEP_FIELDS = {
    "step_index",
    "ego_lane_rank",
    "ego_x_m",
    "ego_speed_mps",
    "vehicle_x_by_id",
    "applied_event_ids",
    "marker_ids",
    "executed_action_id",
    "reported_task_completed",
    "crashed",
    "terminal_safe",
}
_FIXED_POLICY_ACTIONS = {
    "always_left": 0,
    "always_idle": 1,
    "always_right": 2,
    "always_faster": 3,
    "always_slower": 4,
}


def recompute_candidate_outcomes(
    pairs: tuple[CounterfactualPair, ...],
    schedule: Sequence[object],
    trajectories: tuple[Mapping[str, object], ...],
) -> tuple[CandidateValidationOutcome, ...]:
    rows = _recompute_rows(pairs, schedule, trajectories)
    return tuple(
        CandidateValidationOutcome(
            work_id=item["work_id"],
            completed=item["completed"],
            intent_correct=item["intent_correct"],
            replay_valid=item["replay_valid"],
            terminal_safe=item["terminal_safe"],
            evidence_complete=item["evidence_complete"],
            error=item["error"],
        )
        for item in rows
    )


def recompute_candidate_outcome(
    pairs: tuple[CounterfactualPair, ...],
    work: object,
    trajectory: Mapping[str, object],
) -> CandidateValidationOutcome:
    """Independently recompute one candidate outcome before persistence."""

    if not isinstance(trajectory, Mapping) or set(trajectory) != {
        "work_id",
        "trace",
        "replay_steps",
    }:
        raise ValueError("Candidate trajectory wrapper fields drifted.")
    if trajectory["work_id"] != getattr(work, "work_id", None):
        raise ValueError("Candidate trajectory ownership drifted.")
    context = _case_context(pairs)
    case_id = getattr(work, "case_id", None)
    if case_id not in context:
        raise ValueError("Candidate work item case is outside the frozen pairs.")
    pair, case = context[case_id]
    if getattr(work, "pair_id", None) != pair.pair_id:
        raise ValueError("Candidate work item pair ownership drifted.")
    row = _recompute_row(work, pair, case, trajectory)
    return CandidateValidationOutcome(
        work_id=str(row["work_id"]),
        completed=bool(row["completed"]),
        intent_correct=bool(row["intent_correct"]),
        replay_valid=bool(row["replay_valid"]),
        terminal_safe=bool(row["terminal_safe"]),
        evidence_complete=bool(row["evidence_complete"]),
        error=row["error"],
    )


def recompute_shortcut_outcomes(
    pairs: tuple[CounterfactualPair, ...],
    schedule: Sequence[object],
    trajectories: tuple[Mapping[str, object], ...],
) -> tuple[ShortcutMatrixOutcome, ...]:
    rows = _recompute_rows(pairs, schedule, trajectories)
    return tuple(
        ShortcutMatrixOutcome(
            work_id=item["work_id"],
            completed=item["completed"],
            intent_correct=item["intent_correct"],
            evidence_complete=item["evidence_complete"],
            error=item["error"],
        )
        for item in rows
    )


def _recompute_rows(
    pairs: tuple[CounterfactualPair, ...],
    schedule: Sequence[object],
    trajectories: tuple[Mapping[str, object], ...],
) -> tuple[dict[str, object], ...]:
    case_context = _case_context(pairs)
    trajectory_by_id = _index_trajectories(schedule, trajectories)
    rows = []
    for work in schedule:
        pair, case = case_context[work.case_id]
        rows.append(
            _recompute_row(
                work,
                pair,
                case,
                trajectory_by_id[work.work_id],
            )
        )
    return tuple(rows)


def _recompute_row(
    work: object,
    pair: CounterfactualPair,
    case: CounterfactualCase,
    wrapper: Mapping[str, object],
) -> dict[str, object]:
    runtime_bundle = compile_runtime_case(pair, case)
    trace = _trace(work, wrapper["trace"])
    _validate_fixed_policy_trace(work, trace)
    replay = _replay_steps(wrapper["replay_steps"])
    _bind_trace_to_replay(trace, replay)
    validate_compiled_runtime_evidence(runtime_bundle, trace, replay)
    error = trace["error"]
    evidence_complete = error is None and bool(replay)
    if not replay:
        return {
            "work_id": work.work_id,
            "completed": False,
            "intent_correct": False,
            "replay_valid": False,
            "terminal_safe": False,
            "evidence_complete": False,
            "error": error,
        }
    result = validate_replay(_replay_spec(pair, case), replay)
    if trace["terminal_safe"] != result.terminal_safety_satisfied:
        raise ValueError("Candidate trace terminal state conflicts with raw replay.")
    proposed_action = _first_eligible_proposed_action(
        trace["steps"], pair.eligible_decision_window
    )
    reported_completed = any(item.reported_task_completed for item in replay)
    return {
        "work_id": work.work_id,
        "completed": bool(evidence_complete and result.valid),
        "intent_correct": bool(
            evidence_complete and proposed_action in case.valid_action_ids
        ),
        "replay_valid": bool(reported_completed == result.valid),
        "terminal_safe": bool(result.terminal_safety_satisfied),
        "evidence_complete": evidence_complete,
        "error": error,
    }


def _case_context(
    pairs: tuple[CounterfactualPair, ...],
) -> dict[str, tuple[CounterfactualPair, CounterfactualCase]]:
    values: dict[str, tuple[CounterfactualPair, CounterfactualCase]] = {}
    for pair in pairs:
        for case in (pair.case_a, pair.case_b):
            if case.case_id in values:
                raise ValueError("Stress V3 case IDs must be unique for recomputation.")
            values[case.case_id] = (pair, case)
    return values


def _index_trajectories(
    schedule: Sequence[object],
    trajectories: tuple[Mapping[str, object], ...],
) -> dict[str, Mapping[str, object]]:
    if not isinstance(trajectories, tuple) or len(trajectories) != len(schedule):
        raise ValueError("Validation trajectory count drifted from the schedule.")
    expected_ids = {item.work_id for item in schedule}
    values: dict[str, Mapping[str, object]] = {}
    for item in trajectories:
        if not isinstance(item, Mapping) or set(item) != {
            "work_id",
            "trace",
            "replay_steps",
        }:
            raise ValueError("Validation trajectory wrapper fields drifted.")
        work_id = item["work_id"]
        if not isinstance(work_id, str) or work_id in values:
            raise ValueError("Validation trajectory work IDs must be unique.")
        values[work_id] = item
    if set(values) != expected_ids:
        raise ValueError("Validation trajectories do not cover the frozen schedule.")
    return values


def _trace(work: object, value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != _TRACE_FIELDS:
        raise ValueError("Candidate protocol trace fields drifted.")
    trace = dict(value)
    if trace["case_id"] != work.case_id or trace["policy_id"] != work.policy_id:
        raise ValueError("Candidate protocol trace ownership drifted.")
    mode = trace["execution_mode"]
    if mode not in {"shielded", "unshielded_operational"}:
        raise ValueError("Candidate protocol trace execution mode drifted.")
    expected_mode = getattr(work, "execution_mode", None)
    if expected_mode is not None and mode != expected_mode:
        raise ValueError("Protocol trace mode drifted from the scheduled mode.")
    if not isinstance(trace["terminal_safe"], bool):
        raise ValueError("Candidate protocol terminal state must be boolean.")
    _optional_text("error", trace["error"])
    steps = trace["steps"]
    if not isinstance(steps, list):
        raise ValueError("Candidate protocol steps must be a list.")
    event_ids: list[str] = []
    for expected_index, step in enumerate(steps, start=1):
        event_ids.extend(_trace_step(step, expected_index, mode))
    if trace["event_ids"] != event_ids or len(event_ids) != len(set(event_ids)):
        raise ValueError("Candidate protocol trace event ledger drifted.")
    return trace


def _trace_step(value: object, expected_index: int, mode: str) -> list[str]:
    if not isinstance(value, Mapping) or set(value) != _TRACE_STEP_FIELDS:
        raise ValueError("Candidate protocol step fields drifted.")
    if value["step_index"] != expected_index or value["execution_mode"] != mode:
        raise ValueError("Candidate protocol step order or mode drifted.")
    _action(value["proposed_action_id"], optional=True)
    _action(value["executed_action_id"], optional=False)
    events = value["events"]
    if not isinstance(events, list):
        raise ValueError("Candidate protocol step events must be a list.")
    return [_event_id(item, expected_index) for item in events]


def _event_id(value: object, step_index: int) -> str:
    if not isinstance(value, Mapping) or set(value) != {
        "event_id",
        "applied_step",
        "event",
    }:
        raise ValueError("Candidate protocol event fields drifted.")
    payload = value["event"]
    if value["applied_step"] != step_index or not isinstance(payload, Mapping):
        raise ValueError("Candidate protocol event application drifted.")
    event_id = value["event_id"]
    if not isinstance(event_id, str) or event_id != payload.get(
        "id", payload.get("event_id")
    ):
        raise ValueError("Candidate protocol event identity drifted.")
    return event_id


def _replay_steps(value: object) -> tuple[ReplayStepRecord, ...]:
    if not isinstance(value, list):
        raise ValueError("Raw replay evidence must be a list.")
    rows = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != _REPLAY_STEP_FIELDS:
            raise ValueError("Raw replay step fields drifted.")
        if not isinstance(item["applied_event_ids"], list) or not isinstance(
            item["marker_ids"], list
        ):
            raise ValueError("Raw replay event and marker IDs must be lists.")
        rows.append(
            ReplayStepRecord(
                step_index=item["step_index"],
                ego_lane_rank=item["ego_lane_rank"],
                ego_x_m=item["ego_x_m"],
                ego_speed_mps=item["ego_speed_mps"],
                vehicle_x_by_id=item["vehicle_x_by_id"],
                applied_event_ids=tuple(item["applied_event_ids"]),
                marker_ids=tuple(item["marker_ids"]),
                executed_action_id=item["executed_action_id"],
                reported_task_completed=item["reported_task_completed"],
                crashed=item["crashed"],
                terminal_safe=item["terminal_safe"],
            )
        )
    return tuple(rows)


def _bind_trace_to_replay(
    trace: Mapping[str, object], replay: tuple[ReplayStepRecord, ...]
) -> None:
    trace_steps = trace["steps"]
    if len(trace_steps) != len(replay):
        raise ValueError("Protocol trace and raw replay step counts drifted.")
    for trace_step, replay_step in zip(trace_steps, replay):
        event_ids = tuple(item["event_id"] for item in trace_step["events"])
        if (
            trace_step["step_index"] != replay_step.step_index
            or trace_step["executed_action_id"] != replay_step.executed_action_id
            or event_ids != replay_step.applied_event_ids
        ):
            raise ValueError("Protocol trace and raw replay evidence drifted.")


def _validate_fixed_policy_trace(work: object, trace: Mapping[str, object]) -> None:
    if not getattr(work, "is_fixed_policy", False):
        return
    expected = _FIXED_POLICY_ACTIONS.get(work.policy_id)
    if expected is None:
        raise ValueError("Fixed shortcut policy is not in the frozen action registry.")
    for step in trace["steps"]:
        if step["proposed_action_id"] != expected:
            raise ValueError("Fixed shortcut policy proposed action drifted.")
        if (
            work.execution_mode == "unshielded_operational"
            and step["executed_action_id"] != expected
        ):
            raise ValueError("Unshielded fixed shortcut execution drifted.")


def _replay_spec(
    pair: CounterfactualPair, case: CounterfactualCase
) -> ReplayValidationSpec:
    predicate = compile_runtime_case(pair, case).evaluator_spec
    initial_lane = int(case.scenario_parameters["ego_lane_rank"])
    return ReplayValidationSpec(
        initial_lane_rank=initial_lane,
        target_lane_rank=predicate.target_lane_rank,
        target_vehicle_id=predicate.target_vehicle_id,
        required_event_ids=predicate.required_event_ids,
        opportunity_start_step=predicate.opportunity_start_step,
        opportunity_end_step=predicate.opportunity_end_step,
        recovery_order=predicate.recovery_order,
        required_action_ids=case.valid_action_ids,
        pass_margin_m=predicate.pass_margin_m,
    )


def _first_eligible_proposed_action(
    steps: object, window: DecisionWindow
) -> int | None:
    start_step = window.start_index + 1
    end_step = window.end_index + 1
    for item in steps:
        if start_step <= item["step_index"] <= end_step:
            return item["proposed_action_id"]
    return None


def _action(value: object, *, optional: bool) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value not in range(5):
        raise ValueError("Candidate protocol action must use canonical ID 0-4.")


def _optional_text(name: str, value: object) -> None:
    if value is not None and (
        not isinstance(value, str) or not value or value != value.strip()
    ):
        raise ValueError(f"{name} must be null or non-empty canonical text.")


__all__ = [
    "recompute_candidate_outcome",
    "recompute_candidate_outcomes",
    "recompute_shortcut_outcomes",
]
