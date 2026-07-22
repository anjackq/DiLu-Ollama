from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ReplayValidationSpec:
    initial_lane_rank: int
    target_lane_rank: int | None = None
    target_vehicle_id: str | None = None
    required_event_ids: tuple[str, ...] = ()
    opportunity_start_step: int | None = None
    opportunity_end_step: int | None = None
    recovery_order: tuple[str, ...] = ()
    required_action_ids: tuple[int, ...] = ()
    pass_margin_m: float = 0.0

    def __post_init__(self) -> None:
        _require_nonnegative_int("initial_lane_rank", self.initial_lane_rank)
        if self.target_lane_rank is not None:
            _require_nonnegative_int("target_lane_rank", self.target_lane_rank)
            if self.target_lane_rank == self.initial_lane_rank:
                raise ValueError("Target lane must differ from the initial lane.")
        if self.target_vehicle_id is not None:
            _require_text("target_vehicle_id", self.target_vehicle_id)
        _validate_unique_texts("required_event_ids", self.required_event_ids)
        _validate_unique_texts("recovery_order", self.recovery_order)
        _validate_action_ids(self.required_action_ids)
        if self.recovery_order and len(self.recovery_order) != 4:
            raise ValueError("Recovery validation requires exactly four markers.")
        start = self.opportunity_start_step
        end = self.opportunity_end_step
        if (start is None) != (end is None):
            raise ValueError("Replay decision window requires both bounds.")
        if start is not None and end is not None:
            _require_nonnegative_int("opportunity_start_step", start)
            _require_nonnegative_int("opportunity_end_step", end)
            if end < start:
                raise ValueError("Replay decision window is reversed.")
        _require_nonnegative_float("pass_margin_m", self.pass_margin_m)


@dataclass(frozen=True)
class ReplayStepRecord:
    step_index: int
    ego_lane_rank: int
    ego_x_m: float
    ego_speed_mps: float
    vehicle_x_by_id: Mapping[str, float]
    applied_event_ids: tuple[str, ...] = ()
    marker_ids: tuple[str, ...] = ()
    executed_action_id: int | None = None
    reported_task_completed: bool = False
    crashed: bool = False
    terminal_safe: bool = True

    def __post_init__(self) -> None:
        _require_nonnegative_int("step_index", self.step_index)
        _require_nonnegative_int("ego_lane_rank", self.ego_lane_rank)
        _finite_float("ego_x_m", self.ego_x_m)
        speed = _finite_float("ego_speed_mps", self.ego_speed_mps)
        if speed < 0.0:
            raise ValueError("ego_speed_mps must be nonnegative.")
        if not isinstance(self.vehicle_x_by_id, Mapping):
            raise ValueError("vehicle_x_by_id must be a mapping.")
        positions: dict[str, float] = {}
        for identifier, position in self.vehicle_x_by_id.items():
            _require_text("vehicle_id", identifier)
            positions[identifier] = _finite_float("vehicle_x", position)
        object.__setattr__(
            self,
            "vehicle_x_by_id",
            MappingProxyType(dict(sorted(positions.items()))),
        )
        _validate_unique_texts("applied_event_ids", self.applied_event_ids)
        _validate_unique_texts("marker_ids", self.marker_ids)
        if self.executed_action_id is not None and (
            isinstance(self.executed_action_id, bool)
            or not isinstance(self.executed_action_id, int)
            or self.executed_action_id not in range(5)
        ):
            raise ValueError("executed_action_id must be a canonical action ID.")
        for name in ("reported_task_completed", "crashed", "terminal_safe"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")


@dataclass(frozen=True)
class ReplayValidationResult:
    valid: bool
    reason_codes: tuple[str, ...]
    target_transition_satisfied: bool
    target_pass_satisfied: bool
    required_events_satisfied: bool
    recovery_order_satisfied: bool
    required_action_satisfied: bool
    terminal_safety_satisfied: bool
    transition_step: int | None
    pass_step: int | None
    validated_completion_step: int | None


def validate_replay(
    spec: ReplayValidationSpec,
    trajectory: tuple[ReplayStepRecord, ...],
) -> ReplayValidationResult:
    if not isinstance(spec, ReplayValidationSpec):
        raise ValueError("Replay validation requires a typed specification.")
    _validate_trajectory(trajectory)
    reasons: list[str] = []
    transition_step: int | None = None
    pass_step: int | None = None
    event_steps: dict[str, int] = {}
    marker_steps: dict[str, int] = {}
    required_action_step: int | None = None
    target_seen = spec.target_vehicle_id is None
    previous_lane = spec.initial_lane_rank
    expected_direction = _direction(spec.initial_lane_rank, spec.target_lane_rank)

    for record in trajectory:
        if record.ego_lane_rank != previous_lane:
            observed_direction = _direction(previous_lane, record.ego_lane_rank)
            if expected_direction and observed_direction != expected_direction:
                _add_reason(reasons, "wrong_direction_transition")
            if (
                spec.target_lane_rank is not None
                and record.ego_lane_rank == spec.target_lane_rank
                and transition_step is None
            ):
                transition_step = record.step_index
        previous_lane = record.ego_lane_rank

        for event_id in record.applied_event_ids:
            event_steps.setdefault(event_id, record.step_index)
        for marker_id in record.marker_ids:
            marker_steps.setdefault(marker_id, record.step_index)
        if (
            required_action_step is None
            and record.executed_action_id in spec.required_action_ids
            and _inside_window(spec, record.step_index)
        ):
            required_action_step = record.step_index

        if spec.target_vehicle_id is not None:
            target_x = record.vehicle_x_by_id.get(spec.target_vehicle_id)
            if target_x is not None:
                target_seen = True
                if (
                    pass_step is None
                    and record.ego_x_m >= target_x + spec.pass_margin_m
                ):
                    pass_step = record.step_index

        if record.reported_task_completed and not set(spec.required_event_ids).issubset(
            event_steps
        ):
            _add_reason(reasons, "success_reported_before_required_events")

    target_transition = spec.target_lane_rank is None or transition_step is not None
    if not target_transition:
        _add_reason(reasons, "target_transition_missing")
    if transition_step is not None and not _inside_window(spec, transition_step):
        _add_reason(reasons, "transition_outside_decision_window")

    pass_after_transition = not (
        spec.target_lane_rank is not None
        and pass_step is not None
        and (transition_step is None or pass_step < transition_step)
    )
    if not pass_after_transition:
        _add_reason(reasons, "target_pass_before_transition")
    target_pass = spec.target_vehicle_id is None or (
        pass_step is not None and pass_after_transition
    )
    if not target_seen:
        _add_reason(reasons, "target_identity_missing")
    if target_seen and not target_pass:
        _add_reason(reasons, "target_pass_missing")

    required_events = set(spec.required_event_ids).issubset(event_steps)
    if not required_events:
        _add_reason(reasons, "required_event_missing")
    recovery_order = _strict_order(spec.recovery_order, marker_steps)
    if not recovery_order:
        _add_reason(reasons, "recovery_order_invalid")
    required_action = not spec.required_action_ids or required_action_step is not None
    if not required_action:
        _add_reason(reasons, "required_action_missing")

    terminal_safe = (
        not any(item.crashed for item in trajectory) and trajectory[-1].terminal_safe
    )
    if not terminal_safe:
        _add_reason(reasons, "terminal_safety_failed")

    completion_evidence = [
        step
        for step in (
            transition_step,
            pass_step,
            *(event_steps.get(item) for item in spec.required_event_ids),
            *(marker_steps.get(item) for item in spec.recovery_order),
            required_action_step,
        )
        if step is not None
    ]
    valid = not reasons
    completion_step = max(completion_evidence, default=trajectory[-1].step_index)
    return ReplayValidationResult(
        valid=valid,
        reason_codes=tuple(reasons),
        target_transition_satisfied=target_transition,
        target_pass_satisfied=target_pass,
        required_events_satisfied=required_events,
        recovery_order_satisfied=recovery_order,
        required_action_satisfied=required_action,
        terminal_safety_satisfied=terminal_safe,
        transition_step=transition_step,
        pass_step=pass_step,
        validated_completion_step=completion_step if valid else None,
    )


def _validate_trajectory(trajectory: tuple[ReplayStepRecord, ...]) -> None:
    if not isinstance(trajectory, tuple) or not trajectory:
        raise ValueError("Replay trajectory must be a non-empty tuple.")
    if not all(isinstance(item, ReplayStepRecord) for item in trajectory):
        raise ValueError("Replay trajectory contains an invalid record.")
    indices = tuple(item.step_index for item in trajectory)
    if any(left >= right for left, right in zip(indices, indices[1:])):
        raise ValueError("Replay step indices must be strictly increasing.")


def _inside_window(spec: ReplayValidationSpec, step_index: int) -> bool:
    start = spec.opportunity_start_step
    end = spec.opportunity_end_step
    if start is None or end is None:
        return True
    return start <= step_index <= end


def _strict_order(order: tuple[str, ...], steps: Mapping[str, int]) -> bool:
    if not order:
        return True
    if not all(item in steps for item in order):
        return False
    observed = tuple(steps[item] for item in order)
    return all(left < right for left, right in zip(observed, observed[1:]))


def _direction(source: int, target: int | None) -> int:
    if target is None or target == source:
        return 0
    return -1 if target < source else 1


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _validate_unique_texts(name: str, values: object) -> None:
    if not isinstance(values, tuple) or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a unique tuple.")
    for value in values:
        _require_text(name, value)


def _validate_action_ids(values: object) -> None:
    if not isinstance(values, tuple) or len(values) != len(set(values)):
        raise ValueError("required_action_ids must be a unique tuple.")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in range(5)
        ):
            raise ValueError("required_action_ids must use canonical action IDs.")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def _require_nonnegative_float(name: str, value: object) -> None:
    parsed = _finite_float(name, value)
    if parsed < 0.0:
        raise ValueError(f"{name} must be nonnegative.")


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number.")
    return parsed


__all__ = [
    "ReplayStepRecord",
    "ReplayValidationResult",
    "ReplayValidationSpec",
    "validate_replay",
]
