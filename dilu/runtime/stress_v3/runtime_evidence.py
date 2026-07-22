"""Derive Stress V3 evidence markers from authoritative runtime observations."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

from ._validation_evidence import OraclePolicyProtocolAdapter
from .replay_validator import ReplayStepRecord


@dataclass(frozen=True)
class SimulatorSnapshot:
    lane_rank: int
    x_m: float
    speed_mps: float
    crashed: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.lane_rank, bool) or self.lane_rank < 0:
            raise ValueError("Simulator snapshot lane rank must be nonnegative.")
        for name in ("x_m", "speed_mps"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"Simulator snapshot {name} must be finite.")
        if self.speed_mps < 0.0:
            raise ValueError("Simulator snapshot speed must be nonnegative.")
        if not isinstance(self.crashed, bool):
            raise ValueError("Simulator snapshot crashed must be boolean.")


@dataclass(frozen=True)
class MarkerRule:
    marker_id: str
    source: str
    prerequisite: str | None = None
    event_id: str | None = None
    action_ids: tuple[int, ...] = ()
    min_progress_m: float | None = None

    def __post_init__(self) -> None:
        if not self.marker_id or self.marker_id != self.marker_id.strip():
            raise ValueError("Marker rule requires a canonical marker ID.")
        if self.source not in {"event", "action", "progress", "action_progress"}:
            raise ValueError("Marker rule source is not supported.")
        if self.source == "event" and not self.event_id:
            raise ValueError("Event marker rule requires an event ID.")
        if self.source in {"action", "action_progress"} and not self.action_ids:
            raise ValueError("Action marker rule requires action IDs.")
        if any(action not in range(5) for action in self.action_ids):
            raise ValueError("Marker action IDs must be canonical.")
        if self.source in {"progress", "action_progress"} and (
            self.min_progress_m is None or self.min_progress_m < 0.0
        ):
            raise ValueError("Progress marker rule requires a nonnegative threshold.")


@dataclass(frozen=True)
class MarkerProgram:
    rules: tuple[MarkerRule, ...]

    def __post_init__(self) -> None:
        marker_ids = tuple(rule.marker_id for rule in self.rules)
        if len(marker_ids) != len(set(marker_ids)):
            raise ValueError("Marker program IDs must be unique.")
        observed: set[str] = set()
        for rule in self.rules:
            if rule.prerequisite is not None and rule.prerequisite not in observed:
                raise ValueError("Marker prerequisite must precede its rule.")
            observed.add(rule.marker_id)


@dataclass(frozen=True)
class MarkerState:
    initial_x_m: float
    last_step_index: int
    emitted_marker_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.last_step_index < 0:
            raise ValueError("Marker state step index must be nonnegative.")
        if len(self.emitted_marker_ids) != len(set(self.emitted_marker_ids)):
            raise ValueError("Marker state cannot contain duplicate IDs.")


@dataclass(frozen=True)
class MarkerTransition:
    state: MarkerState
    marker_ids: tuple[str, ...]


class StressV3RuntimeEvidenceAdapter:
    """Own the joined protocol trace and raw replay for one episode."""

    def __init__(
        self,
        *,
        case_id: str,
        policy_id: str,
        execution_mode: str,
    ) -> None:
        self._execution_mode = execution_mode
        self._protocol = OraclePolicyProtocolAdapter(
            case_id=case_id,
            policy_id=policy_id,
            execution_mode=execution_mode,
        )
        self._replay: list[ReplayStepRecord] = []
        self._finalized = False

    def record_step(
        self,
        *,
        step_index: int,
        proposed_action_id: int | None,
        executed_action_id: int,
        event_records: Sequence[Mapping[str, object]],
        event_ids: tuple[str, ...],
        marker_ids: tuple[str, ...],
        after: SimulatorSnapshot,
        vehicle_x_by_id: Mapping[str, float],
        crashed: bool,
    ) -> None:
        if self._finalized:
            raise ValueError("Runtime evidence is already finalized.")
        self._protocol.record_step(
            step_index=step_index,
            proposed_action_id=proposed_action_id,
            executed_action_id=executed_action_id,
            execution_mode=self._execution_mode,
            event_records=event_records,
            event_ids=event_ids,
        )
        self._replay.append(
            ReplayStepRecord(
                step_index=step_index,
                ego_lane_rank=after.lane_rank,
                ego_x_m=after.x_m,
                ego_speed_mps=after.speed_mps,
                vehicle_x_by_id=vehicle_x_by_id,
                applied_event_ids=event_ids,
                marker_ids=marker_ids,
                executed_action_id=executed_action_id,
                reported_task_completed=False,
                crashed=bool(crashed),
                terminal_safe=not crashed,
            )
        )

    def finalize(
        self,
        *,
        work_id: str,
        reported_task_completed: bool,
        terminal_safe: bool,
        error: str | None,
    ) -> dict[str, object]:
        if self._finalized:
            raise ValueError("Runtime evidence is already finalized.")
        if not self._replay and error is None:
            raise ValueError("Runtime evidence requires at least one completed step.")
        self._finalized = True
        if self._replay:
            self._replay[-1] = replace(
                self._replay[-1],
                reported_task_completed=bool(reported_task_completed),
                terminal_safe=bool(terminal_safe),
            )
        trace = self._protocol.finalize(
            terminal_safe=bool(terminal_safe),
            error=error,
        )
        return {
            "work_id": work_id,
            "trace": trace.to_dict(),
            "replay_steps": [_replay_step_dict(item) for item in self._replay],
        }


def build_marker_program(case: Mapping[str, object]) -> MarkerProgram:
    v3 = case.get("stress_v3") if isinstance(case, Mapping) else None
    if not isinstance(v3, Mapping):
        raise ValueError("Marker program requires a Stress V3 runtime case.")
    predicate = v3.get("predicate")
    if not isinstance(predicate, Mapping):
        raise ValueError("Marker program requires a predicate mapping.")
    recovery_order = tuple(predicate.get("recovery_order") or ())
    category = str(case.get("category") or "")
    member = str(v3.get("member") or "")
    min_progress = float(predicate.get("min_progress_m", 0.0))
    if not recovery_order:
        return MarkerProgram(())
    if category == "cut_in_then_recover" and member == "A":
        rules = (
            MarkerRule(recovery_order[0], "event", event_id="cut_in"),
            MarkerRule(
                recovery_order[1],
                "action",
                prerequisite=recovery_order[0],
                action_ids=(4,),
            ),
            MarkerRule(
                recovery_order[2],
                "event",
                prerequisite=recovery_order[1],
                event_id="hazard_clear",
            ),
            MarkerRule(
                recovery_order[3],
                "action_progress",
                prerequisite=recovery_order[2],
                action_ids=(1, 3),
                min_progress_m=min_progress,
            ),
        )
    elif category == "stop_go_wave_response" and member == "A":
        rules = (
            MarkerRule(recovery_order[0], "event", event_id="wave_stop"),
            MarkerRule(
                recovery_order[1],
                "event",
                prerequisite=recovery_order[0],
                event_id="wave_clear",
            ),
            MarkerRule(
                recovery_order[2],
                "action",
                prerequisite=recovery_order[1],
                action_ids=(3,),
            ),
            MarkerRule(
                recovery_order[3],
                "progress",
                prerequisite=recovery_order[2],
                min_progress_m=min_progress,
            ),
        )
    else:
        raise ValueError("Recovery predicate has no authoritative marker program.")
    return MarkerProgram(rules)


def initial_marker_state(snapshot: SimulatorSnapshot) -> MarkerState:
    if not isinstance(snapshot, SimulatorSnapshot):
        raise ValueError("Initial marker state requires a simulator snapshot.")
    return MarkerState(
        initial_x_m=float(snapshot.x_m),
        last_step_index=0,
        emitted_marker_ids=(),
    )


def simulator_snapshot_from_env(
    env: object,
    *,
    crashed: bool = False,
) -> SimulatorSnapshot:
    vehicle = getattr(getattr(env, "unwrapped", None), "vehicle", None)
    try:
        lane_rank = int(vehicle.lane_index[2])
        x_m = float(vehicle.position[0])
        speed_mps = float(vehicle.speed)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise ValueError(
            "Runtime evidence requires complete ego simulator state."
        ) from error
    return SimulatorSnapshot(
        lane_rank=lane_rank,
        x_m=x_m,
        speed_mps=speed_mps,
        crashed=bool(crashed),
    )


def vehicle_positions_from_env(env: object) -> dict[str, float]:
    unwrapped = getattr(env, "unwrapped", None)
    ego = getattr(unwrapped, "vehicle", None)
    road = getattr(unwrapped, "road", None)
    values: dict[str, float] = {}
    for vehicle in tuple(getattr(road, "vehicles", ()) or ()):
        if vehicle is ego:
            continue
        vehicle_id = str(getattr(vehicle, "dilu_benchmark_id", "") or "")
        if not vehicle_id:
            raise ValueError("Runtime replay traffic requires stable vehicle IDs.")
        if vehicle_id in values:
            raise ValueError("Runtime replay vehicle IDs must be unique.")
        try:
            values[vehicle_id] = float(vehicle.position[0])
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ValueError(
                "Runtime replay vehicle position is incomplete."
            ) from error
    return dict(sorted(values.items()))


def advance_marker_program(
    program: MarkerProgram,
    state: MarkerState,
    *,
    step_index: int,
    before: SimulatorSnapshot,
    after: SimulatorSnapshot,
    applied_event_ids: tuple[str, ...],
    executed_action_id: int,
) -> MarkerTransition:
    if not isinstance(program, MarkerProgram) or not isinstance(state, MarkerState):
        raise ValueError("Marker transition requires typed program and state.")
    if not isinstance(before, SimulatorSnapshot) or not isinstance(
        after, SimulatorSnapshot
    ):
        raise ValueError("Marker transition requires typed snapshots.")
    if isinstance(step_index, bool) or step_index <= state.last_step_index:
        raise ValueError("Marker simulator steps must strictly increase.")
    if executed_action_id not in range(5):
        raise ValueError("Executed action must be a canonical action ID.")
    if not isinstance(applied_event_ids, tuple) or len(applied_event_ids) != len(
        set(applied_event_ids)
    ):
        raise ValueError("Applied event IDs must be an immutable unique tuple.")
    previous = set(state.emitted_marker_ids)
    emitted = tuple(
        rule.marker_id
        for rule in program.rules
        if rule.marker_id not in previous
        and (rule.prerequisite is None or rule.prerequisite in previous)
        and _rule_satisfied(
            rule,
            state=state,
            after=after,
            applied_event_ids=applied_event_ids,
            executed_action_id=executed_action_id,
        )
    )
    next_state = MarkerState(
        initial_x_m=state.initial_x_m,
        last_step_index=step_index,
        emitted_marker_ids=(*state.emitted_marker_ids, *emitted),
    )
    return MarkerTransition(state=next_state, marker_ids=emitted)


def _rule_satisfied(
    rule: MarkerRule,
    *,
    state: MarkerState,
    after: SimulatorSnapshot,
    applied_event_ids: tuple[str, ...],
    executed_action_id: int,
) -> bool:
    if rule.source == "event":
        return rule.event_id in applied_event_ids
    if rule.source == "action":
        return executed_action_id in rule.action_ids
    progress = max(float(after.x_m) - state.initial_x_m, 0.0)
    if rule.source == "progress":
        return progress >= float(rule.min_progress_m)
    return executed_action_id in rule.action_ids and progress >= float(
        rule.min_progress_m
    )


def _replay_step_dict(item: ReplayStepRecord) -> dict[str, object]:
    return {
        "step_index": item.step_index,
        "ego_lane_rank": item.ego_lane_rank,
        "ego_x_m": item.ego_x_m,
        "ego_speed_mps": item.ego_speed_mps,
        "vehicle_x_by_id": dict(item.vehicle_x_by_id),
        "applied_event_ids": list(item.applied_event_ids),
        "marker_ids": list(item.marker_ids),
        "executed_action_id": item.executed_action_id,
        "reported_task_completed": item.reported_task_completed,
        "crashed": item.crashed,
        "terminal_safe": item.terminal_safe,
    }


__all__ = [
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
    "vehicle_positions_from_env",
]
