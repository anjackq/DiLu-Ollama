"""Counterfactual decision oracle (Traffic V3 design, section 8 rev 3).

At a decision state the simulator is cloned once per meta-action; each branch
applies the action, then hands the ego to a competent IDM+MOBIL continuation for
the rest of the horizon. Branch outcomes label the decision as free,
efficiency-critical, safety-critical or unavoidable, and give every action a regret.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym

from .profiles import DriverProfile, IdmParams, MobilParams
from .road_builder import lane_kind
from .scenario_v3 import motif_statuses
from .stepper import EpisodeStepper, available_action_ids
from .vehicles import ProfiledIDMVehicle

logger = logging.getLogger(__name__)

ACTION_IDS = (0, 1, 2, 3, 4)  # LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER
IDLE = 1
Label = Literal["terminal", "unavoidable", "safety_critical", "efficiency_critical", "free"]


@dataclass(frozen=True)
class OracleConfig:
    horizon_s: float = 8.0
    min_ttc_safe_s: float = 1.0
    delta_m: float = 20.0
    w_collision: float = 1000.0
    w_task: float = 50.0
    w_hard_brake: float = 5.0
    hard_brake_mps: float = 4.0
    continuation_speed_mps: float = 30.0


@dataclass(frozen=True)
class BranchOutcome:
    action: int
    available: bool
    collision: bool
    min_ttc_s: float
    progress_m: float
    task_progress: float
    hard_brakes: int
    value: float
    safe: bool


@dataclass(frozen=True)
class DecisionLabel:
    step_idx: int
    outcomes: tuple[BranchOutcome, ...]
    label: Label
    idle_suboptimal: bool
    best_action: int | None
    best_value: float | None


def _continuation_profile(speed_mps: float) -> DriverProfile:
    """highway-env IDMVehicle defaults (DISTANCE_WANTED 10 = s0 5 + length 5, T 1.5, a 3, b 5)."""
    return DriverProfile(
        vehicle_class="car",
        length_m=5.0,
        driver_type="continuation",
        idm=IdmParams(v0_mps=speed_mps, time_headway_s=1.5, min_gap_m=5.0, accel_mps2=3.0, decel_mps2=5.0),
        mobil=MobilParams(politeness=0.0, threshold_mps2=0.2, safe_decel_mps2=2.0, keep_right_bias_mps2=0.0),
    )


def idm_continuation(env: gym.Env, speed_mps: float = 30.0) -> None:
    """Hand the ego to a competent IDM+MOBIL driver, keeping its pose, target lane and route."""
    u = env.unwrapped
    old = u.vehicle
    lane = u.road.network.get_lane(old.lane_index)
    local = float(lane.local_coordinates(old.position)[0])
    new = ProfiledIDMVehicle.from_profile(
        u.road, old.lane_index, local, float(old.speed), _continuation_profile(speed_mps),
        exit_x_m=getattr(old, "dilu_exit_x_m", None),  # an ego that must exit keeps that intent
    )
    new.position = old.position.copy()
    new.heading = float(old.heading)
    new.target_lane_index = old.target_lane_index
    new.dilu_is_ego = True  # motif actors recognise the ego by this tag
    if getattr(old, "route", None):
        new.route = list(old.route)
    u.road.vehicles = [new if v is old else v for v in u.road.vehicles]
    u.controlled_vehicles = [new if v is old else v for v in u.controlled_vehicles]


def _target_lane_ttc(env: gym.Env) -> float:
    u = env.unwrapped
    ego = u.vehicle
    lane_index = getattr(ego, "target_lane_index", None) or ego.lane_index
    lane = u.road.network.get_lane(lane_index)
    own_s = float(lane.local_coordinates(ego.position)[0])
    ttc = float("inf")
    for other, ahead in zip(u.road.neighbour_vehicles(ego, lane_index), (True, False)):
        if other is None:
            continue
        gap = abs(float(lane.local_coordinates(other.position)[0]) - own_s)
        gap -= (getattr(ego, "LENGTH", 5.0) + getattr(other, "LENGTH", 5.0)) / 2.0
        closing = (ego.speed - other.speed) if ahead else (other.speed - ego.speed)
        if gap <= 0.0:
            return 0.0
        if closing > 0.0:
            ttc = min(ttc, gap / closing)
    return ttc


def rollout_actions(
    stepper: EpisodeStepper,
    actions: Sequence[int],
    config: OracleConfig,
    continuation: Callable[[gym.Env], None],
    *,
    available: bool = True,
) -> BranchOutcome:
    """Clone, execute the commanded ``actions``, hand the ego to ``continuation`` and roll out to
    the horizon. Hard brakes are counted only after the commanded steps."""
    action = int(actions[0])
    commanded = len(actions)
    branch = stepper.clone()
    u = branch.env.unwrapped
    start_kind = lane_kind(u.road, u.vehicle.lane_index)
    x0 = float(u.vehicle.position[0])
    steps = max(1, int(round(config.horizon_s * float(u.config.get("policy_frequency", 1)))))
    min_ttc, hard_brakes = float("inf"), 0
    at_start = motif_statuses(branch.env)
    for k in range(steps):
        before = float(branch.env.unwrapped.vehicle.speed)
        branch.step(int(actions[k]) if k < commanded else IDLE)
        ego = branch.env.unwrapped.vehicle
        if k >= commanded and before - float(ego.speed) > config.hard_brake_mps:
            hard_brakes += 1
        min_ttc = min(min_ttc, _target_lane_ttc(branch.env))
        if ego.crashed or branch.terminal:
            break
        if k == commanded - 1:
            continuation(branch.env)
    ego = branch.env.unwrapped.vehicle
    collision = bool(ego.crashed)
    merged = start_kind in ("ramp", "acceleration") and lane_kind(u.road, ego.lane_index) == "main"
    at_end = motif_statuses(branch.env)
    reached = sum(end.satisfied and not start.satisfied for start, end in zip(at_start, at_end))
    shaping = sum(end.progress - start.progress for start, end in zip(at_start, at_end))
    task = float(merged) + float(reached) + float(shaping)
    progress = float(ego.position[0]) - x0
    value = -config.w_collision * collision + progress + config.w_task * task - config.w_hard_brake * hard_brakes
    safe = (not collision) and min_ttc >= config.min_ttc_safe_s
    return BranchOutcome(action, available, collision, min_ttc, progress, task, hard_brakes, value, safe)


def _rollout(stepper: EpisodeStepper, action: int, available: bool, config: OracleConfig, continuation) -> BranchOutcome:
    return rollout_actions(stepper, (action,), config, continuation, available=available)


def classify(outcomes: Sequence[BranchOutcome], delta_m: float) -> tuple[str, bool]:
    """(label, idle_suboptimal) over the available outcomes (spec section 8 rev 3)."""
    usable = [o for o in outcomes if o.available]
    idle = next(o for o in usable if o.action == IDLE)
    best = max(o.value for o in usable)
    any_safe = any(o.safe for o in usable)
    idle_suboptimal = (not idle.safe and any_safe) or idle.value < best - delta_m
    if not any_safe:
        return "unavoidable", idle_suboptimal
    if any(not o.safe for o in usable):
        return "safety_critical", idle_suboptimal
    if best - idle.value >= delta_m:
        return "efficiency_critical", idle_suboptimal
    return "free", idle_suboptimal


def label_decision(
    stepper: EpisodeStepper,
    config: OracleConfig = OracleConfig(),
    continuation: Callable[[gym.Env], None] | None = None,
) -> DecisionLabel:
    if stepper.terminal:
        return DecisionLabel(stepper.step_idx, (), "terminal", False, None, None)
    if continuation is None:
        def continuation(env: Any) -> None:
            idm_continuation(env, config.continuation_speed_mps)
    available = set(available_action_ids(stepper.env))
    outcomes = tuple(_rollout(stepper, a, a in available, config, continuation) for a in ACTION_IDS)
    label, idle_suboptimal = classify(outcomes, config.delta_m)
    usable = [o for o in outcomes if o.available]
    best = max(usable, key=lambda o: (o.value, -o.action))
    return DecisionLabel(stepper.step_idx, outcomes, label, idle_suboptimal, best.action, best.value)


def regret(label: DecisionLabel, action: int) -> float:
    if label.best_value is None:
        return 0.0
    by_action = {o.action: o for o in label.outcomes}
    chosen = by_action.get(action)
    if chosen is None or not chosen.available:
        chosen = by_action[IDLE]
    return float(label.best_value - chosen.value)


def label_episode(
    stepper: EpisodeStepper, actions: Sequence[int], config: OracleConfig = OracleConfig()
) -> list[DecisionLabel]:
    """Label each decision state, then execute the logged action; stop once terminal."""
    labels: list[DecisionLabel] = []
    for action in actions:
        if stepper.terminal:
            break
        labels.append(label_decision(stepper, config))
        stepper.step(int(action))
    return labels


__all__ = [
    "ACTION_IDS",
    "IDLE",
    "BranchOutcome",
    "DecisionLabel",
    "OracleConfig",
    "classify",
    "idm_continuation",
    "label_decision",
    "label_episode",
    "regret",
    "rollout_actions",
]
