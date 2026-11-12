"""Geometry motifs (spec section 6): ramp merge, ego on-ramp merge, exit, work zone."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..road_builder import lane_kind
from ..treadmill import RAMP_ACTIVATION_M
from .base import MotifStatus
from .registry import register_motif

PAST_MERGE_M = 20.0
PAST_TAPER_M = 10.0
MAX_STOPPED_S = 5.0
STOPPED_MPS = 1.0


def _ego(env: Any) -> Any:
    return env.unwrapped.vehicle


def _spec(env: Any) -> Any:
    return env.unwrapped.road.dilu_road_spec


def _kind(env: Any) -> str:
    return lane_kind(env.unwrapped.road, _ego(env).lane_index)


def _dt(env: Any) -> float:
    return 1.0 / float(env.unwrapped.config.get("policy_frequency", 1))


@register_motif("ramp_merge")
@dataclass
class RampMerge:
    """Ego on the main road; the next on-ramp ahead feeds ``ramp_flow_veh_per_h`` mandatory
    mergers (the treadmill only runs ramp sources while the ego is within 400 m of the ramp).
    Objective: pass the end of the acceleration lane (+20 m) without a collision."""

    ramp_flow_veh_per_h: float
    ramp_index: int = field(default=-1, init=False)
    merge_end_m: float = field(default=0.0, init=False)
    near: bool = field(default=False, init=False)
    passed: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        x = float(_ego(env).position[0])
        ahead = [(r, ramp) for r, ramp in enumerate(_spec(env).on_ramps) if ramp.position_m + ramp.accel_lane_m > x]
        if not ahead or _kind(env) != "main":
            raise ValueError("ramp_merge needs a main-road ego with an on-ramp ahead.")
        self.ramp_index, ramp = ahead[0]
        self.merge_end_m = ramp.position_m + ramp.accel_lane_m
        env.unwrapped.dilu_traffic_v3.treadmill.ramp_flow_overrides[self.ramp_index] = float(self.ramp_flow_veh_per_h)

    def update(self, env: Any, step_idx: int) -> None:
        ego = _ego(env)
        ramp = _spec(env).on_ramps[self.ramp_index]
        x = float(ego.position[0])
        self.crashed = self.crashed or bool(ego.crashed)
        self.near = self.near or x >= ramp.position_m - RAMP_ACTIVATION_M
        self.passed = self.passed or (not self.crashed and x > self.merge_end_m + PAST_MERGE_M)

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(_ego(env).crashed)
        detail = "collision" if crashed else "" if self.near else "not_triggered"
        return MotifStatus(self.kind, self.near, self.passed and not crashed, crashed, detail)


@register_motif("ego_on_ramp_merge")
@dataclass
class EgoOnRampMerge:
    """Ego starts on the on-ramp; the acceleration lane ends at an obstacle.
    Objective: reach a main lane before the acceleration lane ends."""

    merged: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        if _kind(env) not in ("ramp", "acceleration"):
            raise ValueError("ego_on_ramp_merge needs an ego that starts on the on-ramp.")

    def update(self, env: Any, step_idx: int) -> None:
        self.crashed = self.crashed or bool(_ego(env).crashed)
        self.merged = self.merged or (not self.crashed and _kind(env) == "main")

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(_ego(env).crashed)
        merged = self.merged or (not crashed and _kind(env) == "main")
        return MotifStatus(self.kind, True, merged and not crashed, crashed, "collision" if crashed else "")


@register_motif("take_exit")
@dataclass
class TakeExit:
    """Objective: leave by the off-ramp that starts at ``exit_x_m``. The ego keeps its through
    route until it is on the deceleration lane, then is routed to the exit (routing earlier
    would make highway-env steer it onto the single-lane exit curve from any lane). Progress
    potential: share of the lane changes toward the deceleration lane already made."""

    exit_x_m: float
    ramp_index: int = field(default=-1, init=False)
    decel_end_m: float = field(default=0.0, init=False)
    routed: bool = field(default=False, init=False)
    exited: bool = field(default=False, init=False)
    missed: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        matches = [(r, ramp) for r, ramp in enumerate(_spec(env).off_ramps) if abs(ramp.position_m - self.exit_x_m) < 1e-6]
        if not matches or float(_ego(env).position[0]) >= self.exit_x_m:
            raise ValueError(f"take_exit needs an off-ramp at x={self.exit_x_m} ahead of the ego.")
        self.ramp_index, ramp = matches[0]
        self.decel_end_m = ramp.position_m + ramp.decel_lane_m
        _ego(env).dilu_exit_x_m = float(self.exit_x_m)  # copied by the oracle's IDM continuation

    def update(self, env: Any, step_idx: int) -> None:
        ego = _ego(env)
        kind = _kind(env)
        self.crashed = self.crashed or bool(ego.crashed)
        if kind == "deceleration" and not self.routed:
            ego.plan_route_to(f"x{self.ramp_index}")
            self.routed = True
        self.exited = self.exited or (not self.crashed and kind == "exit")
        if not self.exited and kind == "main" and float(ego.position[0]) > self.decel_end_m:
            self.missed = True

    def _progress(self, env: Any) -> float:
        kind = _kind(env)
        if self.exited or kind in ("deceleration", "exit"):
            return 1.0
        lanes = int(_spec(env).lanes)
        if kind != "main":
            return 0.0
        remaining = (lanes - 1 - int(_ego(env).lane_index[2])) + 1
        return 1.0 - remaining / lanes

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(_ego(env).crashed)
        failed = crashed or self.missed
        detail = "collision" if crashed else "missed_exit" if self.missed else ""
        return MotifStatus(self.kind, True, self.exited and not failed, failed, detail, self._progress(env))


@register_motif("work_zone")
@dataclass
class WorkZone:
    """A lane drop (obstacle taper) ahead of the ego. Objective: pass the taper end (+10 m)
    without a collision and without standing still for more than 5 s in total."""

    drop_end_m: float = field(default=0.0, init=False)
    stopped_s: float = field(default=0.0, init=False)
    passed: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        x = float(_ego(env).position[0])
        ahead = [d for d in _spec(env).lane_drops if d.position_m + d.taper_m > x]
        if not ahead:
            raise ValueError("work_zone needs a lane drop ahead of the ego.")
        drop = min(ahead, key=lambda d: d.position_m)
        self.drop_end_m = drop.position_m + drop.taper_m

    def update(self, env: Any, step_idx: int) -> None:
        ego = _ego(env)
        self.crashed = self.crashed or bool(ego.crashed)
        if float(ego.speed) < STOPPED_MPS:
            self.stopped_s += _dt(env)
        self.passed = self.passed or float(ego.position[0]) > self.drop_end_m + PAST_TAPER_M

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(_ego(env).crashed)
        failed = crashed or self.stopped_s > MAX_STOPPED_S
        detail = "collision" if crashed else "stopped" if failed else ""
        return MotifStatus(self.kind, True, self.passed and not failed, failed, detail)


__all__ = ["EgoOnRampMerge", "RampMerge", "TakeExit", "WorkZone"]
