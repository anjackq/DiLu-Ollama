"""Longitudinal motifs (spec section 6): hard-brake leader, slow truck, stop-and-go wave."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import HARD_BRAKE_MPS, MotifStatus, ScriptedActor, actor_profile, bumper_gap, front_ttc, place_actor
from .registry import register_motif

MIN_TTC_S = 1.5
SETTLE_DECISIONS = 3
LEADER_SPEED_OFFSET_MPS = -3.0  # leader cruises slightly slower than the ego, so the ego closes in


def _dt(env: Any) -> float:
    return 1.0 / float(env.unwrapped.config.get("policy_frequency", 1))


def _ego_lane(env: Any) -> int:
    return int(env.unwrapped.vehicle.lane_index[2])


@register_motif("hard_brake_leader")
@dataclass
class HardBrakeLeader:
    """Leader in the ego lane; when the ego's time gap to it drops to ``trigger_time_gap_s`` it
    brakes at ``decel_mps2`` down to ``v_end_mps``. Objective: no collision and front TTC
    >= 1.5 s from the trigger until the leader has settled at ``v_end`` (+3 decisions)."""

    decel_mps2: float
    v_end_mps: float
    trigger_time_gap_s: float
    dx_m: float = 40.0
    actor: ScriptedActor | None = field(default=None, init=False)
    trigger_step: int | None = field(default=None, init=False)
    settled_step: int | None = field(default=None, init=False)
    last_step: int = field(default=0, init=False)
    min_ttc_s: float = field(default=math.inf, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        cruise = max(0.0, float(u.vehicle.speed) + LEADER_SPEED_OFFSET_MPS)
        self.actor = place_actor(
            u.road, u.vehicle, lane_from_left=_ego_lane(env), dx_m=self.dx_m, speed_mps=float(u.vehicle.speed),
            profile=actor_profile(cruise),
        )
        self.actor.enable_lane_change = False

    def update(self, env: Any, step_idx: int) -> None:
        ego = env.unwrapped.vehicle
        self.last_step = step_idx
        self.crashed = self.crashed or bool(ego.crashed)
        if self.trigger_step is None:
            gap = bumper_gap(ego, self.actor)
            if gap >= 0.0 and gap / max(float(ego.speed), 0.1) <= self.trigger_time_gap_s:
                self.trigger_step = step_idx
                self.actor.target_speed = self.v_end_mps
                self.actor.speed_floor = self.v_end_mps
                # the scripted deceleration is also the cap: the leader's own IDM (target v_end) saturates
                self.actor.ACC_MAX = max(float(self.actor.ACC_MAX), abs(self.decel_mps2))
                self.actor.accel_override = -abs(self.decel_mps2)
            return
        self.min_ttc_s = min(self.min_ttc_s, front_ttc(env))
        if self.settled_step is None and float(self.actor.speed) <= self.v_end_mps + 0.5:
            self.settled_step = step_idx

    def status(self, env: Any) -> MotifStatus:
        triggered = self.trigger_step is not None
        crashed = self.crashed or bool(env.unwrapped.vehicle.crashed)
        failed = crashed or (triggered and self.min_ttc_s < MIN_TTC_S)
        settled = self.settled_step is not None and self.last_step - self.settled_step >= SETTLE_DECISIONS
        satisfied = triggered and not failed and settled
        detail = "collision" if crashed else "ttc_below_min" if failed else "" if triggered else "not_triggered"
        return MotifStatus(self.kind, triggered, satisfied, failed, detail)


@register_motif("slow_truck")
@dataclass
class SlowTruck:
    """12 m truck at ``v0_mps`` placed ``dx_m`` ahead in the ego lane, no lane changes.
    Objective: the ego passes it (ego x > truck x + 10 m) without a collision."""

    v0_mps: float
    dx_m: float
    actor: ScriptedActor | None = field(default=None, init=False)
    passed: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        self.actor = place_actor(
            u.road, u.vehicle, lane_from_left=_ego_lane(env), dx_m=self.dx_m, speed_mps=self.v0_mps,
            profile=actor_profile(self.v0_mps, vehicle_class="truck"),
        )
        self.actor.enable_lane_change = False

    def update(self, env: Any, step_idx: int) -> None:
        ego = env.unwrapped.vehicle
        self.crashed = self.crashed or bool(ego.crashed)
        if not self.crashed and float(ego.position[0]) > float(self.actor.position[0]) + 10.0:
            self.passed = True

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(env.unwrapped.vehicle.crashed)
        satisfied = self.passed and not crashed
        return MotifStatus(self.kind, True, satisfied, crashed, "collision" if crashed else "")


@register_motif("stop_and_go_wave")
@dataclass
class StopAndGoWave:
    """Leader ``dx_m`` ahead whose speed follows v_mean + A sin(2 pi t / T); v_mean is
    ``mean_speed_mps`` (default: the ego start speed), raised to A so the wave never needs
    reversing. Objective: two full periods without a collision and with at most two hard
    ego brakes."""

    amplitude_mps: float
    period_s: float
    dx_m: float = 35.0
    mean_speed_mps: float | None = None
    actor: ScriptedActor | None = field(default=None, init=False)
    v_mean_mps: float = field(default=0.0, init=False)
    elapsed_s: float = field(default=0.0, init=False)
    hard_brakes: int = field(default=0, init=False)
    last_ego_speed: float | None = field(default=None, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        mean = float(u.vehicle.speed) if self.mean_speed_mps is None else float(self.mean_speed_mps)
        self.v_mean_mps = max(mean, self.amplitude_mps)
        self.actor = place_actor(
            u.road, u.vehicle, lane_from_left=_ego_lane(env), dx_m=self.dx_m, speed_mps=self.v_mean_mps,
            profile=actor_profile(self.v_mean_mps + self.amplitude_mps + 5.0),
        )
        self.actor.enable_lane_change = False
        self.actor.speed_floor = -1.0  # keep the override for the whole episode

    def target_speed(self, t_s: float) -> float:
        return self.v_mean_mps + self.amplitude_mps * math.sin(2.0 * math.pi * t_s / self.period_s)

    def update(self, env: Any, step_idx: int) -> None:
        ego = env.unwrapped.vehicle
        dt = _dt(env)
        self.crashed = self.crashed or bool(ego.crashed)
        if self.last_ego_speed is not None and self.last_ego_speed - float(ego.speed) > HARD_BRAKE_MPS:
            self.hard_brakes += 1
        self.last_ego_speed = float(ego.speed)
        self.elapsed_s = step_idx * dt
        # accelerate so the leader reaches the wave speed at the end of the coming interval
        self.actor.accel_override = (self.target_speed(self.elapsed_s) - float(self.actor.speed)) / dt

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(env.unwrapped.vehicle.crashed)
        failed = crashed or self.hard_brakes > 2
        satisfied = not failed and self.elapsed_s >= 2.0 * self.period_s
        detail = "collision" if crashed else "hard_brakes" if failed else ""
        return MotifStatus(self.kind, True, satisfied, failed, detail)


__all__ = ["HardBrakeLeader", "SlowTruck", "StopAndGoWave"]
