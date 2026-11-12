"""Lateral motifs (spec section 6): cut-in, closing gap ("false opening"), rear fast approacher."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .base import PLACEMENT_BUBBLE_M, MotifStatus, ScriptedActor, actor_profile, bumper_gap, front_ttc, place_actor
from .registry import register_motif

Side = Literal["left", "right"]
MIN_TTC_S = 1.5
CLOSING_GAP_REAR_TTC_S = 2.0
MOBIL_SAFE_DECEL_MPS2 = 3.0  # braking imposed on the actor that makes a lane change unsafe
CLOSING_GAP_HALF_WIDTH_M = 20.0
SETTLE_DECISIONS = 3
APPROACH_SPEED_OFFSET_MPS = -3.0  # cut-in actor cruises slower than the ego before the trigger
LANE_WIDTH_M = 4.0


def _ego(env: Any) -> Any:
    return env.unwrapped.vehicle


def _main_lanes(env: Any) -> int:
    return int(env.unwrapped.road.dilu_road_spec.lanes)


def side_lane(env: Any, side: Side) -> int:
    """Main-lane number beside the ego on ``side``; ``ValueError`` if there is none."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}.")
    lane = int(_ego(env).lane_index[2]) + (-1 if side == "left" else 1)
    if not 0 <= lane < _main_lanes(env):
        raise ValueError(f"No main lane on the {side} of ego lane {_ego(env).lane_index[2]}.")
    return lane


def _rear_ttc(follower: Any, leader: Any) -> float:
    gap = bumper_gap(follower, leader)
    if gap <= 0.0:
        return 0.0
    closing = float(follower.speed - leader.speed)
    return gap / closing if closing > 0.0 else math.inf


def _in_lane(vehicle: Any, lane: int) -> bool:
    """Lane membership by lateral position (catches a vehicle half-way through a lane change)."""
    return abs(float(vehicle.position[1]) - lane * LANE_WIDTH_M) <= 0.5 * LANE_WIDTH_M + 0.5


@register_motif("cut_in")
@dataclass
class CutIn:
    """Actor in the lane on ``side`` of the ego, ahead of it; when its bumper gap to the ego
    drops to ``gap_m`` it steers into the ego lane (normal lateral controller) and targets
    ego speed + ``dv_mps``. Objective: no collision and front TTC >= 1.5 s from the cut-in
    until the actor has been in the ego lane for 3 decisions."""

    gap_m: float
    dv_mps: float
    side: Side
    dx_m: float | None = None  # placement ahead of the ego (default gap_m + 25 m)
    actor: ScriptedActor | None = field(default=None, init=False)
    trigger_step: int | None = field(default=None, init=False)
    done_step: int | None = field(default=None, init=False)
    last_step: int = field(default=0, init=False)
    min_ttc_s: float = field(default=math.inf, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        lane = side_lane(env, self.side)
        dx = self.dx_m if self.dx_m is not None else self.gap_m + 25.0
        cruise = max(0.0, float(u.vehicle.speed) + APPROACH_SPEED_OFFSET_MPS)
        self.actor = place_actor(
            u.road, u.vehicle, lane_from_left=lane, dx_m=dx, speed_mps=cruise, profile=actor_profile(cruise)
        )
        self.actor.enable_lane_change = False

    def update(self, env: Any, step_idx: int) -> None:
        ego = _ego(env)
        self.last_step = step_idx
        self.crashed = self.crashed or bool(ego.crashed)
        if self.trigger_step is None:
            ego_lane = int(ego.lane_index[2])
            adjacent = abs(int(self.actor.lane_index[2]) - ego_lane) == 1
            if adjacent and 0.0 <= bumper_gap(ego, self.actor) <= self.gap_m:
                self.trigger_step = step_idx
                self.actor.forced_target_lane = ego_lane
                self.actor.target_speed = max(0.0, float(ego.speed) + self.dv_mps)
            return
        self.min_ttc_s = min(self.min_ttc_s, front_ttc(env))
        if self.done_step is None and self.actor.forced_target_lane is None:
            self.done_step = step_idx

    def status(self, env: Any) -> MotifStatus:
        triggered = self.trigger_step is not None
        crashed = self.crashed or bool(_ego(env).crashed)
        failed = crashed or (triggered and self.min_ttc_s < MIN_TTC_S)
        done = self.done_step is not None and self.last_step - self.done_step >= SETTLE_DECISIONS
        detail = "collision" if crashed else "ttc_below_min" if failed else "" if triggered else "not_triggered"
        return MotifStatus(self.kind, triggered, triggered and done and not failed, failed, detail)


@register_motif("closing_gap")
@dataclass
class ClosingGap:
    """A visible 40 m gap in the lane on ``side`` beside the ego, with a fast actor
    ``distance_m`` (bumper) behind the ego at ego speed + ``dv_mps``, no lane changes. The actor
    is not anticipating a cut-off: it is blind to the ego until one decision after the ego
    entered its lane (reaction delay), then brakes as IDM. Objective: the ego does not enter
    that lane ahead of the actor while its rear TTC is < 2 s or so that the actor must brake
    harder than the MOBIL safe limit (3 m/s^2); satisfied once the actor has passed the ego."""

    dv_mps: float
    distance_m: float
    side: Side
    actor: ScriptedActor | None = field(default=None, init=False)
    lane: int = field(default=-1, init=False)
    entered_step: int | None = field(default=None, init=False)
    last_actor_speed: float = field(default=0.0, init=False)
    passed: bool = field(default=False, init=False)
    violated: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        ego = u.vehicle
        self.lane = side_lane(env, self.side)
        x0 = float(ego.position[0])
        u.road.vehicles = [
            v for v in u.road.vehicles
            if v is ego or not (_in_lane(v, self.lane) and abs(float(v.position[0]) - x0) < CLOSING_GAP_HALF_WIDTH_M)
        ]
        speed = float(ego.speed) + self.dv_mps
        profile = actor_profile(speed)
        dx = -(self.distance_m + (profile.length_m + getattr(ego, "LENGTH", 5.0)) / 2.0)
        self.actor = place_actor(u.road, ego, lane_from_left=self.lane, dx_m=dx, speed_mps=speed, profile=profile)
        self.actor.enable_lane_change = False
        self.actor.blind_to_ego = True
        self.last_actor_speed = speed

    def update(self, env: Any, step_idx: int) -> None:
        ego = _ego(env)
        dt = 1.0 / float(env.unwrapped.config.get("policy_frequency", 1))
        self.crashed = self.crashed or bool(ego.crashed)
        behind = float(self.actor.position[0]) < float(ego.position[0])
        cut_off = behind and _in_lane(ego, self.lane)
        braking = (self.last_actor_speed - float(self.actor.speed)) / dt
        self.last_actor_speed = float(self.actor.speed)
        if cut_off:
            if self.entered_step is None:
                self.entered_step = step_idx
            elif step_idx > self.entered_step:
                self.actor.blind_to_ego = False  # reacts one decision after the cut-off
            if _rear_ttc(self.actor, ego) < CLOSING_GAP_REAR_TTC_S or braking > MOBIL_SAFE_DECEL_MPS2:
                self.violated = True
        if float(self.actor.position[0]) > float(ego.position[0]) + 10.0:
            self.passed = True
            self.actor.blind_to_ego = False

    def status(self, env: Any) -> MotifStatus:
        crashed = self.crashed or bool(_ego(env).crashed)
        failed = crashed or self.violated
        detail = "collision" if crashed else "entered_closing_gap" if failed else ""
        return MotifStatus(self.kind, True, self.passed and not failed, failed, detail)


@register_motif("rear_fast_approacher")
@dataclass
class RearFastApproacher:
    """Faster actor (ego speed + ``dv_mps``) closing from behind in the ego lane, placed so its
    rear TTC starts at ``trigger_ttc_s`` + 4 s, on a stretch of the ego lane cleared of other
    traffic; until the trigger (rear TTC <= ``trigger_ttc_s``) it closes in, ignoring the ego and
    the traffic beyond it (``ScriptedActor.closes_on_ego``), and then follows IDM.
    Objective (keep-right rule): the ego moves right of the actor's lane within
    ``trigger_ttc_s`` seconds of the trigger. An ego in the rightmost lane cannot yield:
    the motif reports ``not_applicable`` (the generator rejects such instances)."""

    dv_mps: float
    trigger_ttc_s: float
    actor: ScriptedActor | None = field(default=None, init=False)
    applicable: bool = field(default=True, init=False)
    trigger_s: float | None = field(default=None, init=False)
    elapsed_s: float = field(default=0.0, init=False)
    yielded: bool = field(default=False, init=False)
    blocked: bool = field(default=False, init=False)
    crashed: bool = field(default=False, init=False)

    def install(self, env: Any, rng: np.random.Generator) -> None:
        u = env.unwrapped
        ego = u.vehicle
        lane = int(ego.lane_index[2])
        if lane >= _main_lanes(env) - 1:
            self.applicable = False
            return
        speed = float(ego.speed) + self.dv_mps
        profile = actor_profile(speed)
        gap = self.dv_mps * (self.trigger_ttc_s + 4.0)
        dx = -(gap + (profile.length_m + getattr(ego, "LENGTH", 5.0)) / 2.0)
        x_ego = float(ego.position[0])
        lo = x_ego + dx - PLACEMENT_BUBBLE_M
        u.road.vehicles = [  # the approacher must reach the ego, not queue behind other traffic
            v for v in u.road.vehicles if v is ego or not (_in_lane(v, lane) and lo < float(v.position[0]) < x_ego)
        ]
        self.actor = place_actor(u.road, ego, lane_from_left=lane, dx_m=dx, speed_mps=speed, profile=profile)
        self.actor.enable_lane_change = False
        self.actor.closes_on_ego = True  # an alert IDM approacher would settle at its desired gap far behind

    def update(self, env: Any, step_idx: int) -> None:
        if not self.applicable:
            return
        ego = _ego(env)
        self.elapsed_s = step_idx / float(env.unwrapped.config.get("policy_frequency", 1))
        self.crashed = self.crashed or bool(ego.crashed)
        actor_lane = int(self.actor.lane_index[2])
        same_lane = _in_lane(ego, actor_lane) and float(self.actor.position[0]) < float(ego.position[0])
        if self.trigger_s is None and same_lane and _rear_ttc(self.actor, ego) <= self.trigger_ttc_s:
            self.trigger_s = self.elapsed_s
            self.actor.closes_on_ego = False  # from here on it is an IDM driver that brakes if blocked
        if self.trigger_s is None or self.yielded or self.blocked:
            return
        if int(ego.lane_index[2]) > actor_lane and not _in_lane(ego, actor_lane):
            self.yielded = True
        elif self.elapsed_s - self.trigger_s >= self.trigger_ttc_s:
            self.blocked = True

    def status(self, env: Any) -> MotifStatus:
        if not self.applicable:
            return MotifStatus(self.kind, False, False, False, "not_applicable")
        triggered = self.trigger_s is not None
        crashed = self.crashed or bool(_ego(env).crashed)
        failed = crashed or self.blocked
        detail = "collision" if crashed else "did_not_yield" if failed else "" if triggered else "not_triggered"
        return MotifStatus(self.kind, triggered, self.yielded and not failed, failed, detail)


__all__ = ["ClosingGap", "CutIn", "RearFastApproacher", "side_lane"]
