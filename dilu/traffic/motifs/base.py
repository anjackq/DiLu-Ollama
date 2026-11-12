"""Motif building blocks: status record, protocol, scripted actors and their placement.

A motif is attached to a ``scenario_spec_v3`` case, installed after the background
traffic is populated, updated once per decision and asked for its objective status.
Motifs must read the ego through ``env.unwrapped.vehicle`` on every call (never keep a
reference): the oracle swaps the ego for an IDM continuation inside its branches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from highway_env.road.road import Road

from ..profiles import DriverProfile, IdmParams, MobilParams
from ..road_builder import lane_kind, locate_lane, main_lane_count_at
from ..vehicles import ProfiledIDMVehicle

logger = logging.getLogger(__name__)

PLACEMENT_BUBBLE_M = 15.0
HARD_BRAKE_MPS = 4.0  # ego speed drop per decision counted as a hard brake (= OracleConfig.hard_brake_mps)
_SAME_LANE_LATERAL_M = 3.0


@dataclass(frozen=True)
class MotifStatus:
    kind: str
    triggered: bool
    satisfied: bool
    failed: bool
    detail: str = ""
    # Potential in [0, 1] toward an objective beyond the oracle horizon (e.g. lanes crossed toward
    # an exit). The oracle adds its change over a branch to the task term (potential-based shaping).
    progress: float = 0.0


class Motif(Protocol):
    kind: str

    def install(self, env: Any, rng: np.random.Generator) -> None: ...

    def update(self, env: Any, step_idx: int) -> None: ...

    def status(self, env: Any) -> MotifStatus: ...


class ScriptedActor(ProfiledIDMVehicle):
    """Profiled IDM vehicle whose lane target or acceleration a motif can override.

    ``forced_target_lane``: main-lane number (0 = leftmost) to steer into, bypassing MOBIL; it
    is re-expressed on the current road edge each step, so it survives segment boundaries,
    and is cleared once the actor is in that lane. ``blind_to_ego``: its IDM does not see the
    ego (vehicles tagged ``dilu_is_ego``) and follows whatever is ahead of it instead: an
    inattentive driver, still reacting to the rest of the traffic. ``closes_on_ego``: when the
    vehicle ahead of it is the ego, its IDM sees a free road -- it ignores the ego and everything
    beyond it, but still brakes for any vehicle between itself and the ego (a fast approacher
    closing in; following the ego's leader instead would settle it at traffic speed far behind).
    ``accel_override``: replaces the IDM
    acceleration, except that a braking IDM command (a vehicle ahead) is never weakened:
    ``a = override if a_idm >= 0 else min(a_idm, override)``. It clears itself once the
    speed drops to ``speed_floor`` (one-shot; a negative floor keeps it until replaced).
    """

    # highway-env clips accelerations at ACC_MAX = 6 m/s^2 (kept here, like background traffic);
    # the hard-brake leader raises it per instance for the spec's 8 m/s^2 emergency stops.
    blind_to_ego: bool = False
    closes_on_ego: bool = False
    forced_target_lane: int | None = None
    accel_override: float | None = None
    speed_floor: float = 0.0

    def act(self, action: Any = None) -> None:
        if self.crashed:
            return
        forced = self.forced_target_lane
        if forced is not None and lane_kind(self.road, self.lane_index) == "main":
            if self.lane_index[2] == forced:
                self.forced_target_lane = None
            else:
                self.target_lane_index = (self.lane_index[0], self.lane_index[1], forced)
                saved = self.enable_lane_change
                self.enable_lane_change = False
                try:
                    super().act(action)
                finally:
                    self.enable_lane_change = saved
                self._apply_accel_override()
                return
        super().act(action)
        self._apply_accel_override()

    def acceleration(self, ego_vehicle: Any, front_vehicle: Any = None, rear_vehicle: Any = None) -> float:
        """IDM for this actor without highway-env's clip of the target speed at the lane speed
        limit: motif actors (fast approachers, closing-gap actors) drive above it on purpose."""
        if ego_vehicle is not self:
            return super().acceleration(ego_vehicle, front_vehicle, rear_vehicle)
        if front_vehicle is not None and getattr(front_vehicle, "dilu_is_ego", False):
            if self.closes_on_ego:
                front_vehicle = None
            elif self.blind_to_ego:
                front_vehicle = self.road.neighbour_vehicles(front_vehicle, self.lane_index)[0]
        target = max(float(self.target_speed), 1e-3)
        accel = self.COMFORT_ACC_MAX * (1.0 - (max(float(self.speed), 0.0) / target) ** self.DELTA)
        if front_vehicle is not None:
            distance = max(float(self.lane_distance_to(front_vehicle)), 1e-3)
            accel -= self.COMFORT_ACC_MAX * (self.desired_gap(self, front_vehicle) / distance) ** 2
        return float(accel)

    def _apply_accel_override(self) -> None:
        if self.accel_override is None:
            return
        if self.speed <= self.speed_floor:
            self.accel_override = None
            return
        idm = float(self.action.get("acceleration", 0.0))
        accel = self.accel_override if idm >= 0.0 else min(idm, self.accel_override)
        self.action["acceleration"] = float(np.clip(accel, -self.ACC_MAX, self.ACC_MAX))


def actor_profile(v0_mps: float, *, vehicle_class: str = "car") -> DriverProfile:
    """Scripted-actor profile: middle of the "normal" car / truck driver ranges (spec 4.2), no keep-right."""
    if vehicle_class == "truck":
        idm = IdmParams(v0_mps=v0_mps, time_headway_s=1.85, min_gap_m=2.5, accel_mps2=0.9, decel_mps2=2.0)
        length = 12.0
    else:
        idm = IdmParams(v0_mps=v0_mps, time_headway_s=1.45, min_gap_m=2.85, accel_mps2=1.55, decel_mps2=2.6)
        length = 5.0
    mobil = MobilParams(politeness=0.25, threshold_mps2=0.2, safe_decel_mps2=3.0, keep_right_bias_mps2=0.0)
    return DriverProfile(vehicle_class=vehicle_class, length_m=length, driver_type="scripted", idm=idm, mobil=mobil)


def front_ttc(env: Any) -> float:
    """Time to collision of the ego with its leader in its own lane (inf if not closing)."""
    u = env.unwrapped
    ego = u.vehicle
    leader, _ = u.road.neighbour_vehicles(ego, ego.lane_index)
    if leader is None:
        return float("inf")
    gap = float(leader.position[0] - ego.position[0]) - (getattr(ego, "LENGTH", 5.0) + getattr(leader, "LENGTH", 5.0)) / 2.0
    if gap <= 0.0:
        return 0.0
    closing = float(ego.speed - leader.speed)
    return gap / closing if closing > 0.0 else float("inf")


def bumper_gap(rear: Any, front: Any) -> float:
    """Longitudinal bumper-to-bumper gap from ``rear`` to ``front`` (negative if overlapping or behind)."""
    return float(front.position[0] - rear.position[0]) - (getattr(rear, "LENGTH", 5.0) + getattr(front, "LENGTH", 5.0)) / 2.0


def _main_lane_of(vehicle: Any) -> float:
    return float(vehicle.position[1])


def place_actor(
    road: Road,
    ego: Any,
    *,
    lane_from_left: int,
    dx_m: float,
    speed_mps: float,
    profile: DriverProfile,
    actor_cls: type[ScriptedActor] = ScriptedActor,
) -> ScriptedActor:
    """Place an actor ``dx_m`` ahead of the ego (negative: behind) on main lane ``lane_from_left``.

    Background vehicles whose bumper gap to the slot is below ``PLACEMENT_BUBBLE_M`` in that
    lane (judged by lateral position) are removed first. Raises ``ValueError`` if the slot is
    off the main carriageway, the lane does not exist there, or the slot overlaps the ego.
    """
    x = float(ego.position[0]) + float(dx_m)
    spec = road.dilu_road_spec
    if lane_from_left < 0 or lane_from_left >= main_lane_count_at(spec, x) or lane_from_left >= spec.lanes:
        raise ValueError(f"No main lane {lane_from_left} at x={x:.1f} m.")
    index, local = locate_lane(road, kind="main", x_m=x, lane_from_left=lane_from_left)
    lane = road.network.get_lane(index)
    y = float(lane.position(local, 0.0)[1])
    length = profile.length_m

    def too_close(v: Any) -> bool:
        if abs(_main_lane_of(v) - y) > _SAME_LANE_LATERAL_M:
            return False
        bumper = abs(float(v.position[0]) - x) - (getattr(v, "LENGTH", 5.0) + length) / 2.0
        return bumper < PLACEMENT_BUBBLE_M

    if too_close(ego):
        raise ValueError(f"Actor slot at x={x:.1f} m, lane {lane_from_left} overlaps the ego.")
    removed = [v for v in road.vehicles if v is not ego and too_close(v)]
    road.vehicles = [v for v in road.vehicles if v is ego or v not in removed]
    actor = actor_cls.from_profile(road, index, local, float(speed_mps), profile)
    road.vehicles.append(actor)
    logger.debug("placed %s at x=%.1f lane %d (removed %d)", actor_cls.__name__, x, lane_from_left, len(removed))
    return actor


__all__ = [
    "HARD_BRAKE_MPS",
    "PLACEMENT_BUBBLE_M",
    "Motif",
    "MotifStatus",
    "ScriptedActor",
    "actor_profile",
    "bumper_gap",
    "front_ttc",
    "place_actor",
]
