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

from ..profiles import DriverProfile
from ..road_builder import lane_kind, locate_lane, main_lane_count_at
from ..vehicles import ProfiledIDMVehicle

logger = logging.getLogger(__name__)

PLACEMENT_BUBBLE_M = 15.0
_SAME_LANE_LATERAL_M = 3.0


@dataclass(frozen=True)
class MotifStatus:
    kind: str
    triggered: bool
    satisfied: bool
    failed: bool
    detail: str = ""


class Motif(Protocol):
    kind: str

    def install(self, env: Any, rng: np.random.Generator) -> None: ...

    def update(self, env: Any, step_idx: int) -> None: ...

    def status(self, env: Any) -> MotifStatus: ...


class ScriptedActor(ProfiledIDMVehicle):
    """Profiled IDM vehicle whose lane target or acceleration a motif can override.

    ``forced_target_lane``: main-lane number (0 = leftmost) to steer into, bypassing MOBIL; it
    is re-expressed on the current road edge each step, so it survives segment boundaries,
    and is cleared once the actor is in that lane. ``accel_override``: replaces the IDM
    acceleration until the speed drops to ``speed_floor``, then clears itself (one-shot).
    """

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

    def _apply_accel_override(self) -> None:
        if self.accel_override is None:
            return
        if self.speed <= self.speed_floor:
            self.accel_override = None
            return
        self.action["acceleration"] = float(np.clip(self.accel_override, -self.ACC_MAX, self.ACC_MAX))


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


__all__ = ["PLACEMENT_BUBBLE_M", "Motif", "MotifStatus", "ScriptedActor", "place_actor"]
