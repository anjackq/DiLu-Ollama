"""Profiled background vehicles: per-instance IDM/MOBIL, keep-right, exits and merges."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from highway_env.road.road import Road
from highway_env.vehicle.behavior import IDMVehicle

from .profiles import DriverProfile
from .road_builder import LaneIndex, lane_kind, remaining_length_m

logger = logging.getLogger(__name__)

# Exit preparation (spec 5: "a rightward incentive that grows as the exit approaches"; C7 calibrates it):
# it starts 400 m per lane change before the exit, and the braking an exiting vehicle may impose on
# its new follower rises linearly by up to 2 m/s^2 towards the end of the deceleration lane.
EXIT_PREPARE_PER_LANE_M = 400.0
EXIT_URGENCY_EXTRA_MPS2 = 2.0
_FORBIDDEN_TARGET_KINDS = ("acceleration", "ramp", "exit")


def _through_destination(road: Road) -> str | None:
    edges = getattr(road, "dilu_main_edges", None)
    return edges[-1][1] if edges else None


def exit_lane_changes(road: Road, lane_from_left: int) -> int:
    """Lane changes from main lane ``lane_from_left`` onto the deceleration lane."""
    lanes = int(getattr(getattr(road, "dilu_road_spec", None), "lanes", lane_from_left + 1))
    return max(0, lanes - 1 - int(lane_from_left)) + 1


def _off_ramp_for(road: Road, exit_x_m: float) -> tuple[int, float] | None:
    spec = getattr(road, "dilu_road_spec", None)
    for r, ramp in enumerate(getattr(spec, "off_ramps", ()) or ()):
        if abs(ramp.position_m - exit_x_m) < 1e-6:
            return r, ramp.position_m + ramp.decel_lane_m
    return None


class ProfiledIDMVehicle(IDMVehicle):
    """IDM + MOBIL vehicle whose parameters come from a ``DriverProfile``."""

    dilu_profile: DriverProfile | None = None
    dilu_exit_x_m: float | None = None
    dilu_keep_right_bias: float = 0.0
    dilu_min_gap_m: float = 2.0
    dilu_exit_route_planned: bool = False

    @classmethod
    def from_profile(
        cls,
        road: Road,
        lane_index: LaneIndex,
        longitudinal_m: float,
        speed_mps: float,
        profile: DriverProfile,
        *,
        exit_x_m: float | None = None,
    ) -> ProfiledIDMVehicle:
        lane = road.network.get_lane(lane_index)
        vehicle = cls(
            road,
            lane.position(longitudinal_m, 0.0),
            heading=lane.heading_at(longitudinal_m),
            speed=speed_mps,
            target_lane_index=lane_index,
            target_speed=profile.idm.v0_mps,
            enable_lane_change=True,
        )
        vehicle.lane_index, vehicle.lane = lane_index, lane
        vehicle.LENGTH = profile.length_m
        vehicle.diagonal = float(np.sqrt(vehicle.LENGTH**2 + vehicle.WIDTH**2))
        vehicle.TIME_WANTED = profile.idm.time_headway_s
        vehicle.DISTANCE_WANTED = profile.idm.min_gap_m + profile.length_m
        vehicle.COMFORT_ACC_MAX = profile.idm.accel_mps2
        vehicle.COMFORT_ACC_MIN = -profile.idm.decel_mps2
        vehicle.DELTA = profile.idm.delta
        vehicle.POLITENESS = profile.mobil.politeness
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = profile.mobil.threshold_mps2
        vehicle.LANE_CHANGE_MAX_BRAKING_IMPOSED = profile.mobil.safe_decel_mps2
        vehicle.check_collisions = True
        vehicle.dilu_profile = profile
        vehicle.dilu_exit_x_m = exit_x_m
        vehicle.dilu_keep_right_bias = profile.mobil.keep_right_bias_mps2
        vehicle.dilu_min_gap_m = profile.idm.min_gap_m
        destination = _through_destination(road)
        if destination is not None:
            vehicle.plan_route_to(destination)
        return vehicle

    def desired_gap(self, ego_vehicle: Any, front_vehicle: Any = None, projected: bool = True) -> float:
        """Treiber IDM desired gap, centre-to-centre, with a length-aware jam distance.

        s* = s0 + (L_ego + L_front)/2 + max(0, v*T + v*dv / (2*sqrt(a*b))). highway-env omits
        the max(0, .), so a faster vehicle alongside yields a negative s* and MOBIL approves a
        lane change into it.
        """
        ab = -self.COMFORT_ACC_MAX * self.COMFORT_ACC_MIN
        if projected:
            dv = float(np.dot(ego_vehicle.velocity - front_vehicle.velocity, ego_vehicle.direction))
        else:
            dv = float(ego_vehicle.speed - front_vehicle.speed)
        speed = float(ego_vehicle.speed)
        dynamic = speed * self.TIME_WANTED + speed * dv / (2.0 * np.sqrt(ab))
        lengths = getattr(ego_vehicle, "LENGTH", 5.0) + getattr(front_vehicle, "LENGTH", 5.0)
        return self.dilu_min_gap_m + lengths / 2.0 + max(0.0, dynamic)

    def conflicting_changer(self, lane_index: LaneIndex) -> bool:
        """True if another vehicle is already changing into ``lane_index`` within a desired gap.

        highway-env only aborts for a rival changer ahead; two vehicles from opposite sides
        committing to the same spot side by side collide.
        """
        for other in self.road.vehicles:
            target = getattr(other, "target_lane_index", None)
            if other is self or target is None or other.lane_index == target:
                continue
            if target[2] != lane_index[2] or lane_kind(self.road, target) != lane_kind(self.road, lane_index):
                continue
            if abs(float(other.position[0]) - float(self.position[0])) < self.desired_gap(self, other):
                return True
        return False

    def overlaps_in(self, lane_index: LaneIndex) -> bool:
        """True if the nearest vehicle ahead or behind in ``lane_index`` is closer than the jam gap."""
        lane = self.road.network.get_lane(lane_index)
        own_s = lane.local_coordinates(self.position)[0]
        for other in self.road.neighbour_vehicles(self, lane_index):
            if other is None:
                continue
            centre = abs(lane.local_coordinates(other.position)[0] - own_s)
            bumper = centre - (self.LENGTH + getattr(other, "LENGTH", 5.0)) / 2.0
            if bumper < self.dilu_min_gap_m:
                return True
        return False

    def _exit_window(self) -> tuple[float, float] | None:
        if self.dilu_exit_x_m is None:
            return None
        ramp = _off_ramp_for(self.road, self.dilu_exit_x_m)
        end_x = ramp[1] if ramp else self.dilu_exit_x_m
        changes = exit_lane_changes(self.road, self.lane_index[2]) if lane_kind(self.road, self.lane_index) == "main" else 1
        return self.dilu_exit_x_m - EXIT_PREPARE_PER_LANE_M * changes, end_x

    def preparing_exit(self) -> bool:
        window = self._exit_window()
        return window is not None and window[0] <= float(self.position[0]) <= window[1]

    def exit_braking_limit(self) -> float:
        """Braking this vehicle may impose on its new follower: the MOBIL limit, raised linearly by
        up to ``EXIT_URGENCY_EXTRA_MPS2`` across the exit-preparation window."""
        base = float(self.LANE_CHANGE_MAX_BRAKING_IMPOSED)
        if not self.preparing_exit():
            return base
        start, end = self._exit_window()
        urgency = (float(self.position[0]) - start) / max(end - start, 1.0)
        return base + EXIT_URGENCY_EXTRA_MPS2 * min(1.0, max(0.0, urgency))

    def act(self, action: Any = None) -> None:
        if (
            self.dilu_exit_x_m is not None
            and not self.dilu_exit_route_planned
            and lane_kind(self.road, self.lane_index) == "deceleration"
        ):
            ramp = _off_ramp_for(self.road, self.dilu_exit_x_m)
            if ramp is not None:
                self.plan_route_to(f"x{ramp[0]}")
                self.dilu_exit_route_planned = True
        super().act(action)

    def step(self, dt: float) -> None:
        """highway-env lets IDM braking take a stopped vehicle to negative speed; reversing then
        destabilises the steering controller and the vehicle drifts sideways. Never reverse."""
        if self.speed <= 0.0 and self.action.get("acceleration", 0.0) < 0.0:
            self.action["acceleration"] = 0.0
        super().step(dt)
        if self.speed < 0.0:
            self.speed = 0.0

    def mobil(self, lane_index: LaneIndex) -> bool:
        target_kind = lane_kind(self.road, lane_index)
        exiting = self.preparing_exit()
        if target_kind in _FORBIDDEN_TARGET_KINDS or (target_kind == "deceleration" and not exiting):
            return False
        if self.overlaps_in(lane_index) or self.conflicting_changer(lane_index):
            return False
        direction = 1.0 if lane_index[2] > self.lane_index[2] else -1.0
        new_preceding, new_following = self.road.neighbour_vehicles(self, lane_index)
        new_following_a = self.acceleration(ego_vehicle=new_following, front_vehicle=new_preceding)
        new_following_pred_a = self.acceleration(ego_vehicle=new_following, front_vehicle=self)
        limit = self.exit_braking_limit() if exiting else self.LANE_CHANGE_MAX_BRAKING_IMPOSED
        if new_following_pred_a < -limit:
            return False
        self_pred_a = self.acceleration(ego_vehicle=self, front_vehicle=new_preceding)
        if exiting:
            return direction > 0 and self_pred_a >= -limit
        old_preceding, old_following = self.road.neighbour_vehicles(self)
        self_a = self.acceleration(ego_vehicle=self, front_vehicle=old_preceding)
        old_following_a = self.acceleration(ego_vehicle=old_following, front_vehicle=self)
        old_following_pred_a = self.acceleration(ego_vehicle=old_following, front_vehicle=old_preceding)
        gain = self_pred_a - self_a + self.POLITENESS * (
            new_following_pred_a - new_following_a + old_following_pred_a - old_following_a
        )
        return gain + direction * self.dilu_keep_right_bias >= self.LANE_CHANGE_MIN_ACC_GAIN


class MandatoryMergeVehicle(ProfiledIDMVehicle):
    """Ramp vehicle that must leave the acceleration lane before it ends."""

    MANDATORY_REMAINING_M = 60.0

    def mobil(self, lane_index: LaneIndex) -> bool:
        on_acceleration = lane_kind(self.road, self.lane_index) == "acceleration"
        if on_acceleration and lane_index[2] < self.lane_index[2]:
            if remaining_length_m(self.road, self.lane_index, self.position) < self.MANDATORY_REMAINING_M:
                # Gain is ignored, but both MOBIL safety terms apply (as in highway-env's
                # route-driven branch): the new follower's imposed braking and our own
                # braking behind the new leader.
                if self.overlaps_in(lane_index) or self.conflicting_changer(lane_index):
                    return False
                new_preceding, new_following = self.road.neighbour_vehicles(self, lane_index)
                imposed = self.acceleration(ego_vehicle=new_following, front_vehicle=self)
                own = self.acceleration(ego_vehicle=self, front_vehicle=new_preceding)
                limit = -self.LANE_CHANGE_MAX_BRAKING_IMPOSED
                return imposed >= limit and own >= limit
        return super().mobil(lane_index)


__all__ = [
    "EXIT_PREPARE_PER_LANE_M",
    "EXIT_URGENCY_EXTRA_MPS2",
    "MandatoryMergeVehicle",
    "ProfiledIDMVehicle",
    "exit_lane_changes",
]
