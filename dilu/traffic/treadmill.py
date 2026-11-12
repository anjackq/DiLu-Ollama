"""Stationary-density traffic around the ego: populate, despawn, respawn, ramp sources.

The treadmill keeps a target number of background vehicles per main lane inside
an ego-centred window, so the road never empties during long episodes. All
randomness comes from the generator passed in, so a (seed, action sequence)
pair always replays the same traffic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from highway_env.road.road import Road

from .profiles import DriverProfile, IdmParams, ParameterSet, sample_profile
from .road_builder import LANE_WIDTH_M, RoadSpec, lane_kind, locate_lane
from .vehicles import EXIT_PREPARE_PER_LANE_M, MandatoryMergeVehicle, ProfiledIDMVehicle, exit_lane_changes

logger = logging.getLogger(__name__)

RAMP_ACTIVATION_M = 400.0
EXIT_DESPAWN_M = 100.0
ROAD_END_DESPAWN_M = 50.0
SLOT_JITTER = 0.25
FOLLOWER_BRAKE_MPS2 = 3.0
MAX_INSERTIONS_PER_LANE = 3
CLOSURE_APPROACH_M = 100.0


_DEFAULT_IDM = IdmParams(v0_mps=25.0, time_headway_s=1.45, min_gap_m=2.85, accel_mps2=1.55, decel_mps2=2.6)


def _idm_of(vehicle: Any) -> IdmParams:
    profile = getattr(vehicle, "dilu_profile", None)
    return profile.idm if profile is not None else _DEFAULT_IDM


def _idm_acceleration(
    idm: IdmParams, length: float, speed: float, front_speed: float, centre_gap: float, front_length: float
) -> float:
    """Treiber IDM acceleration with a length-aware jam distance (centre-to-centre gap)."""
    dynamic = speed * idm.time_headway_s + speed * (speed - front_speed) / (
        2.0 * np.sqrt(idm.accel_mps2 * idm.decel_mps2)
    )
    s_star = idm.min_gap_m + (length + front_length) / 2.0 + max(0.0, dynamic)
    free = 1.0 - (max(speed, 0.0) / max(idm.v0_mps, 1e-3)) ** idm.delta
    return float(idm.accel_mps2 * (free - (s_star / max(centre_gap, 1e-3)) ** 2))


def _safe_follow_speed(
    idm: IdmParams, length: float, cap: float, x: float, leader: tuple[float, float, float] | None
) -> float:
    """Highest speed <= cap whose IDM braking behind ``leader`` (x, length, speed) stays safe."""
    if leader is None:
        return float(cap)
    lead_x, lead_len, lead_speed = leader
    for speed in np.arange(cap, -1e-9, -0.5):
        if _idm_acceleration(idm, length, float(speed), lead_speed, lead_x - x, lead_len) >= -FOLLOWER_BRAKE_MPS2:
            return float(speed)
    return 0.0


def _obstacles_in_lane(road: Road, lane: int) -> list[tuple[float, float]]:
    """(x, length) of road objects on main lane ``lane`` (lateral within half a width + 1 m)."""
    y = lane * LANE_WIDTH_M
    return [
        (float(o.position[0]), float(getattr(o, "LENGTH", 2.0)))
        for o in road.objects
        if abs(float(o.position[1]) - y) <= LANE_WIDTH_M / 2.0 + 1.0
    ]


def _occupies_main_lane(road: Road, vehicle: Any, lane: int) -> bool:
    """A vehicle occupies a main lane if it is in it, changing into it, or straddling it.

    Straddling: its centre lies within one lane width of the lane centre (a vehicle whose
    lane index already switched can still be half in the old lane).
    """
    current = vehicle.lane_index
    target = getattr(vehicle, "target_lane_index", current) or current
    if any(index[2] == lane and lane_kind(road, index) == "main" for index in (current, target)):
        return True
    if lane_kind(road, current) != "main" or current[2] >= road.dilu_road_spec.lanes:
        return False
    probe = road.network.get_lane((current[0], current[1], lane))
    _, lateral = probe.local_coordinates(vehicle.position)
    return abs(lateral) < LANE_WIDTH_M


@dataclass(frozen=True)
class TreadmillConfig:
    density_veh_per_km_per_lane: float
    ramp_flow_veh_per_h: float = 0.0
    exit_share: float = 0.0
    truck_share: float = 0.12
    window_behind_m: float = 150.0
    window_ahead_m: float = 300.0
    bubble_m: float = 30.0
    min_spawn_gap_m: float = 10.0
    insert_behind_m: float = 60.0
    insert_ahead_m: float = 120.0


@dataclass(frozen=True)
class TreadmillEvents:
    spawned: int
    despawned: int
    skipped_occupied: int


class Treadmill:
    def __init__(
        self, config: TreadmillConfig, params: ParameterSet, road_spec: RoadSpec, rng: np.random.Generator
    ) -> None:
        self.config = config
        self.params = params
        self.road_spec = road_spec
        self.rng = rng
        self.ramp_flow_overrides: dict[int, float] = {}  # on-ramp index -> veh/h (set by motifs)

    @property
    def target_per_lane(self) -> float:
        window_km = (self.config.window_behind_m + self.config.window_ahead_m) / 1000.0
        return self.config.density_veh_per_km_per_lane * window_km

    def populate(self, road: Road, ego: Any) -> int:
        """Fill every main lane of the window with round(target) vehicles at jittered slots.

        Speeds are assigned front to back with the ego as a vehicle of its lane: each vehicle
        (and the ego, whose speed may only be lowered) gets the highest speed up to its cap at
        which IDM braking behind its leader stays within FOLLOWER_BRAKE_MPS2.
        """
        n = int(round(self.target_per_lane))
        intervals = self._usable_intervals(float(ego.position[0]))
        total = sum(b - a for a, b in intervals)
        if n <= 0 or total <= 0:
            return 0
        spacing = total / n
        ego_lane = ego.lane_index[2] if lane_kind(road, ego.lane_index) == "main" else None
        placed = 0
        for lane in range(self.road_spec.lanes):
            slots = [(k + 0.5 + self.rng.uniform(-SLOT_JITTER, SLOT_JITTER)) * spacing for k in range(n)]
            items: list[tuple[float, Any]] = [
                (x, profile)
                for x, profile in ((self._map_slot(u, intervals), self._sample(lane)) for u in slots)
                if not self._in_closed_zone(lane, x)
            ]
            items += [(ox, ("obstacle", ol)) for ox, ol in _obstacles_in_lane(road, lane)]
            if lane == ego_lane:
                items.append((float(ego.position[0]), None))
            leader: tuple[float, float, float] | None = None
            for x, profile in sorted(items, key=lambda item: -item[0]):
                if isinstance(profile, tuple):  # work-zone obstacle: a stopped leader
                    leader = (x, profile[1], 0.0)
                    continue
                if profile is None:
                    length = float(getattr(ego, "LENGTH", 5.0))
                    ego.speed = _safe_follow_speed(_DEFAULT_IDM, length, float(ego.speed), x, leader)
                    leader = (x, length, float(ego.speed))
                    continue
                speed = _safe_follow_speed(profile.idm, profile.length_m, profile.idm.v0_mps, x, leader)
                self._add(road, lane, x, speed, profile)
                leader = (x, profile.length_m, speed)
                placed += 1
        return placed

    def update(self, road: Road, ego: Any, dt_s: float) -> TreadmillEvents:
        despawned = self._despawn(road, ego)
        spawned = skipped = 0
        x0 = float(ego.position[0])
        if self.target_per_lane > 0:
            counts = self._lane_counts(road, ego)
            for lane in range(self.road_spec.lanes):
                for _ in range(MAX_INSERTIONS_PER_LANE):
                    if counts[lane] >= self.target_per_lane - 0.5:
                        break
                    profile = self._sample(lane)
                    slot = self._insertion_slot(road, ego, lane, profile)
                    if slot is None:
                        skipped += 1
                        break
                    self._add(road, lane, slot[0], slot[1], profile)
                    counts[lane] += 1
                    spawned += 1
        ramp_spawned, ramp_skipped = self._ramp_sources(road, x0, dt_s)
        return TreadmillEvents(spawned + ramp_spawned, despawned, skipped + ramp_skipped)

    def _insertion_slot(
        self, road: Road, ego: Any, lane: int, profile: DriverProfile
    ) -> tuple[float, float] | None:
        """(x, speed) of the safest insertion in the unperceived outer zones, or ``None``.

        Zones are [x0 - window_behind, x0 - insert_behind] and [x0 + insert_ahead, x0 + window_ahead],
        i.e. outside the perception window, so arrivals are invisible to the agent; the zone the
        lane's traffic enters from (measured mean speed vs ego, nominal v0 when empty) is tried
        first. The inserted vehicle takes the IDM equilibrium speed for its gap ahead (capped at
        v0) and needs max(min_spawn_gap, v * min_headway) to its leader; the follower needs its own
        headway plus the stopping margin (closing speed)^2 / (2 * FOLLOWER_BRAKE_MPS2).
        """
        x0 = float(ego.position[0])
        behind = (x0 - self.config.window_behind_m, x0 - self.config.insert_behind_m)
        ahead = (x0 + self.config.insert_ahead_m, x0 + self.config.window_ahead_m)
        occupants = [
            (float(v.position[0]), float(getattr(v, "LENGTH", 5.0)), float(v.speed), _idm_of(v), False)
            for v in road.vehicles
            if _occupies_main_lane(road, v, lane)
        ] + [(ox, ol, 0.0, _DEFAULT_IDM, True) for ox, ol in _obstacles_in_lane(road, lane)]
        in_window = [o[2] for o in occupants if not o[4] and behind[0] <= o[0] <= ahead[1]]
        if in_window:
            lane_speed = float(np.mean(in_window))
        else:
            v0 = self.params.car.v0_range(self.road_spec.lanes - 1 - lane)
            lane_speed = (v0.low + v0.high) / 2.0
        zones = (behind, ahead) if lane_speed > float(ego.speed) else (ahead, behind)
        limit = self.road_spec.length_m - ROAD_END_DESPAWN_M
        for low, high in zones:
            best: tuple[float, float, float] | None = None
            for x in np.arange(low, high + 1e-6, 10.0):
                if not 0.0 <= x <= limit or self._in_closed_zone(lane, float(x)):
                    continue
                speed, margin = self._insertion_margin(float(x), profile, occupants)
                if margin >= 0.0 and (best is None or margin > best[2]):
                    best = (float(x), speed, margin)
            if best is not None:
                return best[0], best[1]
        return None

    def _insertion_margin(self, x: float, profile: DriverProfile, occupants: list[tuple]) -> tuple[float, float]:
        """Insertion speed and acceleration margin (>= 0 means safe) for a slot at ``x``.

        The inserted vehicle matches its leader's speed (capped at v0). Both its own IDM
        braking behind the leader and its follower's IDM braking behind it must stay above
        -FOLLOWER_BRAKE_MPS2 (the MOBIL safety notion), with min_spawn_gap bumper on each side.
        """
        ahead = [o for o in occupants if o[0] >= x]
        behind = [o for o in occupants if o[0] < x]
        speed, margin = profile.idm.v0_mps, float("inf")
        if ahead:
            lead_x, lead_len, lead_speed, _, lead_is_obstacle = min(ahead, key=lambda o: o[0])
            if lead_is_obstacle:
                speed = _safe_follow_speed(profile.idm, profile.length_m, speed, x, (lead_x, lead_len, 0.0))
            else:
                speed = min(speed, lead_speed)
            if lead_x - x - (profile.length_m + lead_len) / 2.0 < self.config.min_spawn_gap_m:
                return speed, float("-inf")
            own = _idm_acceleration(profile.idm, profile.length_m, speed, lead_speed, lead_x - x, lead_len)
            margin = min(margin, own + FOLLOWER_BRAKE_MPS2)
        if behind:
            fol_x, fol_len, fol_speed, fol_idm, _ = max(behind, key=lambda o: o[0])
            if x - fol_x - (profile.length_m + fol_len) / 2.0 < self.config.min_spawn_gap_m:
                return speed, float("-inf")
            imposed = _idm_acceleration(fol_idm, fol_len, fol_speed, speed, x - fol_x, profile.length_m)
            margin = min(margin, imposed + FOLLOWER_BRAKE_MPS2)
        return float(speed), float(margin)

    def _ramp_sources(self, road: Road, x0: float, dt_s: float) -> tuple[int, int]:
        spawned = skipped = 0
        for r, ramp in enumerate(self.road_spec.on_ramps):
            rate = self.ramp_flow_overrides.get(r, self.config.ramp_flow_veh_per_h) / 3600.0
            active = ramp.position_m - RAMP_ACTIVATION_M <= x0 <= ramp.position_m + ramp.accel_lane_m
            if rate <= 0 or not active or self.rng.poisson(rate * dt_s) < 1:
                continue
            index, local = locate_lane(road, kind="ramp", x_m=0.0, ramp_index=r)
            profile = sample_profile(self.params, self.rng, lane_from_right=0, truck_share=self.config.truck_share)
            x = float(road.network.get_lane(index).position(local, 0.0)[0])
            leader = self._slot_leader(road, ("ramp", index), x, profile)
            if leader is False:
                skipped += 1
                continue
            speed = self._equilibrium_speed(profile, x, leader)
            road.vehicles.append(MandatoryMergeVehicle.from_profile(road, index, local, speed, profile))
            spawned += 1
        return spawned, skipped

    def _despawn(self, road: Road, ego: Any) -> int:
        x0 = float(ego.position[0])
        low, high = x0 - self.config.window_behind_m, x0 + self.config.window_ahead_m
        keep, removed = [], 0
        for vehicle in road.vehicles:
            if vehicle is ego:
                keep.append(vehicle)
                continue
            x = float(vehicle.position[0])
            exited = (
                lane_kind(road, vehicle.lane_index) == "exit"
                and vehicle.lane.local_coordinates(vehicle.position)[0] > EXIT_DESPAWN_M
            )
            at_end = x >= self.road_spec.length_m - ROAD_END_DESPAWN_M
            if x < low or x > high or exited or at_end:
                removed += 1
            else:
                keep.append(vehicle)
        road.vehicles = keep
        return removed

    def _lane_counts(self, road: Road, ego: Any) -> list[int]:
        x0 = float(ego.position[0])
        counts = [0] * self.road_spec.lanes
        for vehicle in road.vehicles:
            if vehicle is ego or lane_kind(road, vehicle.lane_index) != "main":
                continue
            lane = vehicle.lane_index[2]
            if lane < self.road_spec.lanes and x0 - self.config.window_behind_m <= vehicle.position[0] <= (
                x0 + self.config.window_ahead_m
            ):
                counts[lane] += 1
        return counts

    def _slot_leader(self, road: Road, lane_key: tuple[str, Any], x: float, profile: DriverProfile):
        """``False`` if the slot is too close to a vehicle, else the (x, length) leader ahead or ``None``."""
        required = max(self.config.min_spawn_gap_m, profile.idm.v0_mps * self.params.min_headway_s)
        leader: tuple[float, float] | None = None
        for vehicle in road.vehicles:
            kind = lane_kind(road, vehicle.lane_index)
            same = (lane_key[0] == "main" and _occupies_main_lane(road, vehicle, lane_key[1])) or (
                kind == "ramp" and lane_key == ("ramp", vehicle.lane_index)
            )
            if not same:
                continue
            other_x, other_len = float(vehicle.position[0]), float(getattr(vehicle, "LENGTH", 5.0))
            bumper = abs(other_x - x) - (profile.length_m + other_len) / 2.0
            if bumper < required:
                return False
            if other_x > x and (leader is None or other_x < leader[0]):
                leader = (other_x, other_len)
        return leader

    @staticmethod
    def _equilibrium_speed(profile: DriverProfile, x: float, leader: tuple[float, float] | None) -> float:
        if leader is None:
            return profile.idm.v0_mps
        gap = leader[0] - x - (profile.length_m + leader[1]) / 2.0
        v_eq = (gap - profile.idm.min_gap_m) / profile.idm.time_headway_s
        return float(min(profile.idm.v0_mps, max(0.0, v_eq)))

    def _usable_intervals(self, x0: float) -> list[tuple[float, float]]:
        lo, hi = 0.0, self.road_spec.length_m - ROAD_END_DESPAWN_M
        raw = [
            (x0 - self.config.window_behind_m, x0 - self.config.bubble_m),
            (x0 + self.config.bubble_m, x0 + self.config.window_ahead_m),
        ]
        return [(max(a, lo), min(b, hi)) for a, b in raw if min(b, hi) > max(a, lo)]

    @staticmethod
    def _map_slot(u: float, intervals: list[tuple[float, float]]) -> float:
        for a, b in intervals:
            if u <= b - a:
                return a + u
            u -= b - a
        return intervals[-1][1]

    def _in_closed_zone(self, lane: int, x: float) -> bool:
        """Closed lane from CLOSURE_APPROACH_M before a lane-drop taper to just past it."""
        return any(
            drop.lane_from_left == lane
            and drop.position_m - CLOSURE_APPROACH_M <= x <= drop.position_m + drop.taper_m + self.config.min_spawn_gap_m
            for drop in self.road_spec.lane_drops
        )

    def _sample(self, lane: int) -> DriverProfile:
        lane_from_right = self.road_spec.lanes - 1 - lane
        return sample_profile(self.params, self.rng, lane_from_right=lane_from_right, truck_share=self.config.truck_share)

    def _exit_for(self, x: float) -> float | None:
        if self.config.exit_share <= 0 or self.rng.random() >= self.config.exit_share:
            return None
        ahead = [r.position_m for r in self.road_spec.off_ramps if r.position_m > x + 50.0]
        return min(ahead) if ahead else None

    def _add(self, road: Road, lane: int, x: float, speed: float, profile: DriverProfile) -> None:
        index, local = locate_lane(road, kind="main", x_m=x, lane_from_left=lane)
        exit_x = self._exit_for(x)  # drawn regardless, so the random stream does not depend on the lane
        if exit_x is not None and exit_x - x < EXIT_PREPARE_PER_LANE_M * exit_lane_changes(road, lane):
            exit_x = None  # the exit cannot be reached from this lane: a through vehicle, not a missed exit
        vehicle = ProfiledIDMVehicle.from_profile(road, index, local, speed, profile, exit_x_m=exit_x)
        road.vehicles.append(vehicle)


__all__ = [
    "EXIT_DESPAWN_M",
    "RAMP_ACTIVATION_M",
    "Treadmill",
    "TreadmillConfig",
    "TreadmillEvents",
]
