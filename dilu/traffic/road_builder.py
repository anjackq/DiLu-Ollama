"""Segmented Traffic V3 highway: main carriageway, on-ramps, off-ramps and lane drops.

The main carriageway is split at every auxiliary-lane boundary into consecutive
segments ``m0 -> m1 -> ...``. Main lanes keep ids ``0..lanes-1`` (0 = leftmost)
on every segment; an acceleration or deceleration lane is id ``lanes`` on its
segment. On-ramps follow highway-env's ``MergeEnv`` geometry (straight ramp,
sine transition, acceleration lane ending at an obstacle); off-ramps follow
``ExitEnv`` (deceleration lane, then a circular exit). Every lane object carries
a ``dilu_kind`` attribute.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from highway_env.road.lane import CircularLane, LineType, SineLane, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.objects import Landmark, Obstacle

logger = logging.getLogger(__name__)

LaneIndex = tuple[str, str, int]
LaneKind = Literal["main", "acceleration", "deceleration", "ramp", "exit"]

LANE_WIDTH_M = StraightLane.DEFAULT_WIDTH
RAMP_AMPLITUDE_M = 3.25
EDGE_MARGIN_START_M = 200.0
EDGE_MARGIN_END_M = 300.0
OBSTACLE_SPACING_M = 10.0


@dataclass(frozen=True)
class OnRamp:
    position_m: float
    accel_lane_m: float
    ramp_m: float = 100.0
    transition_m: float = 80.0


@dataclass(frozen=True)
class OffRamp:
    position_m: float
    decel_lane_m: float
    exit_radius_m: float = 150.0


@dataclass(frozen=True)
class LaneDrop:
    position_m: float
    lane_from_left: int
    taper_m: float = 60.0


@dataclass(frozen=True)
class RoadSpec:
    lanes: int
    length_m: float
    on_ramps: tuple[OnRamp, ...] = ()
    off_ramps: tuple[OffRamp, ...] = ()
    lane_drops: tuple[LaneDrop, ...] = ()
    speed_limit_mps: float = 30.0

    def auxiliary_spans(self) -> list[tuple[float, float, LaneKind]]:
        spans: list[tuple[float, float, LaneKind]] = [
            (r.position_m, r.position_m + r.accel_lane_m, "acceleration") for r in self.on_ramps
        ]
        spans += [(r.position_m, r.position_m + r.decel_lane_m, "deceleration") for r in self.off_ramps]
        return sorted(spans)

    def validate(self) -> None:
        if self.lanes < 1 or self.length_m <= 0:
            raise ValueError("Road needs at least one lane and a positive length.")
        low, high = EDGE_MARGIN_START_M, self.length_m - EDGE_MARGIN_END_M
        for start, end, kind in self.auxiliary_spans():
            if end <= start or not (low <= start and end <= high):
                raise ValueError(f"{kind} lane [{start}, {end}] outside [{low}, {high}].")
        spans = self.auxiliary_spans()
        for (_, prev_end, _), (next_start, _, _) in zip(spans, spans[1:]):
            if next_start < prev_end:
                raise ValueError("Auxiliary-lane segments overlap.")
        for drop in self.lane_drops:
            if not 0 <= drop.lane_from_left < self.lanes:
                raise ValueError(f"Lane drop lane {drop.lane_from_left} not in 0..{self.lanes - 1}.")
            if not (low <= drop.position_m and drop.position_m + drop.taper_m <= high):
                raise ValueError(f"Lane drop at {drop.position_m} outside [{low}, {high}].")
        for ramp in self.on_ramps:
            if min(ramp.ramp_m, ramp.transition_m) <= 0:
                raise ValueError("On-ramp lengths must be positive.")


class SegmentedRoad(Road):
    """Road whose main lanes are split into collinear straight segments.

    highway-env's ``neighbour_vehicles`` filters with ``lane.on_lane`` and therefore cannot
    see more than 5 m past a segment end, which made IDM, MOBIL and TTC blind at every ramp
    boundary. On main lanes the search here spans all segments: a vehicle or object belongs
    to main lane ``i`` if its lateral position is within half a lane width + 1 m (highway-env's
    on_lane margin) of ``y = i * LANE_WIDTH_M``; ordering is by world x.
    """

    def neighbour_vehicles(self, vehicle: Any, lane_index: LaneIndex | None = None) -> tuple[Any, Any]:
        lane_index = lane_index or vehicle.lane_index
        if not lane_index or getattr(self.network.get_lane(lane_index), "dilu_kind", "main") != "main":
            return super().neighbour_vehicles(vehicle, lane_index)
        y = lane_index[2] * LANE_WIDTH_M
        x = float(vehicle.position[0])
        front = rear = None
        s_front = s_rear = None
        for other in self.vehicles + self.objects:
            if other is vehicle or isinstance(other, Landmark):
                continue
            if abs(float(other.position[1]) - y) > LANE_WIDTH_M / 2.0 + 1.0:
                continue
            s = float(other.position[0])
            if x <= s and (s_front is None or s <= s_front):
                s_front, front = s, other
            if s < x and (s_rear is None or s > s_rear):
                s_rear, rear = s, other
        return front, rear


def main_lane_count_at(spec: RoadSpec, x_m: float) -> int:
    """Main plus auxiliary lanes present at longitudinal position ``x_m``."""
    return spec.lanes + sum(1 for start, end, _ in spec.auxiliary_spans() if start <= x_m < end)


def build_road(spec: RoadSpec, np_random: np.random.Generator, *, record_history: bool = False) -> Road:
    spec.validate()
    net = RoadNetwork()
    spans = spec.auxiliary_spans()
    boundaries = sorted({0.0, float(spec.length_m)} | {s for s, _, _ in spans} | {e for _, e, _ in spans})
    nodes = [f"m{i}" for i in range(len(boundaries))]
    node_at = dict(zip(boundaries, nodes))
    c, s, n = LineType.CONTINUOUS_LINE, LineType.STRIPED, LineType.NONE
    main_edges: list[tuple[str, str, float, float]] = []
    aux_lanes: list[tuple[LaneIndex, LaneKind]] = []
    for i, (xa, xb) in enumerate(zip(boundaries, boundaries[1:])):
        aux_kind = next((kind for start, end, kind in spans if start <= xa and xb <= end), None)
        for lane_id in range(spec.lanes):
            last = lane_id == spec.lanes - 1 and aux_kind is None
            lane = StraightLane([xa, lane_id * LANE_WIDTH_M], [xb, lane_id * LANE_WIDTH_M],
                                line_types=[c if lane_id == 0 else n, c if last else s],
                                speed_limit=spec.speed_limit_mps)
            lane.dilu_kind = "main"
            net.add_lane(nodes[i], nodes[i + 1], lane)
        if aux_kind is not None:
            y = spec.lanes * LANE_WIDTH_M
            lane = StraightLane([xa, y], [xb, y], line_types=[n, c],
                                forbidden=aux_kind == "acceleration", speed_limit=spec.speed_limit_mps)
            lane.dilu_kind = aux_kind
            net.add_lane(nodes[i], nodes[i + 1], lane)
            aux_lanes.append(((nodes[i], nodes[i + 1], spec.lanes), aux_kind))
        main_edges.append((nodes[i], nodes[i + 1], xa, xb))

    for r, ramp in enumerate(spec.on_ramps):
        ramp_y = spec.lanes * LANE_WIDTH_M + 2 * RAMP_AMPLITUDE_M
        x_transition = ramp.position_m - ramp.transition_m
        straight = StraightLane([x_transition - ramp.ramp_m, ramp_y], [x_transition, ramp_y],
                                line_types=[c, c], forbidden=True, speed_limit=spec.speed_limit_mps)
        straight.dilu_kind = "ramp"
        net.add_lane(f"r{r}a", f"r{r}b", straight)
        sine = SineLane(straight.position(ramp.ramp_m, -RAMP_AMPLITUDE_M),
                        straight.position(ramp.ramp_m + ramp.transition_m, -RAMP_AMPLITUDE_M),
                        RAMP_AMPLITUDE_M, np.pi / ramp.transition_m, np.pi / 2,
                        line_types=[c, c], forbidden=True, speed_limit=spec.speed_limit_mps)
        sine.dilu_kind = "ramp"
        net.add_lane(f"r{r}b", node_at[ramp.position_m], sine)

    for r, ramp in enumerate(spec.off_ramps):
        x_end = ramp.position_m + ramp.decel_lane_m
        start = np.array([x_end, spec.lanes * LANE_WIDTH_M])
        exit_lane = CircularLane(start + np.array([0.0, ramp.exit_radius_m]), ramp.exit_radius_m,
                                 3 * np.pi / 2, 2 * np.pi, forbidden=True, speed_limit=spec.speed_limit_mps)
        exit_lane.dilu_kind = "exit"
        net.add_lane(node_at[x_end], f"x{r}", exit_lane)

    road = SegmentedRoad(network=net, np_random=np_random, record_history=record_history)
    road.dilu_road_spec = spec
    road.dilu_main_edges = tuple(main_edges)
    for index, kind in aux_lanes:
        if kind == "acceleration":
            lane = net.get_lane(index)
            road.objects.append(Obstacle(road, lane.position(lane.length, 0.0)))
    for drop in spec.lane_drops:
        for k in range(int(round(drop.taper_m / OBSTACLE_SPACING_M)) + 1):
            index, local = locate_lane(road, kind="main", x_m=drop.position_m + k * OBSTACLE_SPACING_M,
                                       lane_from_left=drop.lane_from_left)
            road.objects.append(Obstacle(road, net.get_lane(index).position(local, 0.0)))
    return road


def lane_kind(road: Road, lane_index: LaneIndex) -> LaneKind:
    return getattr(road.network.get_lane(lane_index), "dilu_kind", "main")


def lanes_of_kind(road: Road, kind: LaneKind) -> list[LaneIndex]:
    found: list[LaneIndex] = []
    for _from, targets in road.network.graph.items():
        for _to, lanes in targets.items():
            found += [(_from, _to, i) for i, lane in enumerate(lanes) if getattr(lane, "dilu_kind", "main") == kind]
    return found


def remaining_length_m(road: Road, lane_index: LaneIndex, position: np.ndarray) -> float:
    lane = road.network.get_lane(lane_index)
    longitudinal, _ = lane.local_coordinates(np.asarray(position, dtype=float))
    return max(0.0, float(lane.length - longitudinal))


def locate_lane(
    road: Road,
    *,
    kind: LaneKind,
    x_m: float,
    lane_from_left: int = 0,
    ramp_index: int = 0,
) -> tuple[LaneIndex, float]:
    """Lane index and local longitudinal for a lane of ``kind`` at ``x_m``.

    For ``"ramp"`` and ``"exit"``, ``x_m`` is the local longitudinal on the
    straight ramp lane / exit curve number ``ramp_index``.
    """
    if kind == "main":
        edges = road.dilu_main_edges
        for i, (_from, _to, xa, xb) in enumerate(edges):
            if xa <= x_m < xb or (i == len(edges) - 1 and x_m == xb):
                return (_from, _to, lane_from_left), float(x_m - xa)
        raise ValueError(f"x={x_m} is outside the main carriageway.")
    if kind in ("acceleration", "deceleration"):
        for index in lanes_of_kind(road, kind):
            lane = road.network.get_lane(index)
            if lane.start[0] <= x_m <= lane.end[0]:
                return index, float(x_m - lane.start[0])
        raise ValueError(f"No {kind} lane at x={x_m}.")
    if kind == "ramp":
        return (f"r{ramp_index}a", f"r{ramp_index}b", 0), float(x_m)
    return lanes_of_kind(road, "exit")[ramp_index], float(x_m)


__all__ = [
    "LANE_WIDTH_M",
    "LaneDrop",
    "LaneIndex",
    "LaneKind",
    "OffRamp",
    "OnRamp",
    "RoadSpec",
    "build_road",
    "lane_kind",
    "lanes_of_kind",
    "locate_lane",
    "main_lane_count_at",
    "remaining_length_m",
]
