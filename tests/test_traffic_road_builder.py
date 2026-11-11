"""Segmented Traffic V3 road with ramps and lane drops (plan Task 2)."""

from __future__ import annotations

import numpy as np
import pytest

from dilu.traffic.road_builder import (
    LaneDrop,
    OffRamp,
    OnRamp,
    RoadSpec,
    build_road,
    lanes_of_kind,
    locate_lane,
    main_lane_count_at,
    remaining_length_m,
)

SPEC = RoadSpec(
    lanes=3,
    length_m=3000.0,
    on_ramps=(OnRamp(position_m=500.0, accel_lane_m=200.0),),
    off_ramps=(OffRamp(position_m=1200.0, decel_lane_m=150.0),),
)


def test_lane_count_by_position() -> None:
    assert [main_lane_count_at(SPEC, x) for x in (400, 600, 800, 1250, 1400)] == [3, 4, 3, 4, 3]


def test_acceleration_lane_ends_at_an_obstacle() -> None:
    road = build_road(SPEC, np.random.default_rng(0))
    assert any(abs(o.position[0] - 700.0) <= 1.0 for o in road.objects)


def test_ramp_feeds_the_acceleration_lane() -> None:
    road = build_road(SPEC, np.random.default_rng(0))
    assert len(lanes_of_kind(road, "acceleration")) == 1 and len(lanes_of_kind(road, "ramp")) == 2
    transition = lanes_of_kind(road, "ramp")[-1]
    lane = road.network.get_lane(transition)
    end = lane.position(lane.length, 0.0)  # highway-env 1.8.2 next_lane needs a position (ledger ruling)
    assert road.network.next_lane(transition, position=end) == lanes_of_kind(road, "acceleration")[0]


def test_exit_lane_is_a_forbidden_curve() -> None:
    road = build_road(SPEC, np.random.default_rng(0))
    (exit_lane,) = lanes_of_kind(road, "exit")
    assert road.network.get_lane(exit_lane).forbidden is True


def test_remaining_length_on_the_acceleration_lane() -> None:
    road = build_road(SPEC, np.random.default_rng(0))
    index, local = locate_lane(road, kind="acceleration", x_m=550.0)
    position = road.network.get_lane(index).position(local, 0.0)
    assert abs(remaining_length_m(road, index, position) - 150.0) <= 1.0


def test_lane_drop_places_seven_obstacles() -> None:
    road = build_road(
        RoadSpec(lanes=3, length_m=2000.0, lane_drops=(LaneDrop(position_m=800.0, lane_from_left=0),)),
        np.random.default_rng(0),
    )
    assert sum(800.0 <= o.position[0] <= 860.0 for o in road.objects) == 7


def test_invalid_specs_are_rejected() -> None:
    for bad in (
        RoadSpec(3, 3000.0, on_ramps=(OnRamp(500.0, 200.0),), off_ramps=(OffRamp(600.0, 150.0),)),
        RoadSpec(3, 3000.0, on_ramps=(OnRamp(2800.0, 200.0),)),
        RoadSpec(3, 3000.0, lane_drops=(LaneDrop(800.0, lane_from_left=3),)),
    ):
        with pytest.raises(ValueError):
            bad.validate()
