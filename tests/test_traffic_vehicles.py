"""Profiled, merging and exiting background vehicles (plan Task 3)."""

from __future__ import annotations

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from dilu.traffic.road_builder import OffRamp, OnRamp, RoadSpec, build_road, lane_kind, locate_lane
from dilu.traffic.vehicles import MandatoryMergeVehicle, ProfiledIDMVehicle
from tests.traffic_support import advance, normal_profile

SPEC_WITH_RAMP = RoadSpec(3, 3000.0, on_ramps=(OnRamp(500.0, 200.0),))


def test_profile_parameters_are_instance_level() -> None:
    road = build_road(RoadSpec(3, 3000.0), np.random.default_rng(0))
    a = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 1), 100.0, 25.0, normal_profile(time_headway_s=1.2))
    b = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 1), 200.0, 25.0, normal_profile(time_headway_s=1.7))
    assert (a.TIME_WANTED, b.TIME_WANTED, IDMVehicle.TIME_WANTED) == (1.2, 1.7, 1.5)
    assert a.check_collisions is True and a.LENGTH == 5.0


def test_keep_right_bias_moves_a_vehicle_right_on_an_empty_road() -> None:
    for bias, expected_lane in ((0.3, 2), (0.0, 0)):
        road = build_road(RoadSpec(3, 3000.0), np.random.default_rng(0))
        v = ProfiledIDMVehicle.from_profile(
            road, ("m0", "m1", 0), 200.0, 25.0, normal_profile(v0_mps=25.0, keep_right_bias_mps2=bias)
        )
        road.vehicles.append(v)
        advance(road, 20.0)
        assert v.lane_index[2] == expected_lane


def test_merger_merges_before_the_acceleration_lane_ends() -> None:
    road = build_road(SPEC_WITH_RAMP, np.random.default_rng(0))
    index, local = locate_lane(road, kind="acceleration", x_m=520.0)
    m = MandatoryMergeVehicle.from_profile(road, index, local, 22.0, normal_profile())
    road.vehicles.append(m)
    advance(road, 15.0)
    assert lane_kind(road, m.lane_index) == "main" and not m.crashed


def test_merger_does_not_force_into_a_closed_platoon() -> None:
    road = build_road(SPEC_WITH_RAMP, np.random.default_rng(0))
    for x in range(480, 761, 12):
        lane, local = locate_lane(road, kind="main", x_m=float(x), lane_from_left=2)
        road.vehicles.append(ProfiledIDMVehicle.from_profile(road, lane, local, 22.0, normal_profile(v0_mps=22.0)))
    index, local = locate_lane(road, kind="acceleration", x_m=520.0)
    m = MandatoryMergeVehicle.from_profile(road, index, local, 22.0, normal_profile())
    road.vehicles.append(m)
    advance(road, 12.0)
    assert not m.crashed


def test_exiting_vehicle_takes_the_off_ramp() -> None:
    spec = RoadSpec(3, 3000.0, off_ramps=(OffRamp(1200.0, 150.0),))
    road = build_road(spec, np.random.default_rng(0))
    lane, local = locate_lane(road, kind="main", x_m=500.0)  # ledger pre-flight ruling: local, not 0.0
    v = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(), exit_x_m=1200.0)
    road.vehicles.append(v)
    advance(road, 40.0)
    assert lane_kind(road, v.lane_index) == "exit"
