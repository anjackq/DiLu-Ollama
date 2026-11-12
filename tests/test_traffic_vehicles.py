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


def test_no_lane_change_into_a_faster_vehicle_alongside() -> None:
    # Reproduces the treadmill crash traced in Task 4: B is stuck behind a slow leader and the
    # faster A is 2.5 m ahead in the target lane (side by side). highway-env's IDM desired gap
    # (no max(0, .) on the dynamic term) turned negative and MOBIL approved the change.
    road = build_road(RoadSpec(3, 3000.0), np.random.default_rng(0))
    slow = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 1), 113.0, 15.0, normal_profile(v0_mps=15.0))
    b = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 1), 98.1, 21.8, normal_profile(v0_mps=27.0))
    a = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 0), 100.5, 28.6, normal_profile(v0_mps=30.0))
    road.vehicles += [slow, b, a]
    assert b.mobil(("m0", "m1", 0)) is False


def test_no_simultaneous_change_into_the_same_lane_from_both_sides() -> None:
    # Traced in Task 4 (density 18, seeds 10 and 19): vehicles from lanes 0 and 2 committed to
    # the middle lane at the same spot. A has already committed; B must not.
    road = build_road(RoadSpec(3, 3000.0), np.random.default_rng(0))
    a = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 0), 100.0, 25.0, normal_profile(v0_mps=28.0))
    b = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 2), 101.0, 25.0, normal_profile(v0_mps=28.0))
    slow_a = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 0), 125.0, 15.0, normal_profile(v0_mps=15.0))
    slow_b = ProfiledIDMVehicle.from_profile(road, ("m0", "m1", 2), 125.0, 15.0, normal_profile(v0_mps=15.0))
    road.vehicles += [a, b, slow_a, slow_b]
    a.target_lane_index = ("m0", "m1", 1)
    assert b.mobil(("m0", "m1", 1)) is False


def test_exiting_vehicle_takes_the_off_ramp() -> None:
    spec = RoadSpec(3, 3000.0, off_ramps=(OffRamp(1200.0, 150.0),))
    road = build_road(spec, np.random.default_rng(0))
    lane, local = locate_lane(road, kind="main", x_m=500.0)  # ledger pre-flight ruling: local, not 0.0
    v = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(), exit_x_m=1200.0)
    road.vehicles.append(v)
    advance(road, 40.0)
    assert lane_kind(road, v.lane_index) == "exit"


def test_follower_sees_a_stopped_leader_across_a_segment_boundary() -> None:
    # Review C1: main lanes are split into segments at every ramp boundary and highway-env's
    # neighbour_vehicles only looks 5 m past a segment end, so the follower saw the stopped car
    # 22.8 m ahead and crashed.
    road = build_road(SPEC_WITH_RAMP, np.random.default_rng(0))  # boundary at x = 500
    lane, local = locate_lane(road, kind="main", x_m=530.0, lane_from_left=1)
    stopped = ProfiledIDMVehicle.from_profile(road, lane, local, 0.0, normal_profile(v0_mps=0.01))
    lane, local = locate_lane(road, kind="main", x_m=380.0, lane_from_left=1)
    follower = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(v0_mps=25.0))
    follower.enable_lane_change = False
    road.vehicles += [stopped, follower]
    assert road.neighbour_vehicles(follower)[0] is stopped
    advance(road, 15.0)
    assert not follower.crashed and not stopped.crashed


def test_a_merger_waiting_at_the_lane_end_never_reverses_or_drifts() -> None:
    # Review C1 follow-up: a merger stopped at the acceleration-lane obstacle went to negative
    # speed (highway-env IDM does not clamp at 0); reversing destabilised its heading and it drifted
    # sideways into the main lane (crashes at the merge end in 2/10 moderate, 6/10 dense episodes).
    road = build_road(SPEC_WITH_RAMP, np.random.default_rng(0))
    for x in range(480, 900, 12):
        lane, local = locate_lane(road, kind="main", x_m=float(x), lane_from_left=2)
        v = ProfiledIDMVehicle.from_profile(road, lane, local, 0.0, normal_profile(v0_mps=0.01))
        v.enable_lane_change = False
        road.vehicles.append(v)
    index, local = locate_lane(road, kind="acceleration", x_m=600.0)
    m = MandatoryMergeVehicle.from_profile(road, index, local, 15.0, normal_profile())
    road.vehicles.append(m)
    min_speed, y0 = float("inf"), float(m.position[1])
    for _ in range(100):
        advance(road, 0.2)
        min_speed = min(min_speed, float(m.speed))
    assert min_speed >= 0.0 and abs(float(m.position[1]) - y0) < 0.3 and not m.crashed


def _exit_vehicle(lane_from_left: int, x_m: float) -> ProfiledIDMVehicle:
    road = build_road(RoadSpec(3, 3000.0, off_ramps=(OffRamp(1500.0, 150.0),)), np.random.default_rng(0))
    lane, local = locate_lane(road, kind="main", x_m=x_m, lane_from_left=lane_from_left)
    v = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(), exit_x_m=1500.0)
    road.vehicles.append(v)
    return v


def test_exit_preparation_scales_with_the_lanes_to_cross() -> None:
    # Spec: the rightward incentive grows as the exit approaches; 400 m per lane change
    # (lane 0 of 3 crosses 2 main lanes + the deceleration lane: 1200 m; lane 2 crosses 1: 400 m)
    from dilu.traffic.vehicles import EXIT_PREPARE_PER_LANE_M

    assert EXIT_PREPARE_PER_LANE_M == 400.0
    assert _exit_vehicle(0, 1500.0 - 1100.0).preparing_exit()
    assert not _exit_vehicle(2, 1500.0 - 1100.0).preparing_exit()
    assert _exit_vehicle(2, 1500.0 - 350.0).preparing_exit()


def test_exit_urgency_raises_the_accepted_imposed_braking() -> None:
    from dilu.traffic.vehicles import EXIT_URGENCY_EXTRA_MPS2

    far = _exit_vehicle(2, 1500.0 - 400.0)  # preparation starts here: no urgency yet
    base = far.LANE_CHANGE_MAX_BRAKING_IMPOSED
    assert far.exit_braking_limit() == base
    late = _exit_vehicle(2, 1500.0 + 149.0)  # end of the deceleration lane
    assert abs(late.exit_braking_limit() - (base + EXIT_URGENCY_EXTRA_MPS2 * (549.0 / 550.0))) < 1e-9
    through = _exit_vehicle(2, 500.0)
    through.dilu_exit_x_m = None
    assert through.exit_braking_limit() == base
