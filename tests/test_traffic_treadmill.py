"""Stationary-density treadmill with ramp sources (plan Task 4)."""

from __future__ import annotations

import numpy as np

from dilu.traffic.profiles import fallback_parameter_set
from dilu.traffic.road_builder import OffRamp, OnRamp, RoadSpec, build_road, lane_kind, lanes_of_kind, locate_lane
from dilu.traffic.treadmill import Treadmill, TreadmillConfig
from dilu.traffic.vehicles import MandatoryMergeVehicle, ProfiledIDMVehicle
from tests.traffic_support import advance, normal_profile


def scene(*, density, ego_x, seed=5, off_ramp=False, on_ramp_at=None, ramp_flow=0.0):
    spec = RoadSpec(
        3,
        3000.0,
        on_ramps=(OnRamp(on_ramp_at, 200.0),) if on_ramp_at else (),
        off_ramps=(OffRamp(1200.0, 150.0),) if off_ramp else (),
    )
    road = build_road(spec, np.random.default_rng(seed))
    lane, local = locate_lane(road, kind="main", x_m=ego_x, lane_from_left=1)
    ego = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(v0_mps=25.0))
    road.vehicles.append(ego)
    config = TreadmillConfig(density_veh_per_km_per_lane=density, ramp_flow_veh_per_h=ramp_flow)
    return road, ego, Treadmill(config, fallback_parameter_set(), spec, np.random.default_rng(seed))


def counts_in_window(road, ego, *, lanes):
    x0 = float(ego.position[0])
    return [
        sum(
            1
            for v in road.vehicles
            if v is not ego
            and lane_kind(road, v.lane_index) == "main"
            and v.lane_index[2] == lane
            and x0 - 150.0 <= float(v.position[0]) <= x0 + 300.0
        )
        for lane in range(lanes)
    ]


def add_vehicle(road, *, x, lane=0):
    index, local = locate_lane(road, kind="main", x_m=x, lane_from_left=lane)
    vehicle = ProfiledIDMVehicle.from_profile(road, index, local, 25.0, normal_profile())
    road.vehicles.append(vehicle)
    return vehicle


def add_vehicle_on_exit_lane(road, *, longitudinal):
    (index,) = lanes_of_kind(road, "exit")
    vehicle = ProfiledIDMVehicle.from_profile(road, index, longitudinal, 15.0, normal_profile())
    road.vehicles.append(vehicle)
    return vehicle


def block_all_spawn_points(road, ego):
    # Insertion happens anywhere in the unperceived zones [x0-150, x0-60] and [x0+120, x0+300]
    # (ledger ruling), so blocking means filling both zones with vehicles 25 m apart.
    x0 = float(ego.position[0])
    for lane in range(3):
        for low, high in ((x0 - 150.0, x0 - 60.0), (x0 + 120.0, x0 + 300.0)):
            for x in np.arange(low, high + 1e-6, 25.0):
                add_vehicle(road, x=float(x), lane=lane)


def min_same_lane_gap(road):
    gaps = []
    for lane in range(3):
        xs = sorted(
            float(v.position[0])
            for v in road.vehicles
            if lane_kind(road, v.lane_index) == "main" and v.lane_index[2] == lane
        )
        gaps += [b - a for a, b in zip(xs, xs[1:])]
    return min(gaps)


def test_populate_hits_target_density_and_keeps_the_bubble_clear() -> None:
    road, ego, treadmill = scene(density=18.0, ego_x=1000.0)
    treadmill.populate(road, ego)
    per_lane = counts_in_window(road, ego, lanes=3)
    assert 6.9 <= sum(per_lane) / 3 <= 9.3
    assert all(abs(v.position[0] - ego.position[0]) >= 30.0 for v in road.vehicles if v is not ego)


def test_density_stays_stationary_for_sixty_seconds() -> None:
    road, ego, treadmill = scene(density=18.0, ego_x=300.0)
    treadmill.populate(road, ego)
    samples = []
    for second in range(60):
        advance(road, 1.0)
        treadmill.update(road, ego, 1.0)
        if second % 5 == 4:
            samples.append(sum(counts_in_window(road, ego, lanes=3)))
    assert all(0.85 * 24.3 <= s <= 1.15 * 24.3 for s in samples), samples


def test_no_insertion_onto_a_vehicle_changing_into_the_lane() -> None:
    # Traced in Task 4: inserted vehicles were hit by neighbours mid lane change into their lane.
    road, ego, treadmill = scene(density=30.0, ego_x=1000.0)
    x0 = float(ego.position[0])
    for x in (-150.0, -125.0, -100.0, -75.0, 120.0, 145.0, 170.0, 270.0, 295.0):
        add_vehicle(road, x=x0 + x, lane=0)                     # lane 0's only hole: x0+170..x0+270
    changer = add_vehicle(road, x=x0 + 220.0, lane=1)
    changer.target_lane_index = (changer.lane_index[0], changer.lane_index[1], 0)
    treadmill.update(road, ego, 1.0)
    lane0 = [v for v in road.vehicles if v is not changer and v.lane_index[2] == 0]
    assert all(abs(float(v.position[0]) - (x0 + 220.0)) >= 20.0 for v in lane0)


def test_no_insertion_next_to_a_vehicle_straddling_two_lanes() -> None:
    # Traced in Task 4 (seed 8): a truck whose lane index had already switched to lane 0 was still
    # half in lane 1 (y = 1.7 m) when a car was inserted 7 m behind it in lane 1.
    road, ego, treadmill = scene(density=30.0, ego_x=1000.0)
    x0 = float(ego.position[0])
    for x in (-150.0, -125.0, -100.0, -75.0, 120.0, 145.0, 170.0, 270.0, 295.0):
        add_vehicle(road, x=x0 + x, lane=2)                     # lane 2's only hole: x0+170..x0+270
    straddler = add_vehicle(road, x=x0 + 220.0, lane=1)
    straddler.position = np.array([x0 + 220.0, 6.0])           # halfway between lane 1 (y=4) and lane 2 (y=8)
    treadmill.update(road, ego, 1.0)
    lane2 = [v for v in road.vehicles if v is not straddler and v.lane_index[2] == 2]
    assert all(abs(float(v.position[0]) - (x0 + 220.0)) >= 20.0 for v in lane2)


def test_dense_traffic_stays_stationary_for_sixty_seconds() -> None:
    # Traced in Task 4: dense traffic (30 veh/km/lane) decayed to ~70 % because insertion
    # demanded free-flow headways that dense traffic never offers.
    road, ego, treadmill = scene(density=30.0, ego_x=300.0)
    treadmill.populate(road, ego)
    target = 30.0 * 0.45 * 3
    samples = []
    for second in range(60):
        advance(road, 1.0)
        treadmill.update(road, ego, 1.0)
        if second % 5 == 4:
            samples.append(sum(counts_in_window(road, ego, lanes=3)))
    assert all(0.85 * target <= s <= 1.15 * target for s in samples), samples


def test_spawn_is_skipped_when_the_edge_is_occupied() -> None:
    # density 30 (ledger ruling): the zone blockers stay below the lane target, so spawns are attempted
    road, ego, treadmill = scene(density=30.0, ego_x=1000.0)
    block_all_spawn_points(road, ego)
    events = treadmill.update(road, ego, 1.0)
    assert events.skipped_occupied >= 1 and min_same_lane_gap(road) >= 10.0


def test_out_of_window_and_finished_exit_vehicles_are_removed() -> None:
    # ego at 1300 (ledger ruling): the exit-lane vehicle (~x 1476) is inside the window,
    # so only the exit-lane rule can remove it
    road, ego, treadmill = scene(density=0.0, ego_x=1300.0, off_ramp=True)
    far = add_vehicle(road, x=600.0)
    exited = add_vehicle_on_exit_lane(road, longitudinal=150.0)
    assert ego.position[0] - 150.0 <= exited.position[0] <= ego.position[0] + 300.0
    events = treadmill.update(road, ego, 1.0)
    assert far not in road.vehicles and exited not in road.vehicles and events.despawned == 2


def test_vehicles_at_the_road_end_are_removed() -> None:
    road, ego, treadmill = scene(density=0.0, ego_x=2800.0)
    near_end = add_vehicle(road, x=2960.0)
    treadmill.update(road, ego, 1.0)
    assert near_end not in road.vehicles


def test_treadmill_is_deterministic_for_a_seed() -> None:
    def run(seed):
        road, ego, treadmill = scene(density=18.0, ego_x=300.0, seed=seed)
        treadmill.populate(road, ego)
        for _ in range(20):
            advance(road, 1.0)
            treadmill.update(road, ego, 1.0)
        return [(v.lane_index, round(float(v.position[0]), 6), round(float(v.speed), 6)) for v in road.vehicles]

    assert run(3) == run(3) and run(3) != run(4)


def test_ramp_source_only_spawns_near_the_ramp() -> None:
    for ego_x, expect in ((300.0, False), (1200.0, True)):
        road, ego, treadmill = scene(density=0.0, ego_x=ego_x, on_ramp_at=1500.0, ramp_flow=1200.0)
        spawned = 0
        for _ in range(30):
            advance(road, 1.0)
            spawned += treadmill.update(road, ego, 1.0).spawned
        assert (spawned >= 1) is expect
        assert all(isinstance(v, MandatoryMergeVehicle) for v in road.vehicles if v is not ego)


def test_ramped_road_background_traffic_does_not_crash() -> None:
    # Review C1: segment boundaries at ramps made IDM blind -> NPC crashes in 40-70 % of ramped episodes.
    for density, seeds in ((10.0, (1, 2, 3)), (18.0, (1, 2, 3)), (30.0, (1, 2))):
        for seed in seeds:
            road, ego, treadmill = scene(density=density, ego_x=300.0, seed=seed, off_ramp=True, on_ramp_at=600.0,
                                         ramp_flow=600.0)
            treadmill.populate(road, ego)
            for _ in range(60):
                advance(road, 1.0)
                treadmill.update(road, ego, 1.0)
                assert not any(v.crashed for v in road.vehicles), (density, seed)


def test_no_vehicle_spawns_on_or_just_behind_lane_drop_obstacles() -> None:
    # Review I2: populate and insertion ignored road.objects.
    from dilu.traffic.road_builder import LaneDrop

    spec = RoadSpec(3, 3000.0, lane_drops=(LaneDrop(400.0, 0),))
    for seed in (1, 2, 3):
        road = build_road(spec, np.random.default_rng(seed))
        lane, local = locate_lane(road, kind="main", x_m=300.0, lane_from_left=1)
        ego = ProfiledIDMVehicle.from_profile(road, lane, local, 25.0, normal_profile(v0_mps=25.0))
        road.vehicles.append(ego)
        treadmill = Treadmill(TreadmillConfig(density_veh_per_km_per_lane=18.0), fallback_parameter_set(), spec,
                              np.random.default_rng(seed))
        treadmill.populate(road, ego)
        for obstacle in road.objects:
            for v in road.vehicles:
                if abs(v.position[1] - obstacle.position[1]) < 2.0:
                    assert abs(v.position[0] - obstacle.position[0]) - (v.LENGTH + obstacle.LENGTH) / 2 >= 10.0
        for _ in range(10):
            advance(road, 1.0)
            treadmill.update(road, ego, 1.0)
        assert not any(v.crashed for v in road.vehicles), seed


def test_exit_intent_only_when_the_exit_is_reachable_from_the_spawn_lane() -> None:
    # exit at 1200 m: from x = 700 the right lane (400 m needed) can make it, the left lane
    # (1200 m needed) cannot -- such a vehicle is through traffic, not a guaranteed missed exit
    road, ego, _ = scene(density=0.0, ego_x=600.0, off_ramp=True)
    spec = road.dilu_road_spec
    config = TreadmillConfig(density_veh_per_km_per_lane=0.0, exit_share=1.0)
    tm = Treadmill(config, fallback_parameter_set(), spec, np.random.default_rng(0))
    tm._add(road, 0, 700.0, 25.0, normal_profile())
    tm._add(road, 2, 700.0, 25.0, normal_profile())
    left, right = road.vehicles[-2:]
    assert left.dilu_exit_x_m is None and right.dilu_exit_x_m == 1200.0
