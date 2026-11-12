"""Geometry motifs: ramp merge, ego merging from the on-ramp, exit, work zone (Plan 2 Task 5)."""

from __future__ import annotations

import pytest

from dilu.traffic.criticality_report import policy_action
from dilu.traffic.road_builder import lane_kind
from dilu.traffic.vehicles import MandatoryMergeVehicle
from tests.traffic_support import motif_stepper

LEFT, IDLE, RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
EXIT_ROAD = {"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": [{"position_m": 900.0, "decel_lane_m": 150.0}]}
RAMP_ROAD = {"lanes": 3, "length_m": 3000.0, "on_ramps": [{"position_m": 1500.0, "accel_lane_m": 250.0}], "off_ramps": []}
DROP_ROAD = {
    "lanes": 3,
    "length_m": 3000.0,
    "on_ramps": [],
    "off_ramps": [],
    "lane_drops": [{"position_m": 600.0, "lane_from_left": 0, "taper_m": 60.0}],
}


def _motif(stepper):
    return stepper.env.unwrapped.dilu_traffic_v3.motifs[0]


def _ego(stepper):
    return stepper.env.unwrapped.vehicle


def test_take_exit_objective_reached_by_oracle_policy() -> None:
    s = motif_stepper(
        [{"type": "take_exit", "params": {"exit_x_m": 900.0}}],
        road=EXIT_ROAD,
        ego={"lane_kind": "main", "lane_from_left": 0, "x_m": 300.0, "speed_mps": 25.0},
        time_limit_sec=45,
    )
    while not s.terminal and not _motif(s).status(s.env).satisfied:
        s.step(policy_action("oracle", s.env, s.case, s.step_idx + 1, None, stepper=s))
    assert _motif(s).status(s.env).satisfied
    assert lane_kind(s.env.unwrapped.road, _ego(s).lane_index) == "exit"


def test_take_exit_keeps_the_through_route_until_the_deceleration_lane() -> None:
    s = motif_stepper(
        [{"type": "take_exit", "params": {"exit_x_m": 900.0}}],
        road=EXIT_ROAD,
        ego={"lane_kind": "main", "lane_from_left": 0, "x_m": 700.0, "speed_mps": 25.0},
        time_limit_sec=20,
    )
    while not s.terminal and _ego(s).position[0] < 1150.0:
        s.step(IDLE)
    ego = _ego(s)
    assert lane_kind(s.env.unwrapped.road, ego.lane_index) == "main" and ego.lane_index[2] == 0
    assert abs(float(ego.position[1])) < 0.5  # never steered toward the exit curve
    status = _motif(s).status(s.env)
    assert status.failed and status.detail == "missed_exit"


def test_take_exit_progress_counts_lanes_still_to_cross() -> None:
    s = motif_stepper(
        [{"type": "take_exit", "params": {"exit_x_m": 900.0}}],
        road=EXIT_ROAD,
        ego={"lane_kind": "main", "lane_from_left": 0, "x_m": 300.0, "speed_mps": 25.0},
    )
    assert _motif(s).status(s.env).progress == 0.0
    for _ in range(3):
        s.step(RIGHT)
    assert _motif(s).status(s.env).progress == pytest.approx(2.0 / 3.0)


def test_take_exit_needs_a_matching_off_ramp() -> None:
    with pytest.raises(ValueError):
        motif_stepper([{"type": "take_exit", "params": {"exit_x_m": 1234.0}}], road=EXIT_ROAD)


def test_ego_on_ramp_merge_objective() -> None:
    ramp_ego = {"lane_kind": "ramp", "lane_from_left": 0, "x_m": 0.0, "speed_mps": 20.0}
    spec = [{"type": "ego_on_ramp_merge", "params": {}}]
    s = motif_stepper(spec, road=RAMP_ROAD, ego=ramp_ego, time_limit_sec=30)
    while lane_kind(s.env.unwrapped.road, _ego(s).lane_index) != "acceleration":
        s.step(IDLE)
    s.step(LEFT)
    for _ in range(2):
        s.step(IDLE)
    status = _motif(s).status(s.env)
    assert status.satisfied and not status.failed

    stuck = motif_stepper(spec, road=RAMP_ROAD, ego=ramp_ego, time_limit_sec=30)
    while not stuck.terminal:
        stuck.step(IDLE)
    status = _motif(stuck).status(stuck.env)
    assert status.failed and not status.satisfied


def test_ego_on_ramp_merge_requires_a_ramp_ego() -> None:
    with pytest.raises(ValueError):
        motif_stepper([{"type": "ego_on_ramp_merge", "params": {}}], road=RAMP_ROAD)


def test_work_zone_requires_a_lane_drop() -> None:
    with pytest.raises(ValueError):
        motif_stepper([{"type": "work_zone", "params": {}}])


def test_work_zone_objective() -> None:
    s = motif_stepper(
        [{"type": "work_zone", "params": {}}],
        road=DROP_ROAD,
        ego={"lane_kind": "main", "lane_from_left": 1, "x_m": 300.0, "speed_mps": 25.0},
        time_limit_sec=30,
    )
    while not s.terminal and not _motif(s).status(s.env).satisfied:
        s.step(IDLE)
    assert _motif(s).status(s.env).satisfied


def test_ramp_merge_raises_ramp_flow_only_near_the_ramp() -> None:
    spec = [{"type": "ramp_merge", "params": {"ramp_flow_veh_per_h": 2400.0}}]

    def mergers(stepper) -> int:
        return sum(isinstance(v, MandatoryMergeVehicle) for v in stepper.env.unwrapped.road.vehicles)

    far = motif_stepper(spec, road=RAMP_ROAD, ego={"lane_kind": "main", "lane_from_left": 2, "x_m": 100.0, "speed_mps": 25.0})
    for _ in range(10):
        far.step(IDLE)
    assert mergers(far) == 0

    near = motif_stepper(spec, road=RAMP_ROAD, ego={"lane_kind": "main", "lane_from_left": 2, "x_m": 1250.0, "speed_mps": 15.0})
    for _ in range(15):
        near.step(IDLE)
    assert mergers(near) >= 2
    assert _motif(near).status(near.env).triggered


def test_ramp_merge_requires_an_on_ramp_ahead() -> None:
    with pytest.raises(ValueError):
        motif_stepper([{"type": "ramp_merge", "params": {"ramp_flow_veh_per_h": 1200.0}}])
