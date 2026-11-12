"""Counterfactual decision oracle (plan Task 7).

The braking-leader and empty-road expectations were measured on 2026-11-11 (spec section 8 rev 3).
"""

from __future__ import annotations

from dilu.traffic.oracle import label_decision, label_episode, regret
from dilu.traffic.stepper import CaseStepper
from tests.traffic_support import V3_ENV_MAP, stepper_with, v3_case


def test_braking_leader_leaves_only_left_safe() -> None:
    s = stepper_with(
        ego_lane_from_left=2,
        ego_x_m=100.0,
        ego_speed_mps=25.0,
        npcs=[dict(lane_from_left=2, x_m=125.0, speed_mps=10.0, target_speed_mps=0.0)],
    )
    label = label_decision(s)
    o = {b.action: b for b in label.outcomes}
    assert o[2].available is False
    assert o[0].safe and not o[0].collision
    assert o[1].collision and o[3].collision and o[4].collision
    assert (label.label, label.idle_suboptimal, label.best_action) == ("safety_critical", True, 0)
    assert regret(label, 0) == 0.0 and regret(label, 3) >= 1000.0


def test_empty_road_is_free() -> None:
    label = label_decision(stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=25.0))
    o = {b.action: b for b in label.outcomes}
    assert label.label == "free" and not label.idle_suboptimal
    assert all(b.safe for b in label.outcomes if b.available)
    assert 10.0 <= o[3].progress_m - o[1].progress_m <= 20.0  # measured 14.2 m


def test_leftmost_lane_marks_left_unavailable() -> None:
    label = label_decision(stepper_with(ego_lane_from_left=0, ego_x_m=100.0, ego_speed_mps=25.0))
    assert {b.action: b.available for b in label.outcomes}[0] is False


def test_ramp_ego_has_no_lane_change_actions() -> None:
    case = v3_case(density=0.0, ego={"lane_kind": "ramp", "lane_from_left": 0, "x_m": 20.0, "speed_mps": 20.0})
    label = label_decision(CaseStepper.start(case, env_config_map=V3_ENV_MAP))
    assert [b.available for b in label.outcomes if b.action in (0, 2)] == [False, False]


def test_terminal_state_is_not_branched() -> None:
    s = stepper_with(
        ego_lane_from_left=1,
        ego_x_m=100.0,
        ego_speed_mps=25.0,
        npcs=[dict(lane_from_left=1, x_m=108.0, speed_mps=0.0, target_speed_mps=0.0)],
    )
    while not s.terminal:
        s.step(3)
    label = label_decision(s)
    assert label.label == "terminal" and label.outcomes == ()


def test_label_episode_labels_each_executed_decision() -> None:
    labels = label_episode(stepper_with(ego_lane_from_left=1, ego_x_m=100.0, ego_speed_mps=25.0), [1, 1, 1])
    assert [label.step_idx for label in labels] == [0, 1, 2]


def test_a_commanded_slower_is_not_a_hard_brake() -> None:
    # Review I3: highway-env's speed controller drops 4.34 m/s in the first second of SLOWER.
    label = label_decision(stepper_with(ego_lane_from_left=1, ego_x_m=100.0, ego_speed_mps=25.0))
    assert {b.action: b.hard_brakes for b in label.outcomes}[4] == 0
