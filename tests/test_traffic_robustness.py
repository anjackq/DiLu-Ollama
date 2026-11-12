"""Oracle robustness check: depth-2 search and IDLE continuation vs the default oracle (Plan 2 Task 9)."""

from __future__ import annotations

from dilu.traffic.oracle import label_decision, rollout_actions
from dilu.traffic.robustness import label_decision_depth2, robustness_sample
from tests.traffic_support import stepper_with, v3_case

BRAKING_LEADER = [dict(lane_from_left=2, x_m=125.0, speed_mps=10.0, target_speed_mps=0.0)]


def test_single_action_rollout_matches_the_default_oracle() -> None:
    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=25.0, npcs=BRAKING_LEADER)
    label = label_decision(s)
    from dilu.traffic.oracle import OracleConfig, idm_continuation

    config = OracleConfig()
    for outcome in label.outcomes:
        again = rollout_actions(
            s, (outcome.action,), config, lambda env: idm_continuation(env, config.continuation_speed_mps),
            available=outcome.available,
        )
        assert again == outcome


def _depth2_keeps_depth1_safe_actions(s) -> None:
    depth1 = {o.action: o for o in label_decision(s).outcomes}
    depth2 = {o.action: o for o in label_decision_depth2(s).outcomes}
    for a, o1 in depth1.items():
        if o1.available and o1.safe:
            assert depth2[a].safe and depth2[a].value >= o1.value - 1e-9


def test_depth2_dominates_depth1() -> None:
    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=25.0, npcs=BRAKING_LEADER)
    _depth2_keeps_depth1_safe_actions(s)
    assert label_decision_depth2(s).best_value >= label_decision(s).best_value - 1e-9


def test_depth2_finds_lane_change_then_brake() -> None:
    # Leader in the ego lane brakes to a stop, a car alongside on the right, a slow car ahead on
    # the left: the best plan starts with LEFT, LEFT stays safe, and no depth-1 safe action is lost.
    s = stepper_with(
        ego_lane_from_left=1,
        ego_x_m=100.0,
        ego_speed_mps=25.0,
        npcs=[
            dict(lane_from_left=1, x_m=125.0, speed_mps=10.0, target_speed_mps=0.0),
            dict(lane_from_left=2, x_m=110.0, speed_mps=25.0, target_speed_mps=25.0),
            dict(lane_from_left=0, x_m=150.0, speed_mps=12.0, target_speed_mps=12.0),
        ],
    )
    depth2 = label_decision_depth2(s)
    assert depth2.best_sequences[0][0] == 0
    left = {o.action: o for o in depth2.outcomes}[0]
    assert left.safe
    _depth2_keeps_depth1_safe_actions(s)


def test_robustness_agreement_on_empty_road_is_one() -> None:
    case = v3_case(
        density=0.0, ramp_flow=0.0, exit_share=0.0, time_limit_sec=3,
        road={"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": []},
    )
    report = robustness_sample({"cases": [case]}, fraction=1.0, seed=0)
    assert report["n_decisions"] == 3
    for variant in ("depth2", "idle_continuation"):
        assert report[variant]["label_agreement"] == 1.0
        assert report[variant]["safe_set_agreement"] == 1.0
