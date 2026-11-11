"""scenario_spec_v3 install and dispatch through the existing scenario hooks (plan Task 5)."""

from __future__ import annotations

from dilu.runtime.config_loader import load_runtime_config
from dilu.runtime.highway_scenario_spec import apply_highway_scenario_events, apply_highway_scenario_spec
from dilu.runtime.non_llm_baselines import BaselinePolicy
from dilu.traffic.road_builder import lane_kind, lanes_of_kind
from evaluate_non_llm_baselines import run_baseline_episode
from tests.traffic_support import GOLDEN_V5_IDLE, legacy_case, make_env, v3_case, v5_env_map


def test_install_builds_the_road_and_places_the_ego() -> None:
    case = v3_case(density=0.0)
    env = make_env(case)
    meta = apply_highway_scenario_spec(env, case)
    u = env.unwrapped
    assert meta["scenario_schema"] == "scenario_spec_v3"
    assert lane_kind(u.road, u.vehicle.lane_index) == "main" and u.vehicle.lane_index[2] == 1
    assert abs(u.vehicle.position[0] - 300.0) < 1e-6 and u.vehicle.speed == 25.0
    assert lanes_of_kind(u.road, "acceleration") and lanes_of_kind(u.road, "exit")


def test_background_vehicles_check_collisions() -> None:
    case = v3_case(density=18.0)
    env = make_env(case)
    apply_highway_scenario_spec(env, case)
    vehicles = env.unwrapped.road.vehicles
    assert len(vehicles) > 10 and all(v.check_collisions for v in vehicles)


def test_available_actions_follow_the_geometry() -> None:
    on_ramp = v3_case(density=0.0, ego={"lane_kind": "ramp", "lane_from_left": 0, "x_m": 20.0, "speed_mps": 20.0})
    env = make_env(on_ramp)
    apply_highway_scenario_spec(env, on_ramp)
    assert sorted(env.unwrapped.action_type.get_available_actions()) == [1, 3, 4]
    on_accel = v3_case(
        density=0.0, ego={"lane_kind": "acceleration", "lane_from_left": 0, "x_m": 920.0, "speed_mps": 22.0}
    )
    env = make_env(on_accel)
    apply_highway_scenario_spec(env, on_accel)
    assert 0 in env.unwrapped.action_type.get_available_actions()


def test_same_seed_reproduces_and_a_new_seed_differs() -> None:
    def run(seed):
        case = v3_case(traffic_seed=seed)
        env = make_env(case)
        apply_highway_scenario_spec(env, case)
        for step in range(1, 21):
            apply_highway_scenario_events(env, case, step_idx=step, applied_event_ids=set())
            env.step(1)
        return [(v.lane_index, round(float(v.position[0]), 6)) for v in env.unwrapped.road.vehicles]

    assert run(11) == run(11) and run(11) != run(12)


def test_dense_start_is_consistent_around_the_ego() -> None:
    # Phase 0a smoke (Task 8): with the ego placed at 25 m/s into dense traffic running ~14 m/s,
    # every policy crashed within 2-4 decisions. Initial speeds must be consistent around the ego.
    for seed in (1, 2, 3):
        case = v3_case(density=30.0, traffic_seed=seed)
        env = make_env(case)
        apply_highway_scenario_spec(env, case)
        for step in range(1, 4):
            apply_highway_scenario_events(env, case, step_idx=step, applied_event_ids=set())
            env.step(1)
        assert not any(v.crashed for v in env.unwrapped.road.vehicles), seed


def test_legacy_cases_still_reproduce_v5() -> None:
    runtime = load_runtime_config("configs/iclr2027/minimal_factorial_runtime.yaml")
    for case_id, (steps, crashed, speed) in GOLDEN_V5_IDLE.items():
        r = run_baseline_episode(
            config=runtime,
            env_config_map=v5_env_map(),
            env_type="highway-fast-v0",
            case=legacy_case(case_id),
            policy=BaselinePolicy("idle_always", runtime),
            safety_shields_enabled=False,
        )
        assert (r["steps"], r["crashed"]) == (steps, crashed) and abs(r["avg_ego_speed_mps"] - speed) < 1e-4
