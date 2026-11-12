"""Episode runner shared by the generator and the gates (Plan 2 Tasks 6-7)."""

from __future__ import annotations

import gc

from dilu.traffic.suite_episodes import _Census, run_episode
from tests.traffic_support import place_default_idm, stepper_with, v3_case

PLAIN = {"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": []}


def _case(motifs, *, time_limit_sec=12, ego_lane=1):
    case = v3_case(
        density=0.0,
        ramp_flow=0.0,
        exit_share=0.0,
        road=dict(PLAIN),
        ego={"lane_kind": "main", "lane_from_left": ego_lane, "x_m": 100.0, "speed_mps": 25.0},
        motifs=motifs,
        time_limit_sec=time_limit_sec,
    )
    case["category"] = "test"
    return case


def test_case_without_motifs_succeeds_by_surviving() -> None:
    record = run_episode(_case([], time_limit_sec=5), "idle")
    assert (record.crashed, record.steps, record.max_steps, record.success, record.primary) == (False, 5, 5, True, None)
    assert record.label_names == ()


def test_crash_into_a_hard_braking_leader_fails_the_task() -> None:
    brake = {"type": "hard_brake_leader", "params": {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}}
    record = run_episode(_case([brake], time_limit_sec=15), "idle", label=True)
    assert record.crashed and not record.success
    assert record.primary["kind"] == "hard_brake_leader" and record.primary["failed"]
    assert record.critical_while_active >= 1 and len(record.critical_best_actions) == record.critical_decisions
    assert len(record.label_names) == record.steps


def test_oracle_policy_labels_by_default() -> None:
    record = run_episode(_case([], time_limit_sec=3), "oracle")
    assert len(record.label_names) == 3 and record.success and not record.npc_crashed


def test_constant_policy_runs_and_the_shield_intervenes() -> None:
    brake = {"type": "hard_brake_leader", "params": {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}}
    raw = run_episode(_case([brake], time_limit_sec=12), "always_faster")
    shielded = run_episode(_case([brake], time_limit_sec=12), "always_faster", shield=True)
    assert raw.policy == "always_faster" and shielded.policy == "always_faster+shield"
    assert raw.shield_interventions == 0 and shielded.shield_interventions > 0
    assert raw.crashed


def test_census_counts_completed_ramp_merges() -> None:
    case = v3_case(
        density=10.0,
        ramp_flow=1500.0,
        exit_share=0.0,
        road={"lanes": 3, "length_m": 3000.0, "on_ramps": [{"position_m": 600.0, "accel_lane_m": 250.0}], "off_ramps": []},
        ego={"lane_kind": "main", "lane_from_left": 0, "x_m": 300.0, "speed_mps": 20.0},
        time_limit_sec=30,
    )
    record = run_episode(case, "idm_mobil")
    assert record.merges_completed >= 1 and record.merges_failed == 0
    assert record.teleports == 0 and record.accel_violations == 0
    assert record.initial_traffic_sha


def test_npc_hit_by_the_ego_is_not_an_npc_only_crash() -> None:
    # G3 counts NPC-only crashes; highway-env marks both parties of the ego's own collision.
    brake = {"type": "hard_brake_leader", "params": {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}}
    record = run_episode(_case([brake], time_limit_sec=15), "idle")
    assert record.crashed and not record.npc_crashed


def test_two_npcs_colliding_is_an_npc_only_crash() -> None:
    from highway_env.vehicle.kinematics import Vehicle

    from dilu.traffic.road_builder import locate_lane

    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=20.0)
    place_default_idm(s.env, lane_from_left=0, x_m=200.0, speed_mps=0.0, target_speed_mps=0.0)
    road = s.env.unwrapped.road
    index, local = locate_lane(road, kind="main", x_m=150.0, lane_from_left=0)
    rammer = Vehicle(road, road.network.get_lane(index).position(local, 0.0), speed=20.0)  # no controller
    rammer.check_collisions = True
    road.vehicles.append(rammer)
    from dilu.traffic.suite_episodes import NpcCrashes

    crashes = NpcCrashes()
    for _ in range(5):
        s.step(1)
        crashes.observe(s.env)
    assert rammer.crashed and not s.env.unwrapped.vehicle.crashed
    assert crashes.npc_only


def test_census_does_not_count_a_respawn_with_a_reused_id_as_a_teleport() -> None:
    from dilu.traffic.road_builder import locate_lane
    from dilu.traffic.vehicles import ProfiledIDMVehicle
    from tests.traffic_support import normal_profile

    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=20.0)
    road = s.env.unwrapped.road
    census = _Census()
    for i in range(60):  # CPython reuses a freed object's address, hence its id()
        index, local = locate_lane(road, kind="main", x_m=500.0 if i % 2 else 2500.0, lane_from_left=0)
        road.vehicles.append(ProfiledIDMVehicle.from_profile(road, index, local, 20.0, normal_profile()))
        census.observe(s.env)
        road.vehicles.pop()
        gc.collect()
    assert census.teleports == 0 and census.accel_violations == 0
