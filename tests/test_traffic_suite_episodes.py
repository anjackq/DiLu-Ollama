"""Episode runner shared by the generator and the gates (Plan 2 Tasks 6-7)."""

from __future__ import annotations

from dilu.traffic.suite_episodes import run_episode
from tests.traffic_support import v3_case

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
