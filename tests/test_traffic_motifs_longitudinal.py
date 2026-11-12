"""Longitudinal motifs: hard-brake leader, slow truck, stop-and-go wave (Plan 2 Task 3)."""

from __future__ import annotations

import numpy as np

from dilu.traffic.oracle import label_decision
from tests.traffic_support import motif_stepper

FASTER, IDLE, LEFT = 3, 1, 0


def _motif(stepper):
    return stepper.env.unwrapped.dilu_traffic_v3.motifs[0]


def test_hard_brake_leader_triggers_and_decelerates() -> None:
    params = {"decel_mps2": 8.0, "v_end_mps": 5.0, "trigger_time_gap_s": 2.0, "dx_m": 60.0}
    s = motif_stepper([{"type": "hard_brake_leader", "params": params}])
    motif = _motif(s)
    assert not motif.status(s.env).triggered
    trigger_step = None
    while trigger_step is None and s.step_idx < 30:
        before = float(motif.actor.speed)
        s.step(IDLE)
        if motif.status(s.env).triggered:
            trigger_step = s.step_idx
    assert trigger_step is not None
    assert before - float(motif.actor.speed) >= 0.9 * 8.0  # the spec's 8 m/s^2 is realised, not clipped
    budget = int(np.ceil((25.0 - 5.0) / 8.0 + 1.0))
    for _ in range(budget):
        s.step(4)  # SLOWER: keep the ego out of the leader
    assert motif.actor.speed <= 5.0 + 0.5
    assert motif.actor.lane_index[2] == 1


def test_oracle_flags_hard_brake_as_safety_critical() -> None:
    params = {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}
    s = motif_stepper([{"type": "hard_brake_leader", "params": params}])
    s.step(IDLE)
    assert _motif(s).status(s.env).triggered
    assert label_decision(s).label == "safety_critical"


def test_hard_brake_objective_fails_on_collision() -> None:
    params = {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 2.0, "dx_m": 30.0}
    s = motif_stepper([{"type": "hard_brake_leader", "params": params}])
    while not s.terminal:
        s.step(FASTER)
    status = _motif(s).status(s.env)
    assert status.failed and not status.satisfied


def test_slow_truck_objective_needs_a_pass() -> None:
    spec = [{"type": "slow_truck", "params": {"v0_mps": 15.0, "dx_m": 80.0}}]
    idle = motif_stepper(spec, time_limit_sec=20)
    for _ in range(6):
        idle.step(4)  # SLOWER: stay behind the truck
    assert not _motif(idle).status(idle.env).satisfied
    assert _motif(idle).actor.LENGTH == 12.0

    passing = motif_stepper(spec, time_limit_sec=30)
    passing.step(LEFT)
    for _ in range(3):
        passing.step(FASTER)
    while not passing.terminal and not _motif(passing).status(passing.env).satisfied:
        passing.step(IDLE)
    status = _motif(passing).status(passing.env)
    assert status.satisfied and not status.failed


def test_stop_and_go_leader_speed_oscillates() -> None:
    amplitude, period = 8.0, 12.0
    s = motif_stepper(
        [{"type": "stop_and_go_wave", "params": {"amplitude_mps": amplitude, "period_s": period, "dx_m": 60.0}}],
        ego={"lane_kind": "main", "lane_from_left": 2, "x_m": 100.0, "speed_mps": 15.0},
    )
    leader, speeds = _motif(s).actor, []
    for _ in range(int(period)):
        s.step(4)
        speeds.append(float(leader.speed))
    assert float(np.std(speeds)) >= 0.3 * amplitude
    assert min(speeds) >= 0.0


def test_stop_and_go_wave_around_a_low_mean_nearly_stops() -> None:
    amplitude, period = 8.0, 12.0
    s = motif_stepper(
        [{"type": "stop_and_go_wave", "params": {"amplitude_mps": amplitude, "period_s": period, "dx_m": 60.0, "mean_speed_mps": 9.0}}],
        ego={"lane_kind": "main", "lane_from_left": 2, "x_m": 100.0, "speed_mps": 15.0},
    )
    leader, speeds = _motif(s).actor, []
    for _ in range(int(period) + 2):
        s.step(4)
        speeds.append(float(leader.speed))
    assert min(speeds) <= 3.0 and max(speeds) >= 14.0


def test_hard_brake_leader_never_brakes_harder_than_its_decel() -> None:
    # Regression: target_speed = v_end made the leader's own IDM command saturate at the raised
    # ACC_MAX (decel + 1), and "never weaken IDM braking" kept it: 9 m/s^2 instead of 8 (gate G3).
    spec = [{"type": "hard_brake_leader", "params": {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}}]
    s = motif_stepper(spec, time_limit_sec=10)
    actor = s.env.unwrapped.dilu_traffic_v3.motifs[0].actor
    while not s.terminal:
        before = float(actor.speed)
        s.step(4)  # SLOWER: the ego stays clear, the leader brakes to a stop
        if actor.crashed:
            break
        assert before - float(actor.speed) <= 8.0 + 1e-6
