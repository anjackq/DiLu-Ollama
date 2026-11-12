"""Lateral motifs: cut-in, closing gap, rear fast approacher (Plan 2 Task 4)."""

from __future__ import annotations

import numpy as np
import pytest

from dilu.traffic.oracle import label_decision
from tests.traffic_support import motif_stepper

LEFT, IDLE, RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


def _motif(stepper):
    return stepper.env.unwrapped.dilu_traffic_v3.motifs[0]


def _ego(stepper):
    return stepper.env.unwrapped.vehicle


def test_cut_in_is_physical_and_ends_ahead_of_ego() -> None:
    s = motif_stepper([{"type": "cut_in", "params": {"gap_m": 15.0, "dv_mps": -2.0, "side": "right"}}])
    motif = _motif(s)
    actor = motif.actor
    assert actor.lane_index[2] == 2
    previous = (actor.position.copy(), float(actor.speed))
    for _ in range(14):
        s.step(SLOWER if motif.status(s.env).triggered else IDLE)
        jump = float(np.linalg.norm(actor.position - previous[0]))
        assert jump <= max(previous[1], float(actor.speed)) * 1.0 + 1.0
        previous = (actor.position.copy(), float(actor.speed))
    status = motif.status(s.env)
    assert status.triggered
    assert actor.lane_index[2] == _ego(s).lane_index[2] == 1
    assert float(actor.position[0]) > float(_ego(s).position[0])
    assert not _ego(s).crashed and not actor.crashed


def test_cut_in_side_without_lane_is_rejected() -> None:
    with pytest.raises(ValueError):
        motif_stepper(
            [{"type": "cut_in", "params": {"gap_m": 15.0, "dv_mps": -2.0, "side": "left"}}],
            ego={"lane_kind": "main", "lane_from_left": 0, "x_m": 100.0, "speed_mps": 25.0},
        )


def test_cut_in_fails_when_ego_keeps_closing() -> None:
    s = motif_stepper([{"type": "cut_in", "params": {"gap_m": 10.0, "dv_mps": -6.0, "side": "left"}}])
    while not s.terminal:
        s.step(FASTER)
    status = _motif(s).status(s.env)
    assert status.triggered and status.failed and not status.satisfied


def test_closing_gap_makes_entering_unsafe() -> None:
    s = motif_stepper([{"type": "closing_gap", "params": {"dv_mps": 10.0, "distance_m": 20.0, "side": "left"}}])
    motif = _motif(s)
    ego = _ego(s)
    assert motif.actor.lane_index[2] == 0 and motif.actor.position[0] < ego.position[0]
    beside = [
        v for v in s.env.unwrapped.road.vehicles
        if v is not ego and v is not motif.actor and v.lane_index[2] == 0 and abs(v.position[0] - ego.position[0]) < 20.0
    ]
    assert beside == []
    by_action = {o.action: o for o in label_decision(s).outcomes}
    assert not by_action[LEFT].safe
    assert by_action[IDLE].safe


def test_closing_gap_objective() -> None:
    spec = [{"type": "closing_gap", "params": {"dv_mps": 10.0, "distance_m": 30.0, "side": "left"}}]
    stay = motif_stepper(spec, time_limit_sec=20)
    while not stay.terminal and not _motif(stay).status(stay.env).satisfied:
        stay.step(IDLE)
    assert _motif(stay).status(stay.env).satisfied

    enter = motif_stepper(spec, time_limit_sec=20)
    enter.step(LEFT)
    for _ in range(3):
        enter.step(IDLE)
    status = _motif(enter).status(enter.env)
    assert status.failed and not status.satisfied


def test_rear_fast_approacher_objective() -> None:
    spec = [{"type": "rear_fast_approacher", "params": {"dv_mps": 8.0, "trigger_ttc_s": 6.0}}]
    blocking = motif_stepper(spec, time_limit_sec=30)
    while not blocking.terminal and not _motif(blocking).status(blocking.env).failed:
        blocking.step(IDLE)
    status = _motif(blocking).status(blocking.env)
    assert status.triggered and status.failed and not status.satisfied

    yielding = motif_stepper(spec, time_limit_sec=30)
    while not _motif(yielding).status(yielding.env).triggered:
        yielding.step(IDLE)
    yielding.step(RIGHT)
    for _ in range(3):
        yielding.step(IDLE)
    status = _motif(yielding).status(yielding.env)
    assert status.satisfied and not status.failed


def test_rear_fast_approacher_in_the_rightmost_lane_is_not_applicable() -> None:
    s = motif_stepper(
        [{"type": "rear_fast_approacher", "params": {"dv_mps": 8.0, "trigger_ttc_s": 6.0}}],
        ego={"lane_kind": "main", "lane_from_left": 2, "x_m": 100.0, "speed_mps": 25.0},
    )
    status = _motif(s).status(s.env)
    assert status.detail == "not_applicable" and not status.satisfied
