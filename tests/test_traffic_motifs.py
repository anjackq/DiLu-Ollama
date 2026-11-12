"""Motif framework: scripted actors, placement, registry and scenario integration (Plan 2 Task 2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from dilu.runtime.highway_scenario_spec import apply_highway_scenario_events
from dilu.traffic.motifs import MOTIFS, MotifStatus, ScriptedActor, place_actor
from dilu.traffic.oracle import label_decision
from dilu.traffic.road_builder import lane_kind
from dilu.traffic.stepper import CaseStepper
from tests.traffic_support import V3_ENV_MAP, normal_profile, stepper_with, v3_case

PLAIN_ROAD = {"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": []}


class NeverMotif:
    """Trigger needs the ego beyond the road end: never fires."""

    kind = "test_never"

    def install(self, env: Any, rng: np.random.Generator) -> None:
        self.updates = 0

    def update(self, env: Any, step_idx: int) -> None:
        self.updates += 1

    def status(self, env: Any) -> MotifStatus:
        triggered = float(env.unwrapped.vehicle.position[0]) > 1e6
        return MotifStatus(self.kind, triggered, False, False, "not_triggered" if not triggered else "")


class ReachLeftLaneMotif:
    """Objective: the ego reaches lane 0 (latched)."""

    kind = "test_reach_left"

    def install(self, env: Any, rng: np.random.Generator) -> None:
        self.done = False

    def update(self, env: Any, step_idx: int) -> None:
        self.done = self.done or env.unwrapped.vehicle.lane_index[2] == 0

    def status(self, env: Any) -> MotifStatus:
        return MotifStatus(self.kind, True, self.done, False, "")


def _motif_stepper(monkeypatch, motif_cls, *, ego_lane: int = 1, time_limit_sec: float = 60) -> CaseStepper:
    monkeypatch.setitem(MOTIFS, motif_cls.kind, motif_cls)
    case = v3_case(
        density=0.0,
        ramp_flow=0.0,
        exit_share=0.0,
        road=dict(PLAIN_ROAD),
        ego={"lane_kind": "main", "lane_from_left": ego_lane, "x_m": 100.0, "speed_mps": 25.0},
        motifs=[{"type": motif_cls.kind, "params": {}}],
        time_limit_sec=time_limit_sec,
    )
    return CaseStepper.start(case, env_config_map=V3_ENV_MAP)


def test_scripted_actor_forced_lane_change_is_physical() -> None:
    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=25.0)
    u = s.env.unwrapped
    actor = place_actor(u.road, u.vehicle, lane_from_left=0, dx_m=40.0, speed_mps=25.0, profile=normal_profile())
    actor.forced_target_lane = 1
    reached, previous = None, (actor.position.copy(), float(actor.speed))
    for t in range(1, 7):
        s.step(1)
        jump = float(np.linalg.norm(actor.position - previous[0]))
        assert jump <= max(previous[1], float(actor.speed)) * 1.0 + 1.0
        previous = (actor.position.copy(), float(actor.speed))
        if reached is None and actor.lane_index[2] == 1:
            reached = t
    assert reached is not None and reached <= 4
    assert lane_kind(u.road, actor.lane_index) == "main"
    assert not actor.crashed and not u.vehicle.crashed


def test_place_actor_clears_a_bubble() -> None:
    s = CaseStepper.start(v3_case(density=25.0, ramp_flow=0.0, exit_share=0.0, road=dict(PLAIN_ROAD)), env_config_map=V3_ENV_MAP)
    u = s.env.unwrapped
    ego = u.vehicle
    x0 = float(ego.position[0])
    lane0 = [v for v in u.road.vehicles if v is not ego and v.lane_index[2] == 0 and 20.0 < v.position[0] - x0 < 120.0]
    assert lane0, "fixture needs a background vehicle in lane 0 ahead of the ego"
    occupied = lane0[0]
    dx = float(occupied.position[0]) - x0
    actor = place_actor(u.road, ego, lane_from_left=0, dx_m=dx, speed_mps=float(occupied.speed), profile=normal_profile())
    assert occupied not in u.road.vehicles and actor in u.road.vehicles
    for v in u.road.vehicles:
        if v is actor or abs(float(v.position[1]) - float(actor.position[1])) > 3.0:
            continue
        bumper = abs(float(v.position[0]) - float(actor.position[0])) - (v.LENGTH + actor.LENGTH) / 2.0
        assert bumper >= 15.0


def test_place_actor_rejects_a_slot_off_the_road() -> None:
    s = stepper_with(ego_lane_from_left=1, ego_x_m=100.0, ego_speed_mps=25.0)
    u = s.env.unwrapped
    with pytest.raises(ValueError):
        place_actor(u.road, u.vehicle, lane_from_left=3, dx_m=40.0, speed_mps=25.0, profile=normal_profile())
    with pytest.raises(ValueError):
        place_actor(u.road, u.vehicle, lane_from_left=1, dx_m=5000.0, speed_mps=25.0, profile=normal_profile())


def test_untriggered_motif_reports_not_triggered(monkeypatch) -> None:
    s = _motif_stepper(monkeypatch, NeverMotif, time_limit_sec=8)
    while not s.terminal:
        s.step(1)
    assert s.step_idx == s.max_steps
    state = s.env.unwrapped.dilu_traffic_v3
    status = state.motifs[0].status(s.env)
    assert (status.triggered, status.satisfied, status.detail) == (False, False, "not_triggered")
    assert state.motifs[0].updates == s.max_steps


def test_motif_status_appears_in_step_metadata(monkeypatch) -> None:
    s = _motif_stepper(monkeypatch, NeverMotif)
    meta = apply_highway_scenario_events(s.env, dict(s.case), step_idx=1)
    assert meta["motif_status"] == [
        {
            "kind": "test_never",
            "triggered": False,
            "satisfied": False,
            "failed": False,
            "detail": "not_triggered",
            "progress": 0.0,
        }
    ]


def test_unknown_motif_type_is_rejected() -> None:
    case = v3_case(density=0.0, road=dict(PLAIN_ROAD), motifs=[{"type": "no_such_motif", "params": {}}])
    with pytest.raises(KeyError, match="no_such_motif"):
        CaseStepper.start(case, env_config_map=V3_ENV_MAP)


def test_oracle_credits_a_motif_objective_reached_in_the_branch(monkeypatch) -> None:
    s = _motif_stepper(monkeypatch, ReachLeftLaneMotif)
    label = label_decision(s)
    by_action = {o.action: o for o in label.outcomes}
    assert by_action[0].task_progress == 1.0
    assert by_action[1].task_progress == 0.0
    assert label.best_action == 0


def test_scripted_actor_is_an_idm_vehicle_with_overrides() -> None:
    s = stepper_with(ego_lane_from_left=1, ego_x_m=100.0, ego_speed_mps=25.0)
    u = s.env.unwrapped
    actor = place_actor(u.road, u.vehicle, lane_from_left=1, dx_m=50.0, speed_mps=25.0, profile=normal_profile())
    assert isinstance(actor, ScriptedActor)
    actor.accel_override, actor.speed_floor = -6.0, 10.0
    s.step(1)
    assert 25.0 - 6.0 - 0.5 <= actor.speed <= 25.0 - 6.0 + 0.5
    for _ in range(4):
        s.step(4)
    assert actor.accel_override is None and actor.speed >= 9.0


def test_scripted_actor_may_exceed_the_lane_speed_limit() -> None:
    s = stepper_with(ego_lane_from_left=2, ego_x_m=100.0, ego_speed_mps=25.0)
    u = s.env.unwrapped
    actor = place_actor(u.road, u.vehicle, lane_from_left=0, dx_m=-60.0, speed_mps=35.0, profile=normal_profile(v0_mps=35.0))
    for _ in range(3):
        s.step(1)
    assert actor.speed >= 34.5


def test_blind_actor_ignores_only_the_ego_until_released() -> None:
    s = stepper_with(
        ego_lane_from_left=1,
        ego_x_m=100.0,
        ego_speed_mps=25.0,
        npcs=[dict(lane_from_left=1, x_m=1500.0, speed_mps=0.0, target_speed_mps=0.0)],
    )
    u = s.env.unwrapped
    actor = place_actor(u.road, u.vehicle, lane_from_left=1, dx_m=-60.0, speed_mps=33.0, profile=normal_profile(v0_mps=33.0))
    actor.enable_lane_change = False
    actor.blind_to_ego = True
    s.step(1)
    assert abs(actor.speed - 33.0) < 0.1  # free road once the ego is ignored (stopped car is far)
    actor.blind_to_ego = False
    s.step(1)
    s.step(1)
    assert actor.speed < 32.0


def test_blind_actor_still_sees_the_oracle_continuation_as_the_ego() -> None:
    from dilu.traffic.oracle import idm_continuation

    s = stepper_with(ego_lane_from_left=1, ego_x_m=100.0, ego_speed_mps=25.0)
    clone = s.clone()
    idm_continuation(clone.env)
    assert getattr(clone.env.unwrapped.vehicle, "dilu_is_ego", False)
    assert getattr(s.env.unwrapped.vehicle, "dilu_is_ego", False)
