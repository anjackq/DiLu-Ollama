"""Replayable case stepper with safe env cloning (plan Task 6)."""

from __future__ import annotations

from dilu.traffic.stepper import CaseStepper
from tests.traffic_support import GOLDEN_V5_IDLE, V3_ENV_MAP, legacy_case, v3_case, v5_env_map


def test_clone_is_independent() -> None:
    s = CaseStepper.start(v3_case(), env_config_map=V3_ENV_MAP)
    c = s.clone()
    c.step(3)
    c.step(3)
    assert (s.step_idx, c.step_idx) == (0, 2)
    assert s.env.unwrapped.vehicle.position[0] != c.env.unwrapped.vehicle.position[0]


def test_replay_is_deterministic() -> None:
    actions = [1, 3, 1, 0, 1, 4, 1, 2]

    def run():
        s = CaseStepper.start(v3_case(), env_config_map=V3_ENV_MAP)
        return [s.step(a) for a in actions]

    assert run() == run()


def test_clone_works_after_an_rgb_render() -> None:
    s = CaseStepper.start(v3_case(), env_config_map=V3_ENV_MAP, render_mode="rgb_array")
    s.env.render()
    c = s.clone()
    c.step(1)
    assert c.step_idx == 1 and s.env.unwrapped.viewer is not None


def test_legacy_replay_matches_v5() -> None:
    for case_id, (steps, crashed, _) in GOLDEN_V5_IDLE.items():
        s = CaseStepper.start(legacy_case(case_id), env_config_map=v5_env_map())
        results = []
        while not s.terminal:
            results.append(s.step(1))
        assert (len(results), results[-1].crashed) == (steps, crashed)
