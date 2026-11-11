"""Replayable, clonable episode stepping for the decision oracle.

``CaseStepper`` builds an episode exactly like ``run_baseline_episode`` (make,
configure with the case env config, reset with the case seed, apply the scenario
hook) and steps it through the per-decision scenario hook, so legacy and
``scenario_spec_v3`` cases replay identically to the campaign loops.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import gymnasium as gym

from dilu.runtime.highway_scenario_spec import apply_highway_scenario_events, apply_highway_scenario_spec
from dilu.runtime.task_benchmark import benchmark_max_steps, build_case_env_config

logger = logging.getLogger(__name__)

DEFAULT_MAX_STEPS = 30


@dataclass(frozen=True)
class StepResult:
    crashed: bool
    terminated: bool
    truncated: bool
    ego_x_m: float
    ego_speed_mps: float
    ego_lane: tuple[str, str, int]


class EpisodeStepper(Protocol):
    env: gym.Env
    case: Mapping[str, Any]
    step_idx: int
    max_steps: int

    @property
    def terminal(self) -> bool: ...

    def clone(self) -> EpisodeStepper: ...

    def step(self, action: int) -> StepResult: ...


def clone_env(env: gym.Env) -> gym.Env:
    """Deep copy without the pygame viewer (restored on the original; the clone gets ``None``)."""
    unwrapped = env.unwrapped
    viewer = getattr(unwrapped, "viewer", None)
    unwrapped.viewer = None
    try:
        return copy.deepcopy(env)
    finally:
        unwrapped.viewer = viewer


def available_action_ids(env: gym.Env) -> tuple[int, ...]:
    return tuple(sorted(int(a) for a in env.unwrapped.action_type.get_available_actions()))


class CaseStepper:
    def __init__(
        self,
        env: gym.Env,
        case: Mapping[str, Any],
        *,
        max_steps: int,
        step_idx: int = 0,
        applied_event_ids: set[str] | None = None,
        done: bool = False,
    ) -> None:
        self.env = env
        self.case = case
        self.max_steps = max_steps
        self.step_idx = step_idx
        self.applied_event_ids = set(applied_event_ids or ())
        self._done = done

    @classmethod
    def start(
        cls,
        case: Mapping[str, Any],
        *,
        env_config_map: Mapping[str, Mapping[str, Any]],
        env_type: str = "highway-fast-v0",
        render_mode: str | None = None,
    ) -> CaseStepper:
        case_env_config, snapshot = build_case_env_config(dict(env_config_map), env_type, dict(case))
        env = gym.make(env_type, render_mode=render_mode)
        env.unwrapped.configure(case_env_config[env_type])
        env.reset(seed=int(case["seed"]))
        apply_highway_scenario_spec(env, dict(case))
        max_steps = benchmark_max_steps(dict(case), snapshot, DEFAULT_MAX_STEPS)
        return cls(env, case, max_steps=int(max_steps))

    @property
    def terminal(self) -> bool:
        return self._done or bool(self.env.unwrapped.vehicle.crashed) or self.step_idx >= self.max_steps

    def clone(self) -> CaseStepper:
        return CaseStepper(
            clone_env(self.env),
            self.case,
            max_steps=self.max_steps,
            step_idx=self.step_idx,
            applied_event_ids=set(self.applied_event_ids),
            done=self._done,
        )

    def step(self, action: int) -> StepResult:
        self.step_idx += 1
        apply_highway_scenario_events(
            self.env, dict(self.case), step_idx=self.step_idx, applied_event_ids=self.applied_event_ids
        )
        _, _, terminated, truncated, _ = self.env.step(int(action))
        self._done = self._done or bool(terminated) or bool(truncated)
        ego = self.env.unwrapped.vehicle
        return StepResult(
            crashed=bool(ego.crashed),
            terminated=bool(terminated),
            truncated=bool(truncated),
            ego_x_m=float(ego.position[0]),
            ego_speed_mps=float(ego.speed),
            ego_lane=tuple(ego.lane_index),
        )


__all__ = ["CaseStepper", "EpisodeStepper", "StepResult", "available_action_ids", "clone_env"]
