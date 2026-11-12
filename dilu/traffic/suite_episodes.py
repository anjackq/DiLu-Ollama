"""Run one generated case under a reference policy and record what the generator and the gates need.

The primary motif is ``scenario_spec.motifs[0]``. "Task success" is: no ego collision and the
primary objective satisfied; a case without motifs succeeds by surviving to the time limit. A
decision counts as "while active" if the primary motif was triggered and neither satisfied nor
failed when it was taken.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dilu.runtime.harness_config import ExecutionMode, ShieldConfig
from dilu.runtime.shield_stack import execute_shield_stack

from .criticality_report import ENV_CONFIG_MAP, policy_action
from .oracle import OracleConfig, label_decision
from .road_builder import lane_kind, remaining_length_m
from .scenario_v3 import motif_statuses
from .stepper import CaseStepper, available_action_ids
from .vehicles import MandatoryMergeVehicle

logger = logging.getLogger(__name__)

CRITICAL_LABELS = ("safety_critical", "efficiency_critical")
NPC_ACCEL_BOUNDS_MPS2 = (-8.0, 6.0)  # spec G3; per-decision mean acceleration, 0.5 m/s^2 tolerance
TELEPORT_SLACK_M = 1.0


@dataclass(frozen=True)
class EpisodeRecord:
    case_id: str
    category: str
    policy: str
    crashed: bool
    npc_crashed: bool
    steps: int
    max_steps: int
    success: bool
    primary: dict[str, Any] | None
    label_names: tuple[str, ...]
    critical_decisions: int
    critical_while_active: int
    critical_best_actions: tuple[int, ...]
    initial_traffic_sha: str = ""
    shield_interventions: int = 0
    merges_completed: int = 0
    merges_failed: int = 0
    exits_completed: int = 0
    exits_missed: int = 0
    teleports: int = 0
    accel_violations: int = 0


class _ShieldScenario:
    """The minimal scenario surface the shield primitives read (env, available actions, family)."""

    def __init__(self, env: Any) -> None:
        self.env = env

    def available_action_ids(self) -> tuple[int, ...]:
        return available_action_ids(self.env)

    def scenario_family(self) -> str:
        return "highway"


def shielded_action(env: Any, action: int) -> int:
    """Action after the campaign shield stack (shielded mode, implementation defaults)."""
    result = execute_shield_stack(
        scenario=_ShieldScenario(env),
        proposed_action_id=int(action),
        fallback_modified_action_id=int(action),
        execution_mode=ExecutionMode.SHIELDED,
        shield_config=ShieldConfig.implementation_defaults(),
    )
    return int(result.executed_action_id)


_SERIALS = itertools.count(1)
CONTACT_SLACK_M = 2.0


def _serial(vehicle: Any) -> int:
    """Stable per-object key. ``id()`` is not one: once the treadmill despawns a vehicle and it is
    garbage-collected, a newly spawned vehicle can get the same id, which read as a teleport."""
    serial = getattr(vehicle, "_dilu_census_serial", None)
    if serial is None:
        serial = next(_SERIALS)
        vehicle._dilu_census_serial = serial
    return serial


def _in_contact(a: Any, b: Any) -> bool:
    reach = float(np.hypot((getattr(a, "LENGTH", 5.0) + getattr(b, "LENGTH", 5.0)) / 2.0,
                           (getattr(a, "WIDTH", 2.0) + getattr(b, "WIDTH", 2.0)) / 2.0))
    return float(np.linalg.norm(np.asarray(a.position, float) - np.asarray(b.position, float))) <= reach + CONTACT_SLACK_M


@dataclass
class NpcCrashes:
    """NPC-only crash detection (gate G3). highway-env marks both parties of a collision as
    crashed, so an NPC the ego collided with is not an NPC-only crash: a newly crashed NPC counts
    unless the ego has crashed and the NPC is in contact with it."""

    seen: set[int] = field(default_factory=set)
    npc_only: bool = False

    def observe(self, env: Any) -> None:
        u = env.unwrapped
        ego = u.vehicle
        for v in u.road.vehicles:
            if v is ego or not v.crashed or _serial(v) in self.seen:
                continue
            self.seen.add(_serial(v))
            if not (ego.crashed and _in_contact(ego, v)):
                self.npc_only = True


@dataclass
class _Census:
    """Per-episode NPC physical-sanity bookkeeping (gate G3)."""

    merged: set[int] = field(default_factory=set)
    stuck: set[int] = field(default_factory=set)
    exited: set[int] = field(default_factory=set)
    missed: set[int] = field(default_factory=set)
    last: dict[int, tuple[np.ndarray, float]] = field(default_factory=dict)
    teleports: int = 0
    accel_violations: int = 0

    def observe(self, env: Any) -> None:
        u = env.unwrapped
        road, dt = u.road, 1.0 / float(u.config.get("policy_frequency", 1))
        spec = road.dilu_road_spec
        current: dict[int, tuple[np.ndarray, float]] = {}
        for v in road.vehicles:
            if v is u.vehicle:
                continue
            key, kind = _serial(v), lane_kind(road, v.lane_index)
            current[key] = (np.array(v.position, dtype=float), float(v.speed))
            if key in self.last and not v.crashed:
                pos, speed = self.last[key]
                if float(np.linalg.norm(current[key][0] - pos)) > max(speed, float(v.speed)) * dt + TELEPORT_SLACK_M:
                    self.teleports += 1
                accel = (float(v.speed) - speed) / dt
                low, high = NPC_ACCEL_BOUNDS_MPS2
                if accel < low - 0.5 or accel > high + 0.5:
                    self.accel_violations += 1
            if isinstance(v, MandatoryMergeVehicle):
                if kind == "main":
                    self.merged.add(key)
                elif kind == "acceleration" and remaining_length_m(road, v.lane_index, v.position) < 5.0 and v.speed < 1.0:
                    self.stuck.add(key)
            exit_x = getattr(v, "dilu_exit_x_m", None)
            if exit_x is not None:
                ramp = next((r for r in spec.off_ramps if abs(r.position_m - exit_x) < 1e-6), None)
                if kind == "exit":
                    self.exited.add(key)
                elif ramp is not None and kind == "main" and float(v.position[0]) > ramp.position_m + ramp.decel_lane_m:
                    self.missed.add(key)
        self.last = current


def _traffic_sha(env: Any) -> str:
    u = env.unwrapped
    rows = sorted(
        (round(float(v.position[0]), 1), round(float(v.position[1]), 1), round(float(v.speed), 1))
        for v in u.road.vehicles
        if v is not u.vehicle
    )
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()[:16]


def _active(env: Any) -> bool:
    statuses = motif_statuses(env)
    if not statuses:
        return False
    primary = statuses[0]
    return primary.triggered and not primary.satisfied and not primary.failed


def run_episode(
    case: Mapping[str, Any],
    policy: str,
    *,
    label: bool | None = None,
    config: OracleConfig = OracleConfig(),
    env_config_map: Mapping[str, Mapping[str, Any]] = ENV_CONFIG_MAP,
    rng_seed: int = 0,
    shield: bool = False,
) -> EpisodeRecord:
    """Run ``case`` under ``policy`` (a ``criticality_report.policy_action`` name, including the
    repo's constant baselines). ``shield`` passes each action through the campaign shield stack
    (recorded as policy ``<name>+shield``). Decisions are labelled by the oracle when ``label``
    is true (default: only for the oracle policy)."""
    label = policy == "oracle" if label is None else label
    stepper = CaseStepper.start(case, env_config_map=env_config_map)
    rng = np.random.default_rng(rng_seed)
    names: list[str] = []
    critical = active_critical = 0
    best_actions: list[int] = []
    crashes = NpcCrashes()
    census = _Census()
    census.observe(stepper.env)
    initial_sha = _traffic_sha(stepper.env)
    interventions = 0
    while not stepper.terminal:
        decision = label_decision(stepper, config) if label else None
        if decision is not None:
            names.append(decision.label)
            if decision.label in CRITICAL_LABELS:
                critical += 1
                active_critical += int(_active(stepper.env))
                best_actions.append(int(decision.best_action))
        action = policy_action(policy, stepper.env, case, stepper.step_idx + 1, rng, stepper=stepper, label=decision)
        if shield:
            executed = shielded_action(stepper.env, action)
            interventions += int(executed != action)
            action = executed
        stepper.step(action)
        u = stepper.env.unwrapped
        crashes.observe(stepper.env)
        census.observe(stepper.env)
    u = stepper.env.unwrapped
    crashed = bool(u.vehicle.crashed)
    statuses = motif_statuses(stepper.env)
    primary = asdict(statuses[0]) if statuses else None
    if primary is None:
        success = not crashed and stepper.step_idx >= stepper.max_steps
    else:
        success = not crashed and bool(primary["satisfied"])
    return EpisodeRecord(
        case_id=str(case["case_id"]),
        category=str(case.get("category", "")),
        policy=f"{policy}+shield" if shield else policy,
        crashed=crashed,
        npc_crashed=bool(crashes.npc_only),
        steps=int(stepper.step_idx),
        max_steps=int(stepper.max_steps),
        success=bool(success),
        primary=primary,
        label_names=tuple(names),
        critical_decisions=critical,
        critical_while_active=active_critical,
        critical_best_actions=tuple(best_actions),
        initial_traffic_sha=initial_sha,
        shield_interventions=interventions,
        merges_completed=len(census.merged),
        merges_failed=len(census.stuck - census.merged),
        exits_completed=len(census.exited),
        exits_missed=len(census.missed - census.exited),
        teleports=census.teleports,
        accel_violations=census.accel_violations,
    )


__all__ = ["CRITICAL_LABELS", "NPC_ACCEL_BOUNDS_MPS2", "EpisodeRecord", "run_episode", "shielded_action"]
