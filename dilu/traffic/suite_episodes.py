"""Run one generated case under a reference policy and record what the generator and the gates need.

The primary motif is ``scenario_spec.motifs[0]``. "Task success" is: no ego collision and the
primary objective satisfied; a case without motifs succeeds by surviving to the time limit. A
decision counts as "while active" if the primary motif was triggered and neither satisfied nor
failed when it was taken.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .criticality_report import ENV_CONFIG_MAP, policy_action
from .oracle import OracleConfig, label_decision
from .scenario_v3 import motif_statuses
from .stepper import CaseStepper

logger = logging.getLogger(__name__)

CRITICAL_LABELS = ("safety_critical", "efficiency_critical")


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
) -> EpisodeRecord:
    """Run ``case`` under ``policy`` (a ``criticality_report.POLICIES`` name). Decisions are
    labelled by the oracle when ``label`` is true (default: only for the oracle policy)."""
    label = policy == "oracle" if label is None else label
    stepper = CaseStepper.start(case, env_config_map=env_config_map)
    rng = np.random.default_rng(rng_seed)
    names: list[str] = []
    critical = active_critical = 0
    best_actions: list[int] = []
    npc_crashed = False
    while not stepper.terminal:
        decision = label_decision(stepper, config) if label else None
        if decision is not None:
            names.append(decision.label)
            if decision.label in CRITICAL_LABELS:
                critical += 1
                active_critical += int(_active(stepper.env))
                best_actions.append(int(decision.best_action))
        action = policy_action(policy, stepper.env, case, stepper.step_idx + 1, rng, stepper=stepper, label=decision)
        stepper.step(action)
        u = stepper.env.unwrapped
        npc_crashed = npc_crashed or any(v.crashed for v in u.road.vehicles if v is not u.vehicle)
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
        policy=policy,
        crashed=crashed,
        npc_crashed=bool(npc_crashed),
        steps=int(stepper.step_idx),
        max_steps=int(stepper.max_steps),
        success=bool(success),
        primary=primary,
        label_names=tuple(names),
        critical_decisions=critical,
        critical_while_active=active_critical,
        critical_best_actions=tuple(best_actions),
    )


__all__ = ["CRITICAL_LABELS", "EpisodeRecord", "run_episode"]
