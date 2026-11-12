"""Oracle robustness check (spec section 8): do the labels survive a deeper search or a dumber
continuation?

Along oracle-policy trajectories of sampled cases, every decision is re-labelled
(a) by a depth-2 search: first action x {5 second actions, or hand over to the continuation
    right away} -- the depth-1 branch is included, so depth 2 dominates it by construction;
(b) with an IDLE continuation (the ego keeps IDLE after the first action) instead of IDM.
Agreement with the default oracle is reported for the exact label, the critical/non-critical
split and the set of safe actions.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from .criticality_report import ENV_CONFIG_MAP
from .oracle import ACTION_IDS, BranchOutcome, OracleConfig, classify, idm_continuation, label_decision, rollout_actions
from .stepper import CaseStepper, EpisodeStepper, available_action_ids
from .suite_episodes import CRITICAL_LABELS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Depth2Label:
    label: str
    outcomes: tuple[BranchOutcome, ...]  # per first action: its best continuation
    best_action: int
    best_value: float
    best_sequences: tuple[tuple[int, ...], ...]  # every evaluated sequence, best first


def _idm(config: OracleConfig) -> Callable[[gym.Env], None]:
    def continuation(env: gym.Env) -> None:
        idm_continuation(env, config.continuation_speed_mps)

    return continuation


def _keep_idle(env: gym.Env) -> None:
    return None


def label_decision_depth2(stepper: EpisodeStepper, config: OracleConfig = OracleConfig()) -> Depth2Label:
    available = set(available_action_ids(stepper.env))
    continuation = _idm(config)
    outcomes: list[BranchOutcome] = []
    scored: list[tuple[float, tuple[int, ...]]] = []
    for a in ACTION_IDS:
        if a not in available:
            outcomes.append(rollout_actions(stepper, (a,), config, continuation, available=False))
            continue
        branches = [rollout_actions(stepper, (a,), config, continuation)]
        sequences = [(a,)]
        for b in ACTION_IDS:
            branches.append(rollout_actions(stepper, (a, b), config, continuation))
            sequences.append((a, b))
        scored += [(o.value, seq) for o, seq in zip(branches, sequences)]
        # a first action is safe if ANY plan starting with it is safe; among those, the best value
        outcomes.append(max(branches, key=lambda o: (o.safe, o.value)))
    label, _ = classify(outcomes, config.delta_m)
    usable = [o for o in outcomes if o.available]
    best = max(usable, key=lambda o: (o.value, -o.action))
    ranked = tuple(seq for _, seq in sorted(scored, key=lambda item: (-item[0], item[1])))
    return Depth2Label(label, tuple(outcomes), best.action, best.value, ranked)


def _safe_set(outcomes: Sequence[BranchOutcome]) -> tuple[int, ...]:
    return tuple(o.action for o in outcomes if o.available and o.safe)


def robustness_case(case: Mapping[str, Any], config: OracleConfig = OracleConfig()) -> list[dict[str, Any]]:
    """Re-label every decision on the oracle-policy trajectory of ``case``."""
    stepper = CaseStepper.start(case, env_config_map=ENV_CONFIG_MAP)
    rows = []
    while not stepper.terminal:
        default = label_decision(stepper, config)
        deep = label_decision_depth2(stepper, config)
        idle = label_decision(stepper, config, continuation=_keep_idle)
        rows.append({
            "case_id": case["case_id"],
            "step": stepper.step_idx,
            "default": (default.label, _safe_set(default.outcomes)),
            "depth2": (deep.label, _safe_set(deep.outcomes)),
            "idle_continuation": (idle.label, _safe_set(idle.outcomes)),
        })
        stepper.step(int(default.best_action))
    return rows


def summarize_robustness(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_decisions": len(rows)}
    for variant in ("depth2", "idle_continuation"):
        if not rows:
            out[variant] = {"label_agreement": None, "critical_agreement": None, "safe_set_agreement": None}
            continue
        same_label = [r[variant][0] == r["default"][0] for r in rows]
        same_critical = [(r[variant][0] in CRITICAL_LABELS) == (r["default"][0] in CRITICAL_LABELS) for r in rows]
        same_safe = [tuple(r[variant][1]) == tuple(r["default"][1]) for r in rows]
        out[variant] = {
            "label_agreement": float(np.mean(same_label)),
            "critical_agreement": float(np.mean(same_critical)),
            "safe_set_agreement": float(np.mean(same_safe)),
        }
    return out


def robustness_sample(
    case_set: Mapping[str, Any],
    *,
    fraction: float = 0.05,
    seed: int = 0,
    map_fn: Callable[..., Iterable[list[dict[str, Any]]]] = map,
) -> dict[str, Any]:
    cases = list(case_set["cases"])
    k = min(len(cases), max(1, math.ceil(fraction * len(cases))))
    picked = sorted(np.random.default_rng(seed).choice(len(cases), size=k, replace=False).tolist())
    rows = [row for case_rows in map_fn(robustness_case, [cases[i] for i in picked]) for row in case_rows]
    report = summarize_robustness(rows)
    report.update({"n_cases": k, "fraction": fraction, "seed": seed, "case_ids": [cases[i]["case_id"] for i in picked]})
    return report


__all__ = ["Depth2Label", "label_decision_depth2", "robustness_case", "robustness_sample", "summarize_robustness"]
