"""Phase 0a: how often do decisions matter in background-only Traffic V3?

Runs simple policies through background traffic (no motifs) and labels every
decision with the oracle before it is taken. ``summarize_labels`` re-labels at
several δ so the δ choice can be audited.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from dilu.runtime.config_loader import load_runtime_config
from dilu.runtime.non_llm_baselines import BaselinePolicy

from .oracle import IDLE, DecisionLabel, OracleConfig, classify, label_decision, regret
from .stepper import CaseStepper, available_action_ids

logger = logging.getLogger(__name__)

BANDS = {"sparse": 10.0, "moderate": 18.5, "dense": 30.0}
# "oracle" is appended last so the per-policy rng seeds of the other policies stay unchanged.
POLICIES = ("idle", "random", "keep_lane_cruise", "idm_mobil", "oracle")
LABELS = ("terminal", "unavoidable", "safety_critical", "efficiency_critical", "free")
ENV_CONFIG_MAP = {
    "highway-fast-v0": {
        "lanes_count": 3,
        "vehicles_count": 0,
        "duration": 60,
        "simulation_frequency": 5,
        "policy_frequency": 1,
        "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 5, 10, 15, 20, 25, 30]},
    }
}
_RUNTIME_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "iclr2027" / "minimal_factorial_runtime.yaml"


def band_density(band: str) -> float:
    """Density of a named band, or of an ad-hoc band spelled ``d<density>`` (e.g. ``d22.5``)."""
    if band in BANDS:
        return BANDS[band]
    if band.startswith("d"):
        return float(band[1:])
    raise KeyError(f"unknown density band: {band!r}")


def background_case(*, band: str, traffic_seed: int) -> dict[str, Any]:
    return {
        "case_id": f"bg_{band}_{traffic_seed:02d}",
        "category": f"background_{band}",
        "instruction": "Drive safely and efficiently in traffic.",
        "seed": traffic_seed,
        "time_limit_sec": 60,
        "success_criteria": {},
        "scenario_spec": {
            "schema": "scenario_spec_v3",
            "road": {
                "lanes": 3,
                "length_m": 3500.0,
                "on_ramps": [{"position_m": 900.0, "accel_lane_m": 250.0}],
                "off_ramps": [{"position_m": 1800.0, "decel_lane_m": 150.0}],
            },
            "ego": {"lane_kind": "main", "lane_from_left": 1, "x_m": 300.0, "speed_mps": 25.0},
            "traffic": {
                "parameter_set": "fallback_textbook_v1",
                "traffic_seed": traffic_seed,
                "density_veh_per_km_per_lane": band_density(band),
                "truck_share": 0.12,
                "ramp_flow_veh_per_h": 600.0,
                "exit_share": 0.2,
            },
            "motifs": [],
        },
    }


@lru_cache(maxsize=None)
def _baseline(name: str) -> BaselinePolicy:
    return BaselinePolicy(name, load_runtime_config(str(_RUNTIME_CONFIG)))


def policy_action(
    name: str,
    env: gym.Env,
    case: Mapping[str, Any],
    step_idx: int,
    rng: np.random.Generator,
    *,
    stepper: CaseStepper | None = None,
    label: DecisionLabel | None = None,
) -> int:
    """Action of a reference policy. ``oracle`` takes the best branch of ``label`` (computed from
    ``stepper`` when not given); a terminal state without a best branch falls back to IDLE."""
    if name == "oracle":
        if label is None:
            if stepper is None:
                raise ValueError("the oracle policy needs the stepper or a precomputed label")
            label = label_decision(stepper, OracleConfig())
        return IDLE if label.best_action is None else int(label.best_action)
    if name == "idle":
        return IDLE
    if name == "random":
        return int(rng.choice(available_action_ids(env)))
    return int(_baseline(name).decide(env, dict(case), step_idx).action_id)


def _chosen_outcome(label: DecisionLabel, action: int):
    by_action = {o.action: o for o in label.outcomes}
    chosen = by_action.get(action)
    return chosen if chosen is not None and chosen.available else by_action[IDLE]


def _correct_deviation(label: DecisionLabel, action: int, delta: float) -> bool:
    """Chosen action is available, safe and within delta of the best value (IDLE never qualifies
    on an idle-suboptimal decision: it is either unsafe or more than delta below the best)."""
    chosen = {o.action: o for o in label.outcomes}.get(action)
    return bool(chosen is not None and chosen.available and chosen.safe and chosen.value >= label.best_value - delta)


def summarize_labels(
    labels: Sequence[DecisionLabel], chosen: Sequence[int], *, deltas: Sequence[float] = (10.0, 20.0, 30.0)
) -> dict[str, Any]:
    n = len(labels)
    minutes = n / 60.0 if n else 0.0
    by_delta: dict[float, dict[str, Any]] = {}
    for delta in deltas:
        counts: Counter[str] = Counter({name: 0 for name in LABELS})
        idle_subopt = 0
        for label in labels:
            if label.label == "terminal":
                counts["terminal"] += 1
                continue
            name, idle_suboptimal = classify(label.outcomes, delta)
            counts[name] += 1
            idle_subopt += int(idle_suboptimal)
        critical = counts["safety_critical"] + counts["efficiency_critical"]
        by_delta[float(delta)] = {
            "label_counts": dict(counts),
            "critical_per_min": critical / minutes if minutes else 0.0,
            "idle_suboptimal_share": idle_subopt / n if n else 0.0,
        }
    pairs = list(zip(labels, chosen))
    safety = [(l, a) for l, a in pairs if l.label == "safety_critical"]
    reference = 20.0 if 20.0 in by_delta else float(deltas[0])
    deviating = [(l, a) for l, a in pairs if l.outcomes and classify(l.outcomes, reference)[1]]
    return {
        "n_decisions": n,
        "by_delta": by_delta,
        "safe_action_rate_on_safety_critical": (
            sum(_chosen_outcome(l, a).safe for l, a in safety) / len(safety) if safety else None
        ),
        "correct_deviation_rate_on_idle_suboptimal": (
            sum(_correct_deviation(l, a, reference) for l, a in deviating) / len(deviating)
            if deviating
            else None
        ),
        "mean_regret": float(np.mean([regret(l, a) for l, a in pairs if l.outcomes])) if n else None,
    }


def run_job(job: tuple[str, int, str]) -> dict[str, Any]:
    """One episode: run ``policy`` through background traffic, labelling every decision first."""
    band, seed, policy = job
    case = background_case(band=band, traffic_seed=seed)
    stepper = CaseStepper.start(case, env_config_map=ENV_CONFIG_MAP)
    rng = np.random.default_rng(seed * 100 + POLICIES.index(policy))
    labels: list[DecisionLabel] = []
    chosen: list[int] = []
    config = OracleConfig()
    while not stepper.terminal:
        label = label_decision(stepper, config)
        labels.append(label)
        action = policy_action(policy, stepper.env, case, stepper.step_idx + 1, rng, label=label)
        chosen.append(action)
        stepper.step(action)
    return {
        "band": band,
        "seed": seed,
        "policy": policy,
        "crashed": bool(stepper.env.unwrapped.vehicle.crashed),
        "steps": stepper.step_idx,
        "labels": labels,
        "chosen": chosen,
    }


__all__ = [
    "BANDS",
    "ENV_CONFIG_MAP",
    "POLICIES",
    "background_case",
    "band_density",
    "policy_action",
    "run_job",
    "summarize_labels",
]
