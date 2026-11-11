"""Label the decisions of frozen campaigns by deterministic replay.

Each LLM episode is rebuilt exactly as the campaign built it (frozen runtime
snapshot, raw case JSON, case seed) and re-executed with the actions the
campaign actually executed (post-shield). Before every executed action the
oracle labels the decision state, so the agent's choices can be compared with
what IDLE would have achieved at the same states.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dilu.runtime._minimal_factorial_schedule_support import canonical_sha256
from dilu.runtime.highway_env_config import resolve_simulation_env_bundle

from .oracle import IDLE, DecisionLabel, OracleConfig, label_episode, regret
from .stepper import CaseStepper

logger = logging.getLogger(__name__)


def executed_actions_by_episode(trace_path: Path) -> dict[str, tuple[int, ...]]:
    """``episode_attempt_id`` -> executed (post-shield) action ids ordered by env step."""
    steps: dict[str, list[tuple[int, int]]] = {}
    with open(trace_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            shield = record.get("shield_stack") or {}
            if shield.get("executed_action_id") is None:
                continue  # aborted decision (e.g. transport drift): nothing was executed
            key = record["trace_key"]
            action = int(shield["executed_action_id"])
            steps.setdefault(str(key["episode_attempt_id"]), []).append((int(key["env_step_index"]), action))
    return {episode: tuple(a for _, a in sorted(rows)) for episode, rows in steps.items()}


def campaign_env_config_map(campaign_manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Environment config map exactly as the frozen campaign resolved it."""
    snapshot = campaign_manifest["runtime_snapshot"]
    env_type = campaign_manifest["manifest"]["simulation"]["target_env_id"]
    bundle = resolve_simulation_env_bundle(
        dict(snapshot["runtime_config"]),
        show_trajectories=False,
        render_agent=False,
        env_id_override=env_type,
        native_env_defaults_override=True,
        require_discrete_meta_action=True,
    )
    if canonical_sha256(bundle["env_config_snapshot"]) != canonical_sha256(snapshot["environment_config"]):
        raise ValueError("Resolved environment drifted from the campaign's runtime snapshot.")
    return {key: dict(value) for key, value in bundle["env_config_map"].items()}


def replay_and_label(
    case: Mapping[str, Any],
    env_config_map: Mapping[str, Mapping[str, Any]],
    actions: Sequence[int],
    config: OracleConfig = OracleConfig(),
) -> list[DecisionLabel]:
    stepper = CaseStepper.start(case, env_config_map=env_config_map)
    return label_episode(stepper, actions, config)


def replay_job(job: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], tuple[int, ...]]) -> dict[str, Any]:
    """Replay one logged episode; flag a mismatch if length or crash differ from the summary."""
    episode, case, env_config_map, actions = job
    stepper = CaseStepper.start(case, env_config_map=env_config_map)
    labels = label_episode(stepper, actions)
    crashed = bool(stepper.env.unwrapped.vehicle.crashed)
    mismatch = stepper.step_idx != int(episode["steps"]) or crashed != bool(episode["crashed"])
    rows = [
        {
            "model_slot": episode["model_slot"],
            "condition_id": episode["condition_id"],
            "case_id": episode["case_id"],
            "decision_index": label.step_idx,
            "executed_action": actions[i],
            "label": label.label,
            "idle_suboptimal": label.idle_suboptimal,
            "regret_executed": regret(label, actions[i]),
            "regret_idle": regret(label, IDLE),
        }
        for i, label in enumerate(labels)
    ]
    return {"episode": dict(episode), "mismatch": mismatch, "labels": labels, "chosen": list(actions[: len(labels)]), "rows": rows}


__all__ = ["campaign_env_config_map", "executed_actions_by_episode", "replay_and_label", "replay_job"]
