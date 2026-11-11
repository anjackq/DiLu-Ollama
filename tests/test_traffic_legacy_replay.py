"""Decision labels for frozen campaigns by deterministic replay (plan Task 9)."""

from __future__ import annotations

import copy
import json

import pytest

from dilu.runtime.config_loader import load_runtime_config
from dilu.runtime.highway_env_config import resolve_simulation_env_bundle
from dilu.traffic.legacy_replay import campaign_env_config_map, executed_actions_by_episode, replay_and_label
from tests.traffic_support import REPO_ROOT, legacy_case, v5_env_map


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def minimal_manifest():
    runtime = load_runtime_config(str(REPO_ROOT / "configs" / "iclr2027" / "minimal_factorial_runtime.yaml"))
    bundle = resolve_simulation_env_bundle(
        runtime,
        show_trajectories=False,
        render_agent=False,
        env_id_override="highway-fast-v0",
        native_env_defaults_override=True,
        require_discrete_meta_action=True,
    )
    return {
        "manifest": {"simulation": {"target_env_id": "highway-fast-v0"}},
        "runtime_snapshot": {
            "runtime_config": copy.deepcopy(runtime),
            "environment_config": copy.deepcopy(bundle["env_config_snapshot"]),
        },
    }


def test_executed_actions_are_ordered_by_env_step(tmp_path) -> None:
    trace = tmp_path / "decision_traces.jsonl"
    write_jsonl(
        trace,
        [
            {"trace_key": {"episode_attempt_id": "e1", "env_step_index": 2}, "shield_stack": {"executed_action_id": 4}},
            {"trace_key": {"episode_attempt_id": "e1", "env_step_index": 1}, "shield_stack": {"executed_action_id": 1}},
            {"trace_key": {"episode_attempt_id": "e2", "env_step_index": 1}, "shield_stack": {"executed_action_id": 3}},
        ],
    )
    assert executed_actions_by_episode(trace) == {"e1": (1, 4), "e2": (3,)}


def test_records_without_an_executed_action_are_skipped(tmp_path) -> None:
    # V9: the transport_drift-blocked decision has shield_stack = None (nothing was executed).
    trace = tmp_path / "decision_traces.jsonl"
    write_jsonl(
        trace,
        [
            {"trace_key": {"episode_attempt_id": "e1", "env_step_index": 1}, "shield_stack": {"executed_action_id": 1}},
            {"trace_key": {"episode_attempt_id": "e1", "env_step_index": 2}, "shield_stack": None},
        ],
    )
    assert executed_actions_by_episode(trace) == {"e1": (1,)}


def test_env_map_rejects_a_drifted_snapshot() -> None:
    manifest = minimal_manifest()
    assert "highway-fast-v0" in campaign_env_config_map(manifest)
    manifest["runtime_snapshot"]["environment_config"]["vehicles_count"] = 99
    with pytest.raises(ValueError):
        campaign_env_config_map(manifest)


def test_replay_labels_every_decision_of_a_legacy_episode() -> None:
    labels = replay_and_label(legacy_case("false_opening_stability_012"), v5_env_map(), [1] * 26)
    assert len(labels) == 26 and labels[0].label != "terminal"
