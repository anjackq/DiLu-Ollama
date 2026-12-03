from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional

from dilu.runtime import configure_runtime_env, timestamped_results_path, write_json_atomic

from .logged_scene_loader import planner_state_from_logged_scene
from .selector import build_branch_cards_for_logged_scene, select_logged_scene_branch


def load_logged_scene_manifest(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        if str(path).lower().endswith(".jsonl"):
            return [json.loads(line) for line in handle if line.strip()]
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("scenes"), list):
        return list(payload["scenes"])
    raise ValueError(f"Unsupported scene manifest format: {path}")


def run_logged_scene_batch(
    *,
    scene_records: Iterable[Dict[str, Any]],
    config: Dict[str, Any],
    selector_mode: str = "llm",
    sidecar_command: Optional[str] = None,
    limit: Optional[int] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    scene_list = list(scene_records)
    selected_records = scene_list[: int(limit)] if limit else scene_list
    max_neighbors = int(config.get("world_model_max_neighbors", 6) or 6)
    horizon_sec = float(config.get("world_model_horizon_sec", 3.0) or 3.0)
    step_sec = float(config.get("world_model_step_sec", 0.5) or 0.5)
    shortlist_size = int(config.get("world_model_shortlist_size", 3) or 3)
    sidecar_timeout_sec = float(config.get("world_model_sidecar_timeout_sec", 120.0) or 120.0)
    sidecar_command = sidecar_command or str(config.get("world_model_sidecar_command") or "").strip() or None

    if str(selector_mode).strip().lower() != "analytical":
        configure_runtime_env(config, mode="eval", quiet_override=quiet, progress_override=False)

    episodes: List[Dict[str, Any]] = []
    for record in selected_records:
        planner_state = planner_state_from_logged_scene(record, max_neighbors=max_neighbors)
        branch_cards, branch_meta = build_branch_cards_for_logged_scene(
            planner_state,
            sidecar_command=sidecar_command,
            horizon_sec=horizon_sec,
            step_sec=step_sec,
            shortlist_size=shortlist_size,
            sidecar_timeout_sec=sidecar_timeout_sec,
        )
        selection = select_logged_scene_branch(
            planner_state,
            selector_mode=selector_mode,
            sidecar_command=sidecar_command,
            horizon_sec=horizon_sec,
            step_sec=step_sec,
            shortlist_size=shortlist_size,
            sidecar_timeout_sec=sidecar_timeout_sec,
        )
        episodes.append(
            {
                "scene_id": planner_state.scene_id,
                "sample_token": planner_state.sample_token,
                "route_intent": planner_state.route_intent,
                "branch_meta": branch_meta,
                "branch_cards": [asdict(card) for card in branch_cards],
                "selection": asdict(selection),
            }
        )

    selection_counts: Dict[str, int] = {}
    for episode in episodes:
        semantic_action = episode["selection"]["selected_semantic_action"]
        selection_counts[semantic_action] = selection_counts.get(semantic_action, 0) + 1

    return {
        "scene_count": len(episodes),
        "selector_mode": selector_mode,
        "world_model_backend": str(config.get("world_model_backend") or "drive_occworld"),
        "sidecar_command_configured": bool(sidecar_command),
        "selection_counts": selection_counts,
        "episodes": episodes,
    }


def write_logged_scene_batch_result(payload: Dict[str, Any], *, results_root: str = "results") -> str:
    output_path = timestamped_results_path(
        prefix="steinsgate_world_model_eval",
        ext=".json",
        results_dir=results_root,
    )
    write_json_atomic(output_path, payload)
    return output_path
