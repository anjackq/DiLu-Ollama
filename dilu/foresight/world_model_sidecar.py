from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from typing import Optional

from .schemas import CandidateTrajectory, PlannerState, WorldModelRequest, WorldModelResponse


def _build_request(planner_state: PlannerState, candidate: CandidateTrajectory, forecast_horizon_sec: float) -> WorldModelRequest:
    return WorldModelRequest(
        scene_id=planner_state.scene_id,
        sample_token=planner_state.sample_token,
        ego_state={
            "lane_index": planner_state.ego_state.lane_index,
            "speed_mps": planner_state.ego_state.speed_mps,
            "acceleration_mps2": planner_state.ego_state.acceleration_mps2,
            "route_intent": planner_state.route_intent,
        },
        route_heading_deg=planner_state.ego_state.route_heading_deg,
        semantic_action=candidate.semantic_action,
        action_id=candidate.action_id,
        candidate_trajectory=candidate.points,
        forecast_horizon_sec=forecast_horizon_sec,
    )


def invoke_world_model_sidecar(
    *,
    planner_state: PlannerState,
    candidate: CandidateTrajectory,
    command_template: str,
    timeout_sec: float = 120.0,
    artifacts_dir: Optional[str] = None,
    forecast_horizon_sec: Optional[float] = None,
) -> WorldModelResponse:
    if "{request}" not in command_template or "{response}" not in command_template:
        raise ValueError("world_model_sidecar_command must include {request} and {response} placeholders.")
    request = _build_request(
        planner_state,
        candidate,
        forecast_horizon_sec=forecast_horizon_sec if forecast_horizon_sec is not None else candidate.points[-1].t_sec,
    )
    with tempfile.TemporaryDirectory(dir=artifacts_dir or None) as tmpdir:
        request_path = os.path.join(tmpdir, "world_model_request.json")
        response_path = os.path.join(tmpdir, "world_model_response.json")
        with open(request_path, "w", encoding="utf-8") as handle:
            json.dump(request.to_dict(), handle, indent=2)
        command = command_template.format(request=request_path, response=response_path, artifacts=tmpdir)
        started_at = time.time()
        proc = subprocess.run(
            command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_sec)),
        )
        latency_sec = round(time.time() - started_at, 4)
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"World-model sidecar failed with exit code {proc.returncode}: {stderr}")
        if not os.path.exists(response_path):
            raise FileNotFoundError(f"World-model sidecar did not create response file: {response_path}")
        with open(response_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    response = WorldModelResponse.from_dict(payload)
    metadata = dict(response.backend_metadata)
    metadata.setdefault("forecast_success", True)
    metadata.setdefault("command", command_template)
    metadata["latency_sec"] = latency_sec
    return WorldModelResponse(
        scene_id=response.scene_id,
        sample_token=response.sample_token,
        semantic_action=response.semantic_action,
        occupancy_forecast=response.occupancy_forecast,
        free_space_summary=response.free_space_summary,
        collision_risk_summary=response.collision_risk_summary,
        progress_proxy=response.progress_proxy,
        comfort_proxy=response.comfort_proxy,
        backend_metadata=metadata,
    )
