from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple


SEMANTIC_ACTION_TO_ACTION_ID = {
    "OVERTAKE_LEFT": 0,
    "KEEP": 1,
    "YIELD": 2,
    "EMERGENCY_BRAKE": 3,
}
ACTION_ID_TO_SEMANTIC_ACTION = {value: key for key, value in SEMANTIC_ACTION_TO_ACTION_ID.items()}


@dataclass(frozen=True)
class EgoState:
    lane_index: int
    speed_mps: float
    acceleration_mps2: float
    route_heading_deg: float = 0.0


@dataclass(frozen=True)
class NeighborState:
    actor_id: str
    relative_lane: int
    longitudinal_gap_m: float
    relative_speed_mps: float
    interaction_role: str


@dataclass(frozen=True)
class ManeuverMasks:
    left_available: bool
    right_available: bool
    front_blocked: bool
    rear_threat_left: bool = False
    rear_threat_right: bool = False
    emergency_only: bool = False


@dataclass(frozen=True)
class PlannerState:
    scene_id: str
    sample_token: str
    ego_state: EgoState
    neighbors: Tuple[NeighborState, ...]
    masks: ManeuverMasks
    route_intent: str = "keep_lane"


@dataclass(frozen=True)
class TrajectoryPoint:
    t_sec: float
    longitudinal_m: float
    lateral_lane_offset: float
    speed_mps: float


@dataclass(frozen=True)
class CandidateTrajectory:
    semantic_action: str
    action_id: int
    feasible: bool
    infeasible_reason: str | None
    points: Tuple[TrajectoryPoint, ...]
    target_lane_index: int

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["points"] = [asdict(point) for point in self.points]
        return payload


@dataclass(frozen=True)
class WorldModelRequest:
    scene_id: str
    sample_token: str
    ego_state: Dict[str, Any]
    route_heading_deg: float
    semantic_action: str
    action_id: int
    candidate_trajectory: Tuple[TrajectoryPoint, ...]
    forecast_horizon_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "sample_token": self.sample_token,
            "ego_state": dict(self.ego_state),
            "route_heading_deg": float(self.route_heading_deg),
            "semantic_action": self.semantic_action,
            "action_id": int(self.action_id),
            "candidate_trajectory": [asdict(point) for point in self.candidate_trajectory],
            "forecast_horizon_sec": float(self.forecast_horizon_sec),
        }


@dataclass(frozen=True)
class WorldModelResponse:
    scene_id: str
    sample_token: str
    semantic_action: str
    occupancy_forecast: Dict[str, Any]
    free_space_summary: Dict[str, Any]
    collision_risk_summary: Dict[str, Any]
    progress_proxy: float
    comfort_proxy: float
    backend_metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "WorldModelResponse":
        return cls(
            scene_id=str(payload.get("scene_id") or ""),
            sample_token=str(payload.get("sample_token") or ""),
            semantic_action=str(payload.get("semantic_action") or ""),
            occupancy_forecast=dict(payload.get("occupancy_forecast") or {}),
            free_space_summary=dict(payload.get("free_space_summary") or {}),
            collision_risk_summary=dict(payload.get("collision_risk_summary") or {}),
            progress_proxy=float(payload.get("progress_proxy") or 0.0),
            comfort_proxy=float(payload.get("comfort_proxy") or 0.0),
            backend_metadata=dict(payload.get("backend_metadata") or {}),
        )


@dataclass(frozen=True)
class BranchCard:
    branch_role: str
    semantic_action: str
    action_id: int
    feasible: bool
    risk_score: float
    progress_score: float
    comfort_score: float
    recoverability_score: float
    compact_summary: str
    evidence_refs: Dict[str, Any]
    source: str = "world_model"


@dataclass(frozen=True)
class SelectorResult:
    selected_action_id: int
    selected_semantic_action: str
    selected_branch_role: str
    selected_worldline_label: str
    response_text: str
    decision_source: str
