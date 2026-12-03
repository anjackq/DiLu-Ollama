from __future__ import annotations

from typing import Any, Dict, Iterable, List

from .schemas import EgoState, ManeuverMasks, NeighborState, PlannerState


def _sorted_neighbors(raw_neighbors: Iterable[Dict[str, Any]], max_neighbors: int) -> List[NeighborState]:
    neighbors = [
        NeighborState(
            actor_id=str(item.get("actor_id") or ""),
            relative_lane=int(item.get("relative_lane") or 0),
            longitudinal_gap_m=float(item.get("longitudinal_gap_m") or 0.0),
            relative_speed_mps=float(item.get("relative_speed_mps") or 0.0),
            interaction_role=str(item.get("interaction_role") or "unknown"),
        )
        for item in raw_neighbors
    ]
    neighbors.sort(key=lambda item: (abs(item.longitudinal_gap_m), abs(item.relative_lane)))
    return neighbors[: max(0, int(max_neighbors))]


def planner_state_from_logged_scene(record: Dict[str, Any], max_neighbors: int = 6) -> PlannerState:
    ego_payload = dict(record.get("ego") or {})
    mask_payload = dict(record.get("masks") or {})
    return PlannerState(
        scene_id=str(record.get("scene_id") or ""),
        sample_token=str(record.get("sample_token") or ""),
        ego_state=EgoState(
            lane_index=int(ego_payload.get("lane_index") or 0),
            speed_mps=float(ego_payload.get("speed_mps") or 0.0),
            acceleration_mps2=float(ego_payload.get("acceleration_mps2") or 0.0),
            route_heading_deg=float(ego_payload.get("route_heading_deg") or 0.0),
        ),
        neighbors=tuple(_sorted_neighbors(record.get("neighbors") or [], max_neighbors=max_neighbors)),
        masks=ManeuverMasks(
            left_available=bool(mask_payload.get("left_available", True)),
            right_available=bool(mask_payload.get("right_available", True)),
            front_blocked=bool(mask_payload.get("front_blocked", False)),
            rear_threat_left=bool(mask_payload.get("rear_threat_left", False)),
            rear_threat_right=bool(mask_payload.get("rear_threat_right", False)),
            emergency_only=bool(mask_payload.get("emergency_only", False)),
        ),
        route_intent=str(record.get("route_intent") or "keep_lane"),
    )
