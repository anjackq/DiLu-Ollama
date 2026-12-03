from __future__ import annotations

from typing import List

from .schemas import CandidateTrajectory, PlannerState, SEMANTIC_ACTION_TO_ACTION_ID, TrajectoryPoint


def _trajectory_points(
    *,
    start_speed_mps: float,
    target_lane_index: int,
    lateral_offset: float,
    speed_delta_mps: float,
    horizon_sec: float,
    step_sec: float,
) -> tuple[TrajectoryPoint, ...]:
    points: List[TrajectoryPoint] = []
    longitudinal = 0.0
    steps = max(1, int(round(horizon_sec / max(step_sec, 0.1))))
    for step in range(steps + 1):
        t_sec = round(step * step_sec, 3)
        ratio = min(1.0, t_sec / max(horizon_sec, step_sec))
        speed_mps = max(0.0, start_speed_mps + speed_delta_mps * ratio)
        longitudinal += speed_mps * (step_sec if step > 0 else 0.0)
        points.append(
            TrajectoryPoint(
                t_sec=t_sec,
                longitudinal_m=round(longitudinal, 3),
                lateral_lane_offset=round(lateral_offset * ratio, 3),
                speed_mps=round(speed_mps, 3),
            )
        )
    return tuple(points)


def generate_candidate_trajectories(
    planner_state: PlannerState,
    *,
    horizon_sec: float = 3.0,
    step_sec: float = 0.5,
) -> List[CandidateTrajectory]:
    ego = planner_state.ego_state
    masks = planner_state.masks
    target_lane = int(ego.lane_index)
    action_specs = [
        ("OVERTAKE_LEFT", masks.left_available and not masks.rear_threat_left and not masks.emergency_only, "left_lane_unavailable", -1, +2.0),
        ("KEEP", not masks.emergency_only, "emergency_only", 0, 0.0),
        ("YIELD", not masks.emergency_only, "emergency_only", 1 if masks.right_available else 0, -4.0),
        ("EMERGENCY_BRAKE", True, None, 0, -10.0),
    ]
    candidates: List[CandidateTrajectory] = []
    for semantic_action, feasible, default_reason, lane_delta, speed_delta in action_specs:
        infeasible_reason = None
        if semantic_action == "OVERTAKE_LEFT" and not masks.left_available:
            feasible = False
            infeasible_reason = "left_lane_unavailable"
        elif semantic_action == "OVERTAKE_LEFT" and masks.rear_threat_left:
            feasible = False
            infeasible_reason = "rear_threat_left"
        elif semantic_action != "EMERGENCY_BRAKE" and masks.emergency_only:
            feasible = False
            infeasible_reason = "emergency_only"
        elif not feasible:
            infeasible_reason = default_reason
        target_lane_index = target_lane + lane_delta
        points = _trajectory_points(
            start_speed_mps=ego.speed_mps,
            target_lane_index=target_lane_index,
            lateral_offset=float(lane_delta),
            speed_delta_mps=speed_delta,
            horizon_sec=horizon_sec,
            step_sec=step_sec,
        )
        candidates.append(
            CandidateTrajectory(
                semantic_action=semantic_action,
                action_id=SEMANTIC_ACTION_TO_ACTION_ID[semantic_action],
                feasible=bool(feasible),
                infeasible_reason=infeasible_reason,
                points=points,
                target_lane_index=target_lane_index,
            )
        )
    return candidates
