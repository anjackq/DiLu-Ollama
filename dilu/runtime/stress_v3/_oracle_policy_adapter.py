from __future__ import annotations

import random
from typing import Any

from ..non_llm_baselines import (
    DISCRETE_CONTROL_MODE,
    BaselineDecision,
    BaselineSpec,
)
from .oracles import (
    ObservableStateOracle,
    OracleDecision,
    PrivilegedReferencePlan,
)


class OracleBaselinePolicyAdapter:
    """Expose Stress V3 oracle decisions through the non-LLM runner protocol."""

    def __init__(
        self,
        oracle: ObservableStateOracle | PrivilegedReferencePlan,
        *,
        policy_id: str | None = None,
    ) -> None:
        if not isinstance(oracle, (ObservableStateOracle, PrivilegedReferencePlan)):
            raise ValueError("Oracle adapter requires a typed Stress V3 oracle.")
        self._oracle = oracle
        uses_future_events = isinstance(oracle, PrivilegedReferencePlan)
        self.name = policy_id or (
            oracle.metadata.policy_id
            if isinstance(oracle, ObservableStateOracle)
            else oracle.policy_id
        )
        self.spec = BaselineSpec(
            name=self.name,
            level=3,
            family="stress_v3_validation_oracle",
            control_mode=DISCRETE_CONTROL_MODE,
            uses_future_events=uses_future_events,
        )
        self.target_speed = 0.0

    @property
    def control_mode(self) -> str:
        return self.spec.control_mode

    def decide(
        self,
        env: Any,
        case: dict[str, Any],
        step_idx: int,
        rng: random.Random | None = None,
    ) -> BaselineDecision:
        del case, rng
        decision_index = _decision_index(step_idx)
        if isinstance(self._oracle, ObservableStateOracle):
            decision = self._oracle.decide(
                _observable_snapshot_from_env(env, decision_index=decision_index)
            )
            return _baseline_decision(decision, uses_future_events=False)
        decision = _privileged_decision(self._oracle, decision_index)
        return _baseline_decision(decision, uses_future_events=True)


def _privileged_decision(
    plan: PrivilegedReferencePlan,
    decision_index: int,
) -> OracleDecision:
    decisions = (plan.initial_decision, *plan.events)
    eligible = tuple(
        item for item in decisions if item.decision_index <= decision_index
    )
    if not eligible:
        raise ValueError("Privileged reference plan does not cover the first decision.")
    selected = eligible[-1]
    reason = (
        selected.reason_code
        if isinstance(selected, OracleDecision)
        else f"privileged_event:{selected.event_id}"
    )
    return OracleDecision(
        action_id=selected.action_id,
        semantic_label=selected.semantic_label,
        reason_code=reason,
        decision_index=decision_index,
        policy_id=plan.policy_id,
    )


def _baseline_decision(
    decision: OracleDecision,
    *,
    uses_future_events: bool,
) -> BaselineDecision:
    return BaselineDecision(
        action_id=decision.action_id,
        reason=decision.reason_code,
        metadata={
            "oracle_policy_id": decision.policy_id,
            "oracle_semantic_label": decision.semantic_label.value,
            "oracle_decision_index": decision.decision_index,
            "oracle_uses_future_events": uses_future_events,
            "oracle_competing_agent": False,
        },
    )


def _observable_snapshot_from_env(
    env: Any,
    *,
    decision_index: int,
) -> dict[str, object]:
    unwrapped = getattr(env, "unwrapped", None)
    ego = getattr(unwrapped, "vehicle", None)
    road = getattr(unwrapped, "road", None)
    if ego is None or road is None:
        raise ValueError("Observable oracle requires ego and road state.")
    ego_state = _vehicle_state(ego)
    vehicles = []
    for vehicle in list(getattr(road, "vehicles", ()) or ()):
        if vehicle is ego:
            continue
        track_id = str(getattr(vehicle, "dilu_benchmark_id", "") or "").strip()
        if not track_id:
            raise ValueError(
                "Observable oracle traffic requires stable benchmark track IDs."
            )
        state = _vehicle_state(vehicle)
        vehicles.append(
            {
                "track_id": track_id,
                "lane_rank": state[0],
                "x_m": state[1],
                "speed_mps": state[2],
            }
        )
    vehicles.sort(key=lambda item: item["track_id"])
    return {
        "snapshot_schema": "stress_v3_observable_snapshot_v1",
        "decision_index": decision_index,
        "ego": {
            "lane_rank": ego_state[0],
            "x_m": ego_state[1],
            "speed_mps": ego_state[2],
        },
        "vehicles": vehicles,
    }


def _vehicle_state(vehicle: Any) -> tuple[int, float, float]:
    try:
        lane_rank = int(vehicle.lane_index[2])
        x_m = float(vehicle.position[0])
        speed_mps = float(vehicle.speed)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise ValueError("Oracle vehicle state is incomplete.") from error
    if lane_rank < 0 or speed_mps < 0.0:
        raise ValueError("Oracle vehicle state is outside physical bounds.")
    return lane_rank, x_m, speed_mps


def _decision_index(step_idx: object) -> int:
    if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 1:
        raise ValueError("Runner step index must be a positive integer.")
    return step_idx - 1


__all__ = ["OracleBaselinePolicyAdapter"]
