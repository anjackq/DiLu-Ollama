from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Mapping

from ..protocol_locks import document_sha256
from ..safety_shields import (
    FASTER_ACTION_ID,
    IDLE_ACTION_ID,
    LANE_LEFT_ACTION_ID,
    LANE_RIGHT_ACTION_ID,
    SLOWER_ACTION_ID,
)
from ._oracle_snapshot import (
    ObservedState,
    front_ttc,
    nearest_front,
    nearest_rear,
    parse_snapshot,
    require_nonnegative_int,
    require_positive_float,
    require_text,
    require_uint32,
)
from .schema import IntentLabel


_ACTION_BY_INTENT = {
    IntentLabel.LEFT: LANE_LEFT_ACTION_ID,
    IntentLabel.IDLE: IDLE_ACTION_ID,
    IntentLabel.RIGHT: LANE_RIGHT_ACTION_ID,
    IntentLabel.FASTER: FASTER_ACTION_ID,
    IntentLabel.SLOWER: SLOWER_ACTION_ID,
}


@dataclass(frozen=True)
class ObservableOracleConfig:
    seed: int
    emergency_gap_m: float = 10.0
    emergency_ttc_sec: float = 2.0
    overtake_lead_gap_m: float = 30.0
    overtake_speed_advantage_mps: float = 3.0
    minimum_lane_front_gap_m: float = 15.0
    minimum_lane_rear_gap_m: float = 10.0
    accelerate_clear_gap_m: float = 40.0
    cruise_target_speed_mps: float = 25.0
    cruise_deadband_mps: float = 1.0
    maximum_lane_rank: int = 3

    def __post_init__(self) -> None:
        require_uint32("seed", self.seed)
        for name in (
            "emergency_gap_m",
            "emergency_ttc_sec",
            "overtake_lead_gap_m",
            "overtake_speed_advantage_mps",
            "minimum_lane_front_gap_m",
            "minimum_lane_rear_gap_m",
            "accelerate_clear_gap_m",
            "cruise_target_speed_mps",
            "cruise_deadband_mps",
        ):
            require_positive_float(name, getattr(self, name))
        if self.minimum_lane_front_gap_m <= self.emergency_gap_m:
            raise ValueError("Lane front gap must exceed the emergency gap.")
        if self.accelerate_clear_gap_m <= self.overtake_lead_gap_m:
            raise ValueError("Acceleration clearance must exceed the overtake gap.")
        if (
            isinstance(self.maximum_lane_rank, bool)
            or not isinstance(self.maximum_lane_rank, int)
            or self.maximum_lane_rank < 1
        ):
            raise ValueError("maximum_lane_rank must be a positive integer.")


@dataclass(frozen=True)
class OraclePolicyMetadata:
    policy_id: str
    role: str
    claim_scope: str
    uses_case_metadata: bool
    uses_future_events: bool
    competing_agent: bool = field(default=False, init=False)


@dataclass(frozen=True)
class OracleDecision:
    action_id: int
    semantic_label: IntentLabel
    reason_code: str
    decision_index: int
    policy_id: str

    def __post_init__(self) -> None:
        if self.semantic_label not in _ACTION_BY_INTENT:
            raise ValueError("Oracle decision requires a concrete semantic label.")
        if _ACTION_BY_INTENT[self.semantic_label] != self.action_id:
            raise ValueError("Oracle action and semantic label do not match.")
        require_nonnegative_int("decision_index", self.decision_index)
        require_text("policy_id", self.policy_id)
        require_text("reason_code", self.reason_code)


@dataclass(frozen=True)
class PrivilegedEvent:
    event_id: str
    decision_index: int
    action_id: int
    semantic_label: IntentLabel

    def __post_init__(self) -> None:
        require_text("event_id", self.event_id)
        require_nonnegative_int("decision_index", self.decision_index)
        if self.semantic_label in {IntentLabel.AMBIGUOUS, IntentLabel.NONE}:
            raise ValueError("Privileged events cannot use ambiguous semantic labels.")
        if _ACTION_BY_INTENT.get(self.semantic_label) != self.action_id:
            raise ValueError("Privileged event action and semantic label do not match.")


@dataclass(frozen=True)
class PrivilegedEventPlan:
    events: tuple[PrivilegedEvent, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.events, tuple) or not self.events:
            raise ValueError("Privileged event plan must be a non-empty tuple.")
        if not all(isinstance(item, PrivilegedEvent) for item in self.events):
            raise ValueError("Privileged event plan contains an invalid event.")
        indices = tuple(item.decision_index for item in self.events)
        if any(left >= right for left, right in zip(indices, indices[1:])):
            raise ValueError("Privileged events must be strictly increasing.")
        identifiers = tuple(item.event_id for item in self.events)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Privileged event identifiers must be unique.")


@dataclass(frozen=True)
class PrivilegedReferencePlan:
    policy_id: str
    initial_decision: OracleDecision
    events: tuple[PrivilegedEvent, ...]
    complete: bool = field(default=True, init=False)
    uses_privileged_events: bool = field(default=True, init=False)
    competing_agent: bool = field(default=False, init=False)


class ObservableStateOracle:
    def __init__(self, config: ObservableOracleConfig) -> None:
        if not isinstance(config, ObservableOracleConfig):
            raise ValueError("Observable oracle requires explicit typed config.")
        self.config = config
        self.metadata = OraclePolicyMetadata(
            policy_id=_policy_id("observable_state_oracle_v1", config),
            role="observable_validation_oracle",
            claim_scope="mechanical_solvability_reference_only",
            uses_case_metadata=False,
            uses_future_events=False,
        )

    def decide(self, snapshot: Mapping[str, object]) -> OracleDecision:
        state = parse_snapshot(snapshot)
        lead = nearest_front(state, state.ego_lane_rank)
        lead_gap = None if lead is None else lead.x_m - state.ego_x_m
        lead_ttc = front_ttc(state, lead)

        if lead_gap is not None and (
            lead_gap <= self.config.emergency_gap_m
            or (lead_ttc is not None and lead_ttc <= self.config.emergency_ttc_sec)
        ):
            return self._decision(state, IntentLabel.SLOWER, "emergency_headway")

        pressured = bool(
            lead is not None
            and lead_gap is not None
            and lead_gap <= self.config.overtake_lead_gap_m
            and state.ego_speed_mps - lead.speed_mps
            >= self.config.overtake_speed_advantage_mps
        )
        if pressured:
            safe_directions = tuple(
                offset
                for offset in (-1, 1)
                if self._lane_is_safe(state, state.ego_lane_rank + offset)
            )
            if safe_directions:
                offset = self._select_direction(state, safe_directions)
                label = IntentLabel.LEFT if offset < 0 else IntentLabel.RIGHT
                return self._decision(state, label, "safe_adjacent_opening")

        clear_ahead = lead_gap is None or lead_gap >= self.config.accelerate_clear_gap_m
        below_target = (
            state.ego_speed_mps
            < self.config.cruise_target_speed_mps - self.config.cruise_deadband_mps
        )
        if clear_ahead and below_target:
            return self._decision(state, IntentLabel.FASTER, "clear_road_below_target")
        return self._decision(state, IntentLabel.IDLE, "bounded_hold")

    def _lane_is_safe(self, state: ObservedState, lane_rank: int) -> bool:
        if lane_rank < 0 or lane_rank > self.config.maximum_lane_rank:
            return False
        front = nearest_front(state, lane_rank)
        rear = nearest_rear(state, lane_rank)
        front_gap = math.inf if front is None else front.x_m - state.ego_x_m
        rear_gap = math.inf if rear is None else state.ego_x_m - rear.x_m
        return bool(
            front_gap >= self.config.minimum_lane_front_gap_m
            and rear_gap >= self.config.minimum_lane_rear_gap_m
        )

    def _select_direction(
        self,
        state: ObservedState,
        directions: tuple[int, ...],
    ) -> int:
        if len(directions) == 1:
            return directions[0]
        selector = (self.config.seed + state.decision_index) % len(directions)
        return directions[selector]

    def _decision(
        self,
        state: ObservedState,
        label: IntentLabel,
        reason: str,
    ) -> OracleDecision:
        return OracleDecision(
            action_id=_ACTION_BY_INTENT[label],
            semantic_label=label,
            reason_code=reason,
            decision_index=state.decision_index,
            policy_id=self.metadata.policy_id,
        )


class PrivilegedEventOracle:
    def __init__(self, config: ObservableOracleConfig) -> None:
        self._observable = ObservableStateOracle(config)
        self.metadata = OraclePolicyMetadata(
            policy_id=_policy_id("privileged_event_oracle_v1", config),
            role="privileged_reference_oracle",
            claim_scope="reference_trajectory_only",
            uses_case_metadata=False,
            uses_future_events=True,
        )

    def decide(
        self,
        snapshot: Mapping[str, object],
        event_plan: PrivilegedEventPlan,
    ) -> PrivilegedReferencePlan:
        if not isinstance(event_plan, PrivilegedEventPlan):
            raise ValueError("Privileged oracle requires a typed event plan.")
        observed = self._observable.decide(snapshot)
        if event_plan.events[0].decision_index <= observed.decision_index:
            raise ValueError("Privileged future events must follow the snapshot.")
        initial = OracleDecision(
            action_id=observed.action_id,
            semantic_label=observed.semantic_label,
            reason_code=observed.reason_code,
            decision_index=observed.decision_index,
            policy_id=self.metadata.policy_id,
        )
        return PrivilegedReferencePlan(
            policy_id=self.metadata.policy_id,
            initial_decision=initial,
            events=event_plan.events,
        )


def _policy_id(prefix: str, config: ObservableOracleConfig) -> str:
    return f"{prefix}:{document_sha256(asdict(config)).removeprefix('sha256:')[:16]}"


__all__ = [
    "ObservableOracleConfig",
    "ObservableStateOracle",
    "OracleDecision",
    "OraclePolicyMetadata",
    "PrivilegedEvent",
    "PrivilegedEventOracle",
    "PrivilegedEventPlan",
    "PrivilegedReferencePlan",
]
