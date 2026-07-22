from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

from ._predicate_support import (
    benchmark_failure_reason,
    env_lane_rank,
    env_x,
    is_stress_v3_case,
    optional_action,
    passed_target_ids,
    policy_frequency,
    require_nonnegative_float,
    require_nonnegative_int,
    require_text,
    shield_overridden,
    validate_optional_action,
    validate_unique_texts,
)


@dataclass(frozen=True)
class StressV3PredicateSpec:
    target_lane_rank: int | None = None
    target_vehicle_id: str | None = None
    required_event_ids: tuple[str, ...] = ()
    opportunity_start_step: int | None = None
    opportunity_end_step: int | None = None
    recovery_order: tuple[str, ...] = ()
    min_progress_m: float = 0.0
    passive_trap: bool = False
    pass_margin_m: float = 0.0

    def __post_init__(self) -> None:
        if self.target_lane_rank is not None:
            require_nonnegative_int("target_lane_rank", self.target_lane_rank)
        if self.target_vehicle_id is not None:
            require_text("target_vehicle_id", self.target_vehicle_id)
        validate_unique_texts("required_event_ids", self.required_event_ids)
        validate_unique_texts("recovery_order", self.recovery_order)
        if self.recovery_order and len(self.recovery_order) != 4:
            raise ValueError("Recovery ordering requires four distinct markers.")
        start = self.opportunity_start_step
        end = self.opportunity_end_step
        if (start is None) != (end is None):
            raise ValueError("Opportunity window requires both start and end steps.")
        if start is not None and end is not None:
            require_nonnegative_int("opportunity_start_step", start)
            require_nonnegative_int("opportunity_end_step", end)
            if end < start:
                raise ValueError("Opportunity window end precedes its start.")
        require_nonnegative_float("min_progress_m", self.min_progress_m)
        require_nonnegative_float("pass_margin_m", self.pass_margin_m)
        if not isinstance(self.passive_trap, bool):
            raise ValueError("passive_trap must be a boolean.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "StressV3PredicateSpec":
        if not isinstance(value, Mapping):
            raise ValueError("Stress V3 predicate must be a mapping.")
        allowed = {
            "target_lane_rank",
            "target_vehicle_id",
            "required_event_ids",
            "opportunity_start_step",
            "opportunity_end_step",
            "recovery_order",
            "min_progress_m",
            "passive_trap",
            "pass_margin_m",
        }
        if set(value) - allowed:
            raise ValueError("Stress V3 predicate fields drifted.")
        return cls(
            target_lane_rank=value.get("target_lane_rank"),
            target_vehicle_id=value.get("target_vehicle_id"),
            required_event_ids=tuple(value.get("required_event_ids") or ()),
            opportunity_start_step=value.get("opportunity_start_step"),
            opportunity_end_step=value.get("opportunity_end_step"),
            recovery_order=tuple(value.get("recovery_order") or ()),
            min_progress_m=float(value.get("min_progress_m", 0.0)),
            passive_trap=value.get("passive_trap", False),
            pass_margin_m=float(value.get("pass_margin_m", 0.0)),
        )


@dataclass(frozen=True)
class TemporalStepEvidence:
    step_index: int
    executed_lane_from: int | None = None
    executed_lane_to: int | None = None
    passed_vehicle_ids: tuple[str, ...] = ()
    applied_event_ids: tuple[str, ...] = ()
    marker_ids: tuple[str, ...] = ()
    progress_m: float = 0.0
    proposed_action_id: int | None = None
    parsed_action_id: int | None = None
    final_action_id: int | None = None
    executed_action_id: int | None = None
    fallback_used: bool = False
    shield_overridden: bool = False
    crashed: bool = False

    def __post_init__(self) -> None:
        require_nonnegative_int("step_index", self.step_index)
        lane_values = (self.executed_lane_from, self.executed_lane_to)
        if (lane_values[0] is None) != (lane_values[1] is None):
            raise ValueError("Executed transition requires both lane ranks.")
        for value in lane_values:
            if value is not None:
                require_nonnegative_int("executed lane rank", value)
        if lane_values[0] is not None and lane_values[0] == lane_values[1]:
            raise ValueError("Executed transition must change lane rank.")
        for name in ("passed_vehicle_ids", "applied_event_ids", "marker_ids"):
            validate_unique_texts(name, getattr(self, name))
        require_nonnegative_float("progress_m", self.progress_m)
        for name in (
            "proposed_action_id",
            "parsed_action_id",
            "final_action_id",
            "executed_action_id",
        ):
            validate_optional_action(name, getattr(self, name))
        for name in ("fallback_used", "shield_overridden", "crashed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")


@dataclass(frozen=True)
class TemporalEvidenceLedger:
    steps: tuple[TemporalStepEvidence, ...] = ()

    def append(self, evidence: TemporalStepEvidence) -> "TemporalEvidenceLedger":
        if not isinstance(evidence, TemporalStepEvidence):
            raise ValueError("Ledger accepts TemporalStepEvidence values only.")
        if self.steps and evidence.step_index < self.steps[-1].step_index:
            raise ValueError("Temporal evidence steps must be nondecreasing.")
        return replace(self, steps=(*self.steps, evidence))


@dataclass(frozen=True)
class StressV3PredicateResult:
    target_transition_satisfied: bool
    target_pass_satisfied: bool
    opportunity_satisfied: bool
    required_events_satisfied: bool
    recovery_order_satisfied: bool
    progress_satisfied: bool
    passive_trap_escaped: bool
    passive_trap_failed: bool
    crashed: bool
    task_completed: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "target_transition_satisfied": self.target_transition_satisfied,
            "target_pass_satisfied": self.target_pass_satisfied,
            "opportunity_satisfied": self.opportunity_satisfied,
            "required_events_satisfied": self.required_events_satisfied,
            "recovery_order_satisfied": self.recovery_order_satisfied,
            "progress_satisfied": self.progress_satisfied,
            "passive_trap_escaped": self.passive_trap_escaped,
            "passive_trap_failed": self.passive_trap_failed,
            "crashed": self.crashed,
            "task_completed": self.task_completed,
        }


class StressV3EpisodeEvaluator:
    def __init__(
        self,
        case: Mapping[str, object] | None = None,
        env: object | None = None,
        scenario_spec_metadata: Mapping[str, object] | None = None,
        *,
        spec: StressV3PredicateSpec | None = None,
    ) -> None:
        del scenario_spec_metadata
        if spec is None:
            if not is_stress_v3_case(case):
                raise ValueError("Stress V3 evaluator requires an explicit V3 case.")
            v3 = case["stress_v3"]
            spec = StressV3PredicateSpec.from_mapping(v3.get("predicate") or {})
        self.spec = spec
        self.ledger = TemporalEvidenceLedger()
        self.case = dict(case or {})
        self.case_id = str(self.case.get("case_id") or "stress_v3_fixture")
        self.category = str(self.case.get("category") or "stress_v3")
        self.instruction = str(self.case.get("instruction") or "")
        self.time_limit_sec = float(self.case.get("time_limit_sec") or 1.0)
        self.max_steps = max(
            1, int(math.ceil(self.time_limit_sec * policy_frequency(env)))
        )
        self._initial_lane_rank = env_lane_rank(env)
        self._previous_lane_rank = self._initial_lane_rank
        self._initial_x = env_x(env) or 0.0
        self._crashed = False

    @classmethod
    def from_spec(cls, spec: StressV3PredicateSpec) -> "StressV3EpisodeEvaluator":
        if not isinstance(spec, StressV3PredicateSpec):
            raise ValueError("spec must be a StressV3PredicateSpec.")
        return cls(spec=spec)

    def record_step(self, evidence: TemporalStepEvidence) -> None:
        self.ledger = self.ledger.append(evidence)
        self._crashed = self._crashed or evidence.crashed

    def evaluate(self) -> StressV3PredicateResult:
        steps = self.ledger.steps
        transition_steps = tuple(
            item.step_index
            for item in steps
            if item.executed_lane_to == self.spec.target_lane_rank
            and item.executed_lane_from is not None
        )
        target_transition = (
            True if self.spec.target_lane_rank is None else bool(transition_steps)
        )
        passed = {vehicle for item in steps for vehicle in item.passed_vehicle_ids}
        target_pass = (
            True
            if self.spec.target_vehicle_id is None
            else self.spec.target_vehicle_id in passed
        )
        opportunity = self._opportunity_satisfied(transition_steps)
        events = {event for item in steps for event in item.applied_event_ids}
        required_events = set(self.spec.required_event_ids).issubset(events)
        recovery_order = self._recovery_order_satisfied()
        max_progress = max((item.progress_m for item in steps), default=0.0)
        progress = max_progress >= self.spec.min_progress_m
        any_transition = any(item.executed_lane_from is not None for item in steps)
        passive_escape = (
            True
            if not self.spec.passive_trap
            else any_transition or max_progress >= max(self.spec.min_progress_m, 1e-9)
        )
        passive_failed = self.spec.passive_trap and not passive_escape
        completed = all(
            (
                target_transition,
                target_pass,
                opportunity,
                required_events,
                recovery_order,
                progress,
                not passive_failed,
                not self._crashed,
            )
        )
        return StressV3PredicateResult(
            target_transition_satisfied=target_transition,
            target_pass_satisfied=target_pass,
            opportunity_satisfied=opportunity,
            required_events_satisfied=required_events,
            recovery_order_satisfied=recovery_order,
            progress_satisfied=progress,
            passive_trap_escaped=passive_escape,
            passive_trap_failed=passive_failed,
            crashed=self._crashed,
            task_completed=completed,
        )

    def update(
        self,
        env: object,
        step_idx: int,
        step_metrics: Mapping[str, object],
        crashed: bool,
        info: Mapping[str, object] | None = None,
        action_context: Mapping[str, object] | None = None,
    ) -> None:
        del step_metrics, info
        context = dict(action_context or {})
        lane_rank = env_lane_rank(env)
        transition_from = None
        transition_to = None
        if (
            lane_rank is not None
            and self._previous_lane_rank is not None
            and lane_rank != self._previous_lane_rank
        ):
            transition_from = self._previous_lane_rank
            transition_to = lane_rank
        self._previous_lane_rank = lane_rank
        self.record_step(
            TemporalStepEvidence(
                step_index=step_idx,
                executed_lane_from=transition_from,
                executed_lane_to=transition_to,
                passed_vehicle_ids=passed_target_ids(
                    env,
                    self.spec.target_vehicle_id,
                    self.spec.pass_margin_m,
                ),
                applied_event_ids=tuple(context.get("benchmark_event_ids") or ()),
                marker_ids=tuple(context.get("stress_v3_marker_ids") or ()),
                progress_m=max((env_x(env) or 0.0) - self._initial_x, 0.0),
                proposed_action_id=optional_action(
                    context.get(
                        "shield_proposed_action_id",
                        context.get("model_action_id"),
                    )
                ),
                parsed_action_id=optional_action(context.get("parsed_action_id")),
                final_action_id=optional_action(
                    context.get(
                        "shield_final_action_id",
                        context.get(
                            "final_action_id",
                            context.get("shield_executed_action_id"),
                        ),
                    )
                ),
                executed_action_id=optional_action(
                    context.get(
                        "shield_executed_action_id",
                        context.get("executed_action_id"),
                    )
                ),
                fallback_used=bool(
                    context.get("fallback_used", False)
                    or context.get("fallback_reason")
                ),
                shield_overridden=shield_overridden(context),
                crashed=bool(crashed),
            )
        )

    def finalize(self, crashed: bool, episode_stop_reason: str) -> dict[str, object]:
        self._crashed = self._crashed or bool(crashed)
        result = self.evaluate()
        completed = result.task_completed
        failure_reason = benchmark_failure_reason(
            completed=completed,
            crashed=result.crashed,
            episode_stop_reason=episode_stop_reason,
        )
        return {
            "case_id": self.case_id,
            "instruction": self.instruction,
            "category": self.category,
            "scenario_family": "highway",
            "tags": list(self.case.get("tags") or []),
            "difficulty": str(self.case.get("difficulty") or "hard"),
            "case_group": str(self.case.get("case_group") or self.category),
            "time_limit_sec": self.time_limit_sec,
            "benchmark_success_criteria": {"type": "stress_v3_causal_predicate"},
            "benchmark_criteria_status": result.to_dict(),
            "benchmark_event_ids_applied": sorted(
                {
                    event
                    for item in self.ledger.steps
                    for event in item.applied_event_ids
                }
            ),
            "benchmark_passive_trap_failed": result.passive_trap_failed,
            "benchmark_failure_reason": failure_reason,
            "benchmark_max_progress_m": max(
                (item.progress_m for item in self.ledger.steps), default=0.0
            ),
            "task_completed": completed,
            "completion_rate": 1.0 if completed else 0.0,
            "overall_score": 1.0 if completed else 0.0,
            "driving_score": 1.0 if completed else 0.0,
        }

    def _opportunity_satisfied(self, transition_steps: tuple[int, ...]) -> bool:
        start = self.spec.opportunity_start_step
        end = self.spec.opportunity_end_step
        if start is None or end is None:
            return True
        return any(start <= step <= end for step in transition_steps)

    def _recovery_order_satisfied(self) -> bool:
        if not self.spec.recovery_order:
            return True
        first_steps: dict[str, int] = {}
        for item in self.ledger.steps:
            for marker in item.marker_ids:
                first_steps.setdefault(marker, item.step_index)
        if not all(marker in first_steps for marker in self.spec.recovery_order):
            return False
        observed = tuple(first_steps[marker] for marker in self.spec.recovery_order)
        return all(left < right for left, right in zip(observed, observed[1:]))


__all__ = [
    "StressV3EpisodeEvaluator",
    "StressV3PredicateResult",
    "StressV3PredicateSpec",
    "TemporalEvidenceLedger",
    "TemporalStepEvidence",
    "is_stress_v3_case",
]
