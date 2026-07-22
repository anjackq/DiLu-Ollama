from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class EventTrajectoryRecord:
    event_id: str
    applied_step: int
    event_json: str

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "applied_step": self.applied_step,
            "event": json.loads(self.event_json),
        }


@dataclass(frozen=True)
class ActionEventStep:
    step_index: int
    proposed_action_id: int | None
    executed_action_id: int
    execution_mode: str
    events: tuple[EventTrajectoryRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "proposed_action_id": self.proposed_action_id,
            "executed_action_id": self.executed_action_id,
            "execution_mode": self.execution_mode,
            "events": [item.to_dict() for item in self.events],
        }


@dataclass(frozen=True)
class OraclePolicyProtocolTrace:
    case_id: str
    policy_id: str
    execution_mode: str
    steps: tuple[ActionEventStep, ...]
    event_ids: tuple[str, ...]
    terminal_safe: bool
    error: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "policy_id": self.policy_id,
            "execution_mode": self.execution_mode,
            "steps": [step.to_dict() for step in self.steps],
            "event_ids": list(self.event_ids),
            "terminal_safe": self.terminal_safe,
            "error": self.error,
        }


class OraclePolicyProtocolAdapter:
    """Collect immutable action and event evidence for non-LLM validation runs."""

    def __init__(
        self,
        *,
        case_id: str,
        policy_id: str,
        execution_mode: str,
    ) -> None:
        _require_text("case_id", case_id)
        _require_text("policy_id", policy_id)
        _require_execution_mode(execution_mode)
        self._case_id = case_id
        self._policy_id = policy_id
        self._execution_mode = execution_mode
        self._steps: list[ActionEventStep] = []
        self._event_ids: list[str] = []
        self._finalized = False

    def record_step(
        self,
        *,
        step_index: int,
        proposed_action_id: int | None,
        executed_action_id: int,
        execution_mode: str,
        event_records: Sequence[Mapping[str, object]],
        event_ids: Sequence[str],
    ) -> None:
        if self._finalized:
            raise ValueError("Protocol trace is already finalized.")
        if (
            isinstance(step_index, bool)
            or not isinstance(step_index, int)
            or step_index < 1
        ):
            raise ValueError("step_index must be a positive integer.")
        if self._steps and step_index != self._steps[-1].step_index + 1:
            raise ValueError("Protocol steps must be contiguous and increasing.")
        _require_action("proposed_action_id", proposed_action_id, optional=True)
        _require_action("executed_action_id", executed_action_id, optional=False)
        _require_execution_mode(execution_mode)
        if execution_mode != self._execution_mode:
            raise ValueError("Execution mode drifted within the protocol trace.")

        normalized_ids = tuple(str(item) for item in event_ids)
        records = tuple(
            _event_record(item, applied_step=step_index) for item in event_records
        )
        record_ids = tuple(record.event_id for record in records)
        if record_ids != normalized_ids:
            raise ValueError("Event IDs do not match the complete event records.")
        if set(record_ids) & set(self._event_ids):
            raise ValueError("An event was recorded more than once in an episode.")
        self._event_ids.extend(record_ids)
        self._steps.append(
            ActionEventStep(
                step_index=step_index,
                proposed_action_id=proposed_action_id,
                executed_action_id=executed_action_id,
                execution_mode=execution_mode,
                events=records,
            )
        )

    def finalize(
        self,
        *,
        terminal_safe: bool,
        error: str | None,
    ) -> OraclePolicyProtocolTrace:
        if self._finalized:
            raise ValueError("Protocol trace is already finalized.")
        if not isinstance(terminal_safe, bool):
            raise ValueError("terminal_safe must be a boolean.")
        if error is not None:
            _require_text("error", error)
        self._finalized = True
        return OraclePolicyProtocolTrace(
            case_id=self._case_id,
            policy_id=self._policy_id,
            execution_mode=self._execution_mode,
            steps=tuple(self._steps),
            event_ids=tuple(self._event_ids),
            terminal_safe=terminal_safe,
            error=error,
        )


def _event_record(
    value: Mapping[str, object],
    *,
    applied_step: int,
) -> EventTrajectoryRecord:
    if not isinstance(value, Mapping):
        raise ValueError("Event record must be a mapping.")
    event_id = value.get("id", value.get("event_id"))
    _require_text("event_id", event_id)
    try:
        event_json = json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Event record must be canonical JSON evidence.") from error
    return EventTrajectoryRecord(
        event_id=event_id,
        applied_step=applied_step,
        event_json=event_json,
    )


def _require_action(name: str, value: object, *, optional: bool) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value not in range(5):
        raise ValueError(f"{name} must use canonical action ID 0-4.")


def _require_execution_mode(value: object) -> None:
    if value not in {"shielded", "unshielded_operational"}:
        raise ValueError("Execution mode is not a frozen Stress V3 mode.")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


__all__ = [
    "ActionEventStep",
    "EventTrajectoryRecord",
    "OraclePolicyProtocolAdapter",
    "OraclePolicyProtocolTrace",
]
