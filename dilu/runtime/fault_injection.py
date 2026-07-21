from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import io
from pathlib import Path
from typing import Any

from .protocol_locks import document_sha256


MANDATORY_BRANCH_IDS = (
    "strict_valid_action",
    "recoverable_rejected_strict",
    "invalid_response_fallback",
    "empty_response_fallback",
    "generation_timeout_fallback",
    "unavailable_action_fallback",
    "fixed_idle_fallback",
    "lane_shield_override",
    "longitudinal_shield_override",
    "flow_shield_override",
    "transport_profile_drift",
    "trace_write_failure",
)
FAULT_INJECTION_FIELDS = (
    "branch_id",
    "component",
    "expected_outcome",
    "observed_outcome",
    "error_class",
    "attempt_count",
    "attempt_ids",
    "syntax_status",
    "action_available",
    "fallback_action_id",
    "final_action_id",
    "shield_stage_order",
    "applied_shield_stage",
    "shield_reason",
    "fail_fast",
    "passed",
    "evidence_sha256",
)


@dataclass(frozen=True)
class FaultInjectionRecord:
    branch_id: str
    component: str
    expected_outcome: str
    observed_outcome: str
    error_class: str | None = None
    attempt_ids: tuple[str, ...] = ()
    syntax_status: str | None = None
    action_available: str | None = None
    fallback_action_id: int | None = None
    final_action_id: int | None = None
    shield_stage_order: tuple[str, ...] = ()
    applied_shield_stage: str | None = None
    shield_reason: str | None = None
    fail_fast: bool = False
    passed: bool = True
    evidence_sha256: str = ""

    def __post_init__(self) -> None:
        for name in (
            "branch_id",
            "component",
            "expected_outcome",
            "observed_outcome",
        ):
            _require_text(name, getattr(self, name))
        for name in (
            "error_class",
            "syntax_status",
            "action_available",
            "applied_shield_stage",
            "shield_reason",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        for name in ("fallback_action_id", "final_action_id"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value not in range(5)
            ):
                raise ValueError(f"{name} must be a canonical action ID.")
        if not isinstance(self.attempt_ids, tuple) or len(self.attempt_ids) != len(
            set(self.attempt_ids)
        ):
            raise ValueError("attempt_ids must be an immutable unique tuple.")
        if not isinstance(self.shield_stage_order, tuple):
            raise ValueError("shield_stage_order must be an immutable tuple.")
        for value in (*self.attempt_ids, *self.shield_stage_order):
            _require_text("sequence value", value)
        if not isinstance(self.fail_fast, bool) or not isinstance(self.passed, bool):
            raise ValueError("Fault fixture flags must be booleans.")
        expected_pass = self.expected_outcome == self.observed_outcome
        if self.passed is not expected_pass:
            raise ValueError("Fault fixture pass flag disagrees with its outcome.")
        expected_hash = document_sha256(self._evidence_body())
        if self.evidence_sha256:
            if self.evidence_sha256 != expected_hash:
                raise ValueError("Fault fixture evidence hash did not verify.")
        else:
            object.__setattr__(self, "evidence_sha256", expected_hash)

    @property
    def attempt_count(self) -> int:
        return len(self.attempt_ids)

    def with_observed_outcome(self, value: str) -> "FaultInjectionRecord":
        return replace(
            self,
            observed_outcome=value,
            passed=value == self.expected_outcome,
            evidence_sha256="",
        )

    def to_csv_row(self) -> dict[str, str | int]:
        return {
            "branch_id": self.branch_id,
            "component": self.component,
            "expected_outcome": self.expected_outcome,
            "observed_outcome": self.observed_outcome,
            "error_class": self.error_class or "",
            "attempt_count": self.attempt_count,
            "attempt_ids": "|".join(self.attempt_ids),
            "syntax_status": self.syntax_status or "",
            "action_available": self.action_available or "",
            "fallback_action_id": _optional_int(self.fallback_action_id),
            "final_action_id": _optional_int(self.final_action_id),
            "shield_stage_order": "|".join(self.shield_stage_order),
            "applied_shield_stage": self.applied_shield_stage or "",
            "shield_reason": self.shield_reason or "",
            "fail_fast": _bool_text(self.fail_fast),
            "passed": _bool_text(self.passed),
            "evidence_sha256": self.evidence_sha256,
        }

    def _evidence_body(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "component": self.component,
            "expected_outcome": self.expected_outcome,
            "observed_outcome": self.observed_outcome,
            "error_class": self.error_class,
            "attempt_ids": list(self.attempt_ids),
            "syntax_status": self.syntax_status,
            "action_available": self.action_available,
            "fallback_action_id": self.fallback_action_id,
            "final_action_id": self.final_action_id,
            "shield_stage_order": list(self.shield_stage_order),
            "applied_shield_stage": self.applied_shield_stage,
            "shield_reason": self.shield_reason,
            "fail_fast": self.fail_fast,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class FaultInjectionAudit:
    rows: tuple[FaultInjectionRecord, ...]
    external_model_calls: int = 0
    simulator_episodes: int = 0

    def __post_init__(self) -> None:
        if self.external_model_calls != 0 or self.simulator_episodes != 0:
            raise ValueError("S1F cannot use external models or simulator episodes.")
        validate_fault_injection_rows(self.rows)

    @property
    def status(self) -> str:
        return "passed"


def build_fault_injection_audit() -> FaultInjectionAudit:
    from ._fault_injection_fixtures import build_fault_injection_records

    return FaultInjectionAudit(rows=build_fault_injection_records())


def validate_fault_injection_rows(
    rows: tuple[FaultInjectionRecord, ...],
) -> None:
    if not isinstance(rows, tuple) or not all(
        isinstance(row, FaultInjectionRecord) for row in rows
    ):
        raise ValueError("Fault audit rows must be an immutable typed tuple.")
    observed = tuple(row.branch_id for row in rows)
    if observed != MANDATORY_BRANCH_IDS:
        raise ValueError("Fault audit does not match the mandatory branch set.")
    failed = [row.branch_id for row in rows if not row.passed]
    if failed:
        raise ValueError(f"Fault audit contains a failed fixture: {', '.join(failed)}")


def render_fault_injection_csv(audit: FaultInjectionAudit) -> str:
    if not isinstance(audit, FaultInjectionAudit):
        raise ValueError("audit must be a FaultInjectionAudit.")
    validate_fault_injection_rows(audit.rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=FAULT_INJECTION_FIELDS,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(row.to_csv_row() for row in audit.rows)
    return stream.getvalue()


def write_fault_injection_audit(
    audit: FaultInjectionAudit,
    path: Path,
) -> Path:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Fault audit already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Fault audit temporary file already exists: {temporary}")
    temporary.write_text(
        render_fault_injection_csv(audit),
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(target)
    return target


def _optional_int(value: int | None) -> str | int:
    return "" if value is None else value


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


__all__ = [
    "FAULT_INJECTION_FIELDS",
    "MANDATORY_BRANCH_IDS",
    "FaultInjectionAudit",
    "FaultInjectionRecord",
    "build_fault_injection_audit",
    "render_fault_injection_csv",
    "validate_fault_injection_rows",
    "write_fault_injection_audit",
]
