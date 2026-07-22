from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


CANDIDATE_POLICY_ROLES = (
    "observable_oracle",
    "privileged_oracle",
    "adversarial_shortcut",
)
PARTITION_ORDER = (
    "development",
    "heldout_nuisance",
    "mirrored",
    "heldout_event",
)
FROZEN_CANDIDATE_GATE_ORDER = (
    "evidence_complete",
    "mechanical_replay_valid",
    "privileged_oracle_complete",
    "observable_oracle_complete",
    "observable_intent_pair_correct",
    "candidate_shortcut_rejected",
    "terminal_safety",
)


@dataclass(frozen=True)
class CandidateValidationWorkItem:
    work_id: str
    pair_id: str
    case_id: str
    member: str
    category: str
    coverage_partition: str
    coverage_role: str
    policy_role: str
    policy_id: str
    template_shortcut_policy_id: str
    execution_mode: str

    def __post_init__(self) -> None:
        if self.execution_mode != "unshielded_operational":
            raise ValueError(
                "Candidate validation execution mode must remain unshielded."
            )

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class CandidateValidationOutcome:
    work_id: str
    completed: bool
    intent_correct: bool
    replay_valid: bool
    terminal_safe: bool
    evidence_complete: bool
    error: str | None = None

    def __post_init__(self) -> None:
        _require_text("work_id", self.work_id)
        for name in (
            "completed",
            "intent_correct",
            "replay_valid",
            "terminal_safe",
            "evidence_complete",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.error is not None:
            _require_text("error", self.error)

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class CandidatePairAudit:
    pair_id: str
    category: str
    coverage_partition: str
    coverage_role: str
    gate_results: tuple[tuple[str, bool], ...]
    passed: bool
    selection_status: str
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "pair_id": self.pair_id,
            "category": self.category,
            "coverage_partition": self.coverage_partition,
            "coverage_role": self.coverage_role,
            "gate_results": [
                {"gate": gate, "passed": passed} for gate, passed in self.gate_results
            ],
            "passed": self.passed,
            "selection_status": self.selection_status,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class CandidateSelectionResult:
    valid: bool
    selected_pair_ids: tuple[str, ...]
    development_pair_ids: tuple[str, ...]
    provisional_test_pair_ids: tuple[str, ...]
    pair_audits: tuple[CandidatePairAudit, ...]
    suite_failures: tuple[str, ...]
    observable_completion_overall: float
    observable_completion_by_category: Mapping[str, float]
    candidate_episode_count: int = 720

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observable_completion_by_category",
            MappingProxyType(dict(self.observable_completion_by_category)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "stress_v3_candidate_selection_v1",
            "valid": self.valid,
            "candidate_episode_count": self.candidate_episode_count,
            "selected_pair_ids": list(self.selected_pair_ids),
            "development_pair_ids": list(self.development_pair_ids),
            "provisional_test_pair_ids": list(self.provisional_test_pair_ids),
            "pair_audits": [item.to_dict() for item in self.pair_audits],
            "suite_failures": list(self.suite_failures),
            "observable_completion_overall": self.observable_completion_overall,
            "observable_completion_by_category": dict(
                self.observable_completion_by_category
            ),
        }


@dataclass(frozen=True)
class ShortcutPolicySpec:
    policy_id: str
    execution_mode: str
    is_fixed_policy: bool

    def __post_init__(self) -> None:
        _require_text("policy_id", self.policy_id)
        if self.execution_mode not in {"shielded", "unshielded_operational"}:
            raise ValueError("Shortcut execution mode is not frozen.")


FIXED_SHORTCUT_POLICY_SPECS = tuple(
    ShortcutPolicySpec(
        policy_id=policy_id,
        execution_mode=execution_mode,
        is_fixed_policy=True,
    )
    for policy_id in (
        "always_left",
        "always_idle",
        "always_right",
        "always_faster",
        "always_slower",
    )
    for execution_mode in ("unshielded_operational", "shielded")
)
DIAGNOSTIC_SHORTCUT_POLICY_SPECS = (
    ShortcutPolicySpec("random_seeded", "unshielded_operational", False),
    ShortcutPolicySpec("observation_only_rule", "unshielded_operational", False),
    ShortcutPolicySpec("idm_mobil", "unshielded_operational", False),
)
SHORTCUT_POLICY_SPECS = (
    *FIXED_SHORTCUT_POLICY_SPECS,
    *DIAGNOSTIC_SHORTCUT_POLICY_SPECS,
)


@dataclass(frozen=True)
class ShortcutMatrixWorkItem:
    work_id: str
    pair_id: str
    case_id: str
    member: str
    category: str
    policy_id: str
    execution_mode: str
    is_fixed_policy: bool
    selected_pair_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "work_id": self.work_id,
            "pair_id": self.pair_id,
            "case_id": self.case_id,
            "member": self.member,
            "category": self.category,
            "policy_id": self.policy_id,
            "execution_mode": self.execution_mode,
            "is_fixed_policy": self.is_fixed_policy,
            "selected_pair_ids": list(self.selected_pair_ids),
        }


@dataclass(frozen=True)
class ShortcutMatrixOutcome:
    work_id: str
    completed: bool
    intent_correct: bool
    evidence_complete: bool
    error: str | None = None

    def __post_init__(self) -> None:
        _require_text("work_id", self.work_id)
        for name in ("completed", "intent_correct", "evidence_complete"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.error is not None:
            _require_text("error", self.error)

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class ShortcutPolicyAudit:
    policy_id: str
    execution_mode: str
    is_fixed_policy: bool
    completion_overall: float
    completion_by_category: Mapping[str, float]
    pair_completion_violations: tuple[str, ...]
    pair_intent_correct_violations: tuple[str, ...]
    failures: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "completion_by_category",
            MappingProxyType(dict(self.completion_by_category)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "execution_mode": self.execution_mode,
            "is_fixed_policy": self.is_fixed_policy,
            "completion_overall": self.completion_overall,
            "completion_by_category": dict(self.completion_by_category),
            "pair_completion_violations": list(self.pair_completion_violations),
            "pair_intent_correct_violations": list(self.pair_intent_correct_violations),
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class ShortcutMatrixResult:
    valid: bool
    selection_locked: bool
    selected_pair_ids: tuple[str, ...]
    policy_audits: tuple[ShortcutPolicyAudit, ...]
    suite_failures: tuple[str, ...]
    episode_count: int = 1560

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "stress_v3_shortcut_matrix_result_v1",
            "valid": self.valid,
            "selection_locked": self.selection_locked,
            "selected_pair_ids": list(self.selected_pair_ids),
            "episode_count": self.episode_count,
            "policy_audits": [item.to_dict() for item in self.policy_audits],
            "suite_failures": list(self.suite_failures),
        }


__all__ = [
    "CANDIDATE_POLICY_ROLES",
    "DIAGNOSTIC_SHORTCUT_POLICY_SPECS",
    "FIXED_SHORTCUT_POLICY_SPECS",
    "FROZEN_CANDIDATE_GATE_ORDER",
    "PARTITION_ORDER",
    "SHORTCUT_POLICY_SPECS",
    "CandidatePairAudit",
    "CandidateSelectionResult",
    "CandidateValidationOutcome",
    "CandidateValidationWorkItem",
    "ShortcutMatrixOutcome",
    "ShortcutMatrixResult",
    "ShortcutMatrixWorkItem",
    "ShortcutPolicyAudit",
    "ShortcutPolicySpec",
]
