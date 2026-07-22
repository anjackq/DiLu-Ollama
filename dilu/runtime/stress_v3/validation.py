"""Frozen candidate-validation and shortcut-rejection protocol for Stress V3."""

from ._shortcut_matrix import (
    build_shortcut_matrix_schedule,
    evaluate_shortcut_matrix,
)
from ._oracle_policy_adapter import OracleBaselinePolicyAdapter
from ._validation_evidence import (
    ActionEventStep,
    EventTrajectoryRecord,
    OraclePolicyProtocolAdapter,
    OraclePolicyProtocolTrace,
)
from ._validation_models import (
    CANDIDATE_POLICY_ROLES,
    DIAGNOSTIC_SHORTCUT_POLICY_SPECS,
    FIXED_SHORTCUT_POLICY_SPECS,
    FROZEN_CANDIDATE_GATE_ORDER,
    PARTITION_ORDER,
    SHORTCUT_POLICY_SPECS,
    CandidatePairAudit,
    CandidateSelectionResult,
    CandidateValidationOutcome,
    CandidateValidationWorkItem,
    ShortcutMatrixOutcome,
    ShortcutMatrixResult,
    ShortcutMatrixWorkItem,
    ShortcutPolicyAudit,
    ShortcutPolicySpec,
)
from ._validation_selection import (
    build_candidate_validation_schedule,
    select_validated_candidates,
)


__all__ = [
    "ActionEventStep",
    "CANDIDATE_POLICY_ROLES",
    "CandidatePairAudit",
    "CandidateSelectionResult",
    "CandidateValidationOutcome",
    "CandidateValidationWorkItem",
    "DIAGNOSTIC_SHORTCUT_POLICY_SPECS",
    "EventTrajectoryRecord",
    "FIXED_SHORTCUT_POLICY_SPECS",
    "FROZEN_CANDIDATE_GATE_ORDER",
    "OracleBaselinePolicyAdapter",
    "OraclePolicyProtocolAdapter",
    "OraclePolicyProtocolTrace",
    "PARTITION_ORDER",
    "SHORTCUT_POLICY_SPECS",
    "ShortcutMatrixOutcome",
    "ShortcutMatrixResult",
    "ShortcutMatrixWorkItem",
    "ShortcutPolicyAudit",
    "ShortcutPolicySpec",
    "build_candidate_validation_schedule",
    "build_shortcut_matrix_schedule",
    "evaluate_shortcut_matrix",
    "select_validated_candidates",
]
