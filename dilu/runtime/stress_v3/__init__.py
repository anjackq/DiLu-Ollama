"""Counterfactual Stress V3 benchmark contracts with lazy exports."""

from __future__ import annotations

import importlib
from types import MappingProxyType


_EXPORT_GROUPS = (
    (
        ".schema",
        (
            "CounterfactualCase",
            "CounterfactualPair",
            "DecisionSnapshotKey",
            "DecisionWindow",
            "IntentLabel",
            "build_benchmark_document",
            "load_pair_document",
            "pair_document",
        ),
    ),
    (
        ".snapshots",
        (
            "ScenarioDifference",
            "canonical_scenario_diff",
            "capture_observable_snapshot",
            "nuisance_state_hash",
            "shared_prefix_hash",
        ),
    ),
    (
        ".generator",
        (
            "CANDIDATE_ROLE_ORDER",
            "CATEGORY_CONTRACTS",
            "GENERATOR_VERSION",
            "candidate_bundle_bytes",
            "generate_candidate_pairs",
        ),
    ),
    (
        ".oracles",
        (
            "ObservableOracleConfig",
            "ObservableStateOracle",
            "OracleDecision",
            "OraclePolicyMetadata",
            "PrivilegedEvent",
            "PrivilegedEventOracle",
            "PrivilegedEventPlan",
            "PrivilegedReferencePlan",
        ),
    ),
    (
        ".label_validator",
        ("SnapshotLabelValidationResult", "validate_snapshot_label_pair"),
    ),
    (
        ".predicates",
        (
            "StressV3EpisodeEvaluator",
            "StressV3PredicateResult",
            "StressV3PredicateSpec",
            "TemporalEvidenceLedger",
            "TemporalStepEvidence",
        ),
    ),
    (
        ".replay_validator",
        (
            "ReplayStepRecord",
            "ReplayValidationResult",
            "ReplayValidationSpec",
            "validate_replay",
        ),
    ),
    (
        ".validation",
        (
            "CANDIDATE_POLICY_ROLES",
            "FIXED_SHORTCUT_POLICY_SPECS",
            "CandidateSelectionResult",
            "CandidateValidationOutcome",
            "OracleBaselinePolicyAdapter",
            "OraclePolicyProtocolAdapter",
            "ShortcutMatrixOutcome",
            "ShortcutMatrixResult",
            "build_candidate_validation_schedule",
            "build_shortcut_matrix_schedule",
            "evaluate_shortcut_matrix",
            "select_validated_candidates",
        ),
    ),
    (
        ".sealing",
        (
            "StressV3SealBundle",
            "assert_private_root_ignored",
            "build_stress_v3_seal_bundle",
            "open_sealed_cases",
            "package_reviewer_artifacts",
            "private_leak_tokens",
            "verify_private_sealed_document",
            "verify_public_seal",
            "verify_seal_outputs",
            "write_seal_bundle",
        ),
    ),
    (
        ".intent_annotation",
        (
            "ANNOTATION_PURPOSE_COUNTS",
            "INTENT_LABELS",
            "AnnotationIngestResult",
            "BlindedAnnotationBatch",
            "annotation_manifest_path",
            "build_blinded_annotation_batch",
            "ingest_blinded_annotations",
            "semantic_label_correct",
            "verify_annotation_result",
        ),
    ),
)

_LAZY_EXPORTS = MappingProxyType(
    {
        name: (module_name, name)
        for module_name, names in _EXPORT_GROUPS
        for name in names
    }
)


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(importlib.import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})


__all__ = tuple(_LAZY_EXPORTS)
