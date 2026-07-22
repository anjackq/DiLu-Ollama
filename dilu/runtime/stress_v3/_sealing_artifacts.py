from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Mapping

from ..protocol_locks import document_sha256, file_sha256
from ._category_contracts import CATEGORY_CONTRACTS
from ._sealing_models import StressV3SealBundle
from .generator import candidate_bundle_bytes
from .schema import CounterfactualPair, pair_document
from .validation import (
    CandidateSelectionResult,
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
    ShortcutMatrixResult,
)


def build_artifact_bundle(
    *,
    pairs: tuple[CounterfactualPair, ...],
    development_pairs: tuple[CounterfactualPair, ...],
    sealed_pairs: tuple[CounterfactualPair, ...],
    candidate_outcomes: tuple[CandidateValidationOutcome, ...],
    candidate_trajectories: tuple[Mapping[str, object], ...],
    selection: CandidateSelectionResult,
    shortcut_outcomes: tuple[ShortcutMatrixOutcome, ...],
    shortcut_trajectories: tuple[Mapping[str, object], ...],
    shortcut_result: ShortcutMatrixResult,
    science_lock: Mapping[str, object],
    benchmark_version: str,
) -> StressV3SealBundle:
    science_lock_sha256 = document_sha256(science_lock)
    candidate_document = json.loads(candidate_bundle_bytes(pairs))
    development_document = pair_collection_document(
        "stress_v3_development_cases_v1",
        benchmark_version,
        development_pairs,
    )
    private_sealed_document = pair_collection_document(
        "stress_v3_sealed_cases_private_v1",
        benchmark_version,
        sealed_pairs,
    )
    validation_private = _content_hashed(
        {
            "artifact_type": "stress_v3_candidate_validation_private_v1",
            "schema_version": 1,
            "benchmark_version": benchmark_version,
            "science_lock_sha256": science_lock_sha256,
            "candidate_episode_count": len(candidate_outcomes),
            "outcomes": [item.to_dict() for item in candidate_outcomes],
            "trajectories": [_json_copy(item) for item in candidate_trajectories],
            "selection": selection.to_dict(),
        }
    )
    shortcut_private = _content_hashed(
        {
            "artifact_type": "stress_v3_shortcut_matrix_private_v1",
            "schema_version": 1,
            "benchmark_version": benchmark_version,
            "science_lock_sha256": science_lock_sha256,
            "episode_count": len(shortcut_outcomes),
            "outcomes": [item.to_dict() for item in shortcut_outcomes],
            "trajectories": [_json_copy(item) for item in shortcut_trajectories],
            "result": shortcut_result.to_dict(),
        }
    )
    quotas = category_quotas(development_pairs, sealed_pairs)
    rejection_summary = _rejection_summary(selection)
    audit_summary = _content_hashed(
        {
            "artifact_type": "stress_v3_validation_summary_v1",
            "schema_version": 1,
            "benchmark_version": benchmark_version,
            "science_lock_sha256": science_lock_sha256,
            "candidate_episode_count": 720,
            "sealed_diagnostic_episode_count": 1560,
            "selection_status_counts": dict(
                sorted(
                    Counter(
                        item.selection_status for item in selection.pair_audits
                    ).items()
                )
            ),
            "rejection_summary": rejection_summary,
            "observable_completion_overall": selection.observable_completion_overall,
            "observable_completion_by_category": dict(
                selection.observable_completion_by_category
            ),
            "category_quotas": quotas,
            "shortcut_policy_summary": [
                {
                    "policy_id": item.policy_id,
                    "execution_mode": item.execution_mode,
                    "is_fixed_policy": item.is_fixed_policy,
                    "completion_overall": item.completion_overall,
                    "completion_by_category": dict(item.completion_by_category),
                    "failure_count": len(item.failures),
                }
                for item in shortcut_result.policy_audits
            ],
        }
    )
    counts = _counts(selection)
    public_body = {
        "artifact_type": "stress_v3_seal_v1",
        "schema_version": 1,
        "status": "passed",
        "benchmark_version": benchmark_version,
        "science_lock_sha256": science_lock_sha256,
        "candidate_bundle_sha256": document_sha256(candidate_document),
        "development_cases_sha256": document_sha256(development_document),
        "sealed_content_sha256": document_sha256(private_sealed_document),
        "audit_summary_sha256": document_sha256(audit_summary),
        "counts": counts,
        "category_quotas": quotas,
        "rejection_summary": rejection_summary,
        "checker_hashes": checker_source_hashes(),
        "access_policy": {
            "sealed_cases": "withheld_until_protocol_frozen",
            "authorized_reader": "append_intent_before_read_v1",
            "reviewer_package": "development_only_allowlist_v1",
        },
    }
    public_seal = _content_hashed(public_body)
    return StressV3SealBundle(
        candidate_bundle_private_document=candidate_document,
        candidate_validation_private_document=validation_private,
        shortcut_matrix_private_document=shortcut_private,
        development_document=development_document,
        private_sealed_document=private_sealed_document,
        audit_summary=audit_summary,
        public_seal=public_seal,
    )


def pair_collection_document(
    artifact_type: str,
    benchmark_version: str,
    pairs: tuple[CounterfactualPair, ...],
) -> dict[str, object]:
    body = {
        "artifact_type": artifact_type,
        "schema_version": 1,
        "benchmark_version": benchmark_version,
        "pair_count": len(pairs),
        "case_count": 2 * len(pairs),
        "pairs": [pair_document(pair) for pair in pairs],
    }
    return _content_hashed(body)


def category_quotas(
    development_pairs: tuple[CounterfactualPair, ...],
    sealed_pairs: tuple[CounterfactualPair, ...],
) -> list[dict[str, object]]:
    values = []
    for contract in CATEGORY_CONTRACTS:
        development = tuple(
            pair for pair in development_pairs if pair.category == contract.category
        )
        sealed = tuple(
            pair for pair in sealed_pairs if pair.category == contract.category
        )
        partitions = Counter(
            str(pair.case_a.scenario_parameters["coverage_partition"])
            for pair in sealed
        )
        values.append(
            {
                "category": contract.category,
                "development_pairs": len(development),
                "sealed_nuisance_pairs": partitions["heldout_nuisance"],
                "sealed_mirrored_pairs": partitions["mirrored"],
                "sealed_event_pairs": partitions["heldout_event"],
            }
        )
    return values


def checker_source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        "candidate_validation": file_sha256(root / "validation.py"),
        "independent_replay": file_sha256(root / "replay_validator.py"),
        "seal_recomputation": file_sha256(root / "_sealing_recompute.py"),
        "seal_validation": file_sha256(root / "_sealing_validation.py"),
        "sealed_access_log": file_sha256(root / "_sealed_access_log.py"),
        "reviewer_packaging": file_sha256(root / "_reviewer_package.py"),
        "snapshot_labels": file_sha256(root / "label_validator.py"),
        "temporal_predicates": file_sha256(root / "predicates.py"),
    }


def verify_content_hash(document: Mapping[str, object], artifact_name: str) -> None:
    observed = document.get("content_sha256")
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if observed != document_sha256(body):
        raise ValueError(f"{artifact_name} content hash did not verify.")


def _counts(selection: CandidateSelectionResult) -> dict[str, int]:
    status_counts = Counter(item.selection_status for item in selection.pair_audits)
    return {
        "candidate_pairs": 120,
        "candidate_cases": 240,
        "selected_pairs": 80,
        "development_pairs": 20,
        "development_cases": 40,
        "sealed_pairs": 60,
        "sealed_cases": 120,
        "rejected_candidate_pairs": status_counts["rejected"],
        "unselected_passing_pairs": sum(
            value
            for key, value in status_counts.items()
            if key in {"passing_reserve_not_selected", "passing_not_selected"}
        ),
        "candidate_validation_episodes": 720,
        "sealed_diagnostic_episodes": 1560,
    }


def _rejection_summary(selection: CandidateSelectionResult) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for audit in selection.pair_audits:
        counts.update(audit.rejection_reasons)
    return dict(sorted(counts.items()))


def _content_hashed(body: Mapping[str, object]) -> dict[str, object]:
    document = dict(body)
    document["content_sha256"] = document_sha256(document)
    return document


def _json_copy(value: Mapping[str, object]) -> dict[str, object]:
    return json.loads(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    )


__all__ = [
    "build_artifact_bundle",
    "category_quotas",
    "checker_source_hashes",
    "pair_collection_document",
    "verify_content_hash",
]
