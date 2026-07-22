from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Mapping

from jsonschema import Draft202012Validator

from ..path_utils import read_json_object_strict
from ..protocol_locks import (
    document_sha256,
    verify_lock_document,
)
from ._category_contracts import CATEGORY_CONTRACTS
from ._reviewer_package import package_reviewer_artifacts, private_leak_tokens
from ._sealed_access_log import append_sealed_access_record
from ._sealing_artifacts import (
    build_artifact_bundle,
    verify_content_hash,
)
from ._sealing_io import (
    assert_private_root_ignored,
    expected_bundle_documents,
    read_bundle_outputs,
    write_bundle,
)
from ._sealing_models import StressV3SealBundle
from ._sealing_validation import (
    validate_candidate_trajectories,
    validate_shortcut_trajectories,
    validate_split,
)
from .generator import candidate_bundle_bytes, generate_candidate_pairs
from .schema import CounterfactualPair, load_pair_document
from .validation import (
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
    build_candidate_validation_schedule,
    build_shortcut_matrix_schedule,
    evaluate_shortcut_matrix,
    select_validated_candidates,
)


_PUBLIC_FORBIDDEN_KEYS = {
    "case_id",
    "pair_id",
    "scenario_parameters",
    "scenario_seed",
    "instruction",
    "valid_action_ids",
    "valid_semantic_labels",
    "pair_fingerprint",
    "decision_snapshot_id",
}
_UTC_TIMESTAMP = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
_ACCESS_PURPOSES = {"confirmatory_run", "reviewer_package_scan"}


def build_stress_v3_seal_bundle(
    *,
    pairs: tuple[CounterfactualPair, ...],
    candidate_outcomes: tuple[CandidateValidationOutcome, ...],
    candidate_trajectories: tuple[Mapping[str, object], ...],
    shortcut_outcomes: tuple[ShortcutMatrixOutcome, ...],
    shortcut_trajectories: tuple[Mapping[str, object], ...],
    science_lock: Mapping[str, object],
    benchmark_version: str,
) -> StressV3SealBundle:
    verified_science = verify_lock_document(science_lock)
    _require_text("benchmark_version", benchmark_version)
    if candidate_bundle_bytes(pairs) != candidate_bundle_bytes(
        generate_candidate_pairs()
    ):
        raise ValueError("Candidate pairs drifted from deterministic regeneration.")
    candidate_schedule = build_candidate_validation_schedule(pairs)
    candidate_outcomes = validate_candidate_trajectories(
        pairs,
        candidate_schedule,
        candidate_outcomes,
        candidate_trajectories,
    )
    selection = select_validated_candidates(
        pairs,
        candidate_schedule,
        candidate_outcomes,
    )
    if not selection.valid:
        raise ValueError(
            "Stress V3 candidate validation failed: "
            + ";".join(selection.suite_failures)
        )
    development_ids = set(selection.development_pair_ids)
    sealed_ids = set(selection.provisional_test_pair_ids)
    development_pairs = tuple(pair for pair in pairs if pair.pair_id in development_ids)
    sealed_pairs = tuple(pair for pair in pairs if pair.pair_id in sealed_ids)
    validate_split(development_pairs, sealed_pairs)
    shortcut_schedule = build_shortcut_matrix_schedule(
        sealed_pairs,
        selected_pair_ids=selection.selected_pair_ids,
    )
    shortcut_outcomes = validate_shortcut_trajectories(
        sealed_pairs,
        shortcut_schedule,
        shortcut_outcomes,
        shortcut_trajectories,
    )
    shortcut_result = evaluate_shortcut_matrix(
        shortcut_schedule,
        shortcut_outcomes,
    )
    if not shortcut_result.valid:
        raise ValueError(
            "Stress V3 shortcut matrix invalidated the benchmark version: "
            + ";".join(shortcut_result.suite_failures)
        )
    bundle = build_artifact_bundle(
        pairs=pairs,
        development_pairs=development_pairs,
        sealed_pairs=sealed_pairs,
        candidate_outcomes=candidate_outcomes,
        candidate_trajectories=candidate_trajectories,
        selection=selection,
        shortcut_outcomes=shortcut_outcomes,
        shortcut_trajectories=shortcut_trajectories,
        shortcut_result=shortcut_result,
        science_lock=verified_science,
        benchmark_version=benchmark_version,
    )
    verify_public_seal(bundle.public_seal)
    verify_private_sealed_document(
        bundle.private_sealed_document,
        bundle.public_seal,
    )
    return bundle


def write_seal_bundle(
    bundle: StressV3SealBundle,
    *,
    private_output_root: Path,
    audit_output_root: Path,
    public_output_root: Path,
    require_ignored_private_root: bool = True,
    repo_root: Path | None = None,
) -> dict[str, Path]:
    return write_bundle(
        bundle,
        private_output_root=Path(private_output_root),
        audit_output_root=Path(audit_output_root),
        public_output_root=Path(public_output_root),
        require_ignored_private_root=require_ignored_private_root,
        repo_root=repo_root or Path.cwd(),
    )


def verify_seal_outputs(
    *,
    pairs: tuple[CounterfactualPair, ...],
    candidate_outcomes: tuple[CandidateValidationOutcome, ...],
    candidate_trajectories: tuple[Mapping[str, object], ...],
    shortcut_outcomes: tuple[ShortcutMatrixOutcome, ...],
    shortcut_trajectories: tuple[Mapping[str, object], ...],
    science_lock: Mapping[str, object],
    benchmark_version: str,
    private_output_root: Path,
    audit_output_root: Path,
    public_output_root: Path,
) -> None:
    expected = build_stress_v3_seal_bundle(
        pairs=pairs,
        candidate_outcomes=candidate_outcomes,
        candidate_trajectories=candidate_trajectories,
        shortcut_outcomes=shortcut_outcomes,
        shortcut_trajectories=shortcut_trajectories,
        science_lock=science_lock,
        benchmark_version=benchmark_version,
    )
    observed = read_bundle_outputs(
        private_output_root=Path(private_output_root),
        audit_output_root=Path(audit_output_root),
        public_output_root=Path(public_output_root),
    )
    for name, document in expected_bundle_documents(expected).items():
        if observed[name] != document:
            raise ValueError(f"Stored Stress V3 artifact drifted: {name}")
    verify_public_seal(observed["public_seal"])
    verify_private_sealed_document(
        observed["sealed_cases_private"],
        observed["public_seal"],
    )


def verify_public_seal(value: Mapping[str, object]) -> dict[str, object]:
    document = dict(value)
    verify_content_hash(document, "Public Stress V3 seal")
    schema_path = (
        Path(__file__).resolve().parents[3]
        / "schemas"
        / "iclr2027"
        / "stress_v3_seal.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(document),
        key=lambda item: tuple(str(part) for part in item.path),
    )
    if errors:
        raise ValueError(f"Public Stress V3 seal schema failed: {errors[0].message}")
    forbidden = _find_forbidden_keys(document)
    if forbidden:
        raise ValueError(
            "Public Stress V3 seal exposes private fields: "
            + ",".join(sorted(forbidden))
        )
    counts = document["counts"]
    if (
        counts["selected_pairs"]
        + counts["rejected_candidate_pairs"]
        + counts["unselected_passing_pairs"]
        != counts["candidate_pairs"]
    ):
        raise ValueError("Public Stress V3 seal candidate count arithmetic drifted.")
    quota_categories = [item["category"] for item in document["category_quotas"]]
    expected_categories = [contract.category for contract in CATEGORY_CONTRACTS]
    if quota_categories != expected_categories:
        raise ValueError("Public Stress V3 seal category quota order drifted.")
    return document


def verify_private_sealed_document(
    private_document: Mapping[str, object],
    public_seal: Mapping[str, object],
) -> dict[str, object]:
    seal = verify_public_seal(public_seal)
    document = dict(private_document)
    if document.get("artifact_type") != "stress_v3_sealed_cases_private_v1":
        raise ValueError("Private sealed artifact type drifted.")
    verify_content_hash(document, "Private sealed")
    if seal["sealed_content_sha256"] != document_sha256(document):
        raise ValueError("Public seal private sealed content hash did not verify.")
    if document.get("pair_count") != 60 or document.get("case_count") != 120:
        raise ValueError("Private sealed content requires 60 pairs and 120 cases.")
    if document.get("benchmark_version") != seal.get("benchmark_version"):
        raise ValueError(
            "Private sealed benchmark version drifted from the public seal."
        )
    values = document.get("pairs")
    if not isinstance(values, list) or len(values) != 60:
        raise ValueError("Private sealed content requires 60 pair documents.")
    pairs = tuple(load_pair_document(item) for item in values)
    if len({pair.pair_id for pair in pairs}) != 60:
        raise ValueError("Private sealed pair IDs must be unique.")
    return document


def open_sealed_cases(
    *,
    private_path: Path,
    public_seal: Mapping[str, object],
    frozen_protocol: Mapping[str, object],
    access_log_path: Path,
    reader_id: str,
    purpose: str,
    access_timestamp_utc: str,
) -> dict[str, object]:
    seal = verify_public_seal(public_seal)
    if frozen_protocol.get("artifact_type") != "protocol_frozen_v1":
        raise ValueError("Sealed cases require a verified protocol_frozen_v1 artifact.")
    verified_frozen = verify_lock_document(frozen_protocol)
    if verified_frozen.get("benchmark_seal_sha256") != document_sha256(seal):
        raise ValueError("Frozen protocol does not bind the supplied Stress V3 seal.")
    if verified_frozen.get("science_lock_sha256") != seal.get("science_lock_sha256"):
        raise ValueError(
            "Frozen protocol science-lock dependency drifted from the seal."
        )
    for name, value in (
        ("reader_id", reader_id),
        ("purpose", purpose),
        ("access_timestamp_utc", access_timestamp_utc),
    ):
        _require_text(name, value)
    if purpose not in _ACCESS_PURPOSES:
        raise ValueError("Sealed-case access purpose is not authorized.")
    if not _UTC_TIMESTAMP.fullmatch(access_timestamp_utc):
        raise ValueError("Sealed-case access timestamp must use canonical UTC format.")
    resolved_private = Path(private_path).resolve(strict=True)
    resolved_log = Path(access_log_path).resolve(strict=False)
    if resolved_log.parent != resolved_private.parent:
        raise ValueError(
            "Sealed-case access log must remain beside the private artifact."
        )
    record_body = {
        "artifact_type": "stress_v3_sealed_access_v1",
        "reader_id": reader_id,
        "purpose": purpose,
        "access_timestamp_utc": access_timestamp_utc,
        "public_seal_sha256": document_sha256(seal),
        "protocol_frozen_sha256": document_sha256(verified_frozen),
        "sealed_content_sha256": seal["sealed_content_sha256"],
    }
    append_sealed_access_record(Path(access_log_path), record_body)
    private_document = _read_private_document(resolved_private)
    return verify_private_sealed_document(private_document, seal)


def load_candidate_pairs(path: Path) -> tuple[CounterfactualPair, ...]:
    document = read_json_object_strict(path, artifact_name="Stress V3 candidate bundle")
    values = document.get("pairs")
    if not isinstance(values, list):
        raise ValueError("Candidate bundle requires a pair list.")
    pairs = tuple(load_pair_document(item) for item in values)
    expected = json.loads(candidate_bundle_bytes(generate_candidate_pairs()))
    if document != expected:
        raise ValueError(
            "Candidate bundle did not verify by deterministic regeneration."
        )
    return pairs


def _read_private_document(path: Path) -> dict[str, object]:
    return read_json_object_strict(path, artifact_name="Private Stress V3 cases")


def _find_forbidden_keys(value: object) -> set[str]:
    if isinstance(value, Mapping):
        found = {str(key) for key in value if str(key) in _PUBLIC_FORBIDDEN_KEYS}
        for item in value.values():
            found.update(_find_forbidden_keys(item))
        return found
    if isinstance(value, (list, tuple)):
        found: set[str] = set()
        for item in value:
            found.update(_find_forbidden_keys(item))
        return found
    return set()


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


__all__ = [
    "StressV3SealBundle",
    "assert_private_root_ignored",
    "build_stress_v3_seal_bundle",
    "load_candidate_pairs",
    "open_sealed_cases",
    "package_reviewer_artifacts",
    "private_leak_tokens",
    "verify_private_sealed_document",
    "verify_public_seal",
    "verify_seal_outputs",
    "write_seal_bundle",
]
