from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._smoke_runtime_binding_validation import validate_manifest
from .path_utils import read_json_object_strict
from .protocol_locks import document_sha256, file_sha256, verify_lock_document
from .smoke_development_selection import (
    build_smoke_development_selection,
)


def verify_s1_completion(root: Path) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    manifest = read_json_object_strict(
        root / "S1_MANIFEST.json",
        artifact_name="S1 completion manifest",
    )
    if (
        manifest.get("artifact_type") != "s1_manifest_v1"
        or manifest.get("status") != "passed"
    ):
        raise ValueError("S1 completion manifest is not passed.")
    if manifest.get("model_calls") != 20 or manifest.get("simulator_episodes") != 0:
        raise ValueError("S1 completion accounting drifted.")
    lineage = manifest.get("benchmark_lineage")
    if not isinstance(lineage, Mapping):
        raise ValueError("S1 completion lacks its frozen development selection.")
    artifact_paths = _verify_manifest_artifacts(root, manifest.get("artifacts"))
    required = {
        "model_preflight_s0.json",
        "model_preflight.json",
        "RUNTIME_PROTOCOL_LOCK.json",
        "runtime_bindings/MANIFEST.json",
        "smoke_development_selection.json",
        "stress_v3_development_cases.json",
        "STRESS_V3_SEAL.json",
        "SCIENTIFIC_PROTOCOL_LOCK.json",
        *(f"s1_probe_reports/M{index}.json" for index in range(1, 5)),
    }
    missing = sorted(required - set(artifact_paths))
    if missing:
        raise ValueError(
            "S1 manifest artifact set is incomplete: " + ", ".join(missing)
        )

    selection_path = artifact_paths["smoke_development_selection.json"]
    selection = read_json_object_strict(
        selection_path,
        artifact_name="Smoke development selection",
    )
    development_path = artifact_paths["stress_v3_development_cases.json"]
    public_seal_path = artifact_paths["STRESS_V3_SEAL.json"]
    development = read_json_object_strict(
        development_path,
        artifact_name="Stress V3 development cases",
    )
    public_seal = read_json_object_strict(
        public_seal_path,
        artifact_name="Stress V3 public seal",
    )
    science_lock = verify_lock_document(artifact_paths["SCIENTIFIC_PROTOCOL_LOCK.json"])
    expected_selection = build_smoke_development_selection(
        development,
        public_seal=public_seal,
        science_lock=science_lock,
    )
    if selection != expected_selection:
        raise ValueError("S1 selection drifted from its sealed public benchmark.")
    if lineage != selection_lineage(
        selection,
        selection_path,
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_path=artifact_paths["SCIENTIFIC_PROTOCOL_LOCK.json"],
    ):
        raise ValueError("S1 benchmark lineage drifted from the selection artifact.")

    binding_manifest = read_json_object_strict(
        artifact_paths["runtime_bindings/MANIFEST.json"],
        artifact_name="Smoke runtime binding manifest",
    )
    validate_manifest(binding_manifest)
    if (
        binding_manifest["benchmark_fingerprint"] != lineage["benchmark_fingerprint"]
        or binding_manifest["science_lock_sha256"] != lineage["science_lock_sha256"]
    ):
        raise ValueError("S1 runtime bindings drifted from benchmark lineage.")
    _verify_runtime_binding_artifacts(artifact_paths, binding_manifest)
    _verify_runtime_binding_parents(
        root,
        binding_manifest,
        lineage,
        science_lock=science_lock,
    )
    _load_all_runtime_bindings(root)
    if manifest.get("s0_manifest_sha256") != file_sha256(root / "S0_MANIFEST.json"):
        raise ValueError("S1 completion no longer binds the S0 manifest.")
    return manifest


def selection_lineage(
    selection: Mapping[str, Any],
    selection_path: Path,
    *,
    development_cases_path: Path,
    public_seal_path: Path,
    science_lock_path: Path,
) -> dict[str, Any]:
    return {
        "selection_content_sha256": selection["content_sha256"],
        "selection_artifact_sha256": file_sha256(selection_path),
        "development_cases_sha256": selection["development_cases_sha256"],
        "benchmark_fingerprint": selection["benchmark_fingerprint"],
        "stress_v3_seal_sha256": selection["stress_v3_seal_sha256"],
        "science_lock_sha256": selection["science_lock_sha256"],
        "benchmark_version": selection["benchmark_version"],
        "development_cases_artifact_sha256": file_sha256(development_cases_path),
        "public_seal_artifact_sha256": file_sha256(public_seal_path),
        "science_lock_artifact_sha256": file_sha256(science_lock_path),
    }


def _verify_runtime_binding_artifacts(
    artifact_paths: Mapping[str, Path], manifest: Mapping[str, Any]
) -> None:
    expected: dict[str, str] = {}
    for entry in manifest["bindings"]:
        expected[str(entry["binding_path"])] = str(entry["binding_artifact_sha256"])
        expected[str(entry["authorization_path"])] = str(
            entry["authorization_artifact_sha256"]
        )
    if len(expected) != 64 or not set(expected).issubset(artifact_paths):
        raise ValueError("S1 runtime binding artifact set is incomplete.")
    for relative, expected_sha256 in expected.items():
        if file_sha256(artifact_paths[relative]) != expected_sha256:
            raise ValueError(f"S1 runtime binding artifact drifted: {relative}")


def _verify_runtime_binding_parents(
    root: Path,
    manifest: Mapping[str, Any],
    lineage: Mapping[str, Any],
    *,
    science_lock: Mapping[str, Any],
) -> None:
    s0_preflight = read_json_object_strict(
        root / "s0_preflight.json",
        artifact_name="S0 preflight",
    )
    s1_preflight = read_json_object_strict(
        root / "model_preflight.json",
        artifact_name="S1 preflight",
    )
    expected = {
        "science_lock_sha256": document_sha256(science_lock),
        "s0_preflight_sha256": document_sha256(s0_preflight),
        "s1_preflight_sha256": document_sha256(s1_preflight),
        "parent_runtime_protocol_lock_sha256": file_sha256(
            root / "RUNTIME_PROTOCOL_LOCK.json"
        ),
    }
    if any(manifest[field] != value for field, value in expected.items()):
        raise ValueError("S1 runtime binding parent lineage did not verify.")
    if manifest["science_lock_sha256"] != lineage["science_lock_sha256"] or manifest[
        "conditions"
    ] != s0_preflight.get("resolved_conditions"):
        raise ValueError("S1 runtime binding parent inventory drifted.")


def _load_all_runtime_bindings(root: Path) -> None:
    from .smoke_runtime_bindings import load_smoke_runtime_binding

    for model_slot in ("M1", "M2", "M3", "M4"):
        for condition_index in range(8):
            load_smoke_runtime_binding(
                manifest_path=root / "runtime_bindings" / "MANIFEST.json",
                science_lock_path=root / "SCIENTIFIC_PROTOCOL_LOCK.json",
                s0_preflight_path=root / "s0_preflight.json",
                s1_preflight_path=root / "model_preflight.json",
                runtime_protocol_lock_path=root / "RUNTIME_PROTOCOL_LOCK.json",
                model_slot=model_slot,
                condition_id=f"c{condition_index:03b}",
            )


def _verify_manifest_artifacts(root: Path, records: Any) -> dict[str, Path]:
    if not isinstance(records, list) or not records:
        raise ValueError("S1 manifest artifacts are missing.")
    artifacts: dict[str, Path] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "relative_path",
            "sha256",
        }:
            raise ValueError("S1 manifest artifact record drifted.")
        relative = Path(str(record["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("S1 manifest artifact path escaped the campaign root.")
        canonical = relative.as_posix()
        if canonical in artifacts:
            raise ValueError("S1 manifest artifact paths must be unique.")
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "S1 manifest artifact path escaped the campaign root."
            ) from error
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise ValueError(f"S1 manifest artifact did not verify: {canonical}")
        artifacts[canonical] = path
    return artifacts


__all__ = ["selection_lineage", "verify_s1_completion"]
