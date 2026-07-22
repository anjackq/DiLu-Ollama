from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import validate

from ._s1_completion import selection_lineage, verify_s1_completion
from .path_utils import read_json_object_strict, write_json_atomic
from .protocol_locks import (
    build_runtime_protocol_lock,
    document_sha256,
    file_sha256,
    verify_lock_document,
    write_lock_document,
)
from .smoke_gates import reject_secret_like_keys


_PASSED_TARGETS = (
    "model_preflight_s0.json",
    "RUNTIME_PROTOCOL_LOCK.json",
    "S1_MANIFEST.json",
    "runtime_bindings",
)
_BLOCKED_TARGETS = (
    "model_preflight_s1_blocked.json",
    "S1_BLOCKED.json",
)


def write_s1_artifacts(
    *,
    root: Path,
    science_lock: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    preflight: Mapping[str, Any],
    report_paths: tuple[Path, ...],
    development_selection_path: Path | None = None,
    development_cases_path: Path | None = None,
    public_seal_path: Path | None = None,
    science_lock_artifact_path: Path | None = None,
) -> dict[str, Path]:
    root = Path(root).resolve(strict=True)
    verified_science = verify_lock_document(science_lock)
    payload = dict(preflight)
    _validate_preflight_schema(payload)
    reject_secret_like_keys(payload)
    targets = _BLOCKED_TARGETS if payload["status"] == "blocked" else _PASSED_TARGETS
    _require_targets_absent(root, targets)
    s0_preflight, s0_model = _load_s0_lineage(root, payload)
    verified_reports = _validate_probe_reports(root, payload, report_paths)
    if payload["status"] == "blocked":
        return _write_blocked(root, payload, verified_reports)

    runtime_lock = build_runtime_protocol_lock(
        science_lock=verified_science,
        preflight=payload,
    )
    benchmark_paths, benchmark_lineage = _validate_development_selection(
        root=root,
        selection_path=development_selection_path,
        development_cases_path=development_cases_path,
        public_seal_path=public_seal_path,
        science_lock_artifact_path=science_lock_artifact_path,
        science_lock=verified_science,
        preflight=payload,
    )
    from .smoke_runtime_bindings import validate_smoke_runtime_binding_inputs
    from .transport_probe import ModelProbeReport

    reports = tuple(
        ModelProbeReport.from_mapping(
            read_json_object_strict(path, artifact_name="S1 model probe report")
        )
        for path in verified_reports
    )
    validate_smoke_runtime_binding_inputs(
        science_lock=verified_science,
        runtime_lock=runtime_lock,
        protocol_constants=protocol_constants,
        s0_preflight=s0_preflight,
        s1_preflight=payload,
        reports=reports,
    )
    archive_path = root / "model_preflight_s0.json"
    canonical_path = root / "model_preflight.json"
    runtime_path = root / "RUNTIME_PROTOCOL_LOCK.json"
    manifest_path = root / "S1_MANIFEST.json"
    write_json_atomic(str(archive_path), s0_model)
    write_json_atomic(str(canonical_path), payload)
    write_lock_document(runtime_path, runtime_lock)
    from .smoke_runtime_bindings import write_smoke_runtime_binding_bundle

    binding_artifacts = write_smoke_runtime_binding_bundle(
        root=root,
        science_lock=verified_science,
        s0_preflight=s0_preflight,
        s1_preflight=payload,
        runtime_protocol_lock_path=runtime_path,
        protocol_constants=protocol_constants,
        reports=reports,
    )
    manifest = {
        "artifact_type": "s1_manifest_v1",
        "status": "passed",
        "s0_preflight_sha256": document_sha256(s0_preflight),
        "s0_manifest_sha256": file_sha256(root / "S0_MANIFEST.json"),
        "model_calls": payload["probe_count"],
        "simulator_episodes": 0,
        "transition": {
            "archived_from": "model_preflight.json",
            "archived_to": "model_preflight_s0.json",
            "s0_model_preflight_sha256": document_sha256(s0_model),
        },
        **(
            {"benchmark_lineage": benchmark_lineage}
            if benchmark_lineage is not None
            else {}
        ),
        "artifacts": _artifact_records(
            root,
            (
                archive_path,
                canonical_path,
                runtime_path,
                *verified_reports,
                *binding_artifacts.values(),
                *benchmark_paths,
            ),
        ),
    }
    reject_secret_like_keys(manifest)
    write_json_atomic(str(manifest_path), manifest)
    artifacts = _artifact_mapping(
        root,
        (archive_path, canonical_path, runtime_path, manifest_path, *verified_reports),
    )
    artifacts.update(binding_artifacts)
    artifacts.update(_artifact_mapping(root, benchmark_paths))
    return artifacts


def _write_blocked(
    root: Path,
    preflight: dict[str, Any],
    report_paths: tuple[Path, ...],
) -> dict[str, Path]:
    preflight_path = root / "model_preflight_s1_blocked.json"
    blocked_path = root / "S1_BLOCKED.json"
    blocked = {
        "artifact_type": "s1_blocked_v1",
        "status": "blocked",
        "preflight_sha256": document_sha256(preflight),
        "blocking_reasons": list(preflight["blocking_reasons"]),
        "model_calls": preflight["probe_count"],
        "simulator_episodes": 0,
        "probe_reports": _artifact_records(root, report_paths),
    }
    reject_secret_like_keys(blocked)
    write_json_atomic(str(preflight_path), preflight)
    write_json_atomic(str(blocked_path), blocked)
    return _artifact_mapping(
        root,
        (preflight_path, blocked_path, *report_paths),
    )


def _validate_probe_reports(
    root: Path,
    preflight: Mapping[str, Any],
    report_paths: tuple[Path, ...],
) -> tuple[Path, ...]:
    from .transport_probe import ModelProbeReport

    if len(report_paths) != 4:
        raise ValueError("S1 requires four persisted model probe reports.")
    reports = []
    resolved_paths = []
    for path in report_paths:
        resolved = Path(path).resolve(strict=True)
        try:
            relative = resolved.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "S1 probe reports must remain under the campaign root."
            ) from error
        if relative.parts[:1] != ("s1_probe_reports",):
            raise ValueError("S1 probe reports require the s1_probe_reports directory.")
        payload = read_json_object_strict(
            resolved, artifact_name="S1 model probe report"
        )
        reports.append(ModelProbeReport.from_mapping(payload))
        resolved_paths.append(resolved)
    reports.sort(key=lambda report: report.model.model_slot)
    resolved_paths.sort(key=lambda path: path.name)
    if [report.to_binding_dict() for report in reports] != preflight["model_bindings"]:
        raise ValueError("Persisted model probe reports drifted from S1 preflight.")
    expected_names = [f"M{index}.json" for index in range(1, 5)]
    if [path.name for path in resolved_paths] != expected_names:
        raise ValueError("S1 probe report filenames must match M1..M4.")
    return tuple(resolved_paths)


def _artifact_records(root: Path, paths: tuple[Path, ...]) -> list[dict[str, str]]:
    return [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "sha256": file_sha256(path),
        }
        for path in paths
    ]


def _artifact_mapping(root: Path, paths: tuple[Path, ...]) -> dict[str, Path]:
    return {path.relative_to(root).as_posix(): path for path in paths}


def _validate_development_selection(
    *,
    root: Path,
    selection_path: Path | None,
    development_cases_path: Path | None,
    public_seal_path: Path | None,
    science_lock_artifact_path: Path | None,
    science_lock: Mapping[str, Any],
    preflight: Mapping[str, Any],
) -> tuple[tuple[Path, ...], dict[str, Any] | None]:
    supplied = (
        selection_path,
        development_cases_path,
        public_seal_path,
        science_lock_artifact_path,
    )
    if not any(supplied):
        return (), None
    if not all(supplied):
        raise ValueError(
            "S1 benchmark lineage requires development cases, public seal, and "
            "development selection with the scientific lock."
        )
    expected_paths = (
        root / "smoke_development_selection.json",
        root / "stress_v3_development_cases.json",
        root / "STRESS_V3_SEAL.json",
        root / "SCIENTIFIC_PROTOCOL_LOCK.json",
    )
    resolved_paths = tuple(Path(path).resolve(strict=True) for path in supplied)
    if resolved_paths != expected_paths:
        raise ValueError("S1 benchmark artifacts must use canonical locations.")
    resolved, development_path, seal_path, science_path = resolved_paths
    selection = read_json_object_strict(
        resolved,
        artifact_name="Smoke development selection",
    )
    development = read_json_object_strict(
        development_path,
        artifact_name="Stress V3 development cases",
    )
    public_seal = read_json_object_strict(
        seal_path,
        artifact_name="Stress V3 public seal",
    )
    persisted_science = verify_lock_document(science_path)
    if persisted_science != science_lock:
        raise ValueError("S1 scientific lock artifact drifted from input.")
    from .smoke_development_selection import build_smoke_development_selection

    expected = build_smoke_development_selection(
        development,
        public_seal=public_seal,
        science_lock=science_lock,
    )
    if selection != expected:
        raise ValueError("S1 development selection drifted from sealed public cases.")
    if (
        selection["benchmark_fingerprint"]
        != preflight["fingerprints"]["benchmark_sha256"]
    ):
        raise ValueError("S1 development benchmark drifted from preflight.")
    lineage = selection_lineage(
        selection,
        resolved,
        development_cases_path=development_path,
        public_seal_path=seal_path,
        science_lock_path=science_path,
    )
    return resolved_paths, lineage


def _load_s0_lineage(
    root: Path,
    preflight: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    s0_preflight = read_json_object_strict(
        root / "s0_preflight.json",
        artifact_name="S0 preflight",
    )
    if preflight["s0_preflight_sha256"] != document_sha256(s0_preflight):
        raise ValueError("S1 preflight does not bind the persisted S0 preflight.")
    s0_model = s0_preflight.get("model_preflight")
    if not isinstance(s0_model, dict):
        raise ValueError("Persisted S0 preflight lacks model reservations.")
    canonical = read_json_object_strict(
        root / "model_preflight.json",
        artifact_name="S0 model preflight",
    )
    if canonical != s0_model:
        raise ValueError("S0 model preflight drifted before S1 transition.")
    manifest = read_json_object_strict(
        root / "S0_MANIFEST.json",
        artifact_name="S0 manifest",
    )
    references = {
        item.get("relative_path"): item.get("sha256")
        for item in manifest.get("artifacts", [])
        if isinstance(item, dict)
    }
    if references.get("model_preflight.json") != file_sha256(
        root / "model_preflight.json"
    ):
        raise ValueError("S0 manifest does not bind the model preflight bytes.")
    return s0_preflight, s0_model


def _validate_preflight_schema(preflight: Mapping[str, Any]) -> None:
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "iclr2027"
        / "smoke_artifacts.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validate(instance=dict(preflight), schema=schema)


def _require_targets_absent(root: Path, filenames: tuple[str, ...]) -> None:
    existing = [name for name in filenames if (root / name).exists()]
    if existing:
        raise FileExistsError(
            f"S1 artifact targets already exist: {', '.join(existing)}"
        )


__all__ = ["verify_s1_completion", "write_s1_artifacts"]
