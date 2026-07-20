from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import validate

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
)
_BLOCKED_TARGETS = (
    "model_preflight_s1_blocked.json",
    "S1_BLOCKED.json",
)


def write_s1_artifacts(
    *,
    root: Path,
    science_lock: Mapping[str, Any],
    preflight: Mapping[str, Any],
    report_paths: tuple[Path, ...],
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
    archive_path = root / "model_preflight_s0.json"
    canonical_path = root / "model_preflight.json"
    runtime_path = root / "RUNTIME_PROTOCOL_LOCK.json"
    manifest_path = root / "S1_MANIFEST.json"
    write_json_atomic(str(archive_path), s0_model)
    write_json_atomic(str(canonical_path), payload)
    write_lock_document(runtime_path, runtime_lock)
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
        "artifacts": _artifact_records(
            root,
            (archive_path, canonical_path, runtime_path, *verified_reports),
        ),
    }
    reject_secret_like_keys(manifest)
    write_json_atomic(str(manifest_path), manifest)
    return _artifact_mapping(
        root,
        (archive_path, canonical_path, runtime_path, manifest_path, *verified_reports),
    )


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


__all__ = ["write_s1_artifacts"]
