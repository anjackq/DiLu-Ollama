from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import file_sha256
from dilu.runtime.protocol_locks import write_lock_document
from dilu.runtime.smoke_gates import write_s0_artifacts
from dilu.runtime.smoke_runtime_bindings import load_smoke_runtime_binding
from dilu.runtime.transport_probe import build_s1_preflight, write_s1_artifacts
from tests.test_transport_probe import (
    SHA_A,
    _panel_reports,
    _protocol_constants,
    _s0_bundle,
    _s0_preflight,
    _science_lock,
)


def test_s1_writes_complete_authorized_runtime_binding_bundle(
    tmp_path: Path,
) -> None:
    root, artifacts = _write_passed_s1(tmp_path)
    manifest_path = root / "runtime_bindings" / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["artifact_type"] == "smoke_runtime_binding_bundle_v1"
    assert manifest["binding_count"] == 32
    assert len(manifest["bindings"]) == 32
    assert manifest["parent_runtime_protocol_lock_sha256"] == file_sha256(
        root / "RUNTIME_PROTOCOL_LOCK.json"
    )
    assert "runtime_bindings/MANIFEST.json" in artifacts
    assert len(artifacts) == 73

    binding = load_smoke_runtime_binding(
        manifest_path=manifest_path,
        science_lock_path=root / "SCIENTIFIC_PROTOCOL_LOCK.json",
        s0_preflight_path=root / "s0_preflight.json",
        s1_preflight_path=root / "model_preflight.json",
        runtime_protocol_lock_path=root / "RUNTIME_PROTOCOL_LOCK.json",
        model_slot="M1",
        condition_id="c000",
    )

    assert binding.model_tag == "qwen3:0.6b"
    assert binding.condition_id == "c000"
    assert binding.benchmark_fingerprint == SHA_A
    assert binding.code_revision == SHA_A


def test_runtime_binding_loader_rejects_parent_lock_or_artifact_drift(
    tmp_path: Path,
) -> None:
    root, _ = _write_passed_s1(tmp_path)
    manifest_path = root / "runtime_bindings" / "MANIFEST.json"
    runtime_lock_path = root / "RUNTIME_PROTOCOL_LOCK.json"
    original_runtime_lock = runtime_lock_path.read_bytes()
    runtime_lock_path.write_bytes(original_runtime_lock + b"\n")

    with pytest.raises(ValueError, match="parent runtime protocol lock"):
        load_smoke_runtime_binding(
            manifest_path=manifest_path,
            science_lock_path=root / "SCIENTIFIC_PROTOCOL_LOCK.json",
            s0_preflight_path=root / "s0_preflight.json",
            s1_preflight_path=root / "model_preflight.json",
            runtime_protocol_lock_path=runtime_lock_path,
            model_slot="M1",
            condition_id="c000",
        )

    runtime_lock_path.write_bytes(original_runtime_lock)
    binding_path = root / "runtime_bindings" / "M1" / "c000" / "binding.json"
    binding_path.write_bytes(binding_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="binding artifact"):
        load_smoke_runtime_binding(
            manifest_path=manifest_path,
            science_lock_path=root / "SCIENTIFIC_PROTOCOL_LOCK.json",
            s0_preflight_path=root / "s0_preflight.json",
            s1_preflight_path=root / "model_preflight.json",
            runtime_protocol_lock_path=runtime_lock_path,
            model_slot="M1",
            condition_id="c000",
        )


def test_s1_runtime_binding_bundle_is_non_overwriting(tmp_path: Path) -> None:
    root, _ = _write_passed_s1(tmp_path)
    reports = _panel_reports()
    report_paths = tuple(root / "s1_probe_reports" / f"M{i}.json" for i in range(1, 5))
    preflight = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=reports,
        benchmark_sha256=SHA_A,
    )

    with pytest.raises(FileExistsError):
        write_s1_artifacts(
            root=root,
            science_lock=_science_lock(),
            protocol_constants=_protocol_constants(),
            preflight=preflight,
            report_paths=report_paths,
        )


def test_s1_rejects_probe_transport_drift_before_writing_lock(
    tmp_path: Path,
) -> None:
    root = tmp_path / "drifted"
    write_s0_artifacts(_s0_bundle(), root)
    reports = []
    for report in _panel_reports():
        config = replace(report.config, temperature=0.25)
        reports.append(
            replace(
                report,
                config=config,
                probes=tuple(
                    replace(record, options=config.options) for record in report.probes
                ),
            )
        )
    reports = tuple(reports)
    report_root = root / "s1_probe_reports"
    report_root.mkdir()
    report_paths = []
    for report in reports:
        path = report_root / f"{report.model.model_slot}.json"
        write_json_atomic(str(path), report.to_dict())
        report_paths.append(path)
    preflight = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=reports,
        benchmark_sha256=SHA_A,
    )

    with pytest.raises(ValueError, match="resolved harness"):
        write_s1_artifacts(
            root=root,
            science_lock=_science_lock(),
            protocol_constants=_protocol_constants(),
            preflight=preflight,
            report_paths=tuple(report_paths),
        )

    assert not (root / "RUNTIME_PROTOCOL_LOCK.json").exists()
    assert not (root / "model_preflight_s0.json").exists()


def _write_passed_s1(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    root = tmp_path / "passed"
    root.mkdir()
    science_lock = _science_lock()
    write_lock_document(root / "SCIENTIFIC_PROTOCOL_LOCK.json", science_lock)
    write_s0_artifacts(_s0_bundle(), root)
    reports = _panel_reports()
    report_root = root / "s1_probe_reports"
    report_root.mkdir(parents=True)
    report_paths = []
    for report in reports:
        path = report_root / f"{report.model.model_slot}.json"
        write_json_atomic(str(path), report.to_dict())
        report_paths.append(path)
    preflight = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=reports,
        benchmark_sha256=SHA_A,
    )
    artifacts = write_s1_artifacts(
        root=root,
        science_lock=science_lock,
        protocol_constants=_protocol_constants(),
        preflight=preflight,
        report_paths=tuple(report_paths),
    )
    return root, artifacts
