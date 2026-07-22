import json
from pathlib import Path
from typing import Any

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime._transport_probe_artifacts import verify_s1_completion
from dilu.runtime.protocol_locks import (
    document_sha256,
    verify_lock_document,
    write_lock_document,
)
from dilu.runtime.smoke_development_selection import (
    build_smoke_development_selection,
)
from dilu.runtime.smoke_gates import write_s0_artifacts
from dilu.runtime.transport_probe import build_s1_preflight, write_s1_artifacts
from tests.test_transport_probe import (
    SHA_A,
    _panel_reports,
    _protocol_constants,
    _s0_bundle,
    _s0_preflight,
    _science_lock,
)
from tests.stress_v3_sealing_support import sealing_bundle_for_science_lock


def test_s1_artifact_transition_preserves_s0_and_never_locks_blocked_probe(
    tmp_path: Path,
) -> None:
    passed_root = tmp_path / "passed"
    write_s0_artifacts(_s0_bundle(), passed_root)
    original = (passed_root / "model_preflight.json").read_bytes()
    passed = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(),
        benchmark_sha256=SHA_A,
    )
    passed_report_paths = _write_probe_reports(passed_root, _panel_reports())

    artifacts = write_s1_artifacts(
        root=passed_root,
        science_lock=_science_lock(),
        protocol_constants=_protocol_constants(),
        preflight=passed,
        report_paths=passed_report_paths,
    )

    assert {
        "model_preflight_s0.json",
        "model_preflight.json",
        "RUNTIME_PROTOCOL_LOCK.json",
        "S1_MANIFEST.json",
        "s1_probe_reports/M1.json",
        "s1_probe_reports/M2.json",
        "s1_probe_reports/M3.json",
        "s1_probe_reports/M4.json",
    }.issubset(artifacts)
    assert len(artifacts) == 73
    assert (passed_root / "model_preflight_s0.json").read_bytes() == original
    verify_lock_document(passed_root / "RUNTIME_PROTOCOL_LOCK.json")
    with pytest.raises(FileExistsError, match="already exist"):
        write_s1_artifacts(
            root=passed_root,
            science_lock=_science_lock(),
            protocol_constants=_protocol_constants(),
            preflight=passed,
            report_paths=passed_report_paths,
        )

    blocked_root = tmp_path / "blocked"
    write_s0_artifacts(_s0_bundle(), blocked_root)
    blocked_original = (blocked_root / "model_preflight.json").read_bytes()
    blocked = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(blocked_slot="M1"),
        benchmark_sha256=SHA_A,
    )
    blocked_report_paths = _write_probe_reports(
        blocked_root,
        _panel_reports(blocked_slot="M1"),
    )
    blocked_artifacts = write_s1_artifacts(
        root=blocked_root,
        science_lock=_science_lock(),
        protocol_constants=_protocol_constants(),
        preflight=blocked,
        report_paths=blocked_report_paths,
    )

    assert set(blocked_artifacts) == {
        "model_preflight_s1_blocked.json",
        "S1_BLOCKED.json",
        "s1_probe_reports/M1.json",
        "s1_probe_reports/M2.json",
        "s1_probe_reports/M3.json",
        "s1_probe_reports/M4.json",
    }
    assert (blocked_root / "model_preflight.json").read_bytes() == blocked_original
    assert not (blocked_root / "RUNTIME_PROTOCOL_LOCK.json").exists()


def test_s1_completion_requires_manifest_bound_runtime_bundle_and_selection(
    tmp_path: Path,
) -> None:
    root = tmp_path / "complete"
    write_s0_artifacts(_s0_bundle(), root)
    science = _science_lock()
    seal_bundle = sealing_bundle_for_science_lock(science)
    development = seal_bundle.development_document
    passed = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(),
        benchmark_sha256=document_sha256(development),
    )
    report_paths = _write_probe_reports(root, _panel_reports())
    development_path = root / "stress_v3_development_cases.json"
    public_seal_path = root / "STRESS_V3_SEAL.json"
    science_lock_path = root / "SCIENTIFIC_PROTOCOL_LOCK.json"
    selection_path = root / "smoke_development_selection.json"
    write_json_atomic(str(development_path), development)
    write_json_atomic(str(public_seal_path), seal_bundle.public_seal)
    write_lock_document(science_lock_path, science)
    selection = build_smoke_development_selection(
        development,
        public_seal=seal_bundle.public_seal,
        science_lock=science,
    )
    write_json_atomic(str(selection_path), selection)
    write_s1_artifacts(
        root=root,
        science_lock=science,
        protocol_constants=_protocol_constants(),
        preflight=passed,
        report_paths=report_paths,
        development_selection_path=selection_path,
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_artifact_path=science_lock_path,
    )

    verified = verify_s1_completion(root)

    assert (
        verified["benchmark_lineage"]["selection_content_sha256"]
        == selection["content_sha256"]
    )
    (root / "runtime_bindings" / "MANIFEST.json").unlink()
    with pytest.raises(ValueError, match="S1 manifest artifact"):
        verify_s1_completion(root)


def test_s1_completion_requires_every_binding_declared_by_runtime_manifest(
    tmp_path: Path,
) -> None:
    root = tmp_path / "complete"
    _write_complete_s1(root)
    manifest_path = root / "S1_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    omitted = "runtime_bindings/M1/c000/binding.json"
    manifest["artifacts"] = [
        item for item in manifest["artifacts"] if item["relative_path"] != omitted
    ]
    write_json_atomic(str(manifest_path), manifest)

    with pytest.raises(ValueError, match="runtime binding artifact set"):
        verify_s1_completion(root)


def test_s1_completion_rejects_legacy_manifest_without_selection(
    tmp_path: Path,
) -> None:
    root = tmp_path / "legacy"
    write_s0_artifacts(_s0_bundle(), root)
    passed = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(),
        benchmark_sha256=SHA_A,
    )
    write_s1_artifacts(
        root=root,
        science_lock=_science_lock(),
        protocol_constants=_protocol_constants(),
        preflight=passed,
        report_paths=_write_probe_reports(root, _panel_reports()),
    )

    with pytest.raises(ValueError, match="development selection"):
        verify_s1_completion(root)


def _write_probe_reports(root: Path, reports: tuple[Any, ...]) -> tuple[Path, ...]:
    report_root = root / "s1_probe_reports"
    report_root.mkdir(parents=True, exist_ok=True)
    paths = []
    for report in reports:
        path = report_root / f"{report.model.model_slot}.json"
        write_json_atomic(str(path), report.to_dict())
        paths.append(path)
    return tuple(paths)


def _write_complete_s1(root: Path) -> None:
    science = _science_lock()
    seal_bundle = sealing_bundle_for_science_lock(science)
    development = seal_bundle.development_document
    write_s0_artifacts(_s0_bundle(), root)
    report_paths = _write_probe_reports(root, _panel_reports())
    development_path = root / "stress_v3_development_cases.json"
    public_seal_path = root / "STRESS_V3_SEAL.json"
    science_lock_path = root / "SCIENTIFIC_PROTOCOL_LOCK.json"
    selection_path = root / "smoke_development_selection.json"
    write_json_atomic(str(development_path), development)
    write_json_atomic(str(public_seal_path), seal_bundle.public_seal)
    write_lock_document(science_lock_path, science)
    write_json_atomic(
        str(selection_path),
        build_smoke_development_selection(
            development,
            public_seal=seal_bundle.public_seal,
            science_lock=science,
        ),
    )
    write_s1_artifacts(
        root=root,
        science_lock=science,
        protocol_constants=_protocol_constants(),
        preflight=build_s1_preflight(
            s0_preflight=_s0_preflight(),
            protocol_constants=_protocol_constants(),
            reports=_panel_reports(),
            benchmark_sha256=document_sha256(development),
        ),
        report_paths=report_paths,
        development_selection_path=selection_path,
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_artifact_path=science_lock_path,
    )
