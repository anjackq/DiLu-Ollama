from pathlib import Path
from typing import Any

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import verify_lock_document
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
        preflight=passed,
        report_paths=passed_report_paths,
    )

    assert set(artifacts) == {
        "model_preflight_s0.json",
        "model_preflight.json",
        "RUNTIME_PROTOCOL_LOCK.json",
        "S1_MANIFEST.json",
        "s1_probe_reports/M1.json",
        "s1_probe_reports/M2.json",
        "s1_probe_reports/M3.json",
        "s1_probe_reports/M4.json",
    }
    assert (passed_root / "model_preflight_s0.json").read_bytes() == original
    verify_lock_document(passed_root / "RUNTIME_PROTOCOL_LOCK.json")
    with pytest.raises(FileExistsError, match="already exist"):
        write_s1_artifacts(
            root=passed_root,
            science_lock=_science_lock(),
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


def _write_probe_reports(root: Path, reports: tuple[Any, ...]) -> tuple[Path, ...]:
    report_root = root / "s1_probe_reports"
    report_root.mkdir(parents=True, exist_ok=True)
    paths = []
    for report in reports:
        path = report_root / f"{report.model.model_slot}.json"
        write_json_atomic(str(path), report.to_dict())
        paths.append(path)
    return tuple(paths)
