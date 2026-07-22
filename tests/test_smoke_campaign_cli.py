from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml
import pytest

from dilu.runtime.protocol_locks import (
    build_scientific_protocol_lock,
    write_lock_document,
)
from scripts.run_stress_v3_smoke import _verify_s1_source_state


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stress_v3_smoke.py"
SHA_A = "sha256:" + "a" * 64


def _write_science_lock(path: Path) -> None:
    spec = yaml.safe_load(
        (ROOT / "protocol" / "iclr2027" / "stress_v3_science.yaml").read_text(
            encoding="utf-8"
        )
    )
    lock = build_scientific_protocol_lock(spec=spec, sensitivity_sha256=SHA_A)
    write_lock_document(path, lock)


def test_full_dry_run_prints_exact_budget_and_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "must_not_exist"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S0,S1,S1F,S2,S3,S3R,S4,S5",
            "--root",
            str(root),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "direct_model_calls=148" in result.stdout
    assert "llm_simulator_episodes=176" in result.stdout
    assert "non_llm_simulator_episodes=520" in result.stdout
    assert "total_simulator_episodes=696" in result.stdout
    assert "sealed_test_episodes=0" in result.stdout
    assert "planned_work_items=844" in result.stdout
    assert not root.exists()


def test_dry_run_does_not_import_ollama_client(tmp_path: Path) -> None:
    probe = (
        "import importlib.util, json, sys; "
        f"spec=importlib.util.spec_from_file_location('smoke_cli', r'{SCRIPT}'); "
        "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
        f"code=module.main(['--stage','S0,S1','--root',r'{tmp_path / 'none'}','--dry-run']); "
        "forbidden=[name for name in sys.modules if name == 'ollama' or name.startswith('ollama.')]; "
        "print(json.dumps({'code':code,'forbidden':forbidden}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert '"code": 0' in result.stdout
    assert '"forbidden": []' in result.stdout


def test_non_dry_s0_writes_static_evidence_without_execution(tmp_path: Path) -> None:
    science_lock = tmp_path / "science_lock.json"
    output_root = tmp_path / "s0"
    _write_science_lock(science_lock)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S0",
            "--root",
            str(output_root),
            "--science-lock",
            str(science_lock),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "direct_model_calls=0" in result.stdout
    assert "total_simulator_episodes=0" in result.stdout
    assert "S0 PASS artifacts=6" in result.stdout
    manifest = json.loads(
        (output_root / "S0_MANIFEST.json").read_text(encoding="utf-8")
    )
    preflight = json.loads(
        (output_root / "model_preflight.json").read_text(encoding="utf-8")
    )
    assert manifest["model_calls"] == 0
    assert manifest["simulator_episodes"] == 0
    assert len(preflight["model_bindings"]) == 4
    assert preflight["probe_count"] == 0
    assert (output_root / "campaign_checkpoint_v0001.json").exists()


def test_s1_requires_explicit_live_authorization(tmp_path: Path) -> None:
    science_lock = tmp_path / "science_lock.json"
    output_root = tmp_path / "smoke"
    benchmark = tmp_path / "development_cases.json"
    benchmark.write_text('{"artifact_type":"development_cases_v1"}', encoding="utf-8")
    _write_science_lock(science_lock)
    s0 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S0",
            "--root",
            str(output_root),
            "--science-lock",
            str(science_lock),
            "--ollama-version",
            "0.11.10",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert s0.returncode == 0, s0.stderr

    s1 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S1",
            "--root",
            str(output_root),
            "--science-lock",
            str(science_lock),
            "--benchmark-artifact",
            str(benchmark),
            "--ollama-version",
            "0.11.10",
            "--resume",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert s1.returncode != 0
    assert "--authorize-live-s1" in s1.stderr
    assert not (output_root / "RUNTIME_PROTOCOL_LOCK.json").exists()
    assert not (output_root / "S1_MANIFEST.json").exists()


def test_s1_source_state_must_match_s0_before_live_execution() -> None:
    frozen = {
        "git_commit": "abc123",
        "git_branch": "feature/test",
        "git_dirty": True,
        "git_diff_sha256": SHA_A,
        "code_fingerprint_sha256": SHA_A,
    }

    _verify_s1_source_state({"source_state": frozen}, dict(frozen))

    drifted = {**frozen, "git_diff_sha256": "sha256:" + "b" * 64}
    with pytest.raises(ValueError, match="Source state drifted between S0 and S1"):
        _verify_s1_source_state({"source_state": frozen}, drifted)
