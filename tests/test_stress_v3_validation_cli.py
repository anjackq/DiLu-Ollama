from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3.generator import (
    candidate_bundle_bytes,
    generate_candidate_pairs,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stress_v3_validation.py"


def test_candidate_cli_module_import_does_not_load_gymnasium() -> None:
    probe = (
        "import importlib.util, pathlib, sys; "
        f"p=pathlib.Path({str(SCRIPT)!r}); "
        "s=importlib.util.spec_from_file_location('candidate_cli_probe', p); "
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "print(int('gymnasium' in sys.modules))"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0"


def test_candidate_dry_run_validates_inputs_and_writes_nothing(tmp_path: Path) -> None:
    candidates, science = _inputs(tmp_path)
    output_root = tmp_path / "secure-campaign"

    result = _run(
        "--phase",
        "candidate",
        "--candidate-bundle",
        str(candidates),
        "--science-lock",
        str(science),
        "--root",
        str(output_root),
        "--max-episodes",
        "1",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "candidate_pairs=120" in result.stdout
    assert "candidate_cases=240" in result.stdout
    assert "candidate_episodes=720" in result.stdout
    assert "downstream_shortcut_episodes=1560" in result.stdout
    assert "schedule_sha256=sha256:" in result.stdout
    assert "max_episodes=1" in result.stdout
    assert "planned_this_invocation=1" in result.stdout
    assert "DRY-RUN" in result.stdout
    assert not output_root.exists()


def test_candidate_live_path_is_blocked_before_root_creation_without_authorization(
    tmp_path: Path,
) -> None:
    candidates, science = _inputs(tmp_path)
    output_root = tmp_path / "secure-campaign"

    result = _run(
        "--phase",
        "candidate",
        "--candidate-bundle",
        str(candidates),
        "--science-lock",
        str(science),
        "--root",
        str(output_root),
        "--max-episodes",
        "1",
    )

    assert result.returncode != 0
    assert "authorization" in result.stderr.lower()
    assert not output_root.exists()


def test_candidate_live_path_requires_explicit_episode_cap_before_root_creation(
    tmp_path: Path,
) -> None:
    candidates, science = _inputs(tmp_path)
    output_root = tmp_path / "secure-campaign"

    result = _run(
        "--phase",
        "candidate",
        "--candidate-bundle",
        str(candidates),
        "--science-lock",
        str(science),
        "--root",
        str(output_root),
    )

    assert result.returncode != 0
    assert "--max-episodes" in result.stderr
    assert not output_root.exists()


@pytest.mark.parametrize("max_episodes", ["0", "-1", "721"])
def test_candidate_live_path_rejects_invalid_episode_cap_before_root_creation(
    tmp_path: Path,
    max_episodes: str,
) -> None:
    candidates, science = _inputs(tmp_path)
    output_root = tmp_path / "secure-campaign"

    result = _run(
        "--phase",
        "candidate",
        "--candidate-bundle",
        str(candidates),
        "--science-lock",
        str(science),
        "--root",
        str(output_root),
        "--max-episodes",
        max_episodes,
    )

    assert result.returncode != 0
    assert "--max-episodes" in result.stderr
    assert not output_root.exists()


def test_candidate_live_path_rejects_invalid_authorization_before_root_creation(
    tmp_path: Path,
) -> None:
    candidates, science = _inputs(tmp_path)
    output_root = tmp_path / "secure-campaign"
    authorization = tmp_path / "authorization.json"
    authorization.write_text("{}", encoding="utf-8")

    result = _run(
        "--phase",
        "candidate",
        "--candidate-bundle",
        str(candidates),
        "--science-lock",
        str(science),
        "--config",
        str(ROOT / "config.example.yaml"),
        "--authorization",
        str(authorization),
        "--authorize-live-non-llm-validation",
        "--root",
        str(output_root),
        "--max-episodes",
        "1",
    )

    assert result.returncode != 0
    assert "authorization" in result.stderr.lower()
    assert "executor remains disabled" not in result.stderr.lower()
    assert not output_root.exists()


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    candidates = tmp_path / "candidates.json"
    candidates.write_bytes(candidate_bundle_bytes(generate_candidate_pairs()))
    science = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    science.write_text(
        json.dumps(_science_lock(), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return candidates, science


def _science_lock() -> dict[str, object]:
    spec = {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["component"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }
    return build_scientific_protocol_lock(
        spec=spec,
        sensitivity_sha256="sha256:" + "a" * 64,
    )


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
