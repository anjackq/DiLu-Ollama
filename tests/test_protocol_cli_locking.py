import json
from pathlib import Path
import subprocess
import sys

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import (
    build_scientific_protocol_lock,
    verify_lock_document,
    write_lock_document,
)
from tests.test_protocol_locks import SHA_A, _preflight, _science_spec


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "stress_v3_protocol.py"


def test_runtime_lock_cli_refuses_overwrite_and_duplicate_preflight(
    tmp_path: Path,
) -> None:
    science_path = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    preflight_path = tmp_path / "model_preflight.json"
    runtime_path = tmp_path / "RUNTIME_PROTOCOL_LOCK.json"
    science = build_scientific_protocol_lock(
        spec=_science_spec(),
        sensitivity_sha256=SHA_A,
    )
    write_lock_document(science_path, science)
    write_json_atomic(str(preflight_path), _preflight())

    first = _runtime_lock_command(science_path, preflight_path, runtime_path)
    assert first.returncode == 0, first.stderr
    original = runtime_path.read_bytes()
    verify_lock_document(runtime_path)

    second = _runtime_lock_command(science_path, preflight_path, runtime_path)
    assert second.returncode != 0
    assert "already exists" in second.stderr
    assert runtime_path.read_bytes() == original

    duplicate_path = tmp_path / "duplicate_preflight.json"
    raw = json.dumps(_preflight())
    raw = raw.replace(
        '"artifact_type": "model_preflight_v1"',
        '"artifact_type": "model_preflight_v1", '
        '"artifact_type": "model_preflight_v1"',
        1,
    )
    duplicate_path.write_text(raw, encoding="utf-8")
    duplicate_output = tmp_path / "duplicate_runtime.json"
    duplicate = _runtime_lock_command(science_path, duplicate_path, duplicate_output)
    assert duplicate.returncode != 0
    assert "duplicate JSON field" in duplicate.stderr
    assert not duplicate_output.exists()


def _runtime_lock_command(
    science_path: Path,
    preflight_path: Path,
    output_path: Path,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "runtime-lock",
            "--science-lock",
            str(science_path),
            "--preflight",
            str(preflight_path),
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
