from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3.generator import (
    candidate_bundle_bytes,
    generate_candidate_pairs,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_stress_v3_validation_authorization.py"


def test_authorization_cli_rejects_nonprivate_output_without_simulation(
    tmp_path: Path,
) -> None:
    candidates = tmp_path / "candidates.json"
    candidates.write_bytes(candidate_bundle_bytes(generate_candidate_pairs()))
    science = tmp_path / "SCIENCE.json"
    science.write_text(json.dumps(_science_lock()), encoding="utf-8")
    output = tmp_path / "authorization.json"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--candidate-bundle",
            str(candidates),
            "--science-lock",
            str(science),
            "--config",
            str(ROOT / "config.example.yaml"),
            "--output",
            str(output),
            "--authorization-id",
            "test-only",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "private output root" in result.stderr.lower()
    assert not output.exists()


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
