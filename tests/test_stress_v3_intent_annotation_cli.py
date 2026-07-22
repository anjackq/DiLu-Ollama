from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from dilu.runtime.stress_v3.intent_annotation import (
    INTENT_LABELS,
    annotation_manifest_path,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "build_stress_v3_intent_annotations.py"


def test_cli_exports_ingests_and_verifies_without_exposing_purpose(
    tmp_path: Path,
) -> None:
    responses_path = tmp_path / "responses.jsonl"
    batch_path = tmp_path / "annotations" / "blinded.jsonl"
    _write_jsonl(responses_path, _responses(48))
    export = _run(
        "export",
        "--purpose",
        "smoke_repeatability",
        "--responses",
        str(responses_path),
        "--output",
        str(batch_path),
    )
    assert export.returncode == 0, export.stderr
    public_rows = _read_jsonl(batch_path)
    assert all("purpose" not in row for row in public_rows)
    assert annotation_manifest_path(batch_path).is_file()
    assert annotation_manifest_path(batch_path).parent.name == ".private"

    labels = tuple(INTENT_LABELS[index % len(INTENT_LABELS)] for index in range(48))
    annotator_a = tmp_path / "annotator_a.jsonl"
    annotator_b = tmp_path / "annotator_b.jsonl"
    adjudication = tmp_path / "adjudication.jsonl"
    _write_jsonl(annotator_a, _labels(public_rows, "annotator-a", labels))
    _write_jsonl(annotator_b, _labels(public_rows, "annotator-b", labels))
    _write_jsonl(adjudication, [])

    final_path = tmp_path / "final_labels.jsonl"
    ingest = _run(
        "ingest",
        "--purpose",
        "smoke_repeatability",
        "--batch",
        str(batch_path),
        "--annotator-a",
        str(annotator_a),
        "--annotator-b",
        str(annotator_b),
        "--adjudication",
        str(adjudication),
        "--output",
        str(final_path),
    )
    assert ingest.returncode == 0, ingest.stderr

    coverage_path = tmp_path / "coverage.json"
    verify = _run(
        "verify",
        "--purpose",
        "smoke_repeatability",
        "--batch",
        str(batch_path),
        "--final-labels",
        str(final_path),
        "--output",
        str(coverage_path),
    )
    assert verify.returncode == 0, verify.stderr
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    assert coverage["status"] == "passed"
    assert coverage["coverage"] == "48/48"


def _responses(count: int) -> list[dict[str, object]]:
    return [
        {
            "response_id": f"response-{index:04d}",
            "raw_response": f"free-form intent {index}",
            "is_first_eligible_snapshot": True,
            "model": "secret-model",
            "case_id": f"secret-case-{index}",
        }
        for index in range(count)
    ]


def _labels(
    rows: list[dict[str, object]],
    annotator_id: str,
    labels: tuple[str, ...],
) -> list[dict[str, object]]:
    return [
        {
            "artifact_type": "stress_v3_annotator_label_v1",
            "schema_version": 1,
            "annotation_id": row["annotation_id"],
            "label": label,
            "annotator_id": annotator_id,
            "batch_sha256": row["batch_sha256"],
        }
        for row, label in zip(rows, labels, strict=True)
    ]


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
