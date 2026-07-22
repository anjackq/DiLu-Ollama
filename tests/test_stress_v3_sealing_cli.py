from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3 import (
    candidate_bundle_bytes,
    generate_candidate_pairs,
)
from dilu.runtime.stress_v3.validation import (
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
    build_candidate_validation_schedule,
    build_shortcut_matrix_schedule,
    select_validated_candidates,
)
from tests.stress_v3_sealing_support import build_trajectory as _trajectory
from scripts.validate_and_seal_stress_v3 import _typed_rows_document


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate_and_seal_stress_v3.py"
SHA_A = "sha256:" + "a" * 64


def test_cli_blocks_final_sealing_until_shortcut_provenance_exists(
    tmp_path: Path,
) -> None:
    command, outputs = _cli_fixture(tmp_path)

    sealed = subprocess.run(command, text=True, capture_output=True, check=False)

    assert sealed.returncode != 0
    assert "shortcut campaign provenance" in sealed.stderr
    assert not outputs["private"].exists()
    assert not outputs["public"].exists()


def test_row_loader_rejects_legacy_unbound_documents(tmp_path: Path) -> None:
    path = tmp_path / "legacy-outcomes.json"
    path.write_text(
        json.dumps(
            {
                "artifact_type": "stress_v3_candidate_outcomes_v1",
                "schema_version": 1,
                "outcomes": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fields drifted|bound"):
        _typed_rows_document(
            path,
            artifact_type="stress_v3_candidate_outcomes_v1",
            field="outcomes",
        )


def test_cli_rejects_invalid_science_lock_before_any_output(tmp_path: Path) -> None:
    invalid_lock = tmp_path / "invalid.json"
    invalid_lock.write_text('{"artifact_type":"draft"}', encoding="utf-8")
    private = tmp_path / "results" / "secure"
    command = [
        sys.executable,
        str(SCRIPT),
        "--candidate-bundle",
        str(tmp_path / "missing-candidates.json"),
        "--candidate-outcomes",
        str(tmp_path / "missing-candidate-outcomes.json"),
        "--candidate-trajectories",
        str(tmp_path / "missing-trajectories.json"),
        "--shortcut-outcomes",
        str(tmp_path / "missing-shortcuts.json"),
        "--shortcut-trajectories",
        str(tmp_path / "missing-shortcut-trajectories.json"),
        "--science-lock",
        str(invalid_lock),
        "--benchmark-version",
        "stress_v3_0",
        "--private-output-root",
        str(private),
        "--audit-output-root",
        str(tmp_path / "audit"),
        "--public-output",
        str(tmp_path / "public"),
        "--repo-root",
        str(tmp_path),
    ]

    result = subprocess.run(command, text=True, capture_output=True, check=False)

    assert result.returncode != 0
    assert "recognized protocol lock" in result.stderr
    assert not private.exists()


def _cli_fixture(tmp_path: Path) -> tuple[list[str], dict[str, Path]]:
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("results/\n", encoding="utf-8")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pairs = generate_candidate_pairs()
    schedule = build_candidate_validation_schedule(pairs)
    candidate_outcomes = tuple(
        CandidateValidationOutcome(
            work_id=item.work_id,
            completed=item.policy_role != "adversarial_shortcut",
            intent_correct=item.policy_role != "adversarial_shortcut",
            replay_valid=True,
            terminal_safe=True,
            evidence_complete=True,
        )
        for item in schedule
    )
    selection = select_validated_candidates(pairs, schedule, candidate_outcomes)
    provisional_ids = set(selection.provisional_test_pair_ids)
    provisional = tuple(pair for pair in pairs if pair.pair_id in provisional_ids)
    shortcut_schedule = build_shortcut_matrix_schedule(
        provisional,
        selected_pair_ids=selection.selected_pair_ids,
    )
    case_by_id = {
        case.case_id: case for pair in pairs for case in (pair.case_a, pair.case_b)
    }
    pair_by_id = {pair.pair_id: pair for pair in pairs}
    shortcut_outcomes = tuple(
        ShortcutMatrixOutcome(
            work_id=item.work_id,
            completed=False,
            intent_correct=(
                _fixed_action(item.policy_id)
                in case_by_id[item.case_id].valid_action_ids
                if item.is_fixed_policy
                else False
            ),
            evidence_complete=True,
        )
        for item in shortcut_schedule
    )
    trajectories = [
        _trajectory(
            item,
            pair_by_id[item.pair_id],
            case_by_id[item.case_id],
            completed=item.policy_role != "adversarial_shortcut",
        )
        for item in schedule
    ]
    shortcut_trajectories = [
        _trajectory(
            item,
            pair_by_id[item.pair_id],
            case_by_id[item.case_id],
            completed=False,
            proposed_action=(
                _fixed_action(item.policy_id) if item.is_fixed_policy else None
            ),
        )
        for item in shortcut_schedule
    ]
    science_lock = _science_lock()
    paths = {
        "candidates": inputs / "candidates.json",
        "candidate_outcomes": inputs / "candidate_outcomes.json",
        "trajectories": inputs / "trajectories.json",
        "shortcut_outcomes": inputs / "shortcut_outcomes.json",
        "shortcut_trajectories": inputs / "shortcut_trajectories.json",
        "science_lock": inputs / "SCIENTIFIC_PROTOCOL_LOCK.json",
        "private": tmp_path / "results" / "secure" / "stress_v3_0",
        "audit": tmp_path / "audit",
        "public": tmp_path / "public",
    }
    paths["candidates"].write_bytes(candidate_bundle_bytes(pairs))
    _write_rows(
        paths["candidate_outcomes"],
        "stress_v3_candidate_outcomes_v1",
        "outcomes",
        [item.to_dict() for item in candidate_outcomes],
    )
    _write_rows(
        paths["trajectories"],
        "stress_v3_candidate_trajectories_v1",
        "trajectories",
        trajectories,
    )
    _write_rows(
        paths["shortcut_outcomes"],
        "stress_v3_shortcut_outcomes_v1",
        "outcomes",
        [item.to_dict() for item in shortcut_outcomes],
    )
    _write_rows(
        paths["shortcut_trajectories"],
        "stress_v3_shortcut_trajectories_v1",
        "trajectories",
        shortcut_trajectories,
    )
    paths["science_lock"].write_text(
        json.dumps(science_lock),
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(SCRIPT),
        "--candidate-bundle",
        str(paths["candidates"]),
        "--candidate-outcomes",
        str(paths["candidate_outcomes"]),
        "--candidate-trajectories",
        str(paths["trajectories"]),
        "--shortcut-outcomes",
        str(paths["shortcut_outcomes"]),
        "--shortcut-trajectories",
        str(paths["shortcut_trajectories"]),
        "--science-lock",
        str(paths["science_lock"]),
        "--benchmark-version",
        "stress_v3_0",
        "--private-output-root",
        str(paths["private"]),
        "--audit-output-root",
        str(paths["audit"]),
        "--public-output",
        str(paths["public"]),
        "--repo-root",
        str(tmp_path),
    ]
    return command, paths


def _fixed_action(policy_id: str) -> int:
    return {
        "always_left": 0,
        "always_idle": 1,
        "always_right": 2,
        "always_faster": 3,
        "always_slower": 4,
    }[policy_id]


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
    return build_scientific_protocol_lock(spec=spec, sensitivity_sha256=SHA_A)


def _write_rows(
    path: Path,
    artifact_type: str,
    field: str,
    rows: list[object],
) -> None:
    path.write_text(
        json.dumps(
            {
                "artifact_type": artifact_type,
                "schema_version": 1,
                field: rows,
            }
        ),
        encoding="utf-8",
    )
