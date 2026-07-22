from __future__ import annotations

import dataclasses
from pathlib import Path
import subprocess
import sys

import pytest

from dilu.runtime.campaign_schedule import build_smoke_schedule
from dilu.runtime.smoke_stage_plans import (
    LatencySample,
    build_behavioral_stage_plan,
    build_repeatability_annotation_batch,
    evaluate_runtime_repeatability,
    write_runtime_repeatability_csv,
)
from tests.smoke_stage_support import SHA_B, episode, labels_for


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_stress_v3_smoke.py"


def test_behavioral_plan_freezes_exact_development_only_denominators() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())

    assert len(plan.s2) == 64
    assert {row.model_slot for row in plan.s2} == {"M1"}
    assert len({row.case_id for row in plan.s2}) == 8
    assert len({row.case_id.rsplit("_", 1)[0] for row in plan.s2}) == 4
    assert len({row.condition_id for row in plan.s2}) == 8
    assert len(plan.s3) == 64
    assert {row.model_slot for row in plan.s3} == {"M1", "M2", "M3", "M4"}
    assert len({row.case_id for row in plan.s3}) == 2
    assert {row.case_id.rsplit("_", 1)[0] for row in plan.s3} == {
        "development_s3_pair_01"
    }
    assert len(plan.s3r) == 128
    assert {row.repeat_index for row in plan.s3r} == {2, 3}
    assert len(plan.s4) == 48
    assert {row.model_slot for row in plan.s4} == {"M1", "M2"}
    assert {row.condition_id for row in plan.s4} == {"c000", "c111"}
    assert {row.repeat_index for row in plan.s4} == {1, 2, 3}
    assert all("development_" in row.case_id for row in (*plan.s2, *plan.s3, *plan.s4))
    assert "sealed" not in repr(plan).lower()


def test_runner_dry_run_reports_behavioral_denominators_without_artifacts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "must_not_exist"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--stage",
            "S2,S3,S3R,S4",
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
    for token in (
        "s2_factorial_episodes=64",
        "s2_development_pairs=4",
        "s3_cross_family_episodes=64",
        "s3r_direct_replays=128",
        "s3r_annotation_items=192",
        "s3r_determinism_groups=64",
        "s4_repeatability_episodes=48",
        "s4_behavior_groups=16",
        "s4_latency_groups=4",
        "sealed_test_episodes=0",
    ):
        assert token in result.stdout
    assert not root.exists()


def test_runner_refuses_non_dry_behavioral_planning_success(tmp_path: Path) -> None:
    root = tmp_path / "must_not_exist"
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--stage",
            "S2",
            "--root",
            str(root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "refusing a planned-only success status" in result.stderr
    assert not root.exists()


def test_s4_adverse_model_behavior_passes_when_evidence_is_repeatable(
    tmp_path: Path,
) -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    episodes = tuple(episode(item) for item in plan.s4)
    batch = build_repeatability_annotation_batch(
        episodes,
        plan=plan,
        blinding_key=b"repeatability-test-key",
    )
    labels = labels_for(batch)

    result = evaluate_runtime_repeatability(
        episodes,
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "passed"
    assert len(result.behavior_rows) == 16
    assert len(result.latency_rows) == 4
    assert result.source_episode_count == 48
    assert result.drift_count == 0
    assert result.unclassified_error_count == 0
    assert result.syntax_semantic_agreement_groups == 16
    assert result.action_task_agreement_groups == 16
    assert result.latency_cv_pass_groups == 4
    assert result.latency_ratio_pass_groups == 4
    assert (
        len(
            {
                row.snapshot.request_sha256
                for row in episodes
                if row.snapshot.repeat_index == 1
            }
        )
        > 1
    )
    assert {row.behavior_statuses for row in result.behavior_rows} == {
        ("invalid_passive_unsafe",) * 3
    }
    path = write_runtime_repeatability_csv(
        result,
        tmp_path / "runtime_repeatability.csv",
    )
    assert len(path.read_text(encoding="utf-8").splitlines()) == 17


@pytest.mark.parametrize(
    ("mutation", "expected"),
    (
        (lambda row: dataclasses.replace(row, config_sha256=SHA_B), "drift"),
        (
            lambda row: dataclasses.replace(
                row,
                simulator_seed=row.simulator_seed + 1,
            ),
            "drift",
        ),
        (lambda row: dataclasses.replace(row, trace_complete=False), "trace"),
        (lambda row: dataclasses.replace(row, transport_status="timeout"), "transport"),
        (
            lambda row: dataclasses.replace(row, error_class="unclassified"),
            "unclassified",
        ),
        (
            lambda row: dataclasses.replace(row, executed_action_sequence=(4, 4)),
            "action",
        ),
    ),
)
def test_s4_integrity_and_nonrepeatability_fail_closed(
    mutation: object, expected: str
) -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    episodes = list(episode(item) for item in plan.s4)
    episodes[16] = mutation(episodes[16])  # type: ignore[operator]
    episodes_tuple = tuple(episodes)
    batch = build_repeatability_annotation_batch(
        episodes_tuple,
        plan=plan,
        blinding_key=b"blocking-test-key",
    )
    labels = labels_for(batch)

    result = evaluate_runtime_repeatability(
        episodes_tuple,
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "blocked"
    assert expected in " ".join(result.blocking_reasons).lower()


def test_s4_detects_endpoint_fingerprint_drift_stable_within_one_case() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    episodes = list(episode(item) for item in plan.s4)
    target_key = episodes[0].group_key
    episodes = [
        (
            dataclasses.replace(item, config_sha256=SHA_B)
            if item.group_key == target_key
            else item
        )
        for item in episodes
    ]
    batch = build_repeatability_annotation_batch(
        tuple(episodes),
        plan=plan,
        blinding_key=b"endpoint-drift-key",
    )
    labels = labels_for(batch)

    result = evaluate_runtime_repeatability(
        tuple(episodes),
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "blocked"
    assert result.drift_count == 4
    assert any("drift" in reason for reason in result.blocking_reasons)


def test_s4_cold_start_exclusion_requires_observed_load_evidence() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    episodes = list(episode(item) for item in plan.s4)
    target = episodes[32]
    target_latency_group = (
        target.snapshot.model_slot,
        target.snapshot.condition_id,
        target.snapshot.repeat_index,
    )
    selected_indexes = [
        index
        for index, episode in enumerate(episodes)
        if (
            episode.snapshot.model_slot,
            episode.snapshot.condition_id,
            episode.snapshot.repeat_index,
        )
        == target_latency_group
    ]
    for index in selected_indexes:
        episodes[index] = dataclasses.replace(
            episodes[index],
            latency_samples=(
                LatencySample(9000.0, explicit_load_boundary=True),
                LatencySample(110.0),
            ),
        )
    batch = build_repeatability_annotation_batch(
        tuple(episodes),
        plan=plan,
        blinding_key=b"cold-start-key",
    )
    labels = labels_for(batch)
    passed = evaluate_runtime_repeatability(
        tuple(episodes),
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )
    assert passed.status == "passed"
    assert sum(row.excluded_cold_samples for row in passed.latency_rows) == 4

    for index in selected_indexes:
        episodes[index] = dataclasses.replace(
            episodes[index],
            latency_samples=(LatencySample(9000.0), LatencySample(110.0)),
        )
    unmarked_batch = build_repeatability_annotation_batch(
        tuple(episodes),
        plan=plan,
        blinding_key=b"unmarked-latency-key",
    )
    unmarked_labels = labels_for(unmarked_batch)
    blocked = evaluate_runtime_repeatability(
        tuple(episodes),
        batch=unmarked_batch,
        final_rows=unmarked_labels.final_rows,
        plan=plan,
    )
    assert blocked.status == "blocked"
    assert any("latency" in reason.lower() for reason in blocked.blocking_reasons)
