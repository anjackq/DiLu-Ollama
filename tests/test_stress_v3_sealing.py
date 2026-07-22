from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

import dilu.runtime.stress_v3.sealing as sealing_module
from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.stress_v3.sealing import (
    assert_private_root_ignored,
    build_stress_v3_seal_bundle,
    open_sealed_cases,
    verify_private_sealed_document,
    verify_public_seal,
    verify_seal_outputs,
    write_seal_bundle,
)
from tests.stress_v3_sealing_support import (
    ROOT,
    SCHEMA_PATH,
    build_trajectory as _trajectory,
    frozen_protocol as _frozen_protocol,
    output_roots as _roots,
    scenario_seeds as _scenario_seeds,
    sealed_pairs as _sealed_pairs,
    sealing_fixture as _fixture,
)


def test_seal_builds_exact_role_separated_development_and_test_splits() -> None:
    fixture = _fixture()
    bundle = fixture["bundle"]

    assert bundle.development_document["pair_count"] == 20
    assert bundle.development_document["case_count"] == 40
    assert bundle.private_sealed_document["pair_count"] == 60
    assert bundle.private_sealed_document["case_count"] == 120
    assert bundle.public_seal["counts"] == {
        "candidate_pairs": 120,
        "candidate_cases": 240,
        "selected_pairs": 80,
        "development_pairs": 20,
        "development_cases": 40,
        "sealed_pairs": 60,
        "sealed_cases": 120,
        "rejected_candidate_pairs": 0,
        "unselected_passing_pairs": 40,
        "candidate_validation_episodes": 720,
        "sealed_diagnostic_episodes": 1560,
    }
    for quota in bundle.public_seal["category_quotas"]:
        assert quota["development_pairs"] == 2
        assert quota["sealed_nuisance_pairs"] == 2
        assert quota["sealed_mirrored_pairs"] == 2
        assert quota["sealed_event_pairs"] == 2
    development_seeds = _scenario_seeds(bundle.development_document)
    sealed_seeds = _scenario_seeds(bundle.private_sealed_document)
    assert development_seeds.isdisjoint(sealed_seeds)


def test_public_seal_is_schema_valid_and_contains_no_private_case_surface() -> None:
    bundle = _fixture()["bundle"]
    seal = verify_public_seal(bundle.public_seal)
    serialized = json.dumps(seal, sort_keys=True)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(seal)
    for forbidden in (
        "case_id",
        "pair_id",
        "scenario_parameters",
        "scenario_seed",
        "instruction",
        "valid_action_ids",
        "valid_semantic_labels",
        "pair_fingerprint",
        "decision_snapshot_id",
    ):
        assert forbidden not in serialized
    for pair in _sealed_pairs(bundle.private_sealed_document):
        assert pair["case_a"]["case_id"] not in serialized
        assert pair["case_b"]["case_id"] not in serialized


def test_seal_outputs_are_recomputed_and_private_tampering_is_rejected(
    tmp_path: Path,
) -> None:
    fixture = _fixture()
    roots = _roots(tmp_path)
    paths = write_seal_bundle(
        fixture["bundle"],
        **roots,
        require_ignored_private_root=False,
    )

    verify_seal_outputs(
        pairs=fixture["pairs"],
        candidate_outcomes=fixture["candidate_outcomes"],
        candidate_trajectories=fixture["candidate_trajectories"],
        shortcut_outcomes=fixture["shortcut_outcomes"],
        shortcut_trajectories=fixture["shortcut_trajectories"],
        science_lock=fixture["science_lock"],
        benchmark_version="stress_v3_0",
        **roots,
    )
    private_path = paths["sealed_cases_private"]
    tampered = json.loads(private_path.read_text(encoding="utf-8"))
    tampered["pairs"][0]["case_a"]["scenario_parameters"]["scenario_seed"] += 1
    private_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="[Pp]rivate sealed content hash"):
        verify_private_sealed_document(
            json.loads(private_path.read_text(encoding="utf-8")),
            fixture["bundle"].public_seal,
        )


def test_sealed_open_requires_frozen_protocol_and_logs_before_private_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture()
    roots = _roots(tmp_path)
    paths = write_seal_bundle(
        fixture["bundle"],
        **roots,
        require_ignored_private_root=False,
    )
    access_log = roots["private_output_root"] / "sealed_access_log.jsonl"

    with pytest.raises(ValueError, match="protocol_frozen_v1"):
        open_sealed_cases(
            private_path=paths["sealed_cases_private"],
            public_seal=fixture["bundle"].public_seal,
            frozen_protocol={"artifact_type": "draft"},
            access_log_path=access_log,
            reader_id="unit-reader",
            purpose="confirmatory_run",
            access_timestamp_utc="2026-07-21T12:00:00Z",
        )
    assert not access_log.exists()

    drifted = _frozen_protocol(fixture["bundle"].public_seal)
    drifted["science_lock_sha256"] = "sha256:" + "b" * 64
    body = {key: value for key, value in drifted.items() if key != "content_sha256"}
    drifted["content_sha256"] = document_sha256(body)
    with pytest.raises(ValueError, match="science-lock dependency"):
        open_sealed_cases(
            private_path=paths["sealed_cases_private"],
            public_seal=fixture["bundle"].public_seal,
            frozen_protocol=drifted,
            access_log_path=access_log,
            reader_id="unit-reader",
            purpose="confirmatory_run",
            access_timestamp_utc="2026-07-21T12:00:00Z",
        )
    assert not access_log.exists()

    original_reader = sealing_module._read_private_document

    def guarded_reader(path: Path) -> dict[str, object]:
        assert path == paths["sealed_cases_private"]
        assert access_log.exists()
        assert len(access_log.read_text(encoding="utf-8").splitlines()) == 1
        return original_reader(path)

    monkeypatch.setattr(sealing_module, "_read_private_document", guarded_reader)
    opened = open_sealed_cases(
        private_path=paths["sealed_cases_private"],
        public_seal=fixture["bundle"].public_seal,
        frozen_protocol=_frozen_protocol(fixture["bundle"].public_seal),
        access_log_path=access_log,
        reader_id="unit-reader",
        purpose="confirmatory_run",
        access_timestamp_utc="2026-07-21T12:00:00Z",
    )

    assert opened["case_count"] == 120
    assert not access_log.with_name(f"{access_log.name}.append_pending").exists()


def test_sealed_open_rejects_tampered_access_log_before_private_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture()
    roots = _roots(tmp_path)
    paths = write_seal_bundle(
        fixture["bundle"],
        **roots,
        require_ignored_private_root=False,
    )
    access_log = roots["private_output_root"] / "sealed_access_log.jsonl"
    frozen = _frozen_protocol(fixture["bundle"].public_seal)
    open_sealed_cases(
        private_path=paths["sealed_cases_private"],
        public_seal=fixture["bundle"].public_seal,
        frozen_protocol=frozen,
        access_log_path=access_log,
        reader_id="unit-reader",
        purpose="confirmatory_run",
        access_timestamp_utc="2026-07-21T12:00:00Z",
    )
    access_log.write_text(
        access_log.read_text(encoding="utf-8").replace("unit-reader", "tampered"),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sealing_module,
        "_read_private_document",
        lambda path: pytest.fail(f"private bytes read after log tamper: {path}"),
    )

    with pytest.raises(ValueError, match="record hash"):
        open_sealed_cases(
            private_path=paths["sealed_cases_private"],
            public_seal=fixture["bundle"].public_seal,
            frozen_protocol=frozen,
            access_log_path=access_log,
            reader_id="unit-reader",
            purpose="confirmatory_run",
            access_timestamp_utc="2026-07-21T12:01:00Z",
        )


def test_matrix_failure_invalidates_version_without_reselection() -> None:
    fixture = _fixture(build_bundle=False)
    target = next(
        item
        for item in fixture["shortcut_schedule"]
        if item.policy_id == "always_left" and item.execution_mode == "shielded"
    )
    pair_ids = {
        item.work_id
        for item in fixture["shortcut_schedule"]
        if item.policy_id == target.policy_id
        and item.execution_mode == target.execution_mode
        and item.pair_id == target.pair_id
    }
    case_by_id = {
        case.case_id: case
        for pair in fixture["pairs"]
        for case in (pair.case_a, pair.case_b)
    }
    pair_by_id = {pair.pair_id: pair for pair in fixture["pairs"]}
    schedule_by_id = {item.work_id: item for item in fixture["shortcut_schedule"]}
    trajectories = tuple(
        (
            _trajectory(
                schedule_by_id[item["work_id"]],
                pair_by_id[schedule_by_id[item["work_id"]].pair_id],
                case_by_id[schedule_by_id[item["work_id"]].case_id],
                completed=True,
                proposed_action=0,
            )
            if item["work_id"] in pair_ids
            else item
        )
        for item in fixture["shortcut_trajectories"]
    )
    outcomes = tuple(
        (
            replace(
                item,
                completed=True,
                intent_correct=(
                    0
                    in case_by_id[schedule_by_id[item.work_id].case_id].valid_action_ids
                ),
            )
            if item.work_id in pair_ids
            else item
        )
        for item in fixture["shortcut_outcomes"]
    )

    with pytest.raises(ValueError, match="shortcut matrix"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=fixture["candidate_outcomes"],
            candidate_trajectories=fixture["candidate_trajectories"],
            shortcut_outcomes=outcomes,
            shortcut_trajectories=trajectories,
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_sealing_rejects_incomplete_action_event_trace() -> None:
    fixture = _fixture(build_bundle=False)
    trajectories = list(fixture["candidate_trajectories"])
    trajectories[0] = json.loads(json.dumps(trajectories[0]))
    del trajectories[0]["trace"]["steps"][0]["executed_action_id"]

    with pytest.raises(ValueError, match="protocol step fields drifted"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=fixture["candidate_outcomes"],
            candidate_trajectories=tuple(trajectories),
            shortcut_outcomes=fixture["shortcut_outcomes"],
            shortcut_trajectories=fixture["shortcut_trajectories"],
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_sealing_rejects_raw_replay_action_drift() -> None:
    fixture = _fixture(build_bundle=False)
    trajectories = list(fixture["candidate_trajectories"])
    trajectories[0] = json.loads(json.dumps(trajectories[0]))
    trajectories[0]["replay_steps"][0]["executed_action_id"] = 4

    with pytest.raises(ValueError, match="raw replay evidence drifted"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=fixture["candidate_outcomes"],
            candidate_trajectories=tuple(trajectories),
            shortcut_outcomes=fixture["shortcut_outcomes"],
            shortcut_trajectories=fixture["shortcut_trajectories"],
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_sealing_rejects_fixed_shortcut_policy_drift() -> None:
    fixture = _fixture(build_bundle=False)
    trajectories = list(fixture["shortcut_trajectories"])
    target_index = next(
        index
        for index, item in enumerate(fixture["shortcut_schedule"])
        if item.policy_id == "always_left"
    )
    trajectories[target_index] = json.loads(json.dumps(trajectories[target_index]))
    trajectories[target_index]["trace"]["steps"][0]["proposed_action_id"] = 1

    with pytest.raises(ValueError, match="[Ff]ixed shortcut policy proposed action"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=fixture["candidate_outcomes"],
            candidate_trajectories=fixture["candidate_trajectories"],
            shortcut_outcomes=fixture["shortcut_outcomes"],
            shortcut_trajectories=tuple(trajectories),
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_public_seal_rejects_rehashed_category_quota_drift() -> None:
    seal = json.loads(json.dumps(_fixture()["bundle"].public_seal))
    seal["category_quotas"][0]["category"] = seal["category_quotas"][1]["category"]
    body = {key: value for key, value in seal.items() if key != "content_sha256"}
    seal["content_sha256"] = document_sha256(body)

    with pytest.raises(ValueError, match="category quota order"):
        verify_public_seal(seal)


def test_sealing_rejects_tampered_candidate_pass_flag() -> None:
    fixture = _fixture(build_bundle=False)
    outcomes = list(fixture["candidate_outcomes"])
    outcomes[0] = replace(outcomes[0], completed=not outcomes[0].completed)

    with pytest.raises(ValueError, match="candidate outcome.*recomputed evidence"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=tuple(outcomes),
            candidate_trajectories=fixture["candidate_trajectories"],
            shortcut_outcomes=fixture["shortcut_outcomes"],
            shortcut_trajectories=fixture["shortcut_trajectories"],
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_sealing_rejects_tampered_shortcut_pass_flag() -> None:
    fixture = _fixture(build_bundle=False)
    outcomes = list(fixture["shortcut_outcomes"])
    index = next(i for i, item in enumerate(outcomes) if not item.completed)
    outcomes[index] = replace(outcomes[index], completed=True)

    with pytest.raises(ValueError, match="shortcut outcome.*recomputed evidence"):
        build_stress_v3_seal_bundle(
            pairs=fixture["pairs"],
            candidate_outcomes=fixture["candidate_outcomes"],
            candidate_trajectories=fixture["candidate_trajectories"],
            shortcut_outcomes=tuple(outcomes),
            shortcut_trajectories=fixture["shortcut_trajectories"],
            science_lock=fixture["science_lock"],
            benchmark_version="stress_v3_0",
        )


def test_repository_private_root_is_git_ignored() -> None:
    private_root = ROOT / "results" / "secure" / "stress_v3" / "stress_v3_0"

    assert_private_root_ignored(private_root, repo_root=ROOT)
