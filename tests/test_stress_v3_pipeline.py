from __future__ import annotations

import builtins
import json
from pathlib import Path
import sys
from typing import Mapping

from jsonschema import Draft202012Validator
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_stress_v3_pipeline_is_deterministic_and_has_no_llm_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imported_before = set(sys.modules)
    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if "ollama" in name.lower() or "model_policy" in name.lower():
            raise AssertionError(f"Stress V3 pipeline imported an LLM client: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    from dilu.runtime.stress_v3 import (
        StressV3EpisodeEvaluator,
        StressV3PredicateSpec,
        build_benchmark_document,
        generate_candidate_pairs,
        load_pair_document,
        pair_document,
    )
    from dilu.runtime.stress_v3.replay_validator import validate_replay
    from dilu.runtime.stress_v3.snapshots import canonical_scenario_diff
    from tests.stress_v3_sealing_support import sealing_fixture

    pairs = generate_candidate_pairs()
    tiny_pairs = _two_category_pairs(pairs)
    tiny_document = build_benchmark_document(
        tiny_pairs,
        benchmark_version="stress_v3_pipeline_fixture",
    )
    _validate_tiny_schema(tiny_document)
    assert (
        tuple(load_pair_document(pair_document(pair)) for pair in tiny_pairs)
        == tiny_pairs
    )

    differences = canonical_scenario_diff(
        _observable_scenario(opening_lane=0),
        _observable_scenario(opening_lane=2),
    )
    assert tuple(item.path for item in differences) == (
        "events.gap-open.lane_rank",
        "vehicles.gap.lane_rank",
    )

    case = tiny_pairs[0].case_a
    target_lane = _target_lane(case)
    predicate = StressV3EpisodeEvaluator.from_spec(
        StressV3PredicateSpec(
            target_lane_rank=target_lane,
            target_vehicle_id=str(case.endpoint_predicate["target_identity"]),
            required_event_ids=case.required_event_ids,
            opportunity_start_step=0,
            opportunity_end_step=2,
        )
    )
    predicate.record_step(_predicate_step(case, target_lane))
    assert predicate.evaluate().task_completed
    replay = validate_replay(
        _replay_spec(case, target_lane),
        (_replay_step(case, target_lane),),
    )
    assert replay.valid

    first = sealing_fixture()
    second = sealing_fixture()
    _assert_full_validation_and_seal(first)
    assert _bundle_hashes(first["bundle"]) == _bundle_hashes(second["bundle"])

    first_annotation = _annotation_round_trip(tiny_pairs)
    second_annotation = _annotation_round_trip(tiny_pairs)
    assert first_annotation == second_annotation

    newly_imported = set(sys.modules) - imported_before
    assert not any(
        "ollama" in name.lower() or "model_policy" in name.lower()
        for name in newly_imported
    )


def _two_category_pairs(pairs: tuple[object, ...]) -> tuple[object, ...]:
    categories = tuple(dict.fromkeys(pair.category for pair in pairs))[:2]
    selected = tuple(
        pair
        for pair in pairs
        if pair.category in categories
        and pair.case_a.scenario_parameters["coverage_role"] in {"dev_1", "dev_2"}
    )
    assert len(categories) == 2
    assert len(selected) == 4
    assert {pair.category for pair in selected} == set(categories)
    return selected


def _validate_tiny_schema(document: Mapping[str, object]) -> None:
    schema = json.loads(
        (ROOT / "schemas" / "iclr2027" / "stress_v3_pair.schema.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert document["pair_count"] == 4
    assert document["case_count"] == 8
    for pair in document["pairs"]:
        validator.validate(pair)


def _target_lane(case: object) -> int:
    initial_lane = int(case.scenario_parameters["ego_lane_rank"])
    action = int(case.valid_action_ids[0])
    if action == 0:
        return initial_lane - 1
    if action == 2:
        return initial_lane + 1
    raise AssertionError("Pipeline predicate fixture requires a lane-change case.")


def _predicate_step(case: object, target_lane: int) -> object:
    from dilu.runtime.stress_v3 import TemporalStepEvidence

    initial_lane = int(case.scenario_parameters["ego_lane_rank"])
    action = int(case.valid_action_ids[0])
    return TemporalStepEvidence(
        step_index=1,
        executed_lane_from=initial_lane,
        executed_lane_to=target_lane,
        passed_vehicle_ids=(str(case.endpoint_predicate["target_identity"]),),
        applied_event_ids=case.required_event_ids,
        proposed_action_id=action,
        parsed_action_id=action,
        final_action_id=action,
        executed_action_id=action,
    )


def _replay_spec(case: object, target_lane: int) -> object:
    from dilu.runtime.stress_v3 import ReplayValidationSpec

    return ReplayValidationSpec(
        initial_lane_rank=int(case.scenario_parameters["ego_lane_rank"]),
        target_lane_rank=target_lane,
        target_vehicle_id=str(case.endpoint_predicate["target_identity"]),
        required_event_ids=case.required_event_ids,
        opportunity_start_step=0,
        opportunity_end_step=2,
        required_action_ids=tuple(case.valid_action_ids),
    )


def _replay_step(case: object, target_lane: int) -> object:
    from dilu.runtime.stress_v3 import ReplayStepRecord

    target = str(case.endpoint_predicate["target_identity"])
    return ReplayStepRecord(
        step_index=1,
        ego_lane_rank=target_lane,
        ego_x_m=20.0,
        ego_speed_mps=20.0,
        vehicle_x_by_id={target: 10.0},
        applied_event_ids=case.required_event_ids,
        executed_action_id=int(case.valid_action_ids[0]),
        reported_task_completed=True,
        terminal_safe=True,
    )


def _assert_full_validation_and_seal(fixture: Mapping[str, object]) -> None:
    bundle = fixture["bundle"]
    validation = bundle.candidate_validation_private_document
    selection = validation["selection"]
    roles = {row["trace"]["policy_id"] for row in validation["trajectories"]}
    assert validation["candidate_episode_count"] == 720
    assert len(selection["pair_audits"]) == 120
    assert all(len(audit["gate_results"]) == 7 for audit in selection["pair_audits"])
    assert {
        "stress_v3_observable_oracle_v1",
        "stress_v3_privileged_oracle_v1",
    }.issubset(roles)
    assert bundle.shortcut_matrix_private_document["episode_count"] == 1_560
    assert bundle.development_document["case_count"] == 40
    assert bundle.private_sealed_document["case_count"] == 120
    assert bundle.public_seal["status"] == "passed"


def _bundle_hashes(bundle: object) -> tuple[str, ...]:
    from dilu.runtime.protocol_locks import document_sha256

    return tuple(
        document_sha256(getattr(bundle, name))
        for name in (
            "candidate_bundle_private_document",
            "candidate_validation_private_document",
            "shortcut_matrix_private_document",
            "development_document",
            "private_sealed_document",
            "audit_summary",
            "public_seal",
        )
    )


def _annotation_round_trip(
    pairs: tuple[object, ...],
) -> tuple[str, str]:
    from dilu.runtime.stress_v3 import (
        build_blinded_annotation_batch,
        ingest_blinded_annotations,
        verify_annotation_result,
    )

    cases = tuple(case for pair in pairs for case in (pair.case_a, pair.case_b))
    responses = [
        {
            "response_id": case.case_id,
            "raw_response": f"Intent: {case.valid_semantic_labels[0].value}",
            "is_first_eligible_snapshot": True,
            "model": "must-not-leak",
            "condition": "must-not-leak",
        }
        for case in cases
    ]
    batch = build_blinded_annotation_batch(
        responses,
        purpose="main_endpoint",
        blinding_key=b"stress-v3-pipeline-fixed-blinding-key",
    )
    labels_by_response = {
        case.case_id: case.valid_semantic_labels[0].value for case in cases
    }
    response_by_annotation = {
        item["annotation_id"]: item["response_id"]
        for item in batch.private_manifest["items"]
    }
    labels = tuple(
        labels_by_response[response_by_annotation[row["annotation_id"]]]
        for row in batch.public_rows
    )
    result = ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        _annotation_labels(batch.public_rows, labels, "annotator-a"),
        _annotation_labels(batch.public_rows, labels, "annotator-b"),
        (),
        purpose="main_endpoint",
    )
    coverage = verify_annotation_result(
        batch.public_rows,
        batch.private_manifest,
        result.final_rows,
        purpose="main_endpoint",
        expected_count=len(cases),
    )
    return batch.batch_sha256, coverage["final_labels_sha256"]


def _annotation_labels(
    rows: tuple[Mapping[str, object], ...],
    labels: tuple[str, ...],
    annotator_id: str,
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "artifact_type": "stress_v3_annotator_label_v1",
            "schema_version": 1,
            "annotation_id": row["annotation_id"],
            "label": label,
            "annotator_id": annotator_id,
            "batch_sha256": row["batch_sha256"],
        }
        for row, label in zip(rows, labels, strict=True)
    )


def _observable_scenario(*, opening_lane: int) -> dict[str, object]:
    return {
        "clear_existing_vehicles": True,
        "ego": {"lane_rank": 1, "x_m": 10.0, "speed_mps": 24.0},
        "vehicles": [
            {
                "id": "lead",
                "lane_rank": 1,
                "x_m": 35.0,
                "speed_mps": 18.0,
            },
            {
                "id": "gap",
                "lane_rank": opening_lane,
                "x_m": 28.0,
                "speed_mps": 24.0,
            },
        ],
        "events": [
            {
                "id": "gap-open",
                "type": "reposition_vehicle",
                "step": 1,
                "vehicle_id": "gap",
                "lane_rank": opening_lane,
                "x_m": 48.0,
            }
        ],
    }
