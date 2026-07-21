from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from dilu.runtime.stress_v3.schema import (
    CounterfactualCase,
    CounterfactualPair,
    DecisionSnapshotKey,
    DecisionWindow,
    IntentLabel,
    build_benchmark_document,
    load_pair_document,
    pair_document,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "iclr2027" / "stress_v3_pair.schema.json"
SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def test_pair_schema_is_frozen_complete_and_canonical() -> None:
    pair = _pair()

    assert tuple(label.value for label in IntentLabel) == (
        "LEFT",
        "IDLE",
        "RIGHT",
        "FASTER",
        "SLOWER",
        "AMBIGUOUS",
        "NONE",
    )
    assert pair.case_a.snapshot_key == pair.case_b.snapshot_key
    assert pair.case_a.intervention_value == "left"
    assert pair.case_b.intervention_value == "right"
    assert pair.pair_fingerprint().startswith("sha256:")
    with pytest.raises(dataclasses.FrozenInstanceError):
        pair.pair_id = "changed"  # type: ignore[misc]

    first = pair_document(pair)
    reordered = _pair(parameter_order=("weather", "opening_side", "lead_speed"))
    second = pair_document(reordered)
    assert first == second
    assert json.dumps(first, sort_keys=True, separators=(",", ":")) == json.dumps(
        second,
        sort_keys=True,
        separators=(",", ":"),
    )


def test_pair_rejects_ambiguous_or_undeclared_differences() -> None:
    with pytest.raises(ValueError, match="distinct"):
        _pair(value_b="left")
    with pytest.raises(ValueError, match="semantic sets must be disjoint"):
        _pair(semantic_b=(IntentLabel.LEFT, IntentLabel.RIGHT))
    with pytest.raises(ValueError, match="action sets must be disjoint"):
        _pair(action_b=(0, 2))
    with pytest.raises(ValueError, match="exactly the declared intervention"):
        _pair(case_b_overrides={"weather": "rain", "opening_side": "right"})
    with pytest.raises(ValueError, match="A and B"):
        _pair(member_b="A")


def test_mapping_loader_rejects_missing_snapshot_and_unknown_fields() -> None:
    document = pair_document(_pair())
    del document["case_a"]["snapshot_key"]
    with pytest.raises(ValueError, match="fields drifted"):
        load_pair_document(document)

    document = pair_document(_pair())
    document["case_b"]["undeclared"] = True
    with pytest.raises(ValueError, match="fields drifted"):
        load_pair_document(document)


def test_benchmark_document_rejects_duplicate_pair_and_case_ids() -> None:
    first = _pair(pair_id="pair-001", case_a_id="case-001-a", case_b_id="case-001-b")
    duplicate_pair = _pair(
        pair_id="pair-001",
        case_a_id="case-002-a",
        case_b_id="case-002-b",
    )
    duplicate_case = _pair(
        pair_id="pair-002",
        case_a_id="case-001-a",
        case_b_id="case-002-b",
    )

    with pytest.raises(ValueError, match="Duplicate pair_id"):
        build_benchmark_document(
            (first, duplicate_pair), benchmark_version="stress_v3_0"
        )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        build_benchmark_document(
            (first, duplicate_case), benchmark_version="stress_v3_0"
        )

    document = build_benchmark_document((first,), benchmark_version="stress_v3_0")
    assert document["pair_count"] == 1
    assert document["case_count"] == 2
    assert document["benchmark_fingerprint"].startswith("sha256:")


def test_public_json_schema_matches_python_structural_contract() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    valid = pair_document(_pair())

    validator.validate(valid)
    assert load_pair_document(valid) == _pair()

    missing = pair_document(_pair())
    del missing["eligible_decision_window"]
    assert list(validator.iter_errors(missing))
    with pytest.raises(ValueError, match="fields drifted"):
        load_pair_document(missing)

    extra = pair_document(_pair())
    extra["local_path"] = "forbidden"
    assert list(validator.iter_errors(extra))
    with pytest.raises(ValueError, match="fields drifted"):
        load_pair_document(extra)

    tampered = pair_document(_pair())
    tampered["value_a"] = "right"
    validator.validate(tampered)
    with pytest.raises(ValueError, match="fingerprint did not verify"):
        load_pair_document(tampered)


def _pair(
    *,
    pair_id: str = "pair-001",
    case_a_id: str = "case-001-a",
    case_b_id: str = "case-001-b",
    member_b: str = "B",
    value_b: str = "right",
    semantic_b: tuple[IntentLabel, ...] = (IntentLabel.RIGHT,),
    action_b: tuple[int, ...] = (2,),
    case_b_overrides: dict[str, object] | None = None,
    parameter_order: tuple[str, ...] = ("lead_speed", "opening_side", "weather"),
) -> CounterfactualPair:
    values_a: dict[str, object] = {
        "lead_speed": 18.0,
        "opening_side": "left",
        "weather": "clear",
    }
    values_b: dict[str, object] = {
        "lead_speed": 18.0,
        "opening_side": value_b,
        "weather": "clear",
    }
    values_b.update(case_b_overrides or {})
    params_a = {key: values_a[key] for key in parameter_order}
    params_b = {key: values_b[key] for key in parameter_order}
    snapshot = DecisionSnapshotKey(
        pair_id=pair_id,
        decision_snapshot_id="snapshot-001",
        nuisance_state_hash=SHA_A,
        shared_prefix_hash=SHA_B,
    )
    common = {
        "pair_id": pair_id,
        "template_id": "mandatory_overtake",
        "category": "mandatory_overtake",
        "intervention_field": "opening_side",
        "snapshot_key": snapshot,
        "required_event_ids": ("gap_open", "target_transition", "pass_lead"),
        "endpoint_predicate": {
            "predicate_id": "overtake_terminal_v1",
            "target_vehicle_id": "lead-001",
        },
    }
    return CounterfactualPair(
        pair_id=pair_id,
        template_id="mandatory_overtake",
        category="mandatory_overtake",
        intervention_field="opening_side",
        value_a="left",
        value_b=value_b,
        nuisance_state_hash=SHA_A,
        shared_prefix_hash=SHA_B,
        decision_snapshot_key=snapshot,
        eligible_decision_window=DecisionWindow(start_index=0, end_index=4),
        case_a=CounterfactualCase(
            case_id=case_a_id,
            member="A",
            intervention_value="left",
            scenario_parameters=params_a,
            valid_action_ids=(0,),
            valid_semantic_labels=(IntentLabel.LEFT,),
            **common,
        ),
        case_b=CounterfactualCase(
            case_id=case_b_id,
            member=member_b,
            intervention_value=value_b,
            scenario_parameters=params_b,
            valid_action_ids=action_b,
            valid_semantic_labels=semantic_b,
            **common,
        ),
    )
