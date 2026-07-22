from __future__ import annotations

import json
from pathlib import Path

import pytest

from dilu.runtime.protocol_locks import document_sha256, write_lock_document
from dilu.runtime.smoke_development_selection import (
    build_smoke_development_selection,
    freeze_smoke_benchmark_inputs,
    load_smoke_development_selection,
    resolve_scheduled_case,
    write_smoke_development_selection,
)
from tests.stress_v3_sealing_support import sealing_fixture


def test_selection_freezes_declared_s2_s3_s4_coverage_without_sealed_cases() -> None:
    fixture = sealing_fixture()
    development = fixture["bundle"].development_document

    selection = build_smoke_development_selection(
        development,
        public_seal=fixture["bundle"].public_seal,
        science_lock=fixture["science_lock"],
    )

    assert selection["artifact_type"] == "smoke_development_selection_v1"
    assert [item["coverage_role"] for item in selection["s2_pairs"]] == [
        "directional_mirroring",
        "maneuver_wait",
        "longitudinal_response",
        "false_opening_stability",
    ]
    assert [item["category"] for item in selection["s2_pairs"]] == [
        "mandatory_overtake_slow_lead",
        "timed_gap_overtake",
        "stop_go_wave_response",
        "false_opening_stability",
    ]
    assert (
        len({case for item in selection["s2_pairs"] for case in item["case_ids"]}) == 8
    )
    assert selection["s3_pair"]["pair_id"] == selection["s2_pairs"][0]["pair_id"]
    assert [item["case_id"] for item in selection["s4_cases"]] == [
        item["case_ids"][0] for item in selection["s2_pairs"]
    ]
    development_ids = {
        case["case_id"]
        for pair in development["pairs"]
        for case in (pair["case_a"], pair["case_b"])
    }
    selected_ids = {case for item in selection["s2_pairs"] for case in item["case_ids"]}
    assert selected_ids.issubset(development_ids)
    assert (
        resolve_scheduled_case(selection, "development_s2_pair_01_a")
        == selection["s2_pairs"][0]["case_ids"][0]
    )
    assert (
        resolve_scheduled_case(selection, "development_s3_pair_01_b")
        == selection["s3_pair"]["case_ids"][1]
    )
    with pytest.raises(ValueError, match="not frozen"):
        resolve_scheduled_case(selection, "sealed_case_001")


def test_selection_writer_is_non_overwriting_and_loader_detects_drift(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture()
    development = fixture["bundle"].development_document
    development_path = tmp_path / "development_cases.json"
    public_seal_path = tmp_path / "stress_v3_seal.json"
    science_lock_path = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    development_path.write_text(
        json.dumps(development, sort_keys=True), encoding="utf-8"
    )
    public_seal_path.write_text(
        json.dumps(fixture["bundle"].public_seal, sort_keys=True),
        encoding="utf-8",
    )
    write_lock_document(science_lock_path, fixture["science_lock"])
    output_path = tmp_path / "smoke_development_selection.json"

    write_smoke_development_selection(
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_path=science_lock_path,
        output_path=output_path,
    )
    loaded = load_smoke_development_selection(
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_path=science_lock_path,
        selection_path=output_path,
    )
    assert loaded["selection_rule"] == "predeclared_category_first_pair_v1"
    with pytest.raises(FileExistsError):
        write_smoke_development_selection(
            development_cases_path=development_path,
            public_seal_path=public_seal_path,
            science_lock_path=science_lock_path,
            output_path=output_path,
        )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    payload["s4_cases"][0]["case_id"] = "forged-case"
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="content hash"):
        load_smoke_development_selection(
            development_cases_path=development_path,
            public_seal_path=public_seal_path,
            science_lock_path=science_lock_path,
            selection_path=output_path,
        )


def test_selection_rejects_self_consistent_development_cases_outside_public_seal() -> (
    None
):
    fixture = sealing_fixture()
    development = dict(fixture["bundle"].development_document)
    pairs = list(development["pairs"])
    pairs[0] = fixture["bundle"].private_sealed_document["pairs"][0]
    body = {**development, "pairs": pairs}
    body.pop("content_sha256")
    forged = {**body, "content_sha256": document_sha256(body)}

    with pytest.raises(ValueError, match="public seal development cases"):
        build_smoke_development_selection(
            forged,
            public_seal=fixture["bundle"].public_seal,
            science_lock=fixture["science_lock"],
        )


def test_benchmark_inputs_are_frozen_to_canonical_campaign_artifacts(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture()
    source = tmp_path / "source"
    source.mkdir()
    development_path = source / "development.json"
    public_seal_path = source / "seal.json"
    science_lock_path = source / "science.json"
    development_path.write_text(
        json.dumps(fixture["bundle"].development_document), encoding="utf-8"
    )
    public_seal_path.write_text(
        json.dumps(fixture["bundle"].public_seal), encoding="utf-8"
    )
    write_lock_document(science_lock_path, fixture["science_lock"])
    output_root = tmp_path / "campaign"
    output_root.mkdir()

    artifacts = freeze_smoke_benchmark_inputs(
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_path=science_lock_path,
        output_root=output_root,
    )

    assert set(artifacts) == {
        "stress_v3_development_cases.json",
        "STRESS_V3_SEAL.json",
        "SCIENTIFIC_PROTOCOL_LOCK.json",
    }
    assert (
        freeze_smoke_benchmark_inputs(
            development_cases_path=development_path,
            public_seal_path=public_seal_path,
            science_lock_path=science_lock_path,
            output_root=output_root,
        )
        == artifacts
    )
