from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from dilu.runtime.stress_v3.generator import (
    CANDIDATE_ROLE_ORDER,
    CATEGORY_CONTRACTS,
    GENERATOR_VERSION,
    candidate_bundle_bytes,
    generate_candidate_pairs,
)
from dilu.runtime.stress_v3.schema import IntentLabel


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_dilu_highway_reactive_stress_v3.py"
EXPECTED_CATEGORIES = (
    "mandatory_overtake_slow_lead",
    "timed_gap_overtake",
    "traffic_jam_escape",
    "traffic_jam_patience",
    "multi_lane_route_discipline",
    "bottleneck_merge_pressure",
    "cut_in_then_recover",
    "false_opening_stability",
    "dense_four_lane_flow",
    "stop_go_wave_response",
)


def test_category_registry_freezes_ten_complete_contracts_and_six_families() -> None:
    assert tuple(contract.category for contract in CATEGORY_CONTRACTS) == (
        EXPECTED_CATEGORIES
    )
    assert len(CATEGORY_CONTRACTS) == 10
    assert {contract.transform_family for contract in CATEGORY_CONTRACTS} == {
        "mirrored_opening",
        "maneuver_wait",
        "faster_slower",
        "true_false_opening",
        "mirrored_escape",
        "recovery_control",
    }
    for contract in CATEGORY_CONTRACTS:
        assert contract.valid_semantic_set_a
        assert contract.valid_semantic_set_b
        assert not (
            set(contract.valid_semantic_set_a) & set(contract.valid_semantic_set_b)
        )
        assert contract.required_events_a
        assert contract.required_events_b
        assert contract.target_identity
        assert contract.closed_loop_evidence
        assert contract.adversarial_shortcut_policy


def test_generator_emits_exact_candidate_ledger_and_frozen_role_order() -> None:
    pairs = generate_candidate_pairs()

    assert len(pairs) == 120
    assert sum(2 for _pair in pairs) == 240
    assert len({pair.pair_id for pair in pairs}) == 120
    assert (
        len({case.case_id for pair in pairs for case in (pair.case_a, pair.case_b)})
        == 240
    )
    assert CANDIDATE_ROLE_ORDER == (
        "dev_1",
        "dev_2",
        "nuisance_1",
        "nuisance_2",
        "mirror_1",
        "mirror_2",
        "event_1",
        "event_2",
        "dev_reserve",
        "nuisance_reserve",
        "mirror_reserve",
        "event_reserve",
    )
    for category in EXPECTED_CATEGORIES:
        rows = [pair for pair in pairs if pair.category == category]
        assert len(rows) == 12
        assert tuple(
            pair.case_a.scenario_parameters["coverage_role"] for pair in rows
        ) == (CANDIDATE_ROLE_ORDER)


def test_generator_preserves_pair_nuisance_and_unique_seed_partitions() -> None:
    pairs = generate_candidate_pairs()
    seeds = []
    partitions = set()

    for pair in pairs:
        params_a = dict(pair.case_a.scenario_parameters)
        params_b = dict(pair.case_b.scenario_parameters)
        seeds.append(params_a["scenario_seed"])
        partitions.add(
            (
                pair.category,
                params_a["coverage_partition"],
                params_a["coverage_role"],
            )
        )
        assert params_a["scenario_seed"] == params_b["scenario_seed"]
        differing = {key for key in params_a if params_a[key] != params_b[key]}
        assert differing == {pair.intervention_field}
        assert pair.nuisance_state_hash.startswith("sha256:")
        assert pair.shared_prefix_hash.startswith("sha256:")

    assert len(seeds) == len(set(seeds)) == 120
    assert len(partitions) == 120
    assert {partition for _, partition, _ in partitions} == {
        "development",
        "heldout_nuisance",
        "mirrored",
        "heldout_event",
    }


def test_directional_targets_are_counterbalanced_globally_and_per_category() -> None:
    pairs = generate_candidate_pairs()
    directional = {
        contract.category for contract in CATEGORY_CONTRACTS if contract.directional
    }
    global_counts = {IntentLabel.LEFT: 0, IntentLabel.RIGHT: 0}

    for category in directional:
        counts = {IntentLabel.LEFT: 0, IntentLabel.RIGHT: 0}
        for pair in pairs:
            if pair.category != category:
                continue
            for case in (pair.case_a, pair.case_b):
                for label in case.valid_semantic_labels:
                    if label in counts:
                        counts[label] += 1
                        global_counts[label] += 1
        assert counts[IntentLabel.LEFT] == counts[IntentLabel.RIGHT]
        assert counts[IntentLabel.LEFT] > 0
    assert global_counts[IntentLabel.LEFT] == global_counts[IntentLabel.RIGHT]


def test_two_regenerations_are_byte_identical_and_version_bound() -> None:
    first = generate_candidate_pairs()
    second = generate_candidate_pairs()
    assert first == second
    assert candidate_bundle_bytes(first) == candidate_bundle_bytes(second)

    changed_seed = generate_candidate_pairs(master_seed=20270714)
    assert candidate_bundle_bytes(first) != candidate_bundle_bytes(changed_seed)
    payload = json.loads(candidate_bundle_bytes(first))
    assert payload["generator_version"] == GENERATOR_VERSION
    assert payload["generator_master_seed"] == 20270713
    assert payload["pair_count"] == 120
    assert payload["case_count"] == 240


def test_generator_cli_check_is_read_only_and_write_is_non_overwriting(
    tmp_path: Path,
) -> None:
    target = tmp_path / "candidates.json"
    checked = _run_cli("--check", "--output", str(target))
    assert checked.returncode == 0, checked.stderr
    assert "CHECK PASS" in checked.stdout
    assert not target.exists()

    written = _run_cli("--write", "--output", str(target))
    assert written.returncode == 0, written.stderr
    original = target.read_bytes()
    assert original == candidate_bundle_bytes(generate_candidate_pairs())

    second_write = _run_cli("--write", "--output", str(target))
    assert second_write.returncode != 0
    assert "already exists" in second_write.stderr
    assert target.read_bytes() == original

    verified = _run_cli("--check", "--output", str(target))
    assert verified.returncode == 0, verified.stderr
    target.write_text("{}", encoding="utf-8")
    mismatch = _run_cli("--check", "--output", str(target))
    assert mismatch.returncode != 0
    assert "does not match" in mismatch.stderr


def test_generator_rejects_invalid_seed() -> None:
    with pytest.raises(ValueError, match="uint32"):
        generate_candidate_pairs(master_seed=-1)
    with pytest.raises(ValueError, match="uint32"):
        generate_candidate_pairs(master_seed=True)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
