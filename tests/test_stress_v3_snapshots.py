from __future__ import annotations

from copy import deepcopy

import pytest

from dilu.runtime.highway_scenario_spec import normalize_scenario_spec
from dilu.runtime.stress_v3.snapshots import (
    canonical_scenario_diff,
    capture_observable_snapshot,
    nuisance_state_hash,
    shared_prefix_hash,
)


def test_observable_snapshot_is_canonical_and_excludes_privileged_fields() -> None:
    raw = _scenario()
    raw["hidden_target_vehicle_id"] = "lead-001"
    raw["endpoint_predicate"] = {"predicate_id": "privileged"}

    snapshot = capture_observable_snapshot(raw, decision_index=3)
    reordered = _scenario()
    reordered["vehicles"] = list(reversed(reordered["vehicles"]))
    reordered["events"] = list(reversed(reordered["events"]))

    assert snapshot == capture_observable_snapshot(reordered, decision_index=3)
    assert snapshot["decision_index"] == 3
    assert tuple(item["track_id"] for item in snapshot["vehicles"]) == (
        "gap-001",
        "lead-001",
    )
    assert "events" not in snapshot
    assert "role" not in snapshot["vehicles"][0]
    assert "hidden_target_vehicle_id" not in snapshot
    assert "endpoint_predicate" not in snapshot

    with pytest.raises(TypeError):
        snapshot["decision_index"] = 4  # type: ignore[index]


def test_nuisance_and_prefix_hashes_ignore_only_declared_intervention() -> None:
    left = capture_observable_snapshot(_scenario(opening_lane=0), decision_index=0)
    right = capture_observable_snapshot(_scenario(opening_lane=2), decision_index=0)

    assert nuisance_state_hash(
        left,
        intervention_paths=("vehicles.gap-001.lane_rank",),
    ) == nuisance_state_hash(
        right,
        intervention_paths=("vehicles.gap-001.lane_rank",),
    )
    assert nuisance_state_hash(left) != nuisance_state_hash(right)
    assert shared_prefix_hash((left,)) == shared_prefix_hash((deepcopy(left),))
    assert shared_prefix_hash((left,)) != shared_prefix_hash((left, right))


def test_canonical_diff_is_identity_keyed_and_reports_exact_nested_paths() -> None:
    left = _scenario(opening_lane=0)
    reordered = _scenario(opening_lane=0)
    reordered["vehicles"] = list(reversed(reordered["vehicles"]))
    reordered["events"] = list(reversed(reordered["events"]))
    assert canonical_scenario_diff(left, reordered) == ()

    right = _scenario(opening_lane=2)
    differences = canonical_scenario_diff(left, right)
    assert tuple(item.path for item in differences) == (
        "events.gap-open.lane_rank",
        "vehicles.gap-001.lane_rank",
    )
    assert all(item.value_a == 0 for item in differences)
    assert all(item.value_b == 2 for item in differences)

    drifted = _scenario(opening_lane=2)
    drifted["vehicles"][0]["speed_mps"] = 19.0
    paths = tuple(item.path for item in canonical_scenario_diff(left, drifted))
    assert paths == (
        "events.gap-open.lane_rank",
        "vehicles.gap-001.lane_rank",
        "vehicles.lead-001.speed_mps",
        "vehicles.lead-001.target_speed_mps",
    )


def test_stress_v3_identity_mode_rejects_implicit_or_duplicate_ids() -> None:
    missing_vehicle_id = _scenario()
    del missing_vehicle_id["vehicles"][0]["id"]
    with pytest.raises(ValueError, match="explicit vehicle id"):
        normalize_scenario_spec(missing_vehicle_id, require_explicit_ids=True)

    missing_event_id = _scenario()
    del missing_event_id["events"][0]["id"]
    with pytest.raises(ValueError, match="id cannot be empty"):
        normalize_scenario_spec(missing_event_id, require_explicit_ids=True)

    duplicate = _scenario()
    duplicate["vehicles"][1]["id"] = duplicate["vehicles"][0]["id"]
    with pytest.raises(ValueError, match="duplicate vehicle id"):
        normalize_scenario_spec(duplicate, require_explicit_ids=True)


def test_snapshot_rejects_non_observable_or_malformed_state() -> None:
    with pytest.raises(ValueError, match="decision_index"):
        capture_observable_snapshot(_scenario(), decision_index=-1)
    with pytest.raises(ValueError, match="non-empty"):
        shared_prefix_hash(())
    with pytest.raises(ValueError, match="Unknown intervention path"):
        nuisance_state_hash(
            capture_observable_snapshot(_scenario(), decision_index=0),
            intervention_paths=("vehicles.missing.lane_rank",),
        )


def _scenario(*, opening_lane: int = 0) -> dict[str, object]:
    return {
        "clear_existing_vehicles": True,
        "ego": {"lane_rank": 1, "x_m": 10.0, "speed_mps": 24.0},
        "vehicles": [
            {
                "id": "lead-001",
                "role": "lead",
                "lane_rank": 1,
                "x_m": 35.0,
                "speed_mps": 18.0,
            },
            {
                "id": "gap-001",
                "role": "traffic",
                "lane_rank": opening_lane,
                "x_m": 28.0,
                "speed_mps": 24.0,
            },
        ],
        "events": [
            {
                "id": "gap-open",
                "type": "reposition_vehicle",
                "step": 4,
                "vehicle_id": "gap-001",
                "lane_rank": opening_lane,
                "x_m": 48.0,
            },
            {
                "id": "lead-slow",
                "type": "set_speed",
                "step": 2,
                "vehicle_id": "lead-001",
                "speed_mps": 14.0,
            },
        ],
    }
