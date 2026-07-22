from __future__ import annotations

import importlib.util

import pytest

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3 import validation_campaign
from dilu.runtime.stress_v3.generator import generate_candidate_pairs


def test_validation_campaign_module_exists() -> None:
    assert (
        importlib.util.find_spec("dilu.runtime.stress_v3.validation_campaign")
        is not None
    )


def test_candidate_campaign_plan_binds_720_work_items_to_runtime_cases() -> None:
    pairs = generate_candidate_pairs()
    science_lock = _science_lock()

    first = validation_campaign.build_candidate_campaign_plan(
        pairs=pairs,
        science_lock=science_lock,
    )
    second = validation_campaign.build_candidate_campaign_plan(
        pairs=pairs,
        science_lock=science_lock,
    )
    document = validation_campaign.candidate_plan_document(first)

    assert first == second
    assert len(first.runtime_bundles) == 240
    assert len(first.schedule) == 720
    assert len({item.work_id for item in first.schedule}) == 720
    assert {item.execution_mode for item in first.schedule} == {
        "unshielded_operational"
    }
    assert {item.case_id for item in first.schedule} == {
        item.simulator_case.case_id for item in first.runtime_bundles
    }
    assert document["artifact_type"] == "stress_v3_candidate_campaign_plan_v1"
    assert document["candidate_pairs"] == 120
    assert document["candidate_cases"] == 240
    assert document["candidate_episodes"] == 720
    assert document["downstream_shortcut_episodes"] == 1560
    assert document["schedule_sha256"].startswith("sha256:")
    assert document["science_lock_sha256"].startswith("sha256:")
    assert document["candidate_bundle_sha256"].startswith("sha256:")
    assert "path" not in str(document).lower()


def test_candidate_work_item_execution_binds_policy_case_and_evidence() -> None:
    plan = validation_campaign.build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    work = plan.schedule[0]
    captured: dict[str, object] = {}

    def fake_episode_runner(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        adapter = kwargs["stress_v3_evidence_adapter"]
        bundle = kwargs["stress_v3_runtime_bundle"]
        return {
            "error": None,
            "stress_v3_trajectory": {
                "work_id": kwargs["stress_v3_work_id"],
                "trace": {},
                "replay_steps": [],
            },
            "adapter_type": type(adapter).__name__,
            "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
            "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
            "stress_v3_source_pair_fingerprint": (
                bundle.lineage.source_pair_fingerprint
            ),
            "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
        }

    episode = validation_campaign.execute_candidate_work_item(
        plan=plan,
        work=work,
        config={"simulation_duration": 12},
        env_config_map={"highway-v0": {}},
        env_type="highway-v0",
        episode_runner=fake_episode_runner,
    )

    bundle = captured["stress_v3_runtime_bundle"]
    assert captured["stress_v3_work_id"] == work.work_id
    assert captured["case"] == bundle.simulator_case.to_dict()
    assert captured["safety_shields_enabled"] is False
    assert captured["policy"].name == work.policy_id
    assert episode["stress_v3_trajectory"]["work_id"] == work.work_id


def test_candidate_work_item_rejects_missing_runtime_lineage() -> None:
    plan = validation_campaign.build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    work = plan.schedule[0]

    def lineage_free_runner(**kwargs: object) -> dict[str, object]:
        return {
            "stress_v3_trajectory": {
                "work_id": kwargs["stress_v3_work_id"],
                "trace": {},
                "replay_steps": [],
            }
        }

    with pytest.raises(ValueError, match="lineage"):
        validation_campaign.execute_candidate_work_item(
            plan=plan,
            work=work,
            config={"simulation_duration": 12},
            env_config_map={"highway-v0": {}},
            env_type="highway-v0",
            episode_runner=lineage_free_runner,
        )


def test_candidate_runtime_binding_covers_config_environment_and_shield_mode() -> None:
    first = validation_campaign.candidate_runtime_binding_document(
        config={"simulation_duration": 12, "policy_frequency": 1},
        env_type="highway-fast-v0",
        env_config_map={"highway-fast-v0": {"lanes_count": 4}},
    )
    second = validation_campaign.candidate_runtime_binding_document(
        config={"simulation_duration": 13, "policy_frequency": 1},
        env_type="highway-fast-v0",
        env_config_map={"highway-fast-v0": {"lanes_count": 4}},
    )

    assert first["artifact_type"] == "stress_v3_candidate_runtime_binding_v1"
    assert first["safety_shields_enabled"] is False
    assert first["execution_mode"] == "unshielded_operational"
    assert first["content_sha256"].startswith("sha256:")
    assert first["content_sha256"] != second["content_sha256"]
    assert "simulation_duration" not in first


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
