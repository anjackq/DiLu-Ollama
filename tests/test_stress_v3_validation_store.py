from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.validation_authorization import (
    build_candidate_authorization,
)
from dilu.runtime.stress_v3.validation_campaign import (
    build_candidate_campaign_plan,
)
from dilu.runtime.stress_v3.validation_store import CandidateCampaignStore


SOURCE_SHA256 = "sha256:" + "b" * 64
RUNTIME_SHA256 = "sha256:" + "c" * 64


def test_store_binds_manifest_before_accepting_an_episode(tmp_path: Path) -> None:
    plan, authorization = _plan_and_authorization()
    root = tmp_path / "candidate-private"

    store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        private_root_checker=lambda _path: None,
    )

    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["candidate_episode_budget"] == 720
    assert manifest["schedule_sha256"] == plan.schedule_sha256
    assert manifest["source_state_sha256"] == SOURCE_SHA256
    assert manifest["authorization_sha256"] == authorization["content_sha256"]
    assert len(store.pending_items()) == 720
    with pytest.raises(FileExistsError):
        CandidateCampaignStore.open(
            root=root,
            plan=plan,
            authorization=authorization,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            private_root_checker=lambda _path: None,
        )


def test_store_records_and_resumes_verified_episode_evidence(tmp_path: Path) -> None:
    plan, authorization = _plan_and_authorization()
    root = tmp_path / "candidate-private"
    store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        private_root_checker=lambda _path: None,
    )
    work = plan.schedule[0]

    artifact = store.record_episode(work=work, episode=_episode(work))

    assert artifact.exists()
    assert len(store.pending_items()) == 719
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )
    assert len(resumed.pending_items()) == 719
    assert resumed.completed_work_ids == (work.work_id,)
    assert resumed.trajectories() == (_episode(work)["stress_v3_trajectory"],)
    with pytest.raises(FileExistsError):
        resumed.record_episode(work=work, episode=_episode(work))


def test_resume_reconciles_atomic_episode_written_before_checkpoint(
    tmp_path: Path,
) -> None:
    plan, authorization = _plan_and_authorization()
    root = tmp_path / "candidate-private"
    store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        private_root_checker=lambda _path: None,
    )
    work = plan.schedule[0]
    store.record_episode(work=work, episode=_episode(work))
    checkpoint = json.loads((root / "CHECKPOINT.json").read_text(encoding="utf-8"))
    checkpoint["completed"] = []
    checkpoint.pop("content_sha256")
    from dilu.runtime.protocol_locks import document_sha256

    checkpoint["content_sha256"] = document_sha256(checkpoint)
    write_json_atomic(str(root / "CHECKPOINT.json"), checkpoint)

    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    assert resumed.completed_work_ids == (work.work_id,)
    repaired = json.loads((root / "CHECKPOINT.json").read_text(encoding="utf-8"))
    assert repaired["completed"][0]["work_id"] == work.work_id


def test_resume_fails_closed_on_episode_or_manifest_tamper(tmp_path: Path) -> None:
    plan, authorization = _plan_and_authorization()
    root = tmp_path / "candidate-private"
    store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        private_root_checker=lambda _path: None,
    )
    work = plan.schedule[0]
    artifact = store.record_episode(work=work, episode=_episode(work))
    tampered = json.loads(artifact.read_text(encoding="utf-8"))
    tampered["episode"]["error"] = "tampered"
    artifact.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="hash|integrity"):
        CandidateCampaignStore.open(
            root=root,
            plan=plan,
            authorization=authorization,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            resume=True,
            private_root_checker=lambda _path: None,
        )

    drifted = deepcopy(authorization)
    drifted["source_state_sha256"] = "sha256:" + "c" * 64
    with pytest.raises(ValueError, match="hash|binding"):
        CandidateCampaignStore.open(
            root=tmp_path / "other",
            plan=plan,
            authorization=drifted,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            private_root_checker=lambda _path: None,
        )


def _plan_and_authorization():
    plan = build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    authorization = build_candidate_authorization(
        plan=plan,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        authorization_id="owner-approved-candidate-v1",
    )
    return plan, authorization


def _episode(work: object) -> dict[str, object]:
    trajectory = {
        "work_id": work.work_id,
        "trace": {
            "case_id": work.case_id,
            "policy_id": work.policy_id,
            "execution_mode": work.execution_mode,
            "steps": [],
            "event_ids": [],
            "terminal_safe": False,
            "error": "mocked-before-real-simulation",
        },
        "replay_steps": [],
    }
    return {
        "error": "mocked-before-real-simulation",
        "stress_v3_trajectory": trajectory,
    }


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
