from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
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
from dilu.runtime.stress_v3._validation_models import CandidateValidationOutcome
from dilu.runtime.stress_v3.validation_store import CandidateCampaignStore
from tests.stress_v3_sealing_support import sealing_fixture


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
    invocation = store.begin_invocation(max_episodes=1)
    store.claim_episode(work=work, invocation=invocation)

    artifact = store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )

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
        resumed.record_episode(
            work=work,
            episode=_episode(work),
            invocation=invocation,
            verified_outcome=_valid_outcome(work),
        )


def test_store_rejects_forged_verified_outcome_before_episode_persistence(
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
    invocation = store.begin_invocation(max_episodes=1)
    work = plan.schedule[0]
    observed = _valid_outcome(work)
    forged = CandidateValidationOutcome(
        **{
            **observed.to_dict(),
            "completed": not observed.completed,
        }
    )
    store.claim_episode(work=work, invocation=invocation)

    with pytest.raises(ValueError, match="recomputed|verified outcome"):
        store.record_episode(
            work=work,
            episode=_episode(work),
            invocation=invocation,
            verified_outcome=forged,
        )
    assert store.completed_work_ids == ()
    assert not tuple((root / "episodes").glob("*.json"))


def test_resume_recomputes_self_consistently_rehashed_outcome(tmp_path: Path) -> None:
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
    invocation = store.begin_invocation(max_episodes=1)
    work = plan.schedule[0]
    store.claim_episode(work=work, invocation=invocation)
    path = store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["verified_outcome"]["completed"] = not artifact["verified_outcome"][
        "completed"
    ]
    from dilu.runtime.protocol_locks import document_sha256

    artifact["verified_outcome_sha256"] = document_sha256(artifact["verified_outcome"])
    body = {key: value for key, value in artifact.items() if key != "content_sha256"}
    artifact["content_sha256"] = document_sha256(body)
    write_json_atomic(str(path), artifact)
    checkpoint_path = root / "CHECKPOINT.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["completed"][0]["artifact_sha256"] = artifact["content_sha256"]
    checkpoint_body = {
        key: value for key, value in checkpoint.items() if key != "content_sha256"
    }
    checkpoint["content_sha256"] = document_sha256(checkpoint_body)
    write_json_atomic(str(checkpoint_path), checkpoint)

    with pytest.raises(ValueError, match="recomputed|verified outcome"):
        CandidateCampaignStore.open(
            root=root,
            plan=plan,
            authorization=authorization,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            resume=True,
            private_root_checker=lambda _path: None,
        )


def test_resume_rejects_rehashed_episode_schema_drift(tmp_path: Path) -> None:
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
    invocation = store.begin_invocation(max_episodes=1)
    work = plan.schedule[0]
    store.claim_episode(work=work, invocation=invocation)
    path = store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["schema_version"] = 1
    from dilu.runtime.protocol_locks import document_sha256

    body = {key: value for key, value in artifact.items() if key != "content_sha256"}
    artifact["content_sha256"] = document_sha256(body)
    write_json_atomic(str(path), artifact)
    checkpoint_path = root / "CHECKPOINT.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["completed"][0]["artifact_sha256"] = artifact["content_sha256"]
    checkpoint_body = {
        key: value for key, value in checkpoint.items() if key != "content_sha256"
    }
    checkpoint["content_sha256"] = document_sha256(checkpoint_body)
    write_json_atomic(str(checkpoint_path), checkpoint)

    with pytest.raises(ValueError, match="schema|fields"):
        CandidateCampaignStore.open(
            root=root,
            plan=plan,
            authorization=authorization,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            resume=True,
            private_root_checker=lambda _path: None,
        )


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
    invocation = store.begin_invocation(max_episodes=1)
    store.claim_episode(work=work, invocation=invocation)
    store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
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
    invocation = store.begin_invocation(max_episodes=1)
    store.claim_episode(work=work, invocation=invocation)
    artifact = store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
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
    trajectory = deepcopy(_trajectory_by_work()[work.work_id])
    lineage = _lineage_by_case()[work.case_id]
    return {
        "error": None,
        "stress_v3_trajectory": trajectory,
        **lineage,
    }


def _valid_outcome(work: object) -> CandidateValidationOutcome:
    return _outcome_by_work()[work.work_id]


@lru_cache(maxsize=1)
def _trajectory_by_work() -> dict[str, dict[str, object]]:
    fixture = sealing_fixture(build_bundle=False)
    return {item["work_id"]: item for item in fixture["candidate_trajectories"]}


@lru_cache(maxsize=1)
def _outcome_by_work() -> dict[str, CandidateValidationOutcome]:
    fixture = sealing_fixture(build_bundle=False)
    return {item.work_id: item for item in fixture["candidate_outcomes"]}


@lru_cache(maxsize=1)
def _lineage_by_case() -> dict[str, dict[str, object]]:
    plan, _authorization = _plan_and_authorization()
    return {
        bundle.simulator_case.case_id: {
            "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
            "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
            "stress_v3_source_pair_fingerprint": (
                bundle.lineage.source_pair_fingerprint
            ),
            "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
        }
        for bundle in plan.runtime_bundles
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
