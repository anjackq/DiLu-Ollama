from __future__ import annotations

import json
from pathlib import Path

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.stress_v3.validation_authorization import (
    build_candidate_authorization,
)
from dilu.runtime.stress_v3.validation_campaign import (
    candidate_runtime_binding_document,
)
from dilu.runtime.stress_v3.validation_execution import (
    open_and_run_candidate_campaign,
)
from dilu.runtime.stress_v3.validation_store import CandidateCampaignStore
from tests.test_stress_v3_validation_execution import _plan
from tests.test_stress_v3_validation_store import (
    RUNTIME_SHA256,
    SOURCE_SHA256,
    _episode,
    _plan_and_authorization,
    _valid_outcome,
)


def test_failed_attempt_cannot_reexecute_on_resume(tmp_path: Path) -> None:
    plan = _plan()
    config = {"simulation_duration": 12}
    env_map = {"highway-fast-v0": {"lanes_count": 4}}
    runtime_binding = candidate_runtime_binding_document(
        config=config,
        env_type="highway-fast-v0",
        env_config_map=env_map,
    )
    source_sha256 = "sha256:" + "b" * 64
    authorization = build_candidate_authorization(
        plan=plan,
        source_state_sha256=source_sha256,
        runtime_binding_sha256=runtime_binding["content_sha256"],
        authorization_id="mocked-failed-canary-test-only",
    )
    root = tmp_path / "candidate-private"
    calls = 0

    def broken_runner(**_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        raise RuntimeError("simulator transport failed")

    with pytest.raises(RuntimeError, match="simulator transport failed"):
        open_and_run_candidate_campaign(
            plan=plan,
            authorization=authorization,
            source_state_sha256=source_sha256,
            runtime_binding=runtime_binding,
            root=root,
            resume=False,
            private_root_checker=lambda _path: None,
            config=config,
            env_config_map=env_map,
            env_type="highway-fast-v0",
            episode_runner=broken_runner,
            max_episodes=1,
        )

    with pytest.raises(
        (ValueError, FileExistsError),
        match="attempt|claimed|automatic replay",
    ):
        open_and_run_candidate_campaign(
            plan=plan,
            authorization=authorization,
            source_state_sha256=source_sha256,
            runtime_binding=runtime_binding,
            root=root,
            resume=True,
            private_root_checker=lambda _path: None,
            config=config,
            env_config_map=env_map,
            env_type="highway-fast-v0",
            episode_runner=broken_runner,
            max_episodes=1,
        )

    assert calls == 1


def test_store_rejects_runtime_lineage_drift_before_episode_persistence(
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
    episode = _episode(work)
    episode["stress_v3_runtime_adapter_version"] = "forged-adapter"
    episode["stress_v3_runtime_case_sha256"] = "sha256:" + "f" * 64
    episode["stress_v3_source_pair_fingerprint"] = "sha256:" + "e" * 64
    episode["stress_v3_simulator_seed"] = -1
    store.claim_episode(work=work, invocation=invocation)

    with pytest.raises(ValueError, match="lineage|runtime"):
        store.record_episode(
            work=work,
            episode=episode,
            invocation=invocation,
            verified_outcome=_valid_outcome(work),
        )
    assert store.completed_work_ids == ()


def test_resume_rejects_self_consistently_rehashed_runtime_lineage(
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
    store.claim_episode(work=work, invocation=invocation)
    path = store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["episode"]["stress_v3_runtime_case_sha256"] = "sha256:" + "f" * 64
    artifact["episode_sha256"] = document_sha256(artifact["episode"])
    artifact_body = {
        key: value for key, value in artifact.items() if key != "content_sha256"
    }
    artifact["content_sha256"] = document_sha256(artifact_body)
    write_json_atomic(str(path), artifact)
    checkpoint_path = root / "CHECKPOINT.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["completed"][0]["artifact_sha256"] = artifact["content_sha256"]
    checkpoint_body = {
        key: value for key, value in checkpoint.items() if key != "content_sha256"
    }
    checkpoint["content_sha256"] = document_sha256(checkpoint_body)
    write_json_atomic(str(checkpoint_path), checkpoint)

    with pytest.raises(ValueError, match="lineage|runtime"):
        CandidateCampaignStore.open(
            root=root,
            plan=plan,
            authorization=authorization,
            source_state_sha256=SOURCE_SHA256,
            runtime_binding_sha256=RUNTIME_SHA256,
            resume=True,
            private_root_checker=lambda _path: None,
        )


def test_open_store_rejects_post_open_episode_tampering(tmp_path: Path) -> None:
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
    artifact["episode"]["stress_v3_runtime_case_sha256"] = "sha256:" + "f" * 64
    artifact["episode_sha256"] = document_sha256(artifact["episode"])
    artifact_body = {
        key: value for key, value in artifact.items() if key != "content_sha256"
    }
    artifact["content_sha256"] = document_sha256(artifact_body)
    write_json_atomic(str(path), artifact)

    with pytest.raises(ValueError, match="integrity|lineage|runtime"):
        store.trajectories()
