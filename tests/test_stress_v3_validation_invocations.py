from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.stress_v3.validation_store import CandidateCampaignStore
from tests.test_stress_v3_validation_store import (
    RUNTIME_SHA256,
    SOURCE_SHA256,
    _episode,
    _plan_and_authorization,
    _valid_outcome,
)


def test_store_freezes_and_completes_append_only_invocations(tmp_path: Path) -> None:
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

    first = store.begin_invocation(max_episodes=1)

    assert first.invocation_id == "candidate-000001"
    assert first.max_episodes == 1
    assert first.completed_before == 0
    assert first.planned_work_ids == (plan.schedule[0].work_id,)
    work = plan.schedule[0]
    store.claim_episode(work=work, invocation=first)
    store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=first,
        verified_outcome=_valid_outcome(work),
    )
    completed = store.finish_invocation(first)

    assert completed.invocation_id == first.invocation_id
    assert completed.completed_work_ids == first.planned_work_ids
    assert completed.completed_total == 1
    assert completed.pending_total == 719
    second = store.begin_invocation(max_episodes=5)
    assert second.invocation_id == "candidate-000002"
    assert second.completed_before == 1
    assert second.planned_work_ids == tuple(item.work_id for item in plan.schedule[1:6])


def test_store_resumes_exact_unfinished_invocation_and_rejects_cap_drift(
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
    invocation = store.begin_invocation(max_episodes=6)
    first_work = plan.schedule[0]
    store.claim_episode(work=first_work, invocation=invocation)
    store.record_episode(
        work=first_work,
        episode=_episode(first_work),
        invocation=invocation,
        verified_outcome=_valid_outcome(first_work),
    )
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    with pytest.raises(ValueError, match="max_episodes|cap"):
        resumed.begin_invocation(max_episodes=5)
    recovered = resumed.begin_invocation(max_episodes=6)
    assert recovered == invocation
    assert recovered.planned_work_ids == tuple(
        item.work_id for item in plan.schedule[:6]
    )


def test_concurrent_resume_cannot_claim_the_same_work_twice(tmp_path: Path) -> None:
    plan, authorization = _plan_and_authorization()
    root = tmp_path / "candidate-private"
    first_store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        private_root_checker=lambda _path: None,
    )
    first_invocation = first_store.begin_invocation(max_episodes=1)
    second_store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )
    second_invocation = second_store.begin_invocation(max_episodes=1)
    work = plan.schedule[0]

    first_store.claim_episode(work=work, invocation=first_invocation)
    with pytest.raises(FileExistsError, match="attempt|claim|replay"):
        second_store.claim_episode(work=work, invocation=second_invocation)


def test_store_closes_invocation_after_all_episodes_survive_completion_crash(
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
    invocation = store.begin_invocation(max_episodes=2)
    for work in plan.schedule[:2]:
        store.claim_episode(work=work, invocation=invocation)
        store.record_episode(
            work=work,
            episode=_episode(work),
            invocation=invocation,
            verified_outcome=_valid_outcome(work),
        )

    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )
    recovered = resumed.begin_invocation(max_episodes=2)
    result = resumed.finish_invocation(recovered)

    assert recovered == invocation
    assert result.completed_work_ids == invocation.planned_work_ids
    assert result.completed_total == 2
    assert result.pending_total == 718
    assert (
        root / "invocations" / f"{invocation.invocation_id}.completion.json"
    ).is_file()


def test_store_rejects_multiple_unfinished_invocation_intents(tmp_path: Path) -> None:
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
    intent_path = root / "invocations" / f"{invocation.invocation_id}.intent.json"
    second_path = root / "invocations" / "candidate-000002.intent.json"
    second_path.write_bytes(intent_path.read_bytes())
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    with pytest.raises(ValueError, match="latest|unfinished|sequence"):
        resumed.begin_invocation(max_episodes=1)


def test_store_rejects_tampered_invocation_intent(tmp_path: Path) -> None:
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
    intent_path = root / "invocations" / f"{invocation.invocation_id}.intent.json"
    intent = json.loads(intent_path.read_text(encoding="utf-8"))
    intent["max_episodes"] = 2
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    with pytest.raises(ValueError, match="hash"):
        resumed.begin_invocation(max_episodes=1)


def test_store_rejects_rehashed_invocation_schema_drift(tmp_path: Path) -> None:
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
    intent_path = root / "invocations" / f"{invocation.invocation_id}.intent.json"
    intent = json.loads(intent_path.read_text(encoding="utf-8"))
    intent["schema_version"] = 2
    from dilu.runtime.protocol_locks import document_sha256

    body = {key: value for key, value in intent.items() if key != "content_sha256"}
    intent["content_sha256"] = document_sha256(body)
    write_json_atomic(str(intent_path), intent)
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    with pytest.raises(ValueError, match="schema|fields"):
        resumed.begin_invocation(max_episodes=1)


def test_store_rejects_rehashed_completion_episode_reference_drift(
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
    store.record_episode(
        work=work,
        episode=_episode(work),
        invocation=invocation,
        verified_outcome=_valid_outcome(work),
    )
    store.finish_invocation(invocation)
    completion_path = (
        root / "invocations" / f"{invocation.invocation_id}.completion.json"
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["episode_artifacts"][0]["artifact_sha256"] = "sha256:" + "f" * 64
    from dilu.runtime.protocol_locks import document_sha256

    completion_body = {
        key: value for key, value in completion.items() if key != "content_sha256"
    }
    completion["content_sha256"] = document_sha256(completion_body)
    write_json_atomic(str(completion_path), completion)
    resumed = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=SOURCE_SHA256,
        runtime_binding_sha256=RUNTIME_SHA256,
        resume=True,
        private_root_checker=lambda _path: None,
    )

    with pytest.raises(ValueError, match="episode reference|artifact"):
        resumed.begin_invocation(max_episodes=5)


def test_store_rejects_a_forged_invocation_before_episode_persistence(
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
    forged = deepcopy(invocation)
    object.__setattr__(forged, "intent_sha256", "sha256:" + "f" * 64)
    work = plan.schedule[0]
    store.claim_episode(work=work, invocation=invocation)

    with pytest.raises(ValueError, match="invocation.*intent|hash|binding"):
        store.record_episode(
            work=work,
            episode=_episode(work),
            invocation=forged,
            verified_outcome=_valid_outcome(work),
        )
    assert store.completed_work_ids == ()
