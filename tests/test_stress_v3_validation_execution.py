from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import pytest
from pathlib import Path

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.validation_campaign import (
    build_candidate_campaign_plan,
    candidate_runtime_binding_document,
)
from dilu.runtime.stress_v3.validation_authorization import (
    build_candidate_authorization,
)
from dilu.runtime.stress_v3.validation_execution import (
    open_and_run_candidate_campaign,
    run_candidate_campaign,
)
from dilu.runtime.stress_v3._validation_invocations import (
    CandidateCampaignInvocation,
    CandidateInvocationResult,
)
from tests.stress_v3_sealing_support import sealing_fixture


class _FakeStore:
    def __init__(self, pending: tuple[object, ...]) -> None:
        self._pending = pending
        self.episodes: list[tuple[object, object]] = []
        self.faults: list[tuple[object, Exception]] = []
        self.claims: list[tuple[str, str]] = []

    def pending_items(self) -> tuple[object, ...]:
        return self._pending

    def begin_invocation(self, *, max_episodes: int) -> CandidateCampaignInvocation:
        if max_episodes < 1 or max_episodes > len(self._pending):
            raise ValueError("max_episodes must fit pending episodes")
        return CandidateCampaignInvocation(
            invocation_id="candidate-000001",
            max_episodes=max_episodes,
            completed_before=0,
            planned_work_ids=tuple(
                item.work_id for item in self._pending[:max_episodes]
            ),
            intent_sha256="sha256:" + "f" * 64,
        )

    def finish_invocation(
        self, invocation: CandidateCampaignInvocation
    ) -> CandidateInvocationResult:
        return CandidateInvocationResult(
            invocation_id=invocation.invocation_id,
            completed_work_ids=invocation.planned_work_ids,
            completed_total=len(invocation.planned_work_ids),
            pending_total=len(self._pending) - len(invocation.planned_work_ids),
            completion_sha256="sha256:" + "e" * 64,
        )

    def claim_episode(
        self, *, work: object, invocation: CandidateCampaignInvocation
    ) -> None:
        self.claims.append((invocation.invocation_id, work.work_id))

    def record_episode(
        self,
        *,
        work: object,
        episode: object,
        invocation: CandidateCampaignInvocation,
        verified_outcome: object,
    ) -> None:
        self.episodes.append((work, episode))

    def record_execution_fault(
        self,
        *,
        work: object,
        invocation: CandidateCampaignInvocation,
        error: Exception,
    ) -> None:
        self.faults.append((work, error))


def test_candidate_execution_uses_pending_schedule_and_persists_each_result() -> None:
    plan = _plan()
    store = _FakeStore(plan.schedule[:2])

    completed = run_candidate_campaign(
        plan=plan,
        store=store,
        config={"simulation_duration": 12},
        env_config_map={"highway-fast-v0": {}},
        env_type="highway-fast-v0",
        episode_runner=_fake_episode_runner,
        max_episodes=2,
    )

    assert completed.completed_work_ids == tuple(
        item.work_id for item in plan.schedule[:2]
    )
    assert [item[0].work_id for item in store.episodes] == [
        item.work_id for item in plan.schedule[:2]
    ]
    assert store.faults == []


def test_candidate_execution_persists_unexpected_fault_and_stops() -> None:
    plan = _plan()
    store = _FakeStore(plan.schedule[:2])

    def broken_runner(**_kwargs: object) -> dict[str, object]:
        raise RuntimeError("simulator transport failed")

    with pytest.raises(RuntimeError, match="simulator transport failed"):
        run_candidate_campaign(
            plan=plan,
            store=store,
            config={"simulation_duration": 12},
            env_config_map={"highway-fast-v0": {}},
            env_type="highway-fast-v0",
            episode_runner=broken_runner,
            max_episodes=2,
        )

    assert len(store.faults) == 1
    assert store.faults[0][0] == plan.schedule[0]
    assert store.claims == [("candidate-000001", plan.schedule[0].work_id)]
    assert store.episodes == []


def test_candidate_execution_respects_explicit_invocation_cap() -> None:
    plan = _plan()
    store = _FakeStore(plan.schedule[:6])

    completed = run_candidate_campaign(
        plan=plan,
        store=store,
        config={"simulation_duration": 12},
        env_config_map={"highway-fast-v0": {}},
        env_type="highway-fast-v0",
        episode_runner=_fake_episode_runner,
        max_episodes=1,
    )

    assert completed.completed_work_ids == (plan.schedule[0].work_id,)
    assert [item[0].work_id for item in store.episodes] == [plan.schedule[0].work_id]


@pytest.mark.parametrize("max_episodes", [0, -1, 7])
def test_candidate_execution_rejects_invalid_cap_before_runner(
    max_episodes: int,
) -> None:
    plan = _plan()
    store = _FakeStore(plan.schedule[:6])
    calls = 0

    def counted_runner(**kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _fake_episode_runner(**kwargs)

    with pytest.raises(ValueError, match="max_episodes"):
        run_candidate_campaign(
            plan=plan,
            store=store,
            config={"simulation_duration": 12},
            env_config_map={"highway-fast-v0": {}},
            env_type="highway-fast-v0",
            episode_runner=counted_runner,
            max_episodes=max_episodes,
        )

    assert calls == 0
    assert store.episodes == []


def test_candidate_execution_rejects_forged_evidence_before_persistence() -> None:
    plan = _plan()
    store = _FakeStore(plan.schedule[:1])

    def forged_runner(**kwargs: object) -> dict[str, object]:
        episode = _fake_episode_runner(**kwargs)
        episode["stress_v3_trajectory"]["replay_steps"][0]["marker_ids"] = [
            "forged_recovery"
        ]
        return episode

    with pytest.raises(ValueError, match="marker.*derived|marker.*drift"):
        run_candidate_campaign(
            plan=plan,
            store=store,
            config={"simulation_duration": 12},
            env_config_map={"highway-fast-v0": {}},
            env_type="highway-fast-v0",
            episode_runner=forged_runner,
            max_episodes=1,
        )

    assert store.episodes == []
    assert len(store.faults) == 1


def test_authorized_mocked_execution_completes_exact_resumable_ledger(
    tmp_path: Path,
) -> None:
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
        authorization_id="mocked-test-only",
    )

    completed, store = open_and_run_candidate_campaign(
        plan=plan,
        authorization=authorization,
        source_state_sha256=source_sha256,
        runtime_binding=runtime_binding,
        root=tmp_path / "candidate-private",
        resume=False,
        private_root_checker=lambda _path: None,
        config=config,
        env_config_map=env_map,
        env_type="highway-fast-v0",
        episode_runner=_fake_episode_runner,
        max_episodes=720,
    )

    assert completed.completed_total == 720
    assert len(store.completed_work_ids) == 720
    assert store.pending_items() == ()
    assert len(tuple((store.root / "episodes").glob("*.json"))) == 720
    provenance = store.complete_invocation_provenance()
    assert provenance["schedule_sha256"] == plan.schedule_sha256
    assert len(provenance["invocation_completion_sha256s"]) == 1


def test_authorized_mocked_execution_runs_one_then_five_as_one_pair(
    tmp_path: Path,
) -> None:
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
        authorization_id="mocked-canary-test-only",
    )
    root = tmp_path / "candidate-private"

    first, _ = open_and_run_candidate_campaign(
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
        episode_runner=_fake_episode_runner,
        max_episodes=1,
    )
    second, store = open_and_run_candidate_campaign(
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
        episode_runner=_fake_episode_runner,
        max_episodes=5,
    )

    assert first.completed_total == 1
    assert first.pending_total == 719
    assert second.completed_total == 6
    assert second.pending_total == 714
    assert first.completed_work_ids + second.completed_work_ids == tuple(
        item.work_id for item in plan.schedule[:6]
    )
    assert len({item.pair_id for item in plan.schedule[:6]}) == 1
    assert len(store.verified_outcomes()) == 6


def _fake_episode_runner(**kwargs: object) -> dict[str, object]:
    bundle = kwargs["stress_v3_runtime_bundle"]
    return {
        "error": None,
        "stress_v3_trajectory": deepcopy(
            _valid_trajectories()[kwargs["stress_v3_work_id"]]
        ),
        "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
        "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
        "stress_v3_source_pair_fingerprint": (bundle.lineage.source_pair_fingerprint),
        "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
    }


@lru_cache(maxsize=1)
def _valid_trajectories() -> dict[str, dict[str, object]]:
    fixture = sealing_fixture(build_bundle=False)
    return {item["work_id"]: item for item in fixture["candidate_trajectories"]}


def _plan():
    spec = {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["component"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }
    science_lock = build_scientific_protocol_lock(
        spec=spec,
        sensitivity_sha256="sha256:" + "a" * 64,
    )
    return build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(), science_lock=science_lock
    )
