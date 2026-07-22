from __future__ import annotations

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


class _FakeStore:
    def __init__(self, pending: tuple[object, ...]) -> None:
        self._pending = pending
        self.episodes: list[tuple[object, object]] = []
        self.faults: list[tuple[object, Exception]] = []

    def pending_items(self) -> tuple[object, ...]:
        return self._pending

    def record_episode(self, *, work: object, episode: object) -> None:
        self.episodes.append((work, episode))

    def record_execution_fault(self, *, work: object, error: Exception) -> None:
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
    )

    assert completed == 2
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
        )

    assert len(store.faults) == 1
    assert store.faults[0][0] == plan.schedule[0]
    assert store.episodes == []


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
    )

    assert completed == 720
    assert len(store.completed_work_ids) == 720
    assert store.pending_items() == ()
    assert len(tuple((store.root / "episodes").glob("*.json"))) == 720


def _fake_episode_runner(**kwargs: object) -> dict[str, object]:
    bundle = kwargs["stress_v3_runtime_bundle"]
    return {
        "error": "mocked-only",
        "stress_v3_trajectory": {
            "work_id": kwargs["stress_v3_work_id"],
            "trace": {},
            "replay_steps": [],
        },
        "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
        "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
        "stress_v3_source_pair_fingerprint": (bundle.lineage.source_pair_fingerprint),
        "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
    }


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
