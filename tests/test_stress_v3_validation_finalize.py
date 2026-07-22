from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from dilu.runtime.stress_v3.validation_campaign import (
    build_candidate_campaign_plan,
)
from dilu.runtime.stress_v3.validation_finalize import (
    finalize_candidate_campaign,
)
from tests.stress_v3_sealing_support import sealing_fixture
from scripts.validate_and_seal_stress_v3 import (
    _candidate_outcomes,
    _candidate_trajectories,
)


class _CompleteStore:
    def __init__(
        self,
        *,
        root: Path,
        trajectories: tuple[dict[str, object], ...],
        outcomes: tuple[object, ...],
        schedule_sha256: str,
    ) -> None:
        self.root = root
        self._trajectories = trajectories
        self._outcomes = outcomes
        self._schedule_sha256 = schedule_sha256

    def pending_items(self) -> tuple[object, ...]:
        return ()

    def trajectories(self) -> tuple[dict[str, object], ...]:
        return self._trajectories

    def verified_outcomes(self) -> tuple[object, ...]:
        return self._outcomes

    def verified_evidence(
        self,
    ) -> tuple[tuple[dict[str, object], ...], tuple[object, ...]]:
        return self._trajectories, self._outcomes

    def complete_invocation_provenance(self) -> dict[str, object]:
        return {
            "campaign_manifest_sha256": "sha256:" + "1" * 64,
            "authorization_sha256": "sha256:" + "2" * 64,
            "source_state_sha256": "sha256:" + "3" * 64,
            "runtime_binding_sha256": "sha256:" + "4" * 64,
            "schedule_sha256": self._schedule_sha256,
            "invocation_completion_sha256s": ["sha256:" + "5" * 64],
            "invocation_ledger_sha256": "sha256:" + "6" * 64,
        }


def test_candidate_finalize_recomputes_and_freezes_private_selection(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    store = _CompleteStore(
        root=tmp_path / "candidate-private",
        trajectories=fixture["candidate_trajectories"],
        outcomes=fixture["candidate_outcomes"],
        schedule_sha256=plan.schedule_sha256,
    )
    store.root.mkdir()

    selection = finalize_candidate_campaign(plan=plan, store=store)

    assert selection.valid
    assert len(selection.selected_pair_ids) == 80
    assert (store.root / "candidate_trajectories.json").is_file()
    assert (store.root / "candidate_outcomes.json").is_file()
    assert (store.root / "candidate_selection.json").is_file()
    assert len(_candidate_outcomes(store.root / "candidate_outcomes.json")) == 720
    assert (
        len(_candidate_trajectories(store.root / "candidate_trajectories.json")) == 720
    )
    outcome_document = json.loads(
        (store.root / "candidate_outcomes.json").read_text(encoding="utf-8")
    )
    assert outcome_document["schema_version"] == 2
    assert outcome_document["campaign_provenance"]["schedule_sha256"] == (
        plan.schedule_sha256
    )
    resumed = finalize_candidate_campaign(plan=plan, store=store)

    assert resumed == selection


def test_candidate_finalize_recovers_missing_outputs_after_partial_write(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    store = _CompleteStore(
        root=tmp_path / "candidate-private",
        trajectories=fixture["candidate_trajectories"],
        outcomes=fixture["candidate_outcomes"],
        schedule_sha256=plan.schedule_sha256,
    )
    store.root.mkdir()
    expected = finalize_candidate_campaign(plan=plan, store=store)
    (store.root / "candidate_outcomes.json").unlink()
    (store.root / "candidate_selection.json").unlink()

    resumed = finalize_candidate_campaign(plan=plan, store=store)

    assert resumed == expected
    assert (store.root / "candidate_trajectories.json").is_file()
    assert (store.root / "candidate_outcomes.json").is_file()
    assert (store.root / "candidate_selection.json").is_file()


def test_candidate_finalize_rejects_conflicting_existing_output(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    store = _CompleteStore(
        root=tmp_path / "candidate-private",
        trajectories=fixture["candidate_trajectories"],
        outcomes=fixture["candidate_outcomes"],
        schedule_sha256=plan.schedule_sha256,
    )
    store.root.mkdir()
    finalize_candidate_campaign(plan=plan, store=store)
    path = store.root / "candidate_trajectories.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schedule_sha256"] = "sha256:" + "f" * 64
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="conflicts"):
        finalize_candidate_campaign(plan=plan, store=store)


def test_candidate_finalize_refuses_an_incomplete_campaign(tmp_path: Path) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    store = _CompleteStore(
        root=tmp_path,
        trajectories=fixture["candidate_trajectories"],
        outcomes=fixture["candidate_outcomes"],
        schedule_sha256=plan.schedule_sha256,
    )
    store.pending_items = lambda: (plan.schedule[0],)

    with pytest.raises(ValueError, match="720|incomplete"):
        finalize_candidate_campaign(plan=plan, store=store)


def test_candidate_finalize_requires_complete_invocation_ledger(
    tmp_path: Path,
) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    store = _CompleteStore(
        root=tmp_path / "candidate-private",
        trajectories=fixture["candidate_trajectories"],
        outcomes=fixture["candidate_outcomes"],
        schedule_sha256=plan.schedule_sha256,
    )
    store.root.mkdir()

    def reject_incomplete_ledger() -> dict[str, object]:
        raise ValueError("Candidate invocation ledger is incomplete.")

    store.complete_invocation_provenance = reject_incomplete_ledger

    with pytest.raises(ValueError, match="invocation ledger|incomplete"):
        finalize_candidate_campaign(plan=plan, store=store)


def test_candidate_finalize_rejects_persisted_outcome_drift(tmp_path: Path) -> None:
    fixture = sealing_fixture(build_bundle=False)
    plan = build_candidate_campaign_plan(
        pairs=fixture["pairs"],
        science_lock=fixture["science_lock"],
    )
    outcomes = list(fixture["candidate_outcomes"])
    outcomes[0] = replace(outcomes[0], completed=not outcomes[0].completed)
    store = _CompleteStore(
        root=tmp_path / "candidate-private",
        trajectories=fixture["candidate_trajectories"],
        outcomes=tuple(outcomes),
        schedule_sha256=plan.schedule_sha256,
    )
    store.root.mkdir()

    with pytest.raises(ValueError, match="persisted|verified outcome|recomputation"):
        finalize_candidate_campaign(plan=plan, store=store)
