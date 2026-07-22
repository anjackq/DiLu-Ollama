from __future__ import annotations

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
    ) -> None:
        self.root = root
        self._trajectories = trajectories

    def pending_items(self) -> tuple[object, ...]:
        return ()

    def trajectories(self) -> tuple[dict[str, object], ...]:
        return self._trajectories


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
    )
    store.pending_items = lambda: (plan.schedule[0],)

    with pytest.raises(ValueError, match="720|incomplete"):
        finalize_candidate_campaign(plan=plan, store=store)
