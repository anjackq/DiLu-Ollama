from __future__ import annotations

import dataclasses

import pytest

from dilu.runtime.campaign_schedule import (
    CampaignBudget,
    SmokeCampaignSchedule,
    WorkKind,
    build_smoke_schedule,
    parse_stage_selection,
)


def test_full_smoke_schedule_has_exact_frozen_budgets() -> None:
    schedule = build_smoke_schedule()
    budget = schedule.budget()

    assert [stage.stage_id for stage in schedule.stages] == [
        "S0",
        "S1",
        "S1F",
        "S2",
        "S3",
        "S3R",
        "S4",
        "S5",
    ]
    assert budget == CampaignBudget(
        direct_model_calls=148,
        llm_simulator_episodes=176,
        non_llm_simulator_episodes=520,
    )
    assert budget.total_simulator_episodes == 696
    assert len(schedule.work_items) == 844
    assert len({item.work_key for item in schedule.work_items}) == 844


def test_each_stage_resolves_its_declared_denominator() -> None:
    schedule = build_smoke_schedule()
    expected = {
        "S0": CampaignBudget(),
        "S1": CampaignBudget(direct_model_calls=20),
        "S1F": CampaignBudget(),
        "S2": CampaignBudget(llm_simulator_episodes=64),
        "S3": CampaignBudget(llm_simulator_episodes=64),
        "S3R": CampaignBudget(direct_model_calls=128),
        "S4": CampaignBudget(llm_simulator_episodes=48),
        "S5": CampaignBudget(non_llm_simulator_episodes=520),
    }

    for stage_id, budget in expected.items():
        assert schedule.budget((stage_id,)) == budget


def test_schedule_uses_only_development_placeholders_and_interleaves_cells() -> None:
    schedule = build_smoke_schedule()
    for stage_id in ("S2", "S3", "S4"):
        items = schedule.items_for((stage_id,))
        assert items
        assert all(item.case_id.startswith("development_") for item in items)
        assert all("sealed" not in item.work_key for item in items)

    s2 = schedule.items_for(("S2",))
    assert {item.condition_id for item in s2[:8]} == {
        "c000",
        "c001",
        "c010",
        "c011",
        "c100",
        "c101",
        "c110",
        "c111",
    }
    assert len({item.case_id for item in s2}) == 8


def test_schedule_is_frozen_and_hash_is_deterministic() -> None:
    first = build_smoke_schedule()
    second = build_smoke_schedule()

    assert first.schedule_sha256() == second.schedule_sha256()
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.stages = ()  # type: ignore[misc]


def test_schedule_rejects_duplicate_work_keys() -> None:
    schedule = build_smoke_schedule()

    with pytest.raises(ValueError, match="Duplicate work key"):
        SmokeCampaignSchedule(
            stages=schedule.stages,
            work_items=schedule.work_items + (schedule.work_items[0],),
        )


def test_stage_selection_is_canonical_and_rejects_unknown_or_duplicate() -> None:
    assert parse_stage_selection("S0,S1,S1F,S2") == ("S0", "S1", "S1F", "S2")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_stage_selection("S0,S0")
    with pytest.raises(ValueError, match="Unknown"):
        parse_stage_selection("S0,S9")
    with pytest.raises(ValueError, match="canonical order"):
        parse_stage_selection("S2,S1")
    with pytest.raises(ValueError, match="at least one"):
        parse_stage_selection("")


def test_work_kind_counts_match_budget() -> None:
    schedule = build_smoke_schedule()
    counts = {
        kind: sum(item.kind is kind for item in schedule.work_items)
        for kind in WorkKind
    }

    assert counts == {
        WorkKind.DIRECT_MODEL_CALL: 148,
        WorkKind.LLM_SIMULATOR_EPISODE: 176,
        WorkKind.NON_LLM_SIMULATOR_EPISODE: 520,
    }
