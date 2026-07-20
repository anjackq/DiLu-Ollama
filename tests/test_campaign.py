from __future__ import annotations

import json
from pathlib import Path

import pytest

from dilu.runtime.campaign import SmokeCampaign
from dilu.runtime.campaign_schedule import build_smoke_schedule
from dilu.runtime.protocol_locks import document_sha256


def test_campaign_checkpoint_resumes_only_matching_schedule(tmp_path: Path) -> None:
    schedule = build_smoke_schedule()
    campaign = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-20260720",
        schedule=schedule,
    )
    item = schedule.work_items[0]
    attempt_id = campaign.allocate_attempt(item.work_key)
    campaign.mark_completed(item.work_key)

    resumed = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-20260720",
        schedule=schedule,
        resume=True,
    )

    assert attempt_id in resumed.checkpoint.allocated_attempt_ids
    assert item.work_key in resumed.checkpoint.completed_keys
    assert item.work_key not in {entry.work_key for entry in resumed.pending_items()}


def test_retry_gets_new_attempt_id_without_overwriting_history(tmp_path: Path) -> None:
    schedule = build_smoke_schedule()
    campaign = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-retry",
        schedule=schedule,
    )
    work_key = schedule.work_items[20].work_key

    first = campaign.allocate_attempt(work_key)
    second = campaign.allocate_attempt(work_key)

    assert first != second
    assert campaign.checkpoint.allocated_attempt_ids == (first, second)
    assert first.endswith("-a0001")
    assert second.endswith("-a0002")


def test_existing_campaign_requires_resume_or_new_version(tmp_path: Path) -> None:
    schedule = build_smoke_schedule()
    SmokeCampaign.open(tmp_path, campaign_id="smoke-versioned", schedule=schedule)

    with pytest.raises(ValueError, match="resume"):
        SmokeCampaign.open(
            tmp_path,
            campaign_id="smoke-versioned",
            schedule=schedule,
        )
    second = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-versioned",
        schedule=schedule,
        force_new_version=True,
    )
    assert second.checkpoint.version == 2
    assert len(list(tmp_path.glob("campaign_checkpoint_v*.json"))) == 2


def test_resume_rejects_checkpoint_checksum_drift(tmp_path: Path) -> None:
    schedule = build_smoke_schedule()
    campaign = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-tamper",
        schedule=schedule,
    )
    payload = json.loads(campaign.checkpoint_path.read_text(encoding="utf-8"))
    payload["campaign_id"] = "changed"
    campaign.checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="checksum"):
        SmokeCampaign.open(
            tmp_path,
            campaign_id="smoke-tamper",
            schedule=schedule,
            resume=True,
        )


def test_resume_rejects_rehashed_unknown_work_key(tmp_path: Path) -> None:
    schedule = build_smoke_schedule()
    campaign = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-forged",
        schedule=schedule,
    )
    payload = json.loads(campaign.checkpoint_path.read_text(encoding="utf-8"))
    payload["completed_keys"] = ["s2:unknown"]
    body = {key: value for key, value in payload.items() if key != "content_sha256"}
    payload["content_sha256"] = document_sha256(body)
    campaign.checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown work key"):
        SmokeCampaign.open(
            tmp_path,
            campaign_id="smoke-forged",
            schedule=schedule,
            resume=True,
        )


def test_campaign_rejects_unknown_work_key(tmp_path: Path) -> None:
    campaign = SmokeCampaign.open(
        tmp_path,
        campaign_id="smoke-unknown",
        schedule=build_smoke_schedule(),
    )

    with pytest.raises(ValueError, match="Unknown work key"):
        campaign.allocate_attempt("S2:unknown")
    with pytest.raises(ValueError, match="Unknown work key"):
        campaign.mark_completed("S2:unknown")
