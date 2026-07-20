from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .campaign_schedule import ScheduledWork, SmokeCampaignSchedule
from .path_utils import read_json_object_strict, write_json_atomic
from .protocol_locks import document_sha256


CHECKPOINT_SCHEMA_VERSION = "iclr2027.smoke_campaign_checkpoint.v1"
_CHECKPOINT_PATTERN = re.compile(r"campaign_checkpoint_v([0-9]{4})\.json\Z")


@dataclass(frozen=True)
class CampaignCheckpoint:
    campaign_id: str
    version: int
    schedule_sha256: str
    completed_keys: tuple[str, ...] = ()
    attempt_counts: tuple[tuple[str, int], ...] = ()
    allocated_attempt_ids: tuple[str, ...] = ()
    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    content_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.campaign_id or self.campaign_id != self.campaign_id.strip():
            raise ValueError("campaign_id must be non-empty canonical text.")
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version < 1
        ):
            raise ValueError("Campaign version must be a positive integer.")
        if not _is_sha256(self.schedule_sha256):
            raise ValueError("schedule_sha256 must be a full sha256 digest.")
        if self.schema_version != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("Campaign checkpoint schema version drifted.")
        if len(self.completed_keys) != len(set(self.completed_keys)):
            raise ValueError("Completed work keys must be unique.")
        attempt_keys = [item[0] for item in self.attempt_counts]
        if len(attempt_keys) != len(set(attempt_keys)):
            raise ValueError("Campaign attempt-count keys must be unique.")
        for work_key, count in self.attempt_counts:
            if not isinstance(work_key, str) or not work_key:
                raise ValueError("Campaign attempt-count keys must be canonical text.")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("Campaign attempt counts must be positive integers.")
        if len(self.allocated_attempt_ids) != len(set(self.allocated_attempt_ids)):
            raise ValueError("Allocated attempt IDs must be unique.")
        if len(self.allocated_attempt_ids) != sum(
            count for _, count in self.attempt_counts
        ):
            raise ValueError("Allocated attempt history does not match attempt counts.")
        if self.content_sha256 and self.content_sha256 != document_sha256(self._body()):
            raise ValueError("Campaign checkpoint checksum did not verify.")

    def _body(self) -> dict[str, object]:
        return {
            "campaign_id": self.campaign_id,
            "version": self.version,
            "schedule_sha256": self.schedule_sha256,
            "completed_keys": list(self.completed_keys),
            "attempt_counts": [list(item) for item in self.attempt_counts],
            "allocated_attempt_ids": list(self.allocated_attempt_ids),
            "schema_version": self.schema_version,
        }

    def sealed(self) -> "CampaignCheckpoint":
        return dataclasses.replace(self, content_sha256=document_sha256(self._body()))

    def to_dict(self) -> dict[str, object]:
        sealed = self if self.content_sha256 else self.sealed()
        return {**sealed._body(), "content_sha256": sealed.content_sha256}

    @classmethod
    def from_mapping(cls, value: dict[str, object]) -> "CampaignCheckpoint":
        expected = {
            "campaign_id",
            "version",
            "schedule_sha256",
            "completed_keys",
            "attempt_counts",
            "allocated_attempt_ids",
            "schema_version",
            "content_sha256",
        }
        if set(value) != expected:
            raise ValueError("Campaign checkpoint fields drifted.")
        return cls(
            campaign_id=value["campaign_id"],
            version=value["version"],
            schedule_sha256=value["schedule_sha256"],
            completed_keys=tuple(value["completed_keys"]),
            attempt_counts=tuple(
                (item[0], item[1]) for item in value["attempt_counts"]
            ),
            allocated_attempt_ids=tuple(value["allocated_attempt_ids"]),
            schema_version=value["schema_version"],
            content_sha256=value["content_sha256"],
        )


class SmokeCampaign:
    def __init__(
        self,
        root: Path,
        schedule: SmokeCampaignSchedule,
        checkpoint: CampaignCheckpoint,
    ) -> None:
        self.root = root
        self.schedule = schedule
        self.checkpoint = checkpoint

    @property
    def checkpoint_path(self) -> Path:
        return self.root / f"campaign_checkpoint_v{self.checkpoint.version:04d}.json"

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        campaign_id: str,
        schedule: SmokeCampaignSchedule,
        resume: bool = False,
        force_new_version: bool = False,
    ) -> "SmokeCampaign":
        if resume and force_new_version:
            raise ValueError("resume and force_new_version are mutually exclusive.")
        root = Path(root)
        checkpoints = _checkpoint_paths(root)
        if resume:
            if not checkpoints:
                raise ValueError("No campaign checkpoint is available to resume.")
            payload = read_json_object_strict(
                checkpoints[-1], artifact_name="Campaign checkpoint"
            )
            checkpoint = CampaignCheckpoint.from_mapping(payload)
            if checkpoint.campaign_id != campaign_id:
                raise ValueError("Campaign ID drifted during resume.")
            if checkpoint.schedule_sha256 != schedule.schedule_sha256():
                raise ValueError("Campaign schedule checksum drifted during resume.")
            known_keys = {item.work_key for item in schedule.work_items}
            referenced_keys = set(checkpoint.completed_keys) | {
                work_key for work_key, _ in checkpoint.attempt_counts
            }
            if referenced_keys - known_keys:
                raise ValueError("Campaign checkpoint contains an unknown work key.")
            return cls(root, schedule, checkpoint)
        if checkpoints and not force_new_version:
            raise ValueError("Campaign exists; use resume or force_new_version.")
        version = _checkpoint_version(checkpoints[-1]) + 1 if checkpoints else 1
        root.mkdir(parents=True, exist_ok=True)
        checkpoint = CampaignCheckpoint(
            campaign_id=campaign_id,
            version=version,
            schedule_sha256=schedule.schedule_sha256(),
        ).sealed()
        campaign = cls(root, schedule, checkpoint)
        campaign._persist()
        return campaign

    def allocate_attempt(self, work_key: str) -> str:
        self._require_work_key(work_key)
        counts = dict(self.checkpoint.attempt_counts)
        ordinal = counts.get(work_key, 0) + 1
        counts[work_key] = ordinal
        key_digest = hashlib.sha256(work_key.encode("utf-8")).hexdigest()[:16]
        attempt_id = f"{self.checkpoint.campaign_id}-{key_digest}-a{ordinal:04d}"
        checkpoint = dataclasses.replace(
            self.checkpoint,
            attempt_counts=tuple(sorted(counts.items())),
            allocated_attempt_ids=(
                *self.checkpoint.allocated_attempt_ids,
                attempt_id,
            ),
            content_sha256="",
        ).sealed()
        self._replace_checkpoint(checkpoint)
        return attempt_id

    def mark_completed(self, work_key: str) -> None:
        self._require_work_key(work_key)
        if work_key in self.checkpoint.completed_keys:
            raise ValueError("Work key is already completed.")
        order = {
            item.work_key: index for index, item in enumerate(self.schedule.work_items)
        }
        completed = tuple(
            sorted((*self.checkpoint.completed_keys, work_key), key=order.__getitem__)
        )
        checkpoint = dataclasses.replace(
            self.checkpoint,
            completed_keys=completed,
            content_sha256="",
        ).sealed()
        self._replace_checkpoint(checkpoint)

    def pending_items(
        self,
        stage_ids: tuple[str, ...] | None = None,
    ) -> tuple[ScheduledWork, ...]:
        items = (
            self.schedule.work_items
            if stage_ids is None
            else self.schedule.items_for(stage_ids)
        )
        completed = set(self.checkpoint.completed_keys)
        return tuple(item for item in items if item.work_key not in completed)

    def _require_work_key(self, work_key: str) -> None:
        if work_key not in {item.work_key for item in self.schedule.work_items}:
            raise ValueError(f"Unknown work key: {work_key}")

    def _replace_checkpoint(self, checkpoint: CampaignCheckpoint) -> None:
        self.checkpoint = checkpoint
        self._persist()

    def _persist(self) -> None:
        write_json_atomic(str(self.checkpoint_path), self.checkpoint.to_dict())


def _checkpoint_paths(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.glob("campaign_checkpoint_v*.json")
        if _CHECKPOINT_PATTERN.fullmatch(path.name)
    )


def _checkpoint_version(path: Path) -> int:
    match = _CHECKPOINT_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Invalid campaign checkpoint name: {path.name}")
    return int(match.group(1))


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("sha256:")
        and len(value) == 71
        and all(character in "0123456789abcdef" for character in value[7:])
    )


__all__ = ["CampaignCheckpoint", "SmokeCampaign"]
