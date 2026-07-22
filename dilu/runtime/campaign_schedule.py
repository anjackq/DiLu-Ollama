from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence


STAGE_ORDER = ("S0", "S1", "S1F", "S2", "S3", "S3R", "S4", "S5")
MODEL_SLOTS = ("M1", "M2", "M3", "M4")
CONDITION_IDS = ("c000", "c001", "c010", "c011", "c100", "c101", "c110", "c111")


class WorkKind(str, Enum):
    DIRECT_MODEL_CALL = "direct_model_call"
    LLM_SIMULATOR_EPISODE = "llm_simulator_episode"
    NON_LLM_SIMULATOR_EPISODE = "non_llm_simulator_episode"


@dataclass(frozen=True)
class CampaignBudget:
    direct_model_calls: int = 0
    llm_simulator_episodes: int = 0
    non_llm_simulator_episodes: int = 0

    def __post_init__(self) -> None:
        for value in (
            self.direct_model_calls,
            self.llm_simulator_episodes,
            self.non_llm_simulator_episodes,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Campaign budgets must be nonnegative integers.")

    @property
    def total_simulator_episodes(self) -> int:
        return self.llm_simulator_episodes + self.non_llm_simulator_episodes

    def __add__(self, other: "CampaignBudget") -> "CampaignBudget":
        if not isinstance(other, CampaignBudget):
            return NotImplemented
        return CampaignBudget(
            direct_model_calls=self.direct_model_calls + other.direct_model_calls,
            llm_simulator_episodes=(
                self.llm_simulator_episodes + other.llm_simulator_episodes
            ),
            non_llm_simulator_episodes=(
                self.non_llm_simulator_episodes + other.non_llm_simulator_episodes
            ),
        )


@dataclass(frozen=True)
class SmokeStageSpec:
    stage_id: str
    description: str
    budget: CampaignBudget
    prerequisites: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduledWork:
    work_key: str
    stage_id: str
    kind: WorkKind
    model_slot: str | None = None
    condition_id: str | None = None
    case_id: str | None = None
    policy_id: str | None = None
    probe_id: str | None = None
    repeat_index: int | None = None

    def __post_init__(self) -> None:
        for name in ("work_key", "stage_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be non-empty canonical text.")
        if not isinstance(self.kind, WorkKind):
            raise ValueError("kind must be a WorkKind.")

    def to_dict(self) -> dict[str, object]:
        return {
            "work_key": self.work_key,
            "stage_id": self.stage_id,
            "kind": self.kind.value,
            "model_slot": self.model_slot,
            "condition_id": self.condition_id,
            "case_id": self.case_id,
            "policy_id": self.policy_id,
            "probe_id": self.probe_id,
            "repeat_index": self.repeat_index,
        }


@dataclass(frozen=True)
class SmokeCampaignSchedule:
    stages: tuple[SmokeStageSpec, ...]
    work_items: tuple[ScheduledWork, ...]

    def __post_init__(self) -> None:
        stage_ids = tuple(stage.stage_id for stage in self.stages)
        if stage_ids != STAGE_ORDER:
            raise ValueError("Smoke stages must preserve the frozen canonical order.")
        keys = [item.work_key for item in self.work_items]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate work key in smoke schedule.")
        if any(item.stage_id not in STAGE_ORDER for item in self.work_items):
            raise ValueError("Scheduled work references an unknown stage.")
        for stage in self.stages:
            if self._observed_budget(stage.stage_id) != stage.budget:
                raise ValueError(
                    f"Stage {stage.stage_id} budget does not match its work."
                )

    def items_for(self, stage_ids: Sequence[str]) -> tuple[ScheduledWork, ...]:
        selection = _validate_stage_ids(stage_ids)
        return tuple(item for item in self.work_items if item.stage_id in selection)

    def budget(self, stage_ids: Sequence[str] | None = None) -> CampaignBudget:
        selection = STAGE_ORDER if stage_ids is None else _validate_stage_ids(stage_ids)
        total = CampaignBudget()
        by_id = {stage.stage_id: stage for stage in self.stages}
        for stage_id in selection:
            total += by_id[stage_id].budget
        return total

    def schedule_sha256(self) -> str:
        payload = {
            "stages": [
                {
                    "stage_id": stage.stage_id,
                    "description": stage.description,
                    "budget": stage.budget.__dict__,
                    "prerequisites": list(stage.prerequisites),
                }
                for stage in self.stages
            ],
            "work_items": [item.to_dict() for item in self.work_items],
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def _observed_budget(self, stage_id: str) -> CampaignBudget:
        items = tuple(item for item in self.work_items if item.stage_id == stage_id)
        return CampaignBudget(
            direct_model_calls=sum(
                item.kind is WorkKind.DIRECT_MODEL_CALL for item in items
            ),
            llm_simulator_episodes=sum(
                item.kind is WorkKind.LLM_SIMULATOR_EPISODE for item in items
            ),
            non_llm_simulator_episodes=sum(
                item.kind is WorkKind.NON_LLM_SIMULATOR_EPISODE for item in items
            ),
        )


def build_smoke_schedule() -> SmokeCampaignSchedule:
    work_items = (
        *_s1_work(),
        *_s2_work(),
        *_s3_work(),
        *_s3r_work(),
        *_s4_work(),
        *_s5_work(),
    )
    stages = (
        SmokeStageSpec("S0", "static preflight", CampaignBudget()),
        SmokeStageSpec(
            "S1",
            "native transport probes",
            CampaignBudget(direct_model_calls=20),
            ("S0",),
        ),
        SmokeStageSpec(
            "S1F", "deterministic fault injection", CampaignBudget(), ("S1",)
        ),
        SmokeStageSpec(
            "S2",
            "single-model factorial",
            CampaignBudget(llm_simulator_episodes=64),
            ("S1F",),
        ),
        SmokeStageSpec(
            "S3",
            "cross-family factorial",
            CampaignBudget(llm_simulator_episodes=64),
            ("S2",),
        ),
        SmokeStageSpec(
            "S3R", "generation replay", CampaignBudget(direct_model_calls=128), ("S3",)
        ),
        SmokeStageSpec(
            "S4",
            "runtime repeatability",
            CampaignBudget(llm_simulator_episodes=48),
            ("S3R",),
        ),
        SmokeStageSpec(
            "S5",
            "development benchmark validation",
            CampaignBudget(non_llm_simulator_episodes=520),
            ("S4",),
        ),
    )
    return SmokeCampaignSchedule(stages=stages, work_items=tuple(work_items))


def parse_stage_selection(value: str) -> tuple[str, ...]:
    stages = tuple(item.strip().upper() for item in value.split(",") if item.strip())
    if not stages:
        raise ValueError("Select at least one smoke stage.")
    if len(stages) != len(set(stages)):
        raise ValueError("Duplicate smoke stage selection.")
    return _validate_stage_ids(stages)


def _validate_stage_ids(stage_ids: Sequence[str]) -> tuple[str, ...]:
    stages = tuple(stage_ids)
    unknown = set(stages) - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f"Unknown smoke stage: {sorted(unknown)}")
    indexes = [STAGE_ORDER.index(stage) for stage in stages]
    if indexes != sorted(indexes):
        raise ValueError("Smoke stages must be supplied in canonical order.")
    return stages


def _interleaved_conditions(block_index: int) -> tuple[str, ...]:
    offset = block_index % len(CONDITION_IDS)
    rotated = CONDITION_IDS[offset:] + CONDITION_IDS[:offset]
    return tuple(reversed(rotated)) if block_index % 2 else rotated


def _work_key(stage: str, *parts: object) -> str:
    return ":".join((stage.lower(), *(str(part).lower() for part in parts)))


def _s1_work() -> Iterable[ScheduledWork]:
    probes = ("health", "think_mode", "free_output", "schema_output", "warm_latency")
    for model_slot in MODEL_SLOTS:
        for probe_id in probes:
            yield ScheduledWork(
                work_key=_work_key("S1", model_slot, probe_id),
                stage_id="S1",
                kind=WorkKind.DIRECT_MODEL_CALL,
                model_slot=model_slot,
                probe_id=probe_id,
            )


def _s2_work() -> Iterable[ScheduledWork]:
    for case_index in range(8):
        pair_index = case_index // 2 + 1
        member = "a" if case_index % 2 == 0 else "b"
        case_id = f"development_s2_pair_{pair_index:02d}_{member}"
        for condition_id in _interleaved_conditions(case_index):
            yield ScheduledWork(
                work_key=_work_key("S2", "M1", condition_id, case_id),
                stage_id="S2",
                kind=WorkKind.LLM_SIMULATOR_EPISODE,
                model_slot="M1",
                condition_id=condition_id,
                case_id=case_id,
            )


def _s3_work() -> Iterable[ScheduledWork]:
    for case_index in range(2):
        member = "a" if case_index == 0 else "b"
        case_id = f"development_s3_pair_01_{member}"
        for condition_id in _interleaved_conditions(case_index):
            models = MODEL_SLOTS[case_index:] + MODEL_SLOTS[:case_index]
            for model_slot in models:
                yield ScheduledWork(
                    work_key=_work_key("S3", model_slot, condition_id, case_id),
                    stage_id="S3",
                    kind=WorkKind.LLM_SIMULATOR_EPISODE,
                    model_slot=model_slot,
                    condition_id=condition_id,
                    case_id=case_id,
                )


def _s3r_work() -> Iterable[ScheduledWork]:
    for source in _s3_work():
        for repeat_index in (2, 3):
            yield ScheduledWork(
                work_key=_work_key(
                    "S3R",
                    source.model_slot,
                    source.condition_id,
                    source.case_id,
                    f"r{repeat_index}",
                ),
                stage_id="S3R",
                kind=WorkKind.DIRECT_MODEL_CALL,
                model_slot=source.model_slot,
                condition_id=source.condition_id,
                case_id=source.case_id,
                repeat_index=repeat_index,
            )


def _s4_work() -> Iterable[ScheduledWork]:
    for repeat_index in range(1, 4):
        for case_index in range(4):
            case_id = f"development_s4_case_{case_index + 1:02d}"
            for condition_id in ("c000", "c111"):
                for model_slot in ("M1", "M2"):
                    yield ScheduledWork(
                        work_key=_work_key(
                            "S4", model_slot, condition_id, case_id, f"r{repeat_index}"
                        ),
                        stage_id="S4",
                        kind=WorkKind.LLM_SIMULATOR_EPISODE,
                        model_slot=model_slot,
                        condition_id=condition_id,
                        case_id=case_id,
                        repeat_index=repeat_index,
                    )


def _s5_work() -> Iterable[ScheduledWork]:
    policies = (
        "privileged_event_oracle",
        "observable_state_task_oracle",
        "fixed_idle_unshielded",
        "fixed_idle_shielded",
        "fixed_left_unshielded",
        "fixed_left_shielded",
        "fixed_right_unshielded",
        "fixed_right_shielded",
        "fixed_faster_unshielded",
        "fixed_faster_shielded",
        "fixed_slower_unshielded",
        "fixed_slower_shielded",
        "observation_rule_controller_unshielded",
    )
    for case_index in range(40):
        case_id = f"development_s5_case_{case_index + 1:03d}"
        for policy_id in policies:
            yield ScheduledWork(
                work_key=_work_key("S5", policy_id, case_id),
                stage_id="S5",
                kind=WorkKind.NON_LLM_SIMULATOR_EPISODE,
                case_id=case_id,
                policy_id=policy_id,
            )


__all__ = [
    "CampaignBudget",
    "ScheduledWork",
    "SmokeCampaignSchedule",
    "SmokeStageSpec",
    "WorkKind",
    "build_smoke_schedule",
    "parse_stage_selection",
]
