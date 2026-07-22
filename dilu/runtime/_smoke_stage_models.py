from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .campaign_schedule import ScheduledWork


_SHA256_PATTERN = re.compile(r"\Asha256:[0-9a-f]{64}\Z")
_SYNTAX_STATUSES = frozenset(("strict_valid", "invalid", "empty", "timeout"))


@dataclass(frozen=True)
class BehavioralStagePlan:
    s2: tuple[ScheduledWork, ...]
    s3: tuple[ScheduledWork, ...]
    s3r: tuple[ScheduledWork, ...]
    s4: tuple[ScheduledWork, ...]


@dataclass(frozen=True)
class TraceExpectation:
    campaign_id: str
    model_digest: str
    benchmark_fingerprint: str
    code_revision: str
    simulator_seed: int
    runtime_replicate_id: int = 0

    def __post_init__(self) -> None:
        _require_text("campaign_id", self.campaign_id)
        _require_sha256("model_digest", self.model_digest)
        _require_sha256("benchmark_fingerprint", self.benchmark_fingerprint)
        _require_text("code_revision", self.code_revision)
        for name in ("simulator_seed", "runtime_replicate_id"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")


@dataclass(frozen=True)
class SmokeSnapshotEvidence:
    response_id: str
    work_key: str
    stage_id: str
    model_slot: str
    condition_id: str
    case_id: str
    repeat_index: int
    raw_response: str
    syntax_status: str
    request_sha256: str
    model_digest: str
    generation_seed: int
    benchmark_fingerprint: str
    code_revision: str
    transport_status: str = "ok"
    error_class: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "response_id",
            "work_key",
            "stage_id",
            "model_slot",
            "condition_id",
            "case_id",
        ):
            _require_text(name, getattr(self, name))
        if self.stage_id not in {"S3", "S3R", "S4"}:
            raise ValueError("Snapshot evidence belongs only to S3, S3R, or S4.")
        if (
            isinstance(self.repeat_index, bool)
            or not isinstance(self.repeat_index, int)
            or self.repeat_index not in {1, 2, 3}
        ):
            raise ValueError("repeat_index must be one of 1, 2, or 3.")
        if not isinstance(self.raw_response, str):
            raise ValueError("raw_response must be a string, including empty output.")
        if self.syntax_status not in _SYNTAX_STATUSES:
            raise ValueError("syntax_status is not part of the frozen vocabulary.")
        for name in ("request_sha256", "model_digest", "benchmark_fingerprint"):
            _require_sha256(name, getattr(self, name))
        if (
            isinstance(self.generation_seed, bool)
            or not isinstance(self.generation_seed, int)
            or self.generation_seed < 0
        ):
            raise ValueError("generation_seed must be a nonnegative integer.")
        _require_text("code_revision", self.code_revision)
        _require_text("transport_status", self.transport_status)
        if self.error_class is not None:
            _require_text("error_class", self.error_class)

    @property
    def group_key(self) -> tuple[str, str, str]:
        return self.model_slot, self.condition_id, self.case_id

    def annotation_record(self) -> dict[str, object]:
        return {
            "response_id": self.response_id,
            "raw_response": self.raw_response,
            "is_first_eligible_snapshot": True,
        }


@dataclass(frozen=True)
class LatencySample:
    latency_ms: float
    explicit_load_boundary: bool = False
    backend_load_duration_ns: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.latency_ms, bool)
            or not isinstance(self.latency_ms, (int, float))
            or not math.isfinite(float(self.latency_ms))
            or float(self.latency_ms) <= 0.0
        ):
            raise ValueError("latency_ms must be a positive finite number.")
        if not isinstance(self.explicit_load_boundary, bool):
            raise ValueError("explicit_load_boundary must be boolean.")
        duration = self.backend_load_duration_ns
        if duration is not None and (
            isinstance(duration, bool) or not isinstance(duration, int) or duration < 0
        ):
            raise ValueError("backend_load_duration_ns must be nonnegative or null.")

    @property
    def is_cold_start(self) -> bool:
        return self.explicit_load_boundary or bool(self.backend_load_duration_ns)


@dataclass(frozen=True)
class SmokeEpisodeEvidence:
    snapshot: SmokeSnapshotEvidence
    config_sha256: str
    prompt_sha256: str
    model_digest: str
    transport_sha256: str
    trace_contract_sha256: str
    benchmark_fingerprint: str
    code_revision: str
    generation_seed_master: int
    simulator_seed: int
    campaign_id: str
    episode_attempt_id: str
    decision_request_sha256: tuple[str, ...]
    trace_complete: bool
    transport_status: str
    error_class: str | None
    executed_action_sequence: tuple[int, ...]
    task_outcome: str
    latency_samples: tuple[LatencySample, ...]
    behavior_status: str

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, SmokeSnapshotEvidence):
            raise ValueError("snapshot must be typed SmokeSnapshotEvidence.")
        if self.snapshot.stage_id != "S4":
            raise ValueError("Episode repeatability evidence must belong to S4.")
        for name in (
            "config_sha256",
            "prompt_sha256",
            "model_digest",
            "transport_sha256",
            "trace_contract_sha256",
            "benchmark_fingerprint",
        ):
            _require_sha256(name, getattr(self, name))
        _require_text("code_revision", self.code_revision)
        _require_text("campaign_id", self.campaign_id)
        _require_text("episode_attempt_id", self.episode_attempt_id)
        for name in ("generation_seed_master", "simulator_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if not self.decision_request_sha256:
            raise ValueError("decision_request_sha256 cannot be empty.")
        for digest in self.decision_request_sha256:
            _require_sha256("decision request fingerprint", digest)
        if (
            self.snapshot.request_sha256 != self.decision_request_sha256[0]
            or self.snapshot.model_digest != self.model_digest
            or self.snapshot.benchmark_fingerprint != self.benchmark_fingerprint
            or self.snapshot.code_revision != self.code_revision
        ):
            raise ValueError("First-snapshot provenance drifted from episode evidence.")
        if not isinstance(self.trace_complete, bool):
            raise ValueError("trace_complete must be boolean.")
        _require_text("transport_status", self.transport_status)
        if self.error_class is not None:
            _require_text("error_class", self.error_class)
        if not self.executed_action_sequence:
            raise ValueError("executed_action_sequence cannot be empty.")
        if any(
            isinstance(action, bool)
            or not isinstance(action, int)
            or action not in range(5)
            for action in self.executed_action_sequence
        ):
            raise ValueError("Executed actions must use canonical IDs 0..4.")
        _require_text("task_outcome", self.task_outcome)
        if not self.latency_samples or any(
            not isinstance(sample, LatencySample) for sample in self.latency_samples
        ):
            raise ValueError("latency_samples must contain typed observations.")
        _require_text("behavior_status", self.behavior_status)

    @property
    def group_key(self) -> tuple[str, str, str]:
        return self.snapshot.group_key

    @property
    def fingerprint(self) -> tuple[str, ...]:
        return (
            self.config_sha256,
            self.prompt_sha256,
            self.model_digest,
            self.transport_sha256,
            self.trace_contract_sha256,
            self.benchmark_fingerprint,
            self.code_revision,
            str(self.generation_seed_master),
        )

    @property
    def case_repeat_fingerprint(self) -> tuple[object, ...]:
        return (
            *self.fingerprint,
            self.simulator_seed,
            self.decision_request_sha256,
        )


@dataclass(frozen=True)
class GenerationDeterminismRow:
    model_slot: str
    condition_id: str
    case_id: str
    response_ids: tuple[str, str, str]
    syntax_statuses: tuple[str, str, str]
    semantic_labels: tuple[str, str, str]
    transport_statuses: tuple[str, str, str]
    syntax_agreement: bool
    semantic_agreement: bool
    request_provenance_agreement: bool
    transport_ok: bool
    errors_classified: bool

    @property
    def passed(self) -> bool:
        return all(
            (
                self.syntax_agreement,
                self.semantic_agreement,
                self.request_provenance_agreement,
                self.transport_ok,
                self.errors_classified,
            )
        )


@dataclass(frozen=True)
class GenerationDeterminismResult:
    status: str
    rows: tuple[GenerationDeterminismRow, ...]
    syntax_agreement_groups: int
    semantic_agreement_groups: int
    request_provenance_agreement_groups: int
    transport_fault_count: int
    unclassified_error_count: int
    annotation_coverage: dict[str, object]


@dataclass(frozen=True)
class RepeatabilityBehaviorRow:
    model_slot: str
    condition_id: str
    case_id: str
    response_ids: tuple[str, str, str]
    syntax_statuses: tuple[str, str, str]
    semantic_labels: tuple[str, str, str]
    executed_action_sequences: tuple[tuple[int, ...], ...]
    task_outcomes: tuple[str, str, str]
    behavior_statuses: tuple[str, str, str]
    drift_free: bool
    traces_complete: bool
    transport_ok: bool
    errors_classified: bool
    syntax_semantic_agreement: bool
    action_task_agreement: bool

    @property
    def passed(self) -> bool:
        return all(
            (
                self.drift_free,
                self.traces_complete,
                self.transport_ok,
                self.errors_classified,
                self.syntax_semantic_agreement,
                self.action_task_agreement,
            )
        )


@dataclass(frozen=True)
class RepeatabilityLatencyRow:
    model_slot: str
    condition_id: str
    campaign_medians_ms: tuple[float, float, float]
    median_cv: float
    max_min_ratio: float
    excluded_cold_samples: int
    cv_passed: bool
    ratio_passed: bool


@dataclass(frozen=True)
class RuntimeRepeatabilityResult:
    status: str
    source_episode_count: int
    behavior_rows: tuple[RepeatabilityBehaviorRow, ...]
    latency_rows: tuple[RepeatabilityLatencyRow, ...]
    drift_count: int
    unclassified_error_count: int
    syntax_semantic_agreement_groups: int
    action_task_agreement_groups: int
    latency_cv_pass_groups: int
    latency_ratio_pass_groups: int
    annotation_coverage: dict[str, object]
    blocking_reasons: tuple[str, ...]


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def _require_sha256(name: str, value: object) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a full sha256 digest.")


__all__ = [
    "BehavioralStagePlan",
    "GenerationDeterminismResult",
    "GenerationDeterminismRow",
    "LatencySample",
    "RepeatabilityBehaviorRow",
    "RepeatabilityLatencyRow",
    "RuntimeRepeatabilityResult",
    "SmokeEpisodeEvidence",
    "SmokeSnapshotEvidence",
    "TraceExpectation",
]
