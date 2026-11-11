"""Public deterministic schedule API for the ICLR 2027 minimal factorial."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._minimal_factorial_manifest import (
    REVISION_RE,
    ExperimentManifest,
    ModelSpec,
    RuntimeSnapshot,
    build_harness_config,
    build_runtime_snapshot,
    case_fingerprint,
    load_experiment_manifest,
)
from ._minimal_factorial_manifest import (
    write_frozen_campaign_manifest as _write_frozen_campaign_manifest,
)
from ._case_set_registry import REGISTERED_CASE_SETS
from ._minimal_factorial_schedule_support import canonical_sha256
from ._scientific_runtime_binding import ScientificEpisodeIdentity
from ._scientific_transport_validation import require_model_digest
from .harness_config import HarnessConfig
from .ollama_transport import OllamaModelIdentity


@dataclass(frozen=True)
class ScheduledEpisode:
    stage: str
    campaign_id: str
    model_slot: str
    model_tag: str
    model_digest: str
    condition: HarnessConfig
    condition_id: str
    case_id: str
    simulator_seed: int
    episode_attempt_id: str
    pair_id: str
    template_id: str
    replicate_id: int
    primary_snapshot_id: str
    benchmark_fingerprint: str
    code_revision: str

    def identity(self) -> ScientificEpisodeIdentity:
        return ScientificEpisodeIdentity(
            self.campaign_id,
            self.episode_attempt_id,
            self.case_id,
            self.pair_id,
            self.template_id,
            self.replicate_id,
            self.simulator_seed,
            self.primary_snapshot_id,
            self.benchmark_fingerprint,
            self.code_revision,
        )

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["condition"] = self.condition.to_canonical_dict()
        return payload


def select_smoke_case(
    case_set: Mapping[str, Any], hash_prefix: str
) -> Mapping[str, Any]:
    case_fingerprint(case_set)
    return min(
        case_set["cases"],
        key=lambda case: _digest(f"{hash_prefix}|{case['case_id']}"),
    )


def select_stage1_cases(
    case_set: Mapping[str, Any], hash_prefix: str, *, per_category: int = 3
) -> tuple[Mapping[str, Any], ...]:
    fingerprint = case_fingerprint(case_set)
    available = REGISTERED_CASE_SETS[fingerprint].cases_per_category
    if isinstance(per_category, bool) or not 1 <= per_category <= available:
        raise ValueError(f"per_category must be in [1, {available}].")
    selected: list[Mapping[str, Any]] = []
    for category in sorted({case["category"] for case in case_set["cases"]}):
        cases = [case for case in case_set["cases"] if case["category"] == category]
        selected.extend(
            sorted(cases, key=lambda case: _digest(f"{hash_prefix}|{case['case_id']}"))[
                :per_category
            ]
        )
    return tuple(selected)


def build_smoke_schedule(
    manifest: ExperimentManifest,
    case_set: Mapping[str, Any],
    model_digests: Mapping[str, str],
    *,
    runtime_snapshot: RuntimeSnapshot,
) -> tuple[ScheduledEpisode, ...]:
    fingerprint, revision = _binding(runtime_snapshot, case_set)
    return _episodes(
        "smoke",
        manifest.smoke_campaign_id,
        manifest,
        (select_smoke_case(case_set, manifest.selection.smoke_hash_prefix),),
        _condition_indexes(manifest),
        model_digests,
        revision,
        fingerprint,
    )


def build_union_schedule(
    manifest: ExperimentManifest,
    case_set: Mapping[str, Any],
    model_digests: Mapping[str, str],
    *,
    runtime_snapshot: RuntimeSnapshot,
) -> tuple[ScheduledEpisode, ...]:
    fingerprint, revision = _binding(runtime_snapshot, case_set)
    stage1 = select_stage1_cases(
        case_set,
        manifest.selection.stage1_hash_prefix,
        per_category=int(manifest.selection.stage1_cases_per_category),
    )
    selected = {case["case_id"] for case in stage1}
    remaining = tuple(
        case for case in case_set["cases"] if case["case_id"] not in selected
    )
    stage1_rows = _episodes(
        "stage1",
        manifest.campaign_id,
        manifest,
        stage1,
        _condition_indexes(manifest),
        model_digests,
        revision,
        fingerprint,
    )
    if not _include_stage2(manifest):
        return stage1_rows
    return stage1_rows + _episodes(
        "stage2_additional",
        manifest.campaign_id,
        manifest,
        remaining,
        (0, 7),
        model_digests,
        revision,
        fingerprint,
    )


def write_frozen_campaign_manifest(
    path: str | Path,
    manifest: ExperimentManifest,
    snapshot: RuntimeSnapshot,
    schedule: Sequence[ScheduledEpisode],
    *,
    case_set: Mapping[str, Any],
    model_bindings: Mapping[str, OllamaModelIdentity],
) -> None:
    """Publish only an exact smoke or claim-bearing frozen schedule."""
    digests = _trusted_model_digests(manifest, model_bindings)
    stages = {episode.stage for episode in schedule}
    if stages == {"smoke"}:
        expected = build_smoke_schedule(
            manifest,
            case_set,
            digests,
            runtime_snapshot=snapshot,
        )
    elif stages in ({"stage1"}, {"stage1", "stage2_additional"}):
        expected = build_union_schedule(
            manifest,
            case_set,
            digests,
            runtime_snapshot=snapshot,
        )
    else:
        raise ValueError("Frozen schedule stage vocabulary is invalid.")
    actual_payloads = tuple(
        canonical_sha256(episode.to_payload()) for episode in schedule
    )
    expected_payloads = tuple(
        canonical_sha256(episode.to_payload()) for episode in expected
    )
    if len(set(actual_payloads)) != len(actual_payloads) or sorted(
        actual_payloads
    ) != sorted(expected_payloads):
        raise ValueError("Frozen schedule is not the exact eligible schedule.")
    _write_frozen_campaign_manifest(
        path,
        manifest,
        snapshot,
        expected,
        case_set=case_set,
    )


def _trusted_model_digests(
    manifest: ExperimentManifest,
    model_bindings: Mapping[str, OllamaModelIdentity],
) -> dict[str, str]:
    models = {model.slot: model.tag for model in manifest.models}
    if set(model_bindings) != set(models):
        raise ValueError("Trusted model binding slots drifted.")
    digests: dict[str, str] = {}
    for slot, tag in models.items():
        binding = model_bindings[slot]
        if not isinstance(binding, OllamaModelIdentity) or binding.model_tag != tag:
            raise ValueError("Trusted model slot/tag binding drifted.")
        require_model_digest(
            f"model_bindings.{slot}.model_digest", binding.model_digest
        )
        digests[slot] = binding.model_digest
    return digests


def _condition_indexes(manifest: ExperimentManifest) -> tuple[int, ...]:
    raw = manifest.selection.values.get("condition_indexes", tuple(range(8)))
    indexes = tuple(raw)
    if not indexes or len(indexes) != len(set(indexes)):
        raise ValueError("Condition indexes must be unique and non-empty.")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indexes):
        raise ValueError("Condition indexes must be integers.")
    if any(index not in range(8) for index in indexes):
        raise ValueError("Condition indexes must be in [0, 7].")
    return indexes


def _include_stage2(manifest: ExperimentManifest) -> bool:
    value = manifest.selection.values.get("include_stage2", True)
    if not isinstance(value, bool):
        raise TypeError("include_stage2 must be boolean.")
    return value


def _binding(snapshot: RuntimeSnapshot, case_set: Mapping[str, Any]) -> tuple[str, str]:
    fingerprint = case_fingerprint(case_set)
    if not isinstance(snapshot, RuntimeSnapshot):
        raise TypeError("runtime_snapshot must be a RuntimeSnapshot.")
    if canonical_sha256(snapshot.payload) != snapshot.sha256:
        raise ValueError("Runtime snapshot hash drifted.")
    if snapshot.payload.get("case_set_fingerprint") != fingerprint:
        raise ValueError("Runtime snapshot case fingerprint drifted.")
    revision = snapshot.payload.get("code_revision")
    if not isinstance(revision, str) or not REVISION_RE.fullmatch(revision):
        raise ValueError("Runtime snapshot revision is invalid.")
    return fingerprint, revision


def _episodes(
    stage: str,
    campaign: str,
    manifest: ExperimentManifest,
    cases: Sequence[Mapping[str, Any]],
    indexes: Sequence[int],
    digests: Mapping[str, str],
    revision: str,
    fingerprint: str,
) -> tuple[ScheduledEpisode, ...]:
    rows: list[ScheduledEpisode] = []
    for model in manifest.models:
        digest = digests.get(model.slot, "")
        require_model_digest(f"model_digests.{model.slot}", digest)
        for index in indexes:
            condition = build_harness_config(manifest, index)
            for case in cases:
                rows.append(
                    _episode(
                        stage,
                        campaign,
                        model,
                        digest,
                        condition,
                        case,
                        revision,
                        fingerprint,
                    )
                )
    return tuple(rows)


def _episode(
    stage: str,
    campaign: str,
    model: ModelSpec,
    digest: str,
    condition: HarnessConfig,
    case: Mapping[str, Any],
    revision: str,
    fingerprint: str,
) -> ScheduledEpisode:
    case_id = case["case_id"]
    seed = case["seed"]
    pair = "pair-" + _digest(f"{campaign}|{case_id}|{seed}")
    template = "stress-v2-" + _digest(f"{fingerprint}|{case_id}")
    primary = "snapshot-" + _digest(f"{fingerprint}|{case_id}|{seed}")
    attempt = "episode-" + _digest(
        f"{campaign}|{model.tag}|{digest}|{condition.condition_id()}|{case_id}|{seed}|0"
    )
    return ScheduledEpisode(
        stage,
        campaign,
        model.slot,
        model.tag,
        digest,
        condition,
        condition.condition_id(),
        case_id,
        seed,
        attempt,
        pair,
        template,
        0,
        primary,
        fingerprint,
        revision,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


__all__ = [
    "ExperimentManifest",
    "ModelSpec",
    "RuntimeSnapshot",
    "ScheduledEpisode",
    "build_harness_config",
    "build_runtime_snapshot",
    "build_smoke_schedule",
    "build_union_schedule",
    "load_experiment_manifest",
    "select_smoke_case",
    "select_stage1_cases",
    "write_frozen_campaign_manifest",
]
