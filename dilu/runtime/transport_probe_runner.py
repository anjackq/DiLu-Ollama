from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from .campaign import SmokeCampaign
from .path_utils import read_json_object_strict, write_json_atomic
from .transport_probe import (
    ModelProbeReport,
    ProbeKind,
    ProbedModel,
    TransportProbeConfig,
    build_s1_preflight,
    inspect_probe_model,
    run_model_transport_probes,
    write_s1_artifacts,
)


@dataclass(frozen=True)
class S1TransportOutcome:
    status: str
    reports: tuple[ModelProbeReport, ...]
    preflight: dict[str, Any]
    artifacts: dict[str, Path]


def execute_s1_transport_stage(
    *,
    campaign: SmokeCampaign,
    science_lock: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    benchmark_sha256: str,
    environment_inventory: Mapping[str, Any],
    config: TransportProbeConfig,
    development_selection_path: Path | None = None,
    development_cases_path: Path | None = None,
    public_seal_path: Path | None = None,
    science_lock_artifact_path: Path | None = None,
    inspect_model: Callable[..., ProbedModel] = inspect_probe_model,
    run_probes: Callable[..., ModelProbeReport] = run_model_transport_probes,
) -> S1TransportOutcome:
    reservations = _reservations_by_slot(s0_preflight)
    reports = []
    report_paths = []
    for slot in ("M1", "M2", "M3", "M4"):
        reservation = reservations[slot]
        items = _model_work_items(campaign, slot)
        report_path = campaign.root / "s1_probe_reports" / f"{slot}.json"
        if report_path.exists():
            report = ModelProbeReport.from_mapping(
                read_json_object_strict(
                    report_path,
                    artifact_name=f"S1 {slot} probe report",
                )
            )
            _validate_report(report, reservation, config, campaign, items)
        else:
            completed = set(campaign.checkpoint.completed_keys)
            if any(item.work_key in completed for item in items):
                raise ValueError(
                    f"S1 checkpoint marks {slot} complete without a probe report."
                )
            request_ids = {
                ProbeKind(item.probe_id): campaign.allocate_attempt(item.work_key)
                for item in items
            }
            model = inspect_model(
                model_slot=slot,
                family_label=reservation["family_label"],
                model_tag=reservation["requested_tag"],
                config=config,
            )
            report = run_probes(
                model=model,
                config=config,
                request_ids=request_ids,
            )
            _validate_report(report, reservation, config, campaign, items)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            if report_path.exists():
                raise FileExistsError(f"S1 report appeared concurrently: {report_path}")
            write_json_atomic(str(report_path), report.to_dict())
        _complete_reported_work(campaign, items)
        reports.append(report)
        report_paths.append(report_path)

    ordered_reports = tuple(reports)
    preflight = build_s1_preflight(
        s0_preflight=s0_preflight,
        protocol_constants=protocol_constants,
        reports=ordered_reports,
        benchmark_sha256=benchmark_sha256,
        environment_inventory=environment_inventory,
    )
    artifacts = write_s1_artifacts(
        root=campaign.root,
        science_lock=science_lock,
        protocol_constants=protocol_constants,
        preflight=preflight,
        report_paths=tuple(report_paths),
        development_selection_path=development_selection_path,
        development_cases_path=development_cases_path,
        public_seal_path=public_seal_path,
        science_lock_artifact_path=science_lock_artifact_path,
    )
    return S1TransportOutcome(
        status=preflight["status"],
        reports=ordered_reports,
        preflight=preflight,
        artifacts=artifacts,
    )


def _reservations_by_slot(
    s0_preflight: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    model_preflight = s0_preflight.get("model_preflight")
    if not isinstance(model_preflight, Mapping):
        raise ValueError("S1 requires S0 model reservations.")
    bindings = model_preflight.get("model_bindings")
    if not isinstance(bindings, list):
        raise ValueError("S1 requires typed S0 model bindings.")
    reservations = {
        item.get("model_slot"): item for item in bindings if isinstance(item, Mapping)
    }
    if set(reservations) != {"M1", "M2", "M3", "M4"}:
        raise ValueError("S1 requires exactly one reservation for M1..M4.")
    return reservations


def _model_work_items(campaign: SmokeCampaign, slot: str) -> tuple[Any, ...]:
    items = tuple(
        item for item in campaign.schedule.items_for(("S1",)) if item.model_slot == slot
    )
    if tuple(item.probe_id for item in items) != tuple(
        kind.value for kind in ProbeKind
    ):
        raise ValueError(f"S1 schedule for {slot} drifted from canonical probes.")
    return items


def _validate_report(
    report: ModelProbeReport,
    reservation: Mapping[str, Any],
    config: TransportProbeConfig,
    campaign: SmokeCampaign,
    items: tuple[Any, ...],
) -> None:
    if report.config != config:
        raise ValueError("Persisted S1 probe configuration drifted.")
    expected_identity = (
        reservation["model_slot"],
        reservation["family_label"],
        reservation["requested_tag"],
    )
    observed_identity = (
        report.model.model_slot,
        report.model.family_label,
        report.model.model_tag,
    )
    if observed_identity != expected_identity:
        raise ValueError("Persisted S1 model identity drifted from its reservation.")
    records = {record.probe_kind: record for record in report.probes}
    counts = dict(campaign.checkpoint.attempt_counts)
    allocated = set(campaign.checkpoint.allocated_attempt_ids)
    for item in items:
        kind = ProbeKind(item.probe_id)
        count = counts.get(item.work_key)
        if count is None:
            raise ValueError("Persisted S1 report lacks a campaign attempt allocation.")
        expected_request_id = _attempt_id(campaign, item.work_key, count)
        if records[kind].request_id != expected_request_id:
            raise ValueError("S1 probe request ID drifted from campaign checkpoint.")
        if expected_request_id not in allocated:
            raise ValueError("S1 campaign attempt history is incomplete.")


def _attempt_id(campaign: SmokeCampaign, work_key: str, ordinal: int) -> str:
    key_digest = hashlib.sha256(work_key.encode("utf-8")).hexdigest()[:16]
    return f"{campaign.checkpoint.campaign_id}-{key_digest}-a{ordinal:04d}"


def _complete_reported_work(campaign: SmokeCampaign, items: tuple[Any, ...]) -> None:
    completed = set(campaign.checkpoint.completed_keys)
    for item in items:
        if item.work_key not in completed:
            campaign.mark_completed(item.work_key)
            completed.add(item.work_key)


__all__ = ["S1TransportOutcome", "execute_s1_transport_stage"]
