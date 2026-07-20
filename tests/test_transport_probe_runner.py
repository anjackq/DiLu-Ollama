from dataclasses import replace
from pathlib import Path
from typing import Any

from dilu.runtime.campaign import SmokeCampaign
from dilu.runtime.campaign_schedule import build_smoke_schedule
from dilu.runtime.path_utils import read_json_object_strict, write_json_atomic
from dilu.runtime.smoke_gates import write_s0_artifacts
from dilu.runtime.transport_probe import (
    ProbeKind,
    ProbedModel,
    probe_config_from_protocol,
)
from dilu.runtime.transport_probe_runner import execute_s1_transport_stage
from tests.test_transport_probe import (
    SHA_A,
    _protocol_constants,
    _run_report,
    _s0_bundle,
    _s0_preflight,
    _science_lock,
)


_DIGESTS = {
    "M1": "sha256:" + "a" * 64,
    "M2": "sha256:" + "b" * 64,
    "M3": "sha256:" + "c" * 64,
    "M4": "sha256:" + "d" * 64,
}


def test_s1_runner_resumes_persisted_model_report_and_locks_all_evidence(
    tmp_path: Path,
) -> None:
    root = tmp_path / "smoke"
    schedule = build_smoke_schedule()
    write_s0_artifacts(_s0_bundle(), root)
    campaign = SmokeCampaign.open(
        root,
        campaign_id="stress_v3_smoke",
        schedule=schedule,
    )
    config = probe_config_from_protocol(
        _protocol_constants(),
        native_endpoint="http://localhost:11434/api/chat",
    )
    reservations = _s0_preflight()["model_preflight"]["model_bindings"]
    request_ids = _allocate_model_request_ids(campaign, "M1")
    report = _report_for(reservations[0], request_ids)
    report_path = root / "s1_probe_reports" / "M1.json"
    report_path.parent.mkdir(parents=True)
    write_json_atomic(str(report_path), report.to_dict())
    called_slots: list[str] = []

    def inspect_model(**kwargs: Any) -> ProbedModel:
        slot = kwargs["model_slot"]
        return ProbedModel(
            model_slot=slot,
            family_label=kwargs["family_label"],
            model_tag=kwargs["model_tag"],
            model_digest=_DIGESTS[slot],
        )

    def run_probes(**kwargs: Any):
        model = kwargs["model"]
        called_slots.append(model.model_slot)
        reservation = next(
            item for item in reservations if item["model_slot"] == model.model_slot
        )
        return _report_for(reservation, kwargs["request_ids"])

    outcome = execute_s1_transport_stage(
        campaign=campaign,
        science_lock=_science_lock(),
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        benchmark_sha256=SHA_A,
        environment_inventory=_s0_preflight()["environment_inventory"],
        config=config,
        inspect_model=inspect_model,
        run_probes=run_probes,
    )

    assert outcome.status == "passed"
    assert called_slots == ["M2", "M3", "M4"]
    assert len(campaign.checkpoint.completed_keys) == 20
    assert (root / "RUNTIME_PROTOCOL_LOCK.json").exists()
    manifest = read_json_object_strict(
        root / "S1_MANIFEST.json",
        artifact_name="S1 manifest",
    )
    report_names = {
        item["relative_path"]
        for item in manifest["artifacts"]
        if item["relative_path"].startswith("s1_probe_reports/")
    }
    assert report_names == {
        "s1_probe_reports/M1.json",
        "s1_probe_reports/M2.json",
        "s1_probe_reports/M3.json",
        "s1_probe_reports/M4.json",
    }


def _allocate_model_request_ids(
    campaign: SmokeCampaign,
    model_slot: str,
) -> dict[ProbeKind, str]:
    items = [
        item
        for item in campaign.schedule.items_for(("S1",))
        if item.model_slot == model_slot
    ]
    return {
        ProbeKind(item.probe_id): campaign.allocate_attempt(item.work_key)
        for item in items
    }


def _report_for(
    reservation: dict[str, Any],
    request_ids: dict[ProbeKind, str],
):
    report, _ = _run_report(
        slot=reservation["model_slot"],
        family=reservation["family_label"],
        tag=reservation["requested_tag"],
        digest=_DIGESTS[reservation["model_slot"]],
    )
    records = tuple(
        replace(record, request_id=request_ids[record.probe_kind])
        for record in report.probes
    )
    return replace(report, probes=records)
