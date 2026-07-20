import pytest

from dilu.runtime.transport_probe import ModelProbeReport
from tests.test_transport_probe import _run_report


def test_model_probe_report_round_trip_is_exact_and_fail_closed() -> None:
    report, _ = _run_report()
    payload = report.to_dict()

    assert ModelProbeReport.from_mapping(payload) == report
    drifted = {**payload, "unexpected": True}
    with pytest.raises(ValueError, match="fields drifted"):
        ModelProbeReport.from_mapping(drifted)
