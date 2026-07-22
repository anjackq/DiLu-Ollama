from __future__ import annotations

import importlib.util
from pathlib import Path

from copy import deepcopy

import pytest

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.stress_v3 import validation_authorization
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.validation_campaign import build_candidate_campaign_plan


def test_validation_authorization_module_exists() -> None:
    assert (
        importlib.util.find_spec("dilu.runtime.stress_v3.validation_authorization")
        is not None
    )


def test_candidate_authorization_binds_schedule_source_and_budget() -> None:
    plan = build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    source_sha256 = "sha256:" + "b" * 64
    runtime_sha256 = "sha256:" + "c" * 64
    authorization = validation_authorization.build_candidate_authorization(
        plan=plan,
        source_state_sha256=source_sha256,
        runtime_binding_sha256=runtime_sha256,
        authorization_id="owner-approved-candidate-v1",
    )

    assert (
        validation_authorization.verify_candidate_authorization(
            authorization,
            plan=plan,
            source_state_sha256=source_sha256,
            runtime_binding_sha256=runtime_sha256,
        )
        == authorization
    )
    assert authorization["simulator_episode_budget"] == 720
    assert authorization["phase"] == "candidate"
    assert authorization["runtime_binding_sha256"] == runtime_sha256

    tampered = deepcopy(authorization)
    tampered["simulator_episode_budget"] = 721
    with pytest.raises(ValueError, match="hash|budget"):
        validation_authorization.verify_candidate_authorization(
            tampered,
            plan=plan,
            source_state_sha256=source_sha256,
            runtime_binding_sha256=runtime_sha256,
        )


def test_candidate_authorization_artifact_is_private_and_non_overwriting(
    tmp_path: Path,
) -> None:
    plan = build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    output = tmp_path / "authorization.json"

    document = validation_authorization.prepare_candidate_authorization_artifact(
        output=output,
        plan=plan,
        source_state_sha256="sha256:" + "b" * 64,
        runtime_binding_sha256="sha256:" + "c" * 64,
        authorization_id="owner-approved-candidate-v1",
        private_root_checker=lambda path: path == tmp_path
        or (_ for _ in ()).throw(ValueError("wrong private root")),
    )

    assert output.is_file()
    assert (
        validation_authorization.verify_candidate_authorization(
            document,
            plan=plan,
            source_state_sha256="sha256:" + "b" * 64,
            runtime_binding_sha256="sha256:" + "c" * 64,
        )
        == document
    )
    with pytest.raises(FileExistsError):
        validation_authorization.prepare_candidate_authorization_artifact(
            output=output,
            plan=plan,
            source_state_sha256="sha256:" + "b" * 64,
            runtime_binding_sha256="sha256:" + "c" * 64,
            authorization_id="owner-approved-candidate-v1",
            private_root_checker=lambda _path: None,
        )


def _science_lock() -> dict[str, object]:
    spec = {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["component"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }
    return build_scientific_protocol_lock(
        spec=spec,
        sensitivity_sha256="sha256:" + "a" * 64,
    )
