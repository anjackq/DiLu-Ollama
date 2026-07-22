from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .path_utils import read_json_object_strict
from .protocol_locks import document_sha256, verify_lock_document
from .stress_v3.sealing import verify_public_seal
from .stress_v3.schema import CounterfactualPair, load_pair_document


_DEVELOPMENT_FIELDS = {
    "artifact_type",
    "schema_version",
    "benchmark_version",
    "pair_count",
    "case_count",
    "pairs",
    "content_sha256",
}
_SELECTION_FIELDS = {
    "artifact_type",
    "schema_version",
    "status",
    "selection_rule",
    "development_cases_sha256",
    "benchmark_fingerprint",
    "stress_v3_seal_sha256",
    "science_lock_sha256",
    "benchmark_version",
    "s2_pairs",
    "s3_pair",
    "s4_cases",
    "content_sha256",
}
_S2_COVERAGE = (
    ("directional_mirroring", "mandatory_overtake_slow_lead"),
    ("maneuver_wait", "timed_gap_overtake"),
    ("longitudinal_response", "stop_go_wave_response"),
    ("false_opening_stability", "false_opening_stability"),
)


def build_smoke_development_selection(
    development_document: Mapping[str, Any],
    *,
    public_seal: Mapping[str, Any],
    science_lock: Mapping[str, Any],
) -> dict[str, Any]:
    pairs = _validated_development_pairs(development_document)
    verified_seal, verified_science = _verify_benchmark_lineage(
        development_document=development_document,
        public_seal=public_seal,
        science_lock=science_lock,
    )
    pairs_by_category: dict[str, list[CounterfactualPair]] = {}
    for pair in pairs:
        pairs_by_category.setdefault(pair.category, []).append(pair)

    s2_pairs = []
    selected_pairs = []
    for index, (coverage_role, category) in enumerate(_S2_COVERAGE, start=1):
        candidates = sorted(
            pairs_by_category.get(category, []), key=lambda item: item.pair_id
        )
        if len(candidates) != 2:
            raise ValueError(
                f"Development category {category} requires exactly two pairs."
            )
        selected = candidates[0]
        selected_pairs.append(selected)
        s2_pairs.append(
            {
                "coverage_role": coverage_role,
                "category": category,
                "pair_id": selected.pair_id,
                "schedule_case_ids": [
                    f"development_s2_pair_{index:02d}_a",
                    f"development_s2_pair_{index:02d}_b",
                ],
                "case_ids": [selected.case_a.case_id, selected.case_b.case_id],
            }
        )

    s3_source = selected_pairs[0]
    s3_pair = {
        "coverage_role": "cross_family_directional_pair",
        "category": s3_source.category,
        "pair_id": s3_source.pair_id,
        "schedule_case_ids": [
            "development_s3_pair_01_a",
            "development_s3_pair_01_b",
        ],
        "case_ids": [s3_source.case_a.case_id, s3_source.case_b.case_id],
    }
    s4_cases = [
        {
            "coverage_role": coverage_role,
            "category": pair.category,
            "pair_id": pair.pair_id,
            "member": "a",
            "schedule_case_id": f"development_s4_case_{index:02d}",
            "case_id": pair.case_a.case_id,
        }
        for index, ((coverage_role, _), pair) in enumerate(
            zip(_S2_COVERAGE, selected_pairs), start=1
        )
    ]
    body = {
        "artifact_type": "smoke_development_selection_v1",
        "schema_version": 1,
        "status": "frozen",
        "selection_rule": "predeclared_category_first_pair_v1",
        "development_cases_sha256": document_sha256(development_document),
        "benchmark_fingerprint": document_sha256(development_document),
        "stress_v3_seal_sha256": document_sha256(verified_seal),
        "science_lock_sha256": document_sha256(verified_science),
        "benchmark_version": development_document["benchmark_version"],
        "s2_pairs": s2_pairs,
        "s3_pair": s3_pair,
        "s4_cases": s4_cases,
    }
    return {**body, "content_sha256": document_sha256(body)}


def write_smoke_development_selection(
    *,
    development_cases_path: Path,
    public_seal_path: Path,
    science_lock_path: Path,
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    development = read_json_object_strict(
        development_cases_path,
        artifact_name="Stress V3 development cases",
    )
    public_seal = read_json_object_strict(
        public_seal_path,
        artifact_name="Stress V3 public seal",
    )
    science_lock = read_json_object_strict(
        science_lock_path,
        artifact_name="Scientific protocol lock",
    )
    selection = build_smoke_development_selection(
        development,
        public_seal=public_seal,
        science_lock=science_lock,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_create_new(output_path, selection)
    return output_path


def freeze_smoke_benchmark_inputs(
    *,
    development_cases_path: Path,
    public_seal_path: Path,
    science_lock_path: Path,
    output_root: Path,
) -> dict[str, Path]:
    development = read_json_object_strict(
        development_cases_path,
        artifact_name="Stress V3 development cases",
    )
    public_seal = read_json_object_strict(
        public_seal_path,
        artifact_name="Stress V3 public seal",
    )
    science_lock = read_json_object_strict(
        science_lock_path,
        artifact_name="Scientific protocol lock",
    )
    build_smoke_development_selection(
        development,
        public_seal=public_seal,
        science_lock=science_lock,
    )
    root = Path(output_root).resolve(strict=True)
    documents = {
        "stress_v3_development_cases.json": development,
        "STRESS_V3_SEAL.json": public_seal,
        "SCIENTIFIC_PROTOCOL_LOCK.json": verify_lock_document(science_lock),
    }
    artifacts = {}
    for name, document in documents.items():
        path = root / name
        if path.exists():
            observed = read_json_object_strict(
                path,
                artifact_name=f"Frozen S1 benchmark input {name}",
            )
            if observed != document:
                raise ValueError(f"Frozen S1 benchmark input drifted: {name}")
        else:
            _write_json_create_new(path, document)
        artifacts[name] = path
    return artifacts


def load_smoke_development_selection(
    *,
    development_cases_path: Path,
    public_seal_path: Path,
    science_lock_path: Path,
    selection_path: Path,
) -> dict[str, Any]:
    development = read_json_object_strict(
        development_cases_path,
        artifact_name="Stress V3 development cases",
    )
    selection = read_json_object_strict(
        selection_path,
        artifact_name="Smoke development selection",
    )
    public_seal = read_json_object_strict(
        public_seal_path,
        artifact_name="Stress V3 public seal",
    )
    science_lock = read_json_object_strict(
        science_lock_path,
        artifact_name="Scientific protocol lock",
    )
    verify_smoke_development_selection_artifact(
        selection,
        benchmark_fingerprint=document_sha256(development),
        science_lock_sha256=document_sha256(verify_lock_document(science_lock)),
    )
    if selection != build_smoke_development_selection(
        development,
        public_seal=public_seal,
        science_lock=science_lock,
    ):
        raise ValueError("Smoke development selection drifted from its source cases.")
    return selection


def verify_smoke_development_selection_artifact(
    selection: Mapping[str, Any],
    *,
    benchmark_fingerprint: str,
    science_lock_sha256: str,
) -> dict[str, Any]:
    document = dict(selection)
    if set(document) != _SELECTION_FIELDS:
        raise ValueError("Smoke development selection fields drifted.")
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if document["content_sha256"] != document_sha256(body):
        raise ValueError("Smoke development selection content hash did not verify.")
    if (
        document["artifact_type"] != "smoke_development_selection_v1"
        or document["schema_version"] != 1
        or document["status"] != "frozen"
        or document["benchmark_fingerprint"] != benchmark_fingerprint
        or document["development_cases_sha256"] != benchmark_fingerprint
        or document["science_lock_sha256"] != science_lock_sha256
    ):
        raise ValueError("Smoke development selection lineage did not verify.")
    return document


def resolve_scheduled_case(selection: Mapping[str, Any], schedule_case_id: str) -> str:
    mappings = {}
    for item in selection["s2_pairs"]:
        mappings.update(zip(item["schedule_case_ids"], item["case_ids"]))
    mappings.update(
        zip(selection["s3_pair"]["schedule_case_ids"], selection["s3_pair"]["case_ids"])
    )
    mappings.update(
        (item["schedule_case_id"], item["case_id"]) for item in selection["s4_cases"]
    )
    try:
        return str(mappings[schedule_case_id])
    except KeyError as error:
        raise ValueError(
            f"Scheduled smoke case is not frozen: {schedule_case_id}"
        ) from error


def _validated_development_pairs(
    development_document: Mapping[str, Any],
) -> tuple[CounterfactualPair, ...]:
    if set(development_document) != _DEVELOPMENT_FIELDS:
        raise ValueError("Stress V3 development document fields drifted.")
    body = {
        key: value
        for key, value in development_document.items()
        if key != "content_sha256"
    }
    if (
        development_document["artifact_type"] != "stress_v3_development_cases_v1"
        or development_document["schema_version"] != 1
        or development_document["pair_count"] != 20
        or development_document["case_count"] != 40
        or development_document["content_sha256"] != document_sha256(body)
    ):
        raise ValueError("Stress V3 development document did not verify.")
    pairs = tuple(load_pair_document(item) for item in development_document["pairs"])
    if len(pairs) != 20:
        raise ValueError("Stress V3 development document requires 20 pairs.")
    return pairs


def _verify_benchmark_lineage(
    *,
    development_document: Mapping[str, Any],
    public_seal: Mapping[str, Any],
    science_lock: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    verified_seal = verify_public_seal(public_seal)
    verified_science = verify_lock_document(science_lock)
    expected = {
        "development_cases_sha256": document_sha256(development_document),
        "science_lock_sha256": document_sha256(verified_science),
        "benchmark_version": development_document["benchmark_version"],
    }
    for field, value in expected.items():
        if verified_seal.get(field) != value:
            label = field.replace("_sha256", "").replace("_", " ")
            raise ValueError(f"Stress V3 public seal {label} did not verify.")
    return verified_seal, verified_science


def _write_json_create_new(path: Path, value: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as error:
        raise FileExistsError(
            f"Smoke development selection already exists: {path}"
        ) from error
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


__all__ = [
    "build_smoke_development_selection",
    "freeze_smoke_benchmark_inputs",
    "load_smoke_development_selection",
    "resolve_scheduled_case",
    "verify_smoke_development_selection_artifact",
    "write_smoke_development_selection",
]
