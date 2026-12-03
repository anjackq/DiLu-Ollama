"""Versioned trace schema support for the V8 grounded-decoding condition."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._scientific_trace_payload_validation import (
    validate_serialized_trace_invariants,
)
from ._scientific_trace_serialization import serialize_trace_record

if TYPE_CHECKING:
    from ._scientific_trace_records import DecisionTraceRecord


GROUNDED_TRACE_SCHEMA_VERSION = "iclr2027.decision_trace.v2_grounded"


def grounded_trace_schema_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "iclr2027"
        / "decision_trace_grounded.schema.json"
    )


@lru_cache(maxsize=1)
def grounded_trace_schema() -> dict[str, Any]:
    payload = json.loads(
        grounded_trace_schema_path().read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise ValueError("Grounded decision trace schema must be a JSON object.")
    try:
        import jsonschema
    except ImportError as exc:
        raise RuntimeError(
            "jsonschema is required for grounded trace validation."
        ) from exc
    jsonschema.Draft202012Validator.check_schema(payload)
    return payload


@lru_cache(maxsize=1)
def grounded_trace_schema_sha256() -> str:
    return "sha256:" + hashlib.sha256(
        grounded_trace_schema_path().read_bytes()
    ).hexdigest()


def serialize_grounded_trace_record(
    record: "DecisionTraceRecord",
) -> dict[str, Any]:
    payload = serialize_trace_record(record)
    payload["schema_version"] = GROUNDED_TRACE_SCHEMA_VERSION
    payload["schema_sha256"] = grounded_trace_schema_sha256()
    return payload


def validate_grounded_trace_payload(payload: dict[str, Any]) -> None:
    try:
        import jsonschema
    except ImportError as exc:
        raise RuntimeError(
            "jsonschema is required for grounded trace validation."
        ) from exc
    jsonschema.Draft202012Validator(grounded_trace_schema()).validate(payload)
    if payload["schema_version"] != GROUNDED_TRACE_SCHEMA_VERSION:
        raise ValueError("Grounded decision trace schema version drifted.")
    if payload["schema_sha256"] != grounded_trace_schema_sha256():
        raise ValueError("Grounded decision trace schema hash drifted.")
    validate_serialized_trace_invariants(payload)


__all__ = [
    "GROUNDED_TRACE_SCHEMA_VERSION",
    "grounded_trace_schema_path",
    "grounded_trace_schema_sha256",
    "serialize_grounded_trace_record",
    "validate_grounded_trace_payload",
]
