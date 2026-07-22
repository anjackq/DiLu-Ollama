from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .._append_intent_io import (
    append_intent_path_for,
    durable_append_with_intent,
)
from ..protocol_locks import canonical_json_bytes, document_sha256


_ACCESS_FIELDS = {
    "artifact_type",
    "reader_id",
    "purpose",
    "access_timestamp_utc",
    "public_seal_sha256",
    "protocol_frozen_sha256",
    "sealed_content_sha256",
    "previous_record_sha256",
    "record_sha256",
}


def append_sealed_access_record(
    path: Path,
    body: Mapping[str, object],
) -> dict[str, object]:
    log_path = Path(path)
    previous_hash, expected_offset = verify_sealed_access_log(log_path)
    record_body = {**dict(body), "previous_record_sha256": previous_hash}
    record = {**record_body, "record_sha256": document_sha256(record_body)}
    line = canonical_json_bytes(record) + b"\n"
    durable_append_with_intent(
        log_path,
        line,
        artifact_kind="stress_v3_sealed_access_log",
        episode_attempt_id=str(record["record_sha256"]),
        expected_offset=expected_offset,
        record_sha256=str(record["record_sha256"]),
    )
    return record


def verify_sealed_access_log(path: Path) -> tuple[str | None, int]:
    log_path = Path(path)
    if append_intent_path_for(log_path).exists():
        raise ValueError("Sealed access log has an unresolved append intent.")
    if not log_path.exists():
        return None, 0
    content = log_path.read_bytes()
    if content and not content.endswith(b"\n"):
        raise ValueError("Sealed access log is not newline terminated.")
    previous: str | None = None
    seen: set[str] = set()
    for raw_line in content.splitlines():
        try:
            value = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Sealed access log contains invalid JSON.") from error
        if not isinstance(value, Mapping) or set(value) != _ACCESS_FIELDS:
            raise ValueError("Sealed access log record fields drifted.")
        record = dict(value)
        if record["artifact_type"] != "stress_v3_sealed_access_v1":
            raise ValueError("Sealed access log record type drifted.")
        if record["previous_record_sha256"] != previous:
            raise ValueError("Sealed access log hash chain drifted.")
        claimed = record.pop("record_sha256")
        if claimed != document_sha256(record) or claimed in seen:
            raise ValueError("Sealed access log record hash did not verify.")
        canonical = canonical_json_bytes(value)
        if raw_line != canonical:
            raise ValueError("Sealed access log record is not canonical JSON.")
        seen.add(str(claimed))
        previous = str(claimed)
    return previous, len(content)


__all__ = ["append_sealed_access_record", "verify_sealed_access_log"]
