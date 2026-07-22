"""Strict create-new and hashed JSON I/O for candidate validation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

from ..path_utils import read_json_object_strict
from ..protocol_locks import document_sha256


def episode_filename(work_id: str) -> str:
    digest = hashlib.sha256(work_id.encode("utf-8")).hexdigest()
    return f"{digest}.json"


def read_hashed_document(path: Path, *, artifact_name: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"{artifact_name} is missing.")
    document = read_json_object_strict(path, artifact_name=artifact_name)
    supplied = document.get("content_sha256")
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if supplied != document_sha256(body):
        raise ValueError(f"{artifact_name} content hash did not verify.")
    return document


def write_json_create_new(path: Path, value: Mapping[str, object]) -> None:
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
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


__all__ = ["episode_filename", "read_hashed_document", "write_json_create_new"]
