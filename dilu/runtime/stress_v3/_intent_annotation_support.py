from __future__ import annotations

from collections import Counter
import hashlib
import hmac
import math
from typing import Mapping, Sequence

from ..protocol_locks import document_sha256


INTENT_LABELS = (
    "LEFT",
    "IDLE",
    "RIGHT",
    "FASTER",
    "SLOWER",
    "AMBIGUOUS",
    "NONE",
)
ANNOTATION_PURPOSE_COUNTS = {
    "main_endpoint": 3_840,
    "smoke_determinism": 192,
    "smoke_repeatability": 48,
}
_PUBLIC_KEYS = {
    "artifact_type",
    "schema_version",
    "annotation_id",
    "raw_response",
    "batch_sha256",
}
_LABEL_KEYS = {
    "artifact_type",
    "schema_version",
    "annotation_id",
    "label",
    "annotator_id",
    "batch_sha256",
}
_ADJUDICATION_KEYS = {
    "artifact_type",
    "schema_version",
    "annotation_id",
    "label",
    "adjudicator_id",
    "batch_sha256",
}
_FINAL_KEYS = {
    "artifact_type",
    "schema_version",
    "purpose",
    "batch_sha256",
    "annotation_id",
    "response_id",
    "raw_response_sha256",
    "annotator_a_id",
    "annotator_b_id",
    "annotator_a_label",
    "annotator_b_label",
    "final_label",
    "adjudicated",
    "adjudicator_id",
    "final_labels_sha256",
}
_MANIFEST_KEYS = {
    "artifact_type",
    "schema_version",
    "purpose",
    "batch_sha256",
    "item_count",
    "items",
    "content_sha256",
}
_MAPPING_KEYS = {"annotation_id", "response_id", "raw_response_sha256"}


def verify_batch(
    batch_rows: Sequence[Mapping[str, object]],
    manifest: Mapping[str, object],
    *,
    purpose: str,
) -> tuple[Mapping[str, object], ...]:
    require_purpose(purpose)
    batch = tuple(batch_rows)
    if not batch:
        raise ValueError("Blinded annotation batch is empty.")
    ids: list[str] = []
    cores = []
    hashes: set[object] = set()
    for row in batch:
        if (
            set(row) != _PUBLIC_KEYS
            or row.get("artifact_type") != "stress_v3_blinded_annotation_item_v1"
            or row.get("schema_version") != 1
        ):
            raise ValueError("Blinded batch row schema drifted.")
        annotation_id = require_text("annotation_id", row.get("annotation_id"))
        raw_response = row.get("raw_response")
        if not isinstance(raw_response, str):
            raise ValueError("Blinded raw_response must be a string.")
        ids.append(annotation_id)
        hashes.add(row.get("batch_sha256"))
        cores.append({"annotation_id": annotation_id, "raw_response": raw_response})
    if len(ids) != len(set(ids)):
        raise ValueError("Blinded batch contains duplicate annotation IDs.")
    expected_hash = batch_hash(cores)
    if hashes != {expected_hash}:
        raise ValueError("Immutable annotation batch hash did not verify.")
    _verify_manifest(manifest, purpose, expected_hash, batch)
    return batch


def validate_label_rows(
    rows: Sequence[Mapping[str, object]],
    expected_ids: Sequence[str],
    batch_sha256: str,
    *,
    identity_field: str,
    artifact_type: str,
) -> tuple[dict[str, str], str]:
    if len(rows) != len(expected_ids):
        raise ValueError("Independent annotator coverage must be complete.")
    identities: set[str] = set()
    labels: dict[str, str] = {}
    for row in rows:
        if (
            set(row) != _LABEL_KEYS
            or row.get("artifact_type") != artifact_type
            or row.get("schema_version") != 1
        ):
            raise ValueError("Annotator label row schema drifted.")
        annotation_id = require_text("annotation_id", row.get("annotation_id"))
        if annotation_id in labels:
            raise ValueError("Annotator file contains duplicate annotation IDs.")
        labels[annotation_id] = require_label(row.get("label"))
        identities.add(require_text(identity_field, row.get(identity_field)))
        if row.get("batch_sha256") != batch_sha256:
            raise ValueError("Annotator labels reference a different batch.")
    if set(labels) != set(expected_ids) or len(identities) != 1:
        raise ValueError("Independent annotator coverage or identity drifted.")
    return labels, identities.pop()


def validate_adjudication_rows(
    rows: Sequence[Mapping[str, object]],
    disagreement_ids: Sequence[str],
    batch_sha256: str,
) -> tuple[dict[str, str], str | None]:
    if len(rows) != len(disagreement_ids):
        raise ValueError("Blinded adjudication coverage must match all disagreements.")
    labels: dict[str, str] = {}
    identities: set[str] = set()
    for row in rows:
        if (
            set(row) != _ADJUDICATION_KEYS
            or row.get("artifact_type") != "stress_v3_adjudication_label_v1"
            or row.get("schema_version") != 1
        ):
            raise ValueError("Adjudication label row schema drifted.")
        annotation_id = require_text("annotation_id", row.get("annotation_id"))
        if annotation_id in labels:
            raise ValueError("Adjudication file contains duplicate annotation IDs.")
        labels[annotation_id] = require_label(row.get("label"))
        identities.add(require_text("adjudicator_id", row.get("adjudicator_id")))
        if row.get("batch_sha256") != batch_sha256:
            raise ValueError("Adjudication labels reference a different batch.")
    if set(labels) != set(disagreement_ids) or len(identities) > 1:
        raise ValueError("Blinded adjudication coverage or identity drifted.")
    return labels, next(iter(identities), None)


def validate_final_row(
    row: Mapping[str, object],
    purpose: str,
    batch_sha256: str,
    mapping: Mapping[str, object],
) -> None:
    if (
        set(row) != _FINAL_KEYS
        or row.get("artifact_type") != "stress_v3_final_intent_label_v1"
        or row.get("schema_version") != 1
    ):
        raise ValueError("Final-label row schema drifted.")
    if row.get("purpose") != purpose or row.get("batch_sha256") != batch_sha256:
        raise ValueError("Final-label purpose or batch binding drifted.")
    if (
        row.get("response_id") != mapping["response_id"]
        or row.get("raw_response_sha256") != mapping["raw_response_sha256"]
    ):
        raise ValueError("Final-label source mapping drifted.")
    left = require_label(row.get("annotator_a_label"))
    right = require_label(row.get("annotator_b_label"))
    final = require_label(row.get("final_label"))
    annotator_a = require_text("annotator_a_id", row.get("annotator_a_id"))
    annotator_b = require_text("annotator_b_id", row.get("annotator_b_id"))
    if annotator_a == annotator_b:
        raise ValueError("Final labels require two independent annotator IDs.")
    adjudicated = row.get("adjudicated")
    if not isinstance(adjudicated, bool):
        raise ValueError("Final-label adjudicated flag must be boolean.")
    if left == right and (adjudicated or final != left):
        raise ValueError("Agreed labels must pass through without adjudication.")
    if left == right and row.get("adjudicator_id") is not None:
        raise ValueError("Agreed labels must not carry an adjudicator ID.")
    if left != right and not adjudicated:
        raise ValueError("Disagreed labels require adjudication.")
    if left != right:
        adjudicator = require_text("adjudicator_id", row.get("adjudicator_id"))
        if adjudicator in {annotator_a, annotator_b}:
            raise ValueError("Adjudicator must be separate from both annotators.")


def agreement_summary(
    purpose: str,
    batch_sha256: str,
    labels_a: Mapping[str, str],
    labels_b: Mapping[str, str],
    annotator_a: str,
    annotator_b: str,
    adjudicated_count: int,
) -> dict[str, object]:
    raw_agreement, kappa = agreement_values(labels_a, labels_b)
    return {
        "artifact_type": "stress_v3_annotation_agreement_v1",
        "schema_version": 1,
        "purpose": purpose,
        "batch_sha256": batch_sha256,
        "item_count": len(labels_a),
        "annotator_a_id": annotator_a,
        "annotator_b_id": annotator_b,
        "raw_agreement": raw_agreement,
        "cohens_kappa": kappa,
        "disagreement_count": sum(
            label != labels_b[item] for item, label in labels_a.items()
        ),
        "adjudicated_count": adjudicated_count,
        "coverage_complete": True,
    }


def agreement_values(
    labels_a: Mapping[str, str],
    labels_b: Mapping[str, str],
) -> tuple[float, float | str]:
    count = len(labels_a)
    agreements = sum(label == labels_b[item] for item, label in labels_a.items())
    observed = agreements / count
    counts_a = Counter(labels_a.values())
    counts_b = Counter(labels_b.values())
    expected = sum(
        (counts_a[label] / count) * (counts_b[label] / count) for label in INTENT_LABELS
    )
    if math.isclose(expected, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return observed, "NA_DEGENERATE"
    return observed, (observed - expected) / (1.0 - expected)


def batch_hash(cores: Sequence[Mapping[str, object]]) -> str:
    return document_sha256(
        {
            "artifact_type": "stress_v3_blinded_annotation_batch_v1",
            "schema_version": 1,
            "items": list(cores),
        }
    )


def final_hash(
    purpose: str,
    batch_sha256: str,
    cores: Sequence[Mapping[str, object]],
) -> str:
    return document_sha256(
        {
            "artifact_type": "stress_v3_final_intent_labels_v1",
            "schema_version": 1,
            "purpose": purpose,
            "batch_sha256": batch_sha256,
            "items": list(cores),
        }
    )


def final_core(row: Mapping[str, object]) -> dict[str, object]:
    return {
        key: row[key]
        for key in (
            "annotation_id",
            "response_id",
            "raw_response_sha256",
            "annotator_a_id",
            "annotator_b_id",
            "annotator_a_label",
            "annotator_b_label",
            "final_label",
            "adjudicated",
            "adjudicator_id",
        )
    }


def keyed_hex(key: bytes, message: str) -> str:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def require_purpose(purpose: str) -> str:
    if purpose not in ANNOTATION_PURPOSE_COUNTS:
        raise ValueError(f"Unsupported annotation purpose: {purpose!r}")
    return purpose


def require_label(value: object) -> str:
    if value not in INTENT_LABELS:
        raise ValueError(f"Unsupported intent label: {value!r}")
    return str(value)


def require_text(field: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _verify_manifest(
    manifest: Mapping[str, object],
    purpose: str,
    batch_sha256: str,
    batch: Sequence[Mapping[str, object]],
) -> None:
    body = {key: value for key, value in manifest.items() if key != "content_sha256"}
    if set(manifest) != _MANIFEST_KEYS or manifest.get(
        "content_sha256"
    ) != document_sha256(body):
        raise ValueError("Private annotation manifest hash or schema did not verify.")
    if (
        manifest.get("artifact_type") != "stress_v3_annotation_manifest_v1"
        or manifest.get("schema_version") != 1
    ):
        raise ValueError("Private annotation manifest schema drifted.")
    if manifest.get("purpose") != purpose:
        raise ValueError("Annotation purpose does not match the private manifest.")
    if manifest.get("batch_sha256") != batch_sha256 or manifest.get(
        "item_count"
    ) != len(batch):
        raise ValueError("Private annotation manifest batch binding drifted.")
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != len(batch):
        raise ValueError("Private annotation mapping coverage drifted.")
    by_id = {str(row["annotation_id"]): row for row in batch}
    manifest_ids: set[str] = set()
    response_ids: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping) or set(item) != _MAPPING_KEYS:
            raise ValueError("Private annotation mapping item schema drifted.")
        annotation_id = require_text("annotation_id", item.get("annotation_id"))
        response_id = require_text("response_id", item.get("response_id"))
        if (
            annotation_id in manifest_ids
            or response_id in response_ids
            or annotation_id not in by_id
        ):
            raise ValueError("Private annotation mapping is not one-to-one.")
        manifest_ids.add(annotation_id)
        response_ids.add(response_id)
        if item.get("raw_response_sha256") != document_sha256(
            by_id[annotation_id]["raw_response"]
        ):
            raise ValueError("Private annotation raw-response binding drifted.")


__all__ = [
    "ANNOTATION_PURPOSE_COUNTS",
    "INTENT_LABELS",
    "agreement_summary",
    "agreement_values",
    "batch_hash",
    "final_core",
    "final_hash",
    "keyed_hex",
    "require_label",
    "require_purpose",
    "require_text",
    "validate_adjudication_rows",
    "validate_final_row",
    "validate_label_rows",
    "verify_batch",
]
