from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import secrets
from typing import AbstractSet, Mapping, Sequence

from ..protocol_locks import document_sha256
from ._intent_annotation_support import (
    ANNOTATION_PURPOSE_COUNTS,
    INTENT_LABELS,
    agreement_summary as _agreement_summary,
    agreement_values as _agreement_values,
    batch_hash as _batch_hash,
    final_core as _final_core,
    final_hash as _final_hash,
    keyed_hex as _keyed_hex,
    require_label as _require_label,
    require_purpose as _require_purpose,
    require_text as _require_text,
    validate_adjudication_rows as _validate_adjudication_rows,
    validate_final_row as _validate_final_row,
    validate_label_rows as _validate_label_rows,
    verify_batch as _verify_batch,
)


@dataclass(frozen=True)
class BlindedAnnotationBatch:
    public_rows: tuple[dict[str, object], ...]
    private_manifest: dict[str, object]
    batch_sha256: str


@dataclass(frozen=True)
class AnnotationIngestResult:
    final_rows: tuple[dict[str, object], ...]
    coverage: dict[str, object]


def build_blinded_annotation_batch(
    responses: Sequence[Mapping[str, object]],
    *,
    purpose: str,
    blinding_key: bytes | None = None,
) -> BlindedAnnotationBatch:
    _require_purpose(purpose)
    if not responses:
        raise ValueError("Annotation export requires at least one response.")
    key = blinding_key if blinding_key is not None else secrets.token_bytes(32)
    if not isinstance(key, bytes) or len(key) < 8:
        raise ValueError("blinding_key must contain at least eight bytes.")
    prepared: list[tuple[str, str, str, str]] = []
    seen_response_ids: set[str] = set()
    for response in responses:
        response_id = _require_text("response_id", response.get("response_id"))
        if response_id in seen_response_ids:
            raise ValueError(
                f"Annotation export found duplicate response_id: {response_id}"
            )
        seen_response_ids.add(response_id)
        if response.get("is_first_eligible_snapshot") is not True:
            raise ValueError("Annotation export accepts first-eligible snapshots only.")
        raw_response = response.get("raw_response")
        if not isinstance(raw_response, str):
            raise ValueError("raw_response must be a string, including empty output.")
        annotation_id = "ann_" + _keyed_hex(key, f"id\0{purpose}\0{response_id}")[:32]
        order_key = _keyed_hex(key, f"order\0{purpose}\0{response_id}")
        prepared.append((order_key, annotation_id, response_id, raw_response))
    prepared.sort(key=lambda item: item[0])
    if len({item[1] for item in prepared}) != len(prepared):
        raise ValueError("Annotation ID collision detected.")
    cores = [
        {"annotation_id": annotation_id, "raw_response": raw_response}
        for _, annotation_id, _, raw_response in prepared
    ]
    batch_sha256 = _batch_hash(cores)
    public_rows = tuple(
        {
            "artifact_type": "stress_v3_blinded_annotation_item_v1",
            "schema_version": 1,
            **core,
            "batch_sha256": batch_sha256,
        }
        for core in cores
    )
    manifest_body: dict[str, object] = {
        "artifact_type": "stress_v3_annotation_manifest_v1",
        "schema_version": 1,
        "purpose": purpose,
        "batch_sha256": batch_sha256,
        "item_count": len(public_rows),
        "items": [
            {
                "annotation_id": annotation_id,
                "response_id": response_id,
                "raw_response_sha256": document_sha256(raw_response),
            }
            for _, annotation_id, response_id, raw_response in prepared
        ],
    }
    manifest = {**manifest_body, "content_sha256": document_sha256(manifest_body)}
    _verify_batch(public_rows, manifest, purpose=purpose)
    return BlindedAnnotationBatch(public_rows, manifest, batch_sha256)


def ingest_blinded_annotations(
    batch_rows: Sequence[Mapping[str, object]],
    private_manifest: Mapping[str, object],
    annotator_a_rows: Sequence[Mapping[str, object]],
    annotator_b_rows: Sequence[Mapping[str, object]],
    adjudication_rows: Sequence[Mapping[str, object]],
    *,
    purpose: str,
) -> AnnotationIngestResult:
    batch = _verify_batch(batch_rows, private_manifest, purpose=purpose)
    annotation_ids = tuple(str(row["annotation_id"]) for row in batch)
    batch_sha256 = str(batch[0]["batch_sha256"])
    labels_a, annotator_a = _validate_label_rows(
        annotator_a_rows,
        annotation_ids,
        batch_sha256,
        identity_field="annotator_id",
        artifact_type="stress_v3_annotator_label_v1",
    )
    labels_b, annotator_b = _validate_label_rows(
        annotator_b_rows,
        annotation_ids,
        batch_sha256,
        identity_field="annotator_id",
        artifact_type="stress_v3_annotator_label_v1",
    )
    if annotator_a == annotator_b:
        raise ValueError("Two independent annotator IDs are required.")
    disagreement_ids = tuple(
        item for item in annotation_ids if labels_a[item] != labels_b[item]
    )
    adjudicated, adjudicator = _validate_adjudication_rows(
        adjudication_rows,
        disagreement_ids,
        batch_sha256,
    )
    if adjudicator is not None and adjudicator in {annotator_a, annotator_b}:
        raise ValueError("Adjudicator must be separate from both annotators.")
    mapping = {
        str(item["annotation_id"]): item
        for item in private_manifest["items"]  # type: ignore[index]
    }
    final_cores = []
    for annotation_id in annotation_ids:
        label_a = labels_a[annotation_id]
        label_b = labels_b[annotation_id]
        disagreed = label_a != label_b
        source = mapping[annotation_id]
        final_cores.append(
            {
                "annotation_id": annotation_id,
                "response_id": source["response_id"],
                "raw_response_sha256": source["raw_response_sha256"],
                "annotator_a_id": annotator_a,
                "annotator_b_id": annotator_b,
                "annotator_a_label": label_a,
                "annotator_b_label": label_b,
                "final_label": adjudicated[annotation_id] if disagreed else label_a,
                "adjudicated": disagreed,
                "adjudicator_id": adjudicator if disagreed else None,
            }
        )
    final_hash = _final_hash(purpose, batch_sha256, final_cores)
    final_rows = tuple(
        {
            "artifact_type": "stress_v3_final_intent_label_v1",
            "schema_version": 1,
            "purpose": purpose,
            "batch_sha256": batch_sha256,
            **core,
            "final_labels_sha256": final_hash,
        }
        for core in final_cores
    )
    coverage = _agreement_summary(
        purpose,
        batch_sha256,
        labels_a,
        labels_b,
        annotator_a,
        annotator_b,
        len(adjudicated),
    )
    return AnnotationIngestResult(final_rows, coverage)


def verify_annotation_result(
    batch_rows: Sequence[Mapping[str, object]],
    private_manifest: Mapping[str, object],
    final_rows: Sequence[Mapping[str, object]],
    *,
    purpose: str,
    expected_count: int | None = None,
) -> dict[str, object]:
    batch = _verify_batch(batch_rows, private_manifest, purpose=purpose)
    expected = (
        ANNOTATION_PURPOSE_COUNTS[purpose] if expected_count is None else expected_count
    )
    if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
        raise ValueError("expected_count must be a positive integer.")
    if len(batch) != expected:
        raise ValueError(f"{purpose} expected exactly {expected} annotation items.")
    if len(final_rows) != expected:
        raise ValueError(f"{purpose} expected exactly {expected} final labels.")
    mapping = {
        str(item["annotation_id"]): item
        for item in private_manifest["items"]  # type: ignore[index]
    }
    batch_sha256 = str(batch[0]["batch_sha256"])
    final_cores = [_final_core(row) for row in final_rows]
    observed_hashes = {row.get("final_labels_sha256") for row in final_rows}
    expected_hash = _final_hash(purpose, batch_sha256, final_cores)
    if observed_hashes != {expected_hash}:
        raise ValueError("Immutable final-label hash did not verify.")
    seen: set[str] = set()
    for row in final_rows:
        annotation_id = _require_text("annotation_id", row.get("annotation_id"))
        if annotation_id in seen or annotation_id not in mapping:
            raise ValueError("Final-label annotation coverage drifted.")
        seen.add(annotation_id)
        _validate_final_row(row, purpose, batch_sha256, mapping[annotation_id])
    expected_order = [str(row["annotation_id"]) for row in batch]
    if [str(row["annotation_id"]) for row in final_rows] != expected_order:
        raise ValueError("Final labels must preserve blinded batch order.")
    if (
        len({row["annotator_a_id"] for row in final_rows}) != 1
        or len({row["annotator_b_id"] for row in final_rows}) != 1
    ):
        raise ValueError("Final labels must preserve two fixed annotator identities.")
    adjudicators = {
        row["adjudicator_id"] for row in final_rows if row["adjudicator_id"] is not None
    }
    if len(adjudicators) > 1:
        raise ValueError("Final labels must preserve one adjudicator identity.")
    labels_a = {
        str(row["annotation_id"]): str(row["annotator_a_label"]) for row in final_rows
    }
    labels_b = {
        str(row["annotation_id"]): str(row["annotator_b_label"]) for row in final_rows
    }
    agreement = _agreement_values(labels_a, labels_b)
    disagreements = sum(left != labels_b[item] for item, left in labels_a.items())
    body: dict[str, object] = {
        "artifact_type": "stress_v3_annotation_coverage_v1",
        "schema_version": 1,
        "status": "passed",
        "purpose": purpose,
        "batch_sha256": batch_sha256,
        "final_labels_sha256": expected_hash,
        "expected_count": expected,
        "observed_count": len(final_rows),
        "coverage": f"{len(final_rows)}/{expected}",
        "coverage_complete": True,
        "raw_agreement": agreement[0],
        "cohens_kappa": agreement[1],
        "disagreement_count": disagreements,
        "adjudicated_count": sum(bool(row["adjudicated"]) for row in final_rows),
    }
    return {**body, "content_sha256": document_sha256(body)}


def semantic_label_correct(
    label: str,
    valid_semantic_labels: AbstractSet[str],
) -> bool:
    _require_label(label)
    return label not in {"AMBIGUOUS", "NONE"} and label in valid_semantic_labels


def annotation_manifest_path(batch_path: str | Path) -> Path:
    path = Path(batch_path)
    return path.parent / ".private" / f"{path.stem}.manifest.json"


__all__ = [
    "ANNOTATION_PURPOSE_COUNTS",
    "INTENT_LABELS",
    "AnnotationIngestResult",
    "BlindedAnnotationBatch",
    "annotation_manifest_path",
    "build_blinded_annotation_batch",
    "ingest_blinded_annotations",
    "semantic_label_correct",
    "verify_annotation_result",
]
