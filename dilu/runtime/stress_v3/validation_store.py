"""Private, resumable persistence for Stress V3 validation campaigns."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Mapping

from ..path_utils import read_json_object_strict, write_json_atomic
from ..protocol_locks import document_sha256
from .runtime_cases import RUNTIME_ADAPTER_VERSION
from .validation_authorization import verify_candidate_authorization
from .validation_campaign import CandidateCampaignPlan


PrivateRootChecker = Callable[[Path], None]


class CandidateCampaignStore:
    """Persist one frozen 720-episode campaign without silent replacement."""

    def __init__(
        self,
        *,
        root: Path,
        plan: CandidateCampaignPlan,
        manifest: dict[str, object],
        completed: dict[str, dict[str, str]],
    ) -> None:
        self.root = root
        self.plan = plan
        self.manifest = manifest
        self._completed = completed

    @classmethod
    def open(
        cls,
        *,
        root: Path,
        plan: CandidateCampaignPlan,
        authorization: Mapping[str, object],
        source_state_sha256: str,
        runtime_binding_sha256: str,
        resume: bool = False,
        private_root_checker: PrivateRootChecker,
    ) -> "CandidateCampaignStore":
        if not isinstance(plan, CandidateCampaignPlan):
            raise ValueError("Candidate store requires a typed campaign plan.")
        verified_authorization = verify_candidate_authorization(
            authorization,
            plan=plan,
            source_state_sha256=source_state_sha256,
            runtime_binding_sha256=runtime_binding_sha256,
        )
        target = Path(root).resolve(strict=False)
        private_root_checker(target)
        manifest = _manifest_document(
            plan=plan,
            authorization=verified_authorization,
            source_state_sha256=source_state_sha256,
            runtime_binding_sha256=runtime_binding_sha256,
        )
        if target.exists():
            if not resume:
                raise FileExistsError(
                    "Candidate campaign root exists; use explicit resume mode."
                )
            observed_manifest = _read_hashed_document(
                target / "MANIFEST.json",
                artifact_name="Candidate campaign manifest",
            )
            if observed_manifest != manifest:
                raise ValueError("Candidate campaign manifest binding drifted.")
        else:
            if resume:
                raise FileNotFoundError(
                    "Candidate campaign cannot resume from a missing root."
                )
            (target / "episodes").mkdir(parents=True, exist_ok=False)
            write_json_atomic(str(target / "MANIFEST.json"), manifest)
            write_json_atomic(str(target / "CHECKPOINT.json"), _checkpoint([]))
        completed = _load_and_reconcile(target=target, plan=plan)
        return cls(
            root=target,
            plan=plan,
            manifest=manifest,
            completed=completed,
        )

    @property
    def completed_work_ids(self) -> tuple[str, ...]:
        return tuple(
            item.work_id
            for item in self.plan.schedule
            if item.work_id in self._completed
        )

    def pending_items(self) -> tuple[object, ...]:
        return tuple(
            item for item in self.plan.schedule if item.work_id not in self._completed
        )

    def record_episode(self, *, work: object, episode: Mapping[str, object]) -> Path:
        if work not in self.plan.schedule:
            raise ValueError("Candidate episode drifted from the frozen schedule.")
        if work.work_id in self._completed:
            raise FileExistsError("Candidate episode was already completed.")
        normalized_episode = _validate_episode(work.work_id, episode)
        filename = _episode_filename(work.work_id)
        target = self.root / "episodes" / filename
        if target.exists():
            raise FileExistsError("Candidate episode artifact already exists.")
        body: dict[str, object] = {
            "artifact_type": "stress_v3_candidate_episode_v1",
            "schema_version": 1,
            "work_id": work.work_id,
            "episode": normalized_episode,
            "episode_sha256": document_sha256(normalized_episode),
        }
        artifact = {**body, "content_sha256": document_sha256(body)}
        write_json_atomic(str(target), artifact)
        reference = {
            "work_id": work.work_id,
            "relative_path": f"episodes/{filename}",
            "artifact_sha256": str(artifact["content_sha256"]),
        }
        self._completed[work.work_id] = reference
        self._write_checkpoint()
        return target

    def trajectories(self) -> tuple[Mapping[str, object], ...]:
        trajectories: list[Mapping[str, object]] = []
        for work_id in self.completed_work_ids:
            reference = self._completed[work_id]
            artifact = _read_episode_artifact(
                self.root / reference["relative_path"],
                expected_work_id=work_id,
            )
            episode = artifact["episode"]
            trajectories.append(episode["stress_v3_trajectory"])
        return tuple(trajectories)

    def record_execution_fault(
        self,
        *,
        work: object,
        error: Exception,
    ) -> Path:
        if work not in self.plan.schedule:
            raise ValueError("Candidate fault drifted from the frozen schedule.")
        faults_root = self.root / "faults"
        faults_root.mkdir(exist_ok=True)
        prefix = hashlib.sha256(work.work_id.encode("utf-8")).hexdigest()
        attempt = len(tuple(faults_root.glob(f"{prefix}-*.json"))) + 1
        target = faults_root / f"{prefix}-{attempt:03d}.json"
        body: dict[str, object] = {
            "artifact_type": "stress_v3_candidate_execution_fault_v1",
            "schema_version": 1,
            "work_id": work.work_id,
            "attempt": attempt,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        write_json_atomic(
            str(target),
            {**body, "content_sha256": document_sha256(body)},
        )
        return target

    def _write_checkpoint(self) -> None:
        references = [self._completed[item] for item in self.completed_work_ids]
        write_json_atomic(
            str(self.root / "CHECKPOINT.json"),
            _checkpoint(references),
        )


def _manifest_document(
    *,
    plan: CandidateCampaignPlan,
    authorization: Mapping[str, object],
    source_state_sha256: str,
    runtime_binding_sha256: str,
) -> dict[str, object]:
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_campaign_manifest_v1",
        "schema_version": 1,
        "phase": "candidate",
        "candidate_episode_budget": 720,
        "science_lock_sha256": plan.science_lock_sha256,
        "candidate_bundle_sha256": plan.candidate_bundle_sha256,
        "schedule_sha256": plan.schedule_sha256,
        "source_state_sha256": source_state_sha256,
        "runtime_binding_sha256": runtime_binding_sha256,
        "authorization_sha256": authorization["content_sha256"],
        "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
    }
    return {**body, "content_sha256": document_sha256(body)}


def _checkpoint(references: list[dict[str, str]]) -> dict[str, object]:
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_checkpoint_v1",
        "schema_version": 1,
        "completed": references,
    }
    return {**body, "content_sha256": document_sha256(body)}


def _load_and_reconcile(
    *,
    target: Path,
    plan: CandidateCampaignPlan,
) -> dict[str, dict[str, str]]:
    checkpoint = _read_hashed_document(
        target / "CHECKPOINT.json",
        artifact_name="Candidate campaign checkpoint",
    )
    if (
        set(checkpoint)
        != {
            "artifact_type",
            "schema_version",
            "completed",
            "content_sha256",
        }
        or checkpoint["artifact_type"] != "stress_v3_candidate_checkpoint_v1"
    ):
        raise ValueError("Candidate campaign checkpoint fields drifted.")
    raw_references = checkpoint["completed"]
    if not isinstance(raw_references, list):
        raise ValueError("Candidate campaign checkpoint entries must be a list.")
    expected_ids = {item.work_id for item in plan.schedule}
    checkpoint_by_id = _index_references(raw_references, expected_ids=expected_ids)
    disk_by_id: dict[str, dict[str, str]] = {}
    episodes_root = target / "episodes"
    if not episodes_root.is_dir():
        raise ValueError("Candidate episode directory is missing.")
    for path in sorted(episodes_root.glob("*.json")):
        artifact = _read_episode_artifact(path)
        work_id = str(artifact["work_id"])
        if work_id not in expected_ids or work_id in disk_by_id:
            raise ValueError("Candidate episode ownership or uniqueness drifted.")
        reference = {
            "work_id": work_id,
            "relative_path": f"episodes/{path.name}",
            "artifact_sha256": str(artifact["content_sha256"]),
        }
        disk_by_id[work_id] = reference
    for work_id, reference in checkpoint_by_id.items():
        if disk_by_id.get(work_id) != reference:
            raise ValueError("Candidate checkpoint and episode integrity drifted.")
    if checkpoint_by_id != disk_by_id:
        ordered = [
            disk_by_id[item.work_id]
            for item in plan.schedule
            if item.work_id in disk_by_id
        ]
        write_json_atomic(str(target / "CHECKPOINT.json"), _checkpoint(ordered))
    return disk_by_id


def _index_references(
    values: list[object], *, expected_ids: set[str]
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    expected_fields = {"work_id", "relative_path", "artifact_sha256"}
    for value in values:
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise ValueError("Candidate checkpoint reference fields drifted.")
        reference = {key: str(value[key]) for key in expected_fields}
        work_id = reference["work_id"]
        if work_id not in expected_ids or work_id in result:
            raise ValueError("Candidate checkpoint work IDs drifted.")
        if reference["relative_path"] != f"episodes/{_episode_filename(work_id)}":
            raise ValueError("Candidate checkpoint episode path drifted.")
        result[work_id] = reference
    return result


def _validate_episode(
    expected_work_id: str,
    episode: Mapping[str, object],
) -> dict[str, object]:
    if not isinstance(episode, Mapping):
        raise ValueError("Candidate episode must be a JSON mapping.")
    normalized = dict(episode)
    trajectory = normalized.get("stress_v3_trajectory")
    if (
        not isinstance(trajectory, Mapping)
        or trajectory.get("work_id") != expected_work_id
    ):
        raise ValueError("Candidate episode evidence ownership drifted.")
    document_sha256(normalized)
    return normalized


def _read_episode_artifact(
    path: Path,
    *,
    expected_work_id: str | None = None,
) -> dict[str, object]:
    artifact = _read_hashed_document(
        path,
        artifact_name="Candidate episode artifact",
    )
    expected_fields = {
        "artifact_type",
        "schema_version",
        "work_id",
        "episode",
        "episode_sha256",
        "content_sha256",
    }
    if set(artifact) != expected_fields or artifact["artifact_type"] != (
        "stress_v3_candidate_episode_v1"
    ):
        raise ValueError("Candidate episode artifact fields drifted.")
    work_id = artifact["work_id"]
    if not isinstance(work_id, str) or (
        expected_work_id is not None and work_id != expected_work_id
    ):
        raise ValueError("Candidate episode artifact ownership drifted.")
    episode = _validate_episode(work_id, artifact["episode"])
    if artifact["episode_sha256"] != document_sha256(episode):
        raise ValueError("Candidate episode payload hash did not verify.")
    return artifact


def _read_hashed_document(path: Path, *, artifact_name: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"{artifact_name} is missing.")
    document = read_json_object_strict(path, artifact_name=artifact_name)
    supplied = document.get("content_sha256")
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if supplied != document_sha256(body):
        raise ValueError(f"{artifact_name} content hash did not verify.")
    return document


def _episode_filename(work_id: str) -> str:
    digest = hashlib.sha256(work_id.encode("utf-8")).hexdigest()
    return f"{digest}.json"


__all__ = ["CandidateCampaignStore"]
