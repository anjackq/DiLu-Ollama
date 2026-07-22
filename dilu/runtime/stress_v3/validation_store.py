"""Private, resumable persistence for Stress V3 validation campaigns."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Mapping

from ..path_utils import write_json_atomic
from ..protocol_locks import document_sha256
from ._sealing_recompute import recompute_candidate_outcome
from ._validation_attempts import claim_candidate_episode, read_candidate_attempt
from ._validation_io import read_hashed_document, write_json_create_new
from ._validation_invocations import (
    CandidateCampaignInvocation,
    CandidateInvocationResult,
    begin_candidate_invocation,
    complete_candidate_invocation_provenance,
    finish_candidate_invocation,
    preflight_candidate_invocation_cap,
    verify_candidate_invocation,
)
from ._validation_models import CandidateValidationOutcome
from ._validation_store_artifacts import (
    checkpoint_document,
    episode_lineage,
    episode_filename,
    load_and_reconcile,
    manifest_document,
    read_verified_episode_artifact,
    validate_episode,
    validate_manifest_plan_binding,
)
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
        manifest = manifest_document(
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
            observed_manifest = read_hashed_document(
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
            (target / "invocations").mkdir(exist_ok=False)
            (target / "attempts").mkdir(exist_ok=False)
            write_json_atomic(str(target / "MANIFEST.json"), manifest)
            write_json_atomic(str(target / "CHECKPOINT.json"), checkpoint_document([]))
        completed = load_and_reconcile(
            target=target,
            plan=plan,
            manifest=manifest,
        )
        return cls(root=target, plan=plan, manifest=manifest, completed=completed)

    @classmethod
    def preflight_invocation_cap(
        cls,
        *,
        root: Path,
        plan: CandidateCampaignPlan,
        max_episodes: int,
        resume: bool,
        private_root_checker: PrivateRootChecker,
    ) -> None:
        if not isinstance(plan, CandidateCampaignPlan):
            raise ValueError("Candidate preflight requires a typed campaign plan.")
        target = Path(root).resolve(strict=False)
        private_root_checker(target)
        if not resume:
            if target.exists():
                raise FileExistsError(
                    "Candidate campaign root exists; use explicit resume mode."
                )
            if max_episodes < 1 or max_episodes > len(plan.schedule):
                raise ValueError("max_episodes must be between 1 and pending episodes.")
            return
        if not target.exists():
            raise FileNotFoundError(
                "Candidate campaign cannot resume from a missing root."
            )
        manifest = read_hashed_document(
            target / "MANIFEST.json",
            artifact_name="Candidate campaign manifest",
        )
        validate_manifest_plan_binding(manifest, plan)
        completed = load_and_reconcile(
            target=target,
            plan=plan,
            manifest=manifest,
        )
        completed_ids = tuple(
            item.work_id for item in plan.schedule if item.work_id in completed
        )
        preflight_candidate_invocation_cap(
            root=target,
            manifest=manifest,
            schedule=plan.schedule,
            completed_work_ids=completed_ids,
            completed_references=completed,
            max_episodes=max_episodes,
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

    def begin_invocation(self, *, max_episodes: int) -> CandidateCampaignInvocation:
        return begin_candidate_invocation(
            root=self.root,
            manifest=self.manifest,
            schedule=self.plan.schedule,
            completed_work_ids=self.completed_work_ids,
            completed_references=self._completed,
            max_episodes=max_episodes,
        )

    def finish_invocation(
        self, invocation: CandidateCampaignInvocation
    ) -> CandidateInvocationResult:
        verify_candidate_invocation(
            root=self.root,
            manifest=self.manifest,
            schedule=self.plan.schedule,
            invocation=invocation,
        )
        return finish_candidate_invocation(
            root=self.root,
            invocation=invocation,
            schedule_size=len(self.plan.schedule),
            completed_work_ids=self.completed_work_ids,
            completed_references=self._completed,
        )

    def claim_episode(
        self, *, work: object, invocation: CandidateCampaignInvocation
    ) -> None:
        if work not in self.plan.schedule or work.work_id not in (
            invocation.planned_work_ids
        ):
            raise ValueError("Candidate attempt drifted from its frozen invocation.")
        verify_candidate_invocation(
            root=self.root,
            manifest=self.manifest,
            schedule=self.plan.schedule,
            invocation=invocation,
        )
        claim_candidate_episode(
            target=self.root,
            manifest=self.manifest,
            invocation_id=invocation.invocation_id,
            invocation_intent_sha256=invocation.intent_sha256,
            work_id=work.work_id,
        )

    def record_episode(
        self,
        *,
        work: object,
        episode: Mapping[str, object],
        invocation: CandidateCampaignInvocation,
        verified_outcome: CandidateValidationOutcome,
    ) -> Path:
        if work not in self.plan.schedule:
            raise ValueError("Candidate episode drifted from the frozen schedule.")
        if work.work_id in self._completed:
            raise FileExistsError("Candidate episode was already completed.")
        if (
            not isinstance(invocation, CandidateCampaignInvocation)
            or work.work_id not in invocation.planned_work_ids
        ):
            raise ValueError("Candidate episode drifted from its frozen invocation.")
        verify_candidate_invocation(
            root=self.root,
            manifest=self.manifest,
            schedule=self.plan.schedule,
            invocation=invocation,
        )
        if (
            not isinstance(verified_outcome, CandidateValidationOutcome)
            or verified_outcome.work_id != work.work_id
            or not verified_outcome.evidence_complete
            or not verified_outcome.replay_valid
            or verified_outcome.error is not None
        ):
            raise ValueError("Candidate episode lacks an admissible verified outcome.")
        normalized_episode = validate_episode(
            work.work_id,
            episode,
            expected_lineage=episode_lineage(self.plan, work),
        )
        attempt = read_candidate_attempt(
            target=self.root,
            manifest=self.manifest,
            invocation_id=invocation.invocation_id,
            invocation_intent_sha256=invocation.intent_sha256,
            work_id=work.work_id,
        )
        recomputed_outcome = recompute_candidate_outcome(
            self.plan.pairs,
            work,
            normalized_episode["stress_v3_trajectory"],
        )
        if recomputed_outcome != verified_outcome:
            raise ValueError(
                "Candidate verified outcome conflicts with recomputed evidence."
            )
        outcome_document = verified_outcome.to_dict()
        filename = episode_filename(work.work_id)
        target = self.root / "episodes" / filename
        if target.exists():
            raise FileExistsError("Candidate episode artifact already exists.")
        body: dict[str, object] = {
            "artifact_type": "stress_v3_candidate_episode_v2",
            "schema_version": 2,
            "work_id": work.work_id,
            "invocation_id": invocation.invocation_id,
            "invocation_intent_sha256": invocation.intent_sha256,
            "attempt_sha256": attempt["content_sha256"],
            "episode": normalized_episode,
            "episode_sha256": document_sha256(normalized_episode),
            "verified_outcome": outcome_document,
            "verified_outcome_sha256": document_sha256(outcome_document),
        }
        artifact = {**body, "content_sha256": document_sha256(body)}
        write_json_create_new(target, artifact)
        self._completed[work.work_id] = {
            "work_id": work.work_id,
            "relative_path": f"episodes/{filename}",
            "artifact_sha256": str(artifact["content_sha256"]),
        }
        self._write_checkpoint()
        return target

    def verified_evidence(
        self,
    ) -> tuple[
        tuple[Mapping[str, object], ...],
        tuple[CandidateValidationOutcome, ...],
    ]:
        observed = load_and_reconcile(
            target=self.root,
            plan=self.plan,
            manifest=self.manifest,
        )
        if observed != self._completed:
            raise ValueError("Candidate completed ledger changed after store open.")
        trajectories: list[Mapping[str, object]] = []
        outcomes: list[CandidateValidationOutcome] = []
        work_by_id = {item.work_id: item for item in self.plan.schedule}
        for work_id in self.completed_work_ids:
            artifact, outcome = read_verified_episode_artifact(
                target=self.root,
                manifest=self.manifest,
                plan=self.plan,
                work=work_by_id[work_id],
                reference=self._completed[work_id],
            )
            trajectories.append(artifact["episode"]["stress_v3_trajectory"])
            outcomes.append(outcome)
        return tuple(trajectories), tuple(outcomes)

    def trajectories(self) -> tuple[Mapping[str, object], ...]:
        return self.verified_evidence()[0]

    def verified_outcomes(self) -> tuple[CandidateValidationOutcome, ...]:
        return self.verified_evidence()[1]

    def record_execution_fault(
        self,
        *,
        work: object,
        invocation: CandidateCampaignInvocation,
        error: Exception,
    ) -> Path:
        if work not in self.plan.schedule:
            raise ValueError("Candidate fault drifted from the frozen schedule.")
        faults_root = self.root / "faults"
        faults_root.mkdir(exist_ok=True)
        prefix = hashlib.sha256(work.work_id.encode("utf-8")).hexdigest()
        target = faults_root / f"{prefix}.json"
        attempt = read_candidate_attempt(
            target=self.root,
            manifest=self.manifest,
            invocation_id=invocation.invocation_id,
            invocation_intent_sha256=invocation.intent_sha256,
            work_id=work.work_id,
        )
        body: dict[str, object] = {
            "artifact_type": "stress_v3_candidate_execution_fault_v1",
            "schema_version": 1,
            "work_id": work.work_id,
            "invocation_id": invocation.invocation_id,
            "attempt_sha256": attempt["content_sha256"],
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        write_json_create_new(target, {**body, "content_sha256": document_sha256(body)})
        return target

    def complete_invocation_provenance(self) -> dict[str, object]:
        return complete_candidate_invocation_provenance(
            root=self.root,
            manifest=self.manifest,
            schedule=self.plan.schedule,
            completed_work_ids=self.completed_work_ids,
            completed_references=self._completed,
        )

    def _write_checkpoint(self) -> None:
        references = [self._completed[item] for item in self.completed_work_ids]
        write_json_atomic(
            str(self.root / "CHECKPOINT.json"),
            checkpoint_document(references),
        )


__all__ = ["CandidateCampaignStore"]
