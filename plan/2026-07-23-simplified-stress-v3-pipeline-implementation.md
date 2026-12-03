# Simplified Stress V3 Simulation Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the active Stress V3 authorization/campaign/sealing workflow with the approved B1/D1/E1/R1 pipeline: standard benchmark files, familiar DiLu-Ollama runners, durable per-episode resume, one 720-episode non-LLM screening pass, and a 3,840-episode model factorial.

**Architecture:** Keep the existing Stress V3 generator, runtime compiler, marker/predicate logic, independent replay checker, and immutable `HarnessConfig` conditions. Add small standard-runner layers for benchmark export, typed screening capabilities, deterministic episode planning, append-only JSONL persistence, ledger-free harness execution, offline selection, and offline analysis; old campaign modules remain reference-only until exact-equivalence tests pass.

**Tech Stack:** Python 3.11, frozen dataclasses, JSON/JSONL/CSV, existing Gymnasium/highway-env adapters, existing Ollama scientific transport, `pytest`, Ruff, Black, and PowerShell.

---

## Scope And Safety Boundary

This plan implements and tests software only. Every test must mock Gym/Ollama or
operate on deterministic files. Do **not** start:

- a Gym/highway-env episode;
- an Ollama request;
- the 720-episode screening run;
- development smoke;
- the 3,840-episode factorial.

Real simulation remains a separate owner-authorized step after all tasks and the
final code review pass.

The approved scientific design is:

```text
Screening:
3 named non-LLM screening policies x 240 candidate cases = 720 episodes

Selection:
20 development pairs / 40 development cases
60 test pairs / 120 test cases

Formal evaluation:
4 models x 8 HarnessConfig conditions x 120 test cases = 3,840 episodes
```

## File And Responsibility Map

### New focused modules

- `dilu/runtime/benchmark_case_io.py`
  - Gym-free benchmark path resolution, case-set loading/normalization, compact
    legacy fingerprinting, and full content hashing. `task_benchmark.py`
    re-exports these APIs for compatibility.
- `dilu/runtime/evaluation_plan.py`
  - Frozen episode keys, deterministic plans, run-manifest construction, and
    manifest compatibility.
- `dilu/runtime/evaluation_stream.py`
  - One-writer run-root lock, append-intent recovery, JSONL validation,
    completed-key indexing, and durable failure rows.
- `dilu/runtime/evaluation_runtime.py`
  - Ledger-free `EvaluationEpisodeRuntime` for existing `HarnessConfig`,
    transport, deterministic generation contexts, and model identity binding.
- `dilu/runtime/stress_v3/case_sets.py`
  - Candidate/development/test standard case-set documents, loader round trips,
    runtime-bundle reconstruction, and case lineage.
- `dilu/runtime/stress_v3/screening.py`
  - Typed `StressV3ScreeningCapability`, named screening policies, schedule
    ownership, and independently verified screening rows.
- `dilu/runtime/stress_v3/episode_evidence.py`
  - Actor-neutral Stress V3 work ownership, predicate hashes, runtime evidence
    attachment, and independent verification for screening, ordinary
    non-LLM, and model actors.
- `dilu/runtime/stress_v3/decision_evidence.py`
  - First-decision snapshot/response/action capture for SLM episodes without
    changing the existing replay trajectory schema.
- `dilu/runtime/stress_v3/selection.py`
  - Complete-screening validation, exact frozen gate reuse, deterministic
    development/test export, and rejection reporting.
- `dilu/runtime/stress_v3/result_validation.py`
  - Coverage, lineage, condition, counterfactual pairing, and independent replay
    validation for screening and formal results.
- `dilu/runtime/stress_v3/analysis.py`
  - Descriptive category summaries and model-specific paired effects after
    validation succeeds.

### New CLIs

- `scripts/build_stress_v3_case_sets.py`
  - Gym-free candidate case-set and manifest export.
- `scripts/select_stress_v3_cases.py`
  - Offline selection from a complete screening `episodes.jsonl`.
- `scripts/analyze_stress_v3_results.py`
  - Offline validation and table generation; never launches simulation.

### Existing entry points to modify

- `evaluate_non_llm_baselines.py`
  - Add `--resume`, durable episode rows, and the three named screening roles.
- `evaluate_models_ollama.py`
  - Add `--resume`, `--harness-conditions`, ledger-free evaluation runtime,
    Stress V3 evidence capture, and condition-aware summaries.

### Existing scientific logic to retain

- `dilu/runtime/task_benchmark.py`
- `dilu/runtime/harness_config.py`
- `dilu/runtime/stress_v3/runtime_cases.py`
- `dilu/runtime/stress_v3/runtime_evidence.py`
- `dilu/runtime/stress_v3/_sealing_recompute.py`
- `dilu/runtime/stress_v3/_validation_selection.py`
- `dilu/runtime/_append_intent_io.py`

The new active modules must not import `validation_authorization`,
`validation_campaign`, `validation_invocations`, `validation_store`, or
`sealing`.

---

## Task 1: Export Standard Stress V3 Case Sets

**Files:**
- Create: `dilu/runtime/benchmark_case_io.py`
- Create: `dilu/runtime/stress_v3/case_sets.py`
- Create: `scripts/build_stress_v3_case_sets.py`
- Create: `tests/test_benchmark_case_io.py`
- Create: `tests/test_stress_v3_case_sets.py`
- Modify: `dilu/runtime/task_benchmark.py:1-310`
- Modify: `dilu/runtime/stress_v3/__init__.py`
- Read/reuse: `dilu/runtime/stress_v3/runtime_cases.py:87-180`
- Read/reuse: `dilu/runtime/task_benchmark.py:165-310`

- [ ] **Step 1: Extract a Gym-free benchmark I/O boundary**

Move only these pure responsibilities from `task_benchmark.py` into
`benchmark_case_io.py`:

```text
resolve_benchmark_case_set_path()
load_benchmark_case_set()
build_benchmark_case_set_fingerprint()
case-set normalization helpers/constants used by those functions
```

Keep compatibility imports/re-exports in `task_benchmark.py`. The new module
must not import Gymnasium, NumPy, scenario application, evaluators, scoring, or
safety shields.

Add:

```python
def benchmark_content_sha256(path: Path) -> str:
    """Return the full sha256:<64 hex> digest of the exact case-set bytes."""
```

Use the full content digest for run manifests, runtime binding, resume, and
analysis. Retain the existing shortened
`<benchmark_name>:<16 hex>` fingerprint only as legacy/reporting metadata; do
not pass it to `RuntimeLockBinding`.

- [ ] **Step 2: Test the import boundary**

Run the new module in a clean subprocess and assert `gymnasium` is absent from
`sys.modules` after import:

```powershell
python -m pytest tests/test_benchmark_case_io.py -q
```

Expected: FAIL before extraction, then PASS after the minimal move.

- [ ] **Step 3: Write failing envelope and count tests**

Add tests that build the deterministic 120-pair candidate pool and require:

```python
document = build_candidate_case_set(generate_candidate_pairs())

assert document["benchmark_name"] == "dilu_highway_reactive_stress_v3_candidates"
assert document["version"] == "stress_v3_v1"
assert document["target_env_id"] == "highway-fast-v0"
assert len(document["cases"]) == 240
assert len({case["case_id"] for case in document["cases"]}) == 240
assert set(Counter(case["category"] for case in document["cases"]).values()) == {24}
```

Require each case to contain exactly the standard retained fields plus nested
`scenario_spec` and `stress_v3`. Do not add top-level screening answers.

- [ ] **Step 4: Run the focused case-set test and verify RED**

Run:

```powershell
python -m pytest tests/test_stress_v3_case_sets.py -q
```

Expected: FAIL because `dilu.runtime.stress_v3.case_sets` does not exist.

- [ ] **Step 5: Implement the minimal document builder**

Implement these public contracts:

```python
@dataclass(frozen=True)
class StressV3CaseLineage:
    case_id: str
    pair_id: str
    member: str
    source_pair_fingerprint: str
    runtime_case_sha256: str


def build_candidate_case_set(
    pairs: tuple[CounterfactualPair, ...],
) -> dict[str, object]: ...


def build_case_lineage(
    pairs: tuple[CounterfactualPair, ...],
) -> tuple[StressV3CaseLineage, ...]: ...
```

Use `compile_runtime_cases(pairs)` and each bundle's
`simulator_case.to_dict()`. Preserve the compiler output; do not reimplement
scenario or predicate generation.

- [ ] **Step 6: Add loader-round-trip and fingerprint tests**

Write the document to `tmp_path/cases.json`, call
`load_benchmark_case_set()`, and assert:

- all 240 normalized cases survive;
- `scenario_spec` and nested `stress_v3` are byte-equivalent after canonical
  serialization;
- `build_benchmark_case_set_fingerprint()` is stable across two writes;
- `benchmark_content_sha256()` is a full `sha256:` digest and is distinct from
  the shortened legacy fingerprint;
- every loader-normalized case hash matches the lineage index;
- pair ownership and member `A/B` survive;
- policy-facing data is not added to `PolicyCaseView`.

- [ ] **Step 7: Add runtime-bundle reconstruction**

Implement:

```python
def reconstruct_runtime_bundle(
    case: Mapping[str, object],
    lineage: StressV3CaseLineage,
) -> StressV3RuntimeBundle: ...
```

Reconstruct only from the normalized standard case and lineage:

- `SimulatorCase` from canonical case JSON;
- `PolicyCaseView(case_id)`;
- `StressV3PredicateSpec.from_mapping(case["stress_v3"]["predicate"])`;
- `EvidenceProducer` values from `evidence_contract`;
- `build_marker_program(case)`;
- `RuntimeCaseLineage` from the lineage index.

Reject a recomputed runtime-case hash or case/member/pair mismatch.

- [ ] **Step 8: Add the Gym-free builder CLI**

The CLI accepts:

```powershell
python scripts/build_stress_v3_case_sets.py `
  --candidate-pairs results/secure/stress_v3/stress_v3_0/candidates.json `
  --output-root benchmarks/stress_v3/v1 `
  --check
```

`--check` validates without writing. `--write` creates only:

```text
benchmarks/stress_v3/v1/candidates_240.json
benchmarks/stress_v3/v1/candidate_manifest.json
```

The manifest includes generator version/seed, benchmark fingerprint, and the
240-row lineage index. `candidate_manifest.json` is immutable candidate
provenance. It must not create or overwrite the final combined `manifest.json`,
nor create development/test files before screening selection.

- [ ] **Step 9: Verify Task 1**

Run:

```powershell
python -m pytest tests/test_benchmark_case_io.py tests/test_stress_v3_case_sets.py tests/test_task_benchmark.py tests/test_stress_v3_runtime_cases.py -q
python scripts/build_stress_v3_case_sets.py --candidate-pairs results/secure/stress_v3/stress_v3_0/candidates.json --output-root temp/stress_v3_case_set_check --check
```

Expected: tests PASS; `--check` reports `120 pairs / 240 cases`; no Gym import
or output directory is created.

- [ ] **Step 10: Commit**

```powershell
git add dilu/runtime/benchmark_case_io.py dilu/runtime/task_benchmark.py dilu/runtime/stress_v3/case_sets.py dilu/runtime/stress_v3/__init__.py scripts/build_stress_v3_case_sets.py tests/test_benchmark_case_io.py tests/test_stress_v3_case_sets.py
git commit -m "feat(benchmark): export standard Stress V3 case sets"
```

---

## Task 2: Deterministic Episode Planning And Run Manifests

**Files:**
- Create: `dilu/runtime/evaluation_plan.py`
- Create: `tests/test_evaluation_plan.py`
- Read/reuse: `dilu/runtime/harness_config.py:195-283`

- [ ] **Step 1: Write failing key and uniqueness tests**

Define the expected public types in the test:

```python
@dataclass(frozen=True)
class EpisodeKey:
    actor_id: str
    condition_id: str
    case_id: str
    seed: int

    def canonical_id(self) -> str: ...


@dataclass(frozen=True)
class PlannedEpisode:
    key: EpisodeKey
    actor_kind: Literal["model", "baseline"]
    case_index: int
```

Test that the canonical key is stable and distinguishes actor, condition,
case, and seed.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_evaluation_plan.py -q
```

Expected: FAIL on missing module.

- [ ] **Step 3: Implement immutable plans**

Implement:

```python
@dataclass(frozen=True)
class EvaluationPlan:
    run_kind: Literal["baseline", "screening", "model_factorial"]
    episodes: tuple[PlannedEpisode, ...]

    def expected_count(self) -> int: ...
    def pending(self, completed: Collection[EpisodeKey]) -> tuple[PlannedEpisode, ...]: ...


def build_baseline_plan(
    baseline_ids: tuple[str, ...],
    cases: tuple[Mapping[str, object], ...],
) -> EvaluationPlan: ...


def build_model_factorial_plan(
    model_ids: tuple[str, ...],
    conditions: tuple[HarnessConfig, ...],
    cases: tuple[Mapping[str, object], ...],
) -> EvaluationPlan: ...
```

Use condition ID `reference` for ordinary non-LLM rows. Keep plan order stable:
actor order, condition order, then case-file order.

- [ ] **Step 4: Test the approved counts**

Require:

- three screening baselines x 240 cases = 720 unique keys;
- four models x eight `resolve_evaluation_conditions()` x 120 cases = 3,840 unique
  keys;
- `c000,c111` x one model x four cases = eight keys;
- duplicate actor IDs, condition IDs, case IDs, or keys fail closed.

- [ ] **Step 5: Implement run-manifest construction**

Add frozen manifest inputs and pure functions:

```python
def build_run_manifest(
    *,
    run_id: str,
    plan: EvaluationPlan,
    benchmark_path: Path,
    benchmark_sha256: str,
    actor_identities: Mapping[str, Mapping[str, object]],
    condition_hashes: Mapping[str, str],
    runtime_config_sha256: str,
    code_revision: str,
    source_dirty: bool,
) -> dict[str, object]: ...


def assert_manifest_compatible(
    stored: Mapping[str, object],
    expected: Mapping[str, object],
) -> None: ...
```

Compatibility ignores only `created_at`; it must bind the benchmark hash,
actors/model digests, condition hashes, runtime config hash, source state,
expected episode count, and output schema version.

Here and throughout this plan, `benchmark_sha256` means the full
`sha256:<64 hex>` content digest from `benchmark_content_sha256()`. Store the
short legacy benchmark fingerprint in a separate
`benchmark_legacy_fingerprint` field.

- [ ] **Step 6: Verify Task 2**

Run:

```powershell
python -m pytest tests/test_evaluation_plan.py tests/test_harness_config.py -q
```

Expected: PASS with an explicit assertion of `3_840`.

- [ ] **Step 7: Commit**

```powershell
git add dilu/runtime/evaluation_plan.py tests/test_evaluation_plan.py
git commit -m "feat(evaluation): add deterministic episode plans"
```

---

## Task 3: Durable Per-Episode JSONL Resume

**Files:**
- Create: `dilu/runtime/evaluation_stream.py`
- Create: `tests/test_evaluation_stream.py`
- Read/reuse: `dilu/runtime/_append_intent_io.py`
- Read/reuse: `dilu/runtime/_campaign_attempt_io.py:8-31`

- [ ] **Step 1: Write failing create/resume tests**

Exercise this interface:

```python
with EvaluationRunStream.open(
    root=tmp_path / "run",
    expected_manifest=manifest,
    resume=False,
) as stream:
    stream.append_completed(key, episode)

with EvaluationRunStream.open(
    root=tmp_path / "run",
    expected_manifest=manifest,
    resume=True,
) as resumed:
    assert resumed.completed_keys == frozenset({key})
```

Require `run_manifest.json`, `episodes.jsonl`, and `failures.jsonl`. A
non-resume open of a non-empty root must fail.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_evaluation_stream.py -q
```

Expected: FAIL on missing module.

- [ ] **Step 3: Implement canonical completed and failure rows**

Every completed line has:

```text
schema_version
episode_key
episode_key_sha256
actor_kind
actor_id
condition_id
case_id
seed
benchmark_sha256
condition_sha256
payload
row_sha256
```

Every failure line has the same ownership fields plus:

```text
failure_id
failure_class
failure_message
retryable_after_fix
created_at
```

Canonicalize with sorted-key, compact, ASCII JSON and reject NaN/Infinity.
`row_sha256` hashes the row without its own hash field.

- [ ] **Step 4: Implement process-lifetime run-root locking**

Use `run.lock` with exclusive creation and a canonical record:

```text
schema_version
pid
host
run_manifest_sha256
created_at
```

Hold ownership for the `EvaluationRunStream` context lifetime. A second live
writer fails immediately. On `--resume`, reclaim a stale lock only if:

- the recorded PID is no longer alive;
- the manifest hash matches;
- the lock record is structurally valid.

Inject `pid_is_alive` in tests instead of creating real competing processes.

After acquiring/reclaiming `run.lock` and verifying the manifest, recover
subordinate `episodes.jsonl.lock` and `failures.jsonl.lock` files left by the
same crashed writer. Since the process-lifetime run lock is the sole writer
authority, cleanup is allowed only while holding the newly acquired run lock,
after the previous run-lock PID is proven dead, and only for the two exact
expected lock paths. Reject symlinks, directories, unexpected lock names, or a
live prior PID. Then perform append-intent recovery before opening either
stream.

- [ ] **Step 5: Reuse durable append intents**

Wrap every `durable_append_with_intent()` call in
`exclusive_append_lock(lock_path_for(path))` for both JSONL files, in addition
to the process-lifetime run-root lock. Add recovery under the same per-file
lock; load `<file>.append_pending` and compare its expected byte offset and
line hash:

- complete matching line: accept and clear intent;
- absent/truncated tail: truncate to expected offset, `fsync`, clear intent;
- any different bytes or internal corruption: raise
  `EvaluationStreamCorruptionError`.

Do not use invocation, attempt, claim, completion, or authorization artifacts.

- [ ] **Step 6: Add corruption and duplicate tests**

Cover:

- duplicate episode key;
- duplicate canonical row;
- malformed middle line;
- missing final newline;
- complete pending append;
- absent pending append;
- truncated pending append;
- wrong pending row hash;
- manifest drift;
- live lock;
- stale lock with wrong manifest;
- crash with stale `run.lock`, `episodes.jsonl.lock`, and a pending episode
  append recovers in run-lock -> subordinate-lock -> append-intent order;
- crash with stale `run.lock` and `failures.jsonl.lock` recovers the exact
  failure lock only;
- subordinate lock with a live run-lock owner is never removed;
- `--resume` on a new empty root;
- failure rows never entering `completed_keys`;
- a historical failure for key `K` followed by a verified completed row for
  `K` is classified as resolved history;
- a failure for key `K` with no completed row remains unresolved.

Expose:

```python
@property
def unresolved_failure_keys(self) -> frozenset[EpisodeKey]: ...

@property
def resolved_failure_history(self) -> tuple[Mapping[str, object], ...]: ...
```

`failures.jsonl` is append-only operational history. It does not permanently
poison a key that later obtains one valid completed row after `--resume`.

- [ ] **Step 7: Verify Task 3**

Run:

```powershell
python -m pytest tests/test_evaluation_stream.py tests/test_append_intent_durability.py -q
```

Expected: PASS; no filesystem artifacts outside `tmp_path`.

- [ ] **Step 8: Commit**

```powershell
git add dilu/runtime/evaluation_stream.py tests/test_evaluation_stream.py
git commit -m "feat(runtime): add resumable episode streams"
```

---

## Task 4: Add Resume To The Ordinary Non-LLM Runner

**Files:**
- Modify: `evaluate_non_llm_baselines.py:739-974`
- Create: `tests/test_non_llm_resume.py`
- Modify: `tests/test_non_llm_baselines.py`
- Reuse: `dilu/runtime/evaluation_plan.py`
- Reuse: `dilu/runtime/evaluation_stream.py`

- [ ] **Step 1: Make the CLI testable**

Change:

```python
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```

Add:

```text
--resume
```

Keep all old arguments and defaults compatible.

- [ ] **Step 2: Write a failing two-case resume test**

Mock:

- config loading;
- benchmark loading/validation;
- environment-bundle resolution;
- `run_baseline_episode()`.

First invocation returns one completed episode then raises an infrastructure
exception on the second. Assert:

- one line exists in `episodes.jsonl`;
- one line exists in `failures.jsonl`;
- `main()` returns non-zero;
- no aggregate claims two completed cases.

Resume after fixing the mock and assert the first key is skipped and only the
missing key runs. The second key's earlier failure row remains as resolved
history, `unresolved_failure_keys` becomes empty, and final summaries use only
the verified completed row.

- [ ] **Step 3: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_non_llm_resume.py -q
```

Expected: FAIL because `--resume` and the stream integration are absent.

- [ ] **Step 4: Build the plan before Gym resolution**

After case-set loading and baseline-name resolution:

1. build the deterministic `EvaluationPlan`;
2. validate output-root/resume and manifest preconditions;
3. only then call `resolve_simulation_env_bundle()`.

This ordering ensures corrupt roots, manifest drift, and duplicate plans fail
before Gym import/environment creation.

- [ ] **Step 5: Persist each episode immediately**

For each pending work item:

1. call `run_baseline_episode()`;
2. classify a non-null episode `error` as infrastructure failure;
3. append scientific negative outcomes (`task_completed=False`, crash, wrong
   maneuver) as completed data;
4. append infrastructure diagnostics to `failures.jsonl`;
5. stop and return non-zero on infrastructure failure;
6. never retry within the same invocation.

- [ ] **Step 6: Rebuild summaries from the completed stream**

At clean completion, read all completed rows, group by baseline, and reuse:

- `aggregate_results()`;
- `category_summary()`;
- existing CSV/report writers.

Keep the legacy bundle:

```text
non_llm_baseline_report.json
baseline_summary.csv
episode_metrics.csv
category_summary.csv
```

The legacy report is a derived view; `episodes.jsonl` is resume truth.

- [ ] **Step 7: Verify ordinary-command compatibility**

Run:

```powershell
python -m pytest tests/test_non_llm_resume.py tests/test_non_llm_baselines.py tests/test_cross_scenario_benchmark.py -q
```

Expected: PASS; existing `--list-baselines` and ordinary Stress V1/V2 behavior
remain unchanged.

- [ ] **Step 8: Commit**

```powershell
git add evaluate_non_llm_baselines.py tests/test_non_llm_resume.py tests/test_non_llm_baselines.py
git commit -m "feat(evaluation): resume non-LLM benchmark runs"
```

---

## Task 5: Run Typed Stress V3 Screening Through The Baseline CLI

**Files:**
- Create: `dilu/runtime/stress_v3/screening.py`
- Create: `dilu/runtime/stress_v3/episode_evidence.py`
- Create: `tests/test_stress_v3_screening.py`
- Create: `tests/test_stress_v3_baseline_evidence.py`
- Modify: `dilu/runtime/stress_v3/validation_policies.py`
- Modify: `evaluate_non_llm_baselines.py:805-950`
- Modify: `tests/test_stress_v3_validation_policies.py`
- Reuse: `dilu/runtime/stress_v3/_sealing_recompute.py`

- [ ] **Step 1: Write failing capability-isolation tests**

Define:

```python
@dataclass(frozen=True)
class StressV3ScreeningCapability:
    case_id: str
    policy_role: Literal[
        "observable_oracle",
        "privileged_oracle",
        "adversarial_shortcut",
    ]
    fixed_action_id: int | None = None
    privileged_plan: PrivilegedEventPlan | None = None
```

Test:

- observable role receives neither fixed action nor privileged plan;
- privileged role receives only its typed plan;
- shortcut role receives only its fixed action;
- ordinary baselines and model actors cannot request the capability;
- no capability contains category, valid labels, predicate, future scenario
  events, pair-member answer, or full case.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_stress_v3_screening.py -q
```

Expected: FAIL on missing module.

- [ ] **Step 3: Refactor policy construction around the capability**

Implement:

```python
SCREENING_BASELINE_IDS = (
    "stress_v3_observable_oracle",
    "stress_v3_privileged_oracle",
    "stress_v3_candidate_shortcut",
)


def build_screening_capability(
    work: CandidateValidationWorkItem,
    bundle: StressV3RuntimeBundle,
) -> StressV3ScreeningCapability: ...


def resolve_screening_policy(
    baseline_id: str,
    capability: StressV3ScreeningCapability,
    *,
    simulator_seed: int,
) -> OracleBaselinePolicyAdapter | CandidateShortcutPolicy: ...
```

Move only policy construction from `resolve_candidate_policy()`; keep a
deprecated compatibility wrapper for old tests/modules. The policy's
`decide()` method still receives only the opaque `PolicyCaseView`.

- [ ] **Step 4: Build exact screening ownership**

Join the standard candidate case file to the deterministically regenerated
120-pair source using:

- case ID;
- pair ID/member;
- source-pair fingerprint;
- runtime-case hash.

Map `(baseline_id, case_id)` to the existing
`CandidateValidationWorkItem.work_id`, preserving exact old work IDs and
frozen schedule semantics even though baseline CLI iteration order differs.

- [ ] **Step 5: Attach Stress V3 evidence for every non-LLM actor**

Implement the actor-neutral contract:

```python
@dataclass(frozen=True)
class StressV3EpisodeWorkItem:
    work_id: str
    pair_id: str
    case_id: str
    member: str
    policy_id: str
    execution_mode: str


def prepare_stress_v3_baseline_episode(
    *,
    case: Mapping[str, object],
    actor_id: str,
    execution_mode: str,
    manifest: Mapping[str, object],
) -> tuple[
    StressV3EpisodeWorkItem,
    StressV3RuntimeBundle,
    StressV3RuntimeEvidenceAdapter,
]: ...
```

For **any** baseline evaluated on a Stress V3 candidate/dev/test case:

- reconstruct and verify the runtime bundle;
- pass only `bundle.policy_view` to the policy;
- attach the canonical runtime evidence adapter;
- compute predicate/source/runtime hashes;
- independently recompute before append.

The three screening actor IDs additionally receive their typed screening
capability. Ordinary baselines receive no screening capability, valid labels,
predicate, future plan, or full simulator case.

- [ ] **Step 6: Write generic baseline evidence tests**

Run an ordinary fixed baseline such as `always_left` and an observation-based
baseline on one mocked Stress V3 pair. Require the same trajectory, lineage,
predicate hash, and verified outcome fields as screening rows. Tampering with
events/markers/actions must block append.

- [ ] **Step 7: Write the mocked six-episode causal-pair test**

Select one pair and run its `A/B x three roles` through a mocked
`run_baseline_episode()`. Assert each persisted row contains:

```text
stress_v3_work_id
stress_v3_trajectory.trace
stress_v3_trajectory.replay_steps
stress_v3_runtime_case_sha256
stress_v3_source_pair_fingerprint
stress_v3_predicate_spec_sha256
stress_v3_verified_outcome
```

The screening runner must force `unshielded_operational` for these three roles
and record that decision in the row/manifest.

- [ ] **Step 8: Independently verify before append**

Implement:

```python
def verify_screening_episode(
    *,
    pairs: tuple[CounterfactualPair, ...],
    work: CandidateValidationWorkItem,
    episode: Mapping[str, object],
) -> CandidateValidationOutcome: ...
```

Call `recompute_candidate_outcome()` on the trajectory. Permit append only
when:

- `evidence_complete is True`;
- `replay_valid is True`;
- `error is None`.

Persist `completed=False`, `intent_correct=False`, or `terminal_safe=False` as
scientific outcomes. Treat missing/malformed/tampered evidence as
infrastructure failure, append only a failure diagnostic, and stop.

The actor-neutral verifier in `episode_evidence.py` performs the same
recomputation for ordinary non-LLM reference rows; the screening wrapper adds
only candidate schedule ownership and screening outcome typing.

- [ ] **Step 9: Add the full dry schedule test**

Without Gym:

```python
plan = build_screening_plan(candidate_case_set)
assert len(plan.episodes) == 720
assert len({work.key for work in plan.episodes}) == 720
```

Require 240 rows per role, six rows per pair, and 72 rows per category.

- [ ] **Step 10: Verify Task 5**

Run:

```powershell
python -m pytest tests/test_stress_v3_screening.py tests/test_stress_v3_baseline_evidence.py tests/test_stress_v3_validation_policies.py tests/test_stress_v3_protocol_adapter.py tests/test_stress_v3_sealing_recompute.py -q
```

Expected: PASS with no Gym/Ollama call.

- [ ] **Step 11: Commit**

```powershell
git add dilu/runtime/stress_v3/screening.py dilu/runtime/stress_v3/episode_evidence.py dilu/runtime/stress_v3/validation_policies.py evaluate_non_llm_baselines.py tests/test_stress_v3_screening.py tests/test_stress_v3_baseline_evidence.py tests/test_stress_v3_validation_policies.py
git commit -m "feat(benchmark): run Stress V3 screening through baseline CLI"
```

---

## Task 6: Select And Export Development/Test Case Sets Offline

**Files:**
- Create: `dilu/runtime/stress_v3/selection.py`
- Create: `scripts/select_stress_v3_cases.py`
- Create: `tests/test_stress_v3_selection.py`
- Reuse: `dilu/runtime/stress_v3/_validation_selection.py`
- Reuse: `dilu/runtime/stress_v3/_sealing_recompute.py`

- [ ] **Step 1: Write the full shortcut truth table**

Parameterize all four combinations of:

```text
all_shortcut_completed
all_shortcut_intent_correct
```

Require rejection only for:

```python
(not all_shortcut_completed) and (not all_shortcut_intent_correct)
```

This must exactly match the current `_audit_pair()` behavior.

- [ ] **Step 2: Write failing complete-coverage tests**

The loader must reject:

- fewer or more than 720 rows;
- duplicate episode keys/work IDs;
- missing role/member;
- wrong benchmark fingerprint;
- wrong runtime/pair/predicate hash;
- any unresolved screening failure key;
- producer-supplied verified outcomes that disagree with recomputation.

Historical failure rows are allowed only when the same episode key later has
one verified completed row. Include their IDs/count in the audit report; never
use them as scientific outcomes.

- [ ] **Step 3: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_stress_v3_selection.py -q
```

Expected: FAIL on missing module.

- [ ] **Step 4: Implement independent row loading**

Implement:

```python
def load_verified_screening_outcomes(
    *,
    episodes_path: Path,
    candidate_case_set_path: Path,
) -> tuple[
    tuple[CounterfactualPair, ...],
    tuple[CandidateValidationWorkItem, ...],
    tuple[CandidateValidationOutcome, ...],
]: ...
```

Regenerate the source pairs, verify every case lineage, and call
`recompute_candidate_outcomes()`. Never trust stored replay-valid or outcome
booleans.

- [ ] **Step 5: Prove old/new selector equivalence**

Use deterministic synthetic trajectories for 120 pairs and assert the new
wrapper returns exactly the existing selector's:

- pair audits;
- gate order/results;
- rejection reasons;
- selected pair IDs;
- development IDs;
- provisional test IDs.

Do not copy selection logic into the wrapper.

- [ ] **Step 6: Implement output documents**

On valid selection, write atomically:

```text
stress_v3_dev_40.json
stress_v3_test_120.json
selection_report.json
rejected_pairs.json
manifest.json
```

The final `manifest.json` is a combined immutable index, not a replacement for
candidate provenance. It contains:

```text
schema_version
candidate_manifest_path
candidate_manifest_sha256
candidate_benchmark_sha256
candidate_lineage[240]
selection_report_sha256
development_benchmark_sha256
test_benchmark_sha256
development_lineage[40]
test_lineage[120]
selected_pair_ids
rejected_pair_ids
```

Read and verify `candidate_manifest.json`; copy its lineage values into the
combined manifest; never mutate or overwrite `candidate_manifest.json`.

Require:

- 20 development and 60 test pairs;
- 40 and 120 cases;
- two development and six test pairs per category;
- no overlap in case IDs, pair IDs, scenario seeds, or parameter hashes;
- original runtime-case/source-pair hashes preserved;
- deterministic output bytes.

- [ ] **Step 7: Implement the CLI**

The approved command remains:

```powershell
python scripts/select_stress_v3_cases.py `
  --episodes results/stress_v3/screening_v1/episodes.jsonl `
  --output-root benchmarks/stress_v3/v1
```

Locate `run_manifest.json` next to `episodes.jsonl`, verify it identifies the
candidate case set, and refuse an output root containing conflicting selected
artifacts. Add `--check` for read-only verification. If an identical final
manifest already exists, `--check` succeeds; normal write mode never silently
replaces it.

- [ ] **Step 8: Verify Task 6**

Run:

```powershell
python -m pytest tests/test_stress_v3_selection.py tests/test_stress_v3_validation.py tests/test_stress_v3_sealing_recompute.py -q
```

Expected: PASS; fixture selection yields `20 / 60 pairs` and `40 / 120 cases`.

- [ ] **Step 9: Commit**

```powershell
git add dilu/runtime/stress_v3/selection.py scripts/select_stress_v3_cases.py tests/test_stress_v3_selection.py
git commit -m "feat(benchmark): select Stress V3 development and test cases"
```

---

## Task 7: Add A Ledger-Free Harness Evaluation Runtime

**Files:**
- Create: `dilu/runtime/evaluation_runtime.py`
- Create: `dilu/runtime/_harness_runtime_context.py`
- Create: `tests/test_evaluation_runtime.py`
- Modify: `dilu/runtime/harness_config.py:161-283`
- Modify: `dilu/runtime/ollama_scientific_client.py:73-125`
- Modify: `dilu/runtime/scientific_runtime.py:95-180`
- Modify: `dilu/driver_agent/driverAgent.py:240-540`
- Modify: `evaluate_models_ollama.py:1640-1760`

- [ ] **Step 1: Write failing runtime tests**

Define:

```python
@dataclass(frozen=True)
class EvaluationEpisodeIdentity:
    run_id: str
    episode_key: str
    case_id: str
    pair_id: str
    template_id: str
    replicate_id: int
    simulator_seed: int
    primary_snapshot_id: str
    benchmark_content_sha256: str
    code_revision: str


@dataclass(frozen=True)
class EvaluationEpisodeRuntime:
    harness_config: HarnessConfig
    identity: EvaluationEpisodeIdentity
    runtime_binding: EvaluationRuntimeBinding
    transport_client: OllamaScientificClient
```

Require the new runtime to:

- validate config/model/endpoint/capability binding;
- create the same request IDs and generation seeds as
  `ScientificEpisodeRuntime` for equivalent identity fields;
- expose no authorization artifact, invocation, or attempt ledger;
- use its own frozen `EvaluationRuntimeBinding`, not
  `RuntimeLockBinding`/`VerifiedRuntimeLockBinding`.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_evaluation_runtime.py -q
```

Expected: FAIL on missing module.

- [ ] **Step 3: Extract shared deterministic generation helpers**

Move the pure request-ID/generation-seed calculations into:

```python
def harness_request_id(
    run_id: str,
    episode_id: str,
    case_id: str,
    decision_index: int,
) -> str: ...


def harness_generation_seed(
    *,
    config: HarnessConfig,
    model_digest: str,
    case_id: str,
    pair_id: str,
    snapshot_id: str,
    replicate_id: int,
    decision_index: int,
) -> int: ...
```

Make `ScientificEpisodeRuntime` call the helpers so old and new modes cannot
drift.

- [ ] **Step 4: Bind a zero-retry evaluation configuration**

Add without changing old campaign validation:

```python
def RetryPolicy.validate_evaluation(self) -> None:
    # max retries == 0; cooldown == 0; every retry flag is False


def HarnessConfig.validate_evaluation(self) -> None: ...
def HarnessConfig.evaluation_config_hash(self) -> str: ...


def resolve_evaluation_conditions(
    base: HarnessConfig,
) -> tuple[HarnessConfig, ...]: ...
```

`resolve_evaluation_conditions()` first resolves the existing eight
`c000...c111` factor cells, then replaces the retry policy uniformly with:

```python
RetryPolicy(
    max_transport_unavailable_retries=0,
    retry_cooldown_sec=0.0,
    retry_on_timeout=False,
    retry_on_empty_output=False,
    retry_on_schema_rejection=False,
)
```

Condition IDs and the three experimental factors remain unchanged; the full
evaluation config hashes bind the zero-retry policy.

Extend `OllamaScientificClient` with an explicit constructor mode whose
default is `scientific_campaign`. In `evaluation` mode it calls
`validate_evaluation()` and therefore executes exactly one transport attempt.
The old default retains its current one pre-accept retry and all existing
tests. Do not add a retry in the outer runner.

- [ ] **Step 5: Implement the evaluation runtime**

Build `EvaluationRuntimeBinding` directly from the evaluation config, prompt
artifact, transport capabilities, model identity, endpoint, full benchmark
content SHA, and code revision. `validate_binding()` recomputes and compares
it on every episode. `generation_context()` returns
`ScientificGenerationContext` but does not register an attempt.

The binding uses `benchmark_content_sha256`, never the shortened reporting
fingerprint. It contains no source artifact, authorization artifact, campaign
ID, or attempt ID.

Do not weaken or modify `VerifiedRuntimeLockBinding`; old scientific campaign
tests must continue to require authorization.

- [ ] **Step 6: Generalize DriverAgent without weakening old mode**

Introduce a narrow `HarnessGenerationRuntime` protocol used only by
`DriverAgent`. Both runtime types provide:

```text
harness_config
identity
transport_client
model_tag
model_digest
native_endpoint
validate_binding()
generation_context()
```

Keep the public `scientific_runtime=` constructor argument for compatibility
and add a distinct `evaluation_runtime=` argument. Reject both-or-neither
ambiguity inside the harness path. Route either runtime to a renamed private
`_initialize_harness_runtime()` that uses only the shared protocol above.

Do **not** add `trace_writer`, `build_trace_record()`, attempt methods, campaign
IDs, or authorization hashes to `EvaluationEpisodeRuntime`. Those remain
legacy campaign-only capabilities of `ScientificEpisodeRuntime`.

- [ ] **Step 7: Split `run_episode()` into explicit legacy and evaluation paths**

Add a separate optional parameter:

```python
evaluation_runtime: EvaluationEpisodeRuntime | None = None
```

At function entry:

- reject simultaneous `scientific_runtime` and `evaluation_runtime`;
- for `scientific_runtime`, retain the current verified-lock check,
  `trace_writer`, `build_trace_record()`, trace references, campaign/attempt
  identity, and authorized provenance;
- for `evaluation_runtime`, validate the ordinary runtime binding, apply its
  `HarnessConfig`, model tag, transport client, deterministic generation
  context, execution mode, and shield config, but set the campaign trace
  writer/factory to `None`;
- pass the selected runtime to `DriverAgent` through the matching named
  argument.

Keep `_scientific_attempt_guard` scoped only to the
`scientific_runtime=` keyword:

- `ScientificEpisodeRuntime`: retain begin/complete/abort ledger behavior;
- `EvaluationEpisodeRuntime`: never enters the decorator's attempt lifecycle;
  outer `episodes.jsonl` persistence is the only episode completion mechanism.

At the result-metadata block (`evaluate_models_ollama.py:2549-2565`), branch
explicitly:

- legacy mode retains source/authorization trace provenance;
- evaluation mode records `condition_id`, full config hash, model digest,
  benchmark content SHA, run ID, episode key, and
  `provenance_mode="evaluation_run_manifest"` only.

Do not read `trace_writer`, `build_trace_record()`,
`source_artifact_sha256`, `authorization_artifact_sha256`,
`campaign_id`, or `episode_attempt_id` from the evaluation runtime.

- [ ] **Step 8: Add regression tests**

Require:

- all old runtime factorization/scientific-runtime tests pass unchanged;
- evaluation runtime cannot be used with a mismatched model digest,
  endpoint, config hash, or benchmark hash;
- evaluation runtime/client rejects a nonzero retry count and performs one
  mocked transport attempt for pre-accept unavailability;
- legacy scientific client still performs its existing bounded retry under the
  default mode;
- a fake evaluation runtime whose `trace_writer`, `build_trace_record`, and
  attempt attributes raise on access completes the mocked `run_episode()`
  path without touching them;
- a fake scientific runtime still exercises trace-before-step and
  begin/complete/abort exactly as before;
- the eight `HarnessConfig` conditions remain `c000...c111`;
- no authorization/campaign module is imported by
  `evaluation_runtime.py`.

- [ ] **Step 9: Verify Task 7**

Run:

```powershell
python -m pytest tests/test_evaluation_runtime.py tests/test_runtime_factorization_integration.py tests/test_scientific_legacy_boundary.py tests/test_scientific_driver_transport.py tests/test_scientific_transport.py tests/test_harness_config.py -q
```

Expected: PASS without network access.

- [ ] **Step 10: Commit**

```powershell
git add dilu/runtime/evaluation_runtime.py dilu/runtime/_harness_runtime_context.py dilu/runtime/harness_config.py dilu/runtime/ollama_scientific_client.py dilu/runtime/scientific_runtime.py dilu/driver_agent/driverAgent.py evaluate_models_ollama.py tests/test_evaluation_runtime.py tests/test_harness_config.py tests/test_scientific_transport.py
git commit -m "feat(runtime): add ledger-free harness evaluation runtime"
```

---

## Task 8: Add Factorial Resume And Stress V3 Evidence To The Model Runner

**Files:**
- Create: `dilu/runtime/stress_v3/decision_evidence.py`
- Create: `tests/test_model_factorial_resume.py`
- Create: `tests/test_stress_v3_model_evidence.py`
- Modify: `evaluate_models_ollama.py:1690-2580`
- Modify: `evaluate_models_ollama.py:3244-4955`
- Reuse: `dilu/runtime/evaluation_plan.py`
- Reuse: `dilu/runtime/evaluation_stream.py`
- Reuse: `dilu/runtime/evaluation_runtime.py`

- [ ] **Step 1: Add CLI parsing tests**

Add:

```text
--harness-conditions all|c000,c001,...
--resume
```

Require:

- `all` resolves exactly the existing eight immutable conditions;
- subsets preserve canonical condition order;
- unknown/duplicate IDs fail;
- `--harness-conditions` requires `--benchmark-case-set`;
- no option changes ordinary single-profile runs unless explicitly supplied.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```powershell
python -m pytest tests/test_model_factorial_resume.py -q
```

Expected: FAIL because the CLI options and plan are absent.

- [ ] **Step 3: Build and validate the full plan before Gym**

Resolve model identities/Ollama capabilities, condition configs, benchmark,
and manifest. Then build:

```python
plan = build_model_factorial_plan(models, conditions, cases)
```

Reject root/manifest/plan errors before environment creation. The formal
fixture must assert exactly 3,840 unique keys.

Build one verified-capability `OllamaScientificClient` in `evaluation` mode per
model from the existing identity inspector and transport preflight results.
Bind the zero-retry evaluation `HarnessConfig`; the client must expose
`max_transport_unavailable_retries=0` and one maximum attempt. Reuse that
client across the model's episodes; construct one lightweight
`EvaluationEpisodeRuntime` per episode/condition. Unit tests inject the client
and preflight result, so this step performs no network access during
implementation.

- [ ] **Step 4: Add Stress V3 runtime arguments to `run_episode()`**

Add optional typed arguments:

```python
stress_v3_runtime_bundle: StressV3RuntimeBundle | None = None
stress_v3_evidence_adapter: StressV3RuntimeEvidenceAdapter | None = None
stress_v3_work_id: str | None = None
stress_v3_decision_evidence: StressV3DecisionEvidenceCollector | None = None
```

When present:

- verify `benchmark_case == bundle.simulator_case.to_dict()`;
- initialize marker state from the simulator after reset;
- capture the pre-step simulator snapshot;
- advance the authoritative marker program after `env.step`;
- record proposed and executed actions, events, markers, positions, crash, and
  terminal state;
- finalize the existing trajectory wrapper without changing its schema.

- [ ] **Step 5: Capture the first decision evidence**

Implement a frozen collector that records only the first decision:

```text
first_eligible_snapshot
raw_model_response
contract_text
proposed_action_id
fallback_modified_action_id
executed_action_id
runtime_parse_path
used_fallback
decision_latency_ms
```

Use:

- pre-step observable simulator snapshot;
- `agent.last_generation_result.raw_response` as `raw_model_response`;
- `agent.last_generation_result.contract_text` as the parser-facing contract
  text;
- `shield_stack.proposed_action_id`;
- `shield_stack.fallback_modified_action_id`;
- `shield_stack.executed_action_id`.

The collector must reject a second first-decision record and any action outside
`0..4`. Add a fixture where `raw_response != contract_text` and assert both are
preserved without substituting the normalized `response` returned by
`few_shot_decision()`. The collector is diagnostic evidence, not an oracle
input.

- [ ] **Step 6: Independently verify before stream append**

For every Stress V3 episode:

1. reconstruct the original pair/case from the benchmark manifest;
2. recompute the candidate-style outcome from raw trace/replay;
3. verify runtime-case, source-pair, and predicate hashes;
4. store `stress_v3_verified_outcome`;
5. append only after all evidence checks pass.

Malformed output/fallback, wrong action, incomplete task, and collision remain
completed scientific results. Simulator/transport/trace/replay/persistence
errors append a failure row and stop non-zero.

- [ ] **Step 7: Implement condition-aware resume**

For each pending plan item:

- construct one `EvaluationEpisodeRuntime`;
- call `run_episode(evaluation_runtime=...)` with its `HarnessConfig`;
- append immediately;
- release per-episode objects;
- skip completed keys on `--resume`.

Do not quarantine or silently skip remaining cells after timeout collapse in
factorial mode. A transport failure is infrastructure failure and stops the
run; it cannot become zero-score model evidence.

- [ ] **Step 8: Rebuild summaries from JSONL**

After complete execution, group all completed rows by
`(model, condition_id)` and reuse `aggregate_results()`. Write:

```text
summaries/model_condition_summary.csv
summaries/category_summary.csv
summaries/runtime_diagnostics.csv
summaries/eval_compare.json
```

Keep existing non-factorial report behavior compatible.

- [ ] **Step 9: Add mocked interruption tests**

Cover:

- interruption after one of eight planned smoke rows;
- resume executes only seven;
- condition hash drift rejects resume;
- a valid negative outcome is completed;
- transport error is failure-only and stops;
- event/marker/action/predicate/lineage tampering is never appended;
- a complete 3,840-key dry plan creates no output and calls neither Gym nor
  Ollama.

- [ ] **Step 10: Verify Task 8**

Run:

```powershell
python -m pytest tests/test_model_factorial_resume.py tests/test_stress_v3_model_evidence.py tests/test_runtime_factorization_integration.py tests/test_task_benchmark.py tests/test_reactive_guardrails.py tests/test_timeout_policy.py -q
```

Expected: PASS; no live model or simulator call.

- [ ] **Step 11: Commit**

```powershell
git add dilu/runtime/stress_v3/decision_evidence.py evaluate_models_ollama.py tests/test_model_factorial_resume.py tests/test_stress_v3_model_evidence.py
git commit -m "feat(evaluation): run resumable Stress V3 factorials"
```

---

## Task 9: Validate And Analyze Results Offline

**Files:**
- Create: `dilu/runtime/stress_v3/result_validation.py`
- Create: `dilu/runtime/stress_v3/analysis.py`
- Create: `scripts/analyze_stress_v3_results.py`
- Create: `tests/test_stress_v3_result_validation.py`
- Create: `tests/test_stress_v3_analysis.py`
- Read/reuse: `dilu/runtime/benchmark_case_io.py`
- Read/reuse: `dilu/runtime/scientific_reporting.py`

- [ ] **Step 1: Write failing coverage validation tests**

Require the formal validator to accept exactly:

```text
4 models x 8 conditions x 120 cases = 3,840 completed rows
```

Reject:

- missing/duplicate/extra key;
- model or condition substitution;
- benchmark/condition/runtime hash drift;
- absent A/B member;
- invalid source/runtime/predicate hash;
- replay-invalid or evidence-incomplete row;
- infrastructure error stored as completed.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```powershell
python -m pytest tests/test_stress_v3_result_validation.py tests/test_stress_v3_analysis.py -q
```

Expected: FAIL on missing modules.

- [ ] **Step 3: Implement independent coverage/replay validation**

Implement:

```python
@dataclass(frozen=True)
class StressV3CoverageReport:
    expected_episodes: int
    completed_episodes: int
    missing_keys: tuple[str, ...]
    duplicate_keys: tuple[str, ...]
    invalid_rows: tuple[str, ...]
    valid: bool


def validate_formal_results(
    *,
    run_root: Path,
    benchmark_path: Path,
) -> StressV3CoverageReport: ...
```

Reconstruct predicate/replay specs from the benchmark and regenerated source
pairs. Recompute every outcome; never trust a stored `replay_valid` field.

- [ ] **Step 4: Implement descriptive paired outputs**

Only after validation succeeds, produce:

- model-condition coverage;
- model-specific paired completion risk differences;
- category-macro task/completion/crash summaries;
- strict-format, fallback, and latency diagnostics;
- non-LLM baseline comparisons in a separate table;
- missing/rejected episode report.

Keep all inference descriptive unless the already-approved statistical
protocol explicitly defines a test. Do not add model-population or universal
scaling claims.

Load the non-LLM reference stream from a separate required baseline run root.
Validate that it uses the same test benchmark content SHA and contains the
requested baseline actors. Independently recompute every non-LLM Stress V3
trajectory and require the same runtime/source/predicate hash contract as model
rows.

Build the exact expected baseline keys from its `run_manifest.json`:

```text
requested baseline actors x 1 reference condition x 120 test cases
```

Require every requested actor to have all 120 unique cases, reject
missing/duplicate/extra keys, and require
`unresolved_failure_keys == empty`. Historical resolved failures remain audit
history only. Never mix baseline rows into the 3,840 LLM coverage denominator
and never emit `baseline_comparisons.csv` from partial coverage.

- [ ] **Step 5: Implement the analyzer CLI**

```powershell
python scripts/analyze_stress_v3_results.py `
  --model-run-root results/stress_v3/main_v1 `
  --baseline-run-root results/stress_v3/non_llm_test_v1 `
  --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_test_120.json `
  --output-root results/stress_v3/main_v1/analysis
```

It writes:

```text
coverage_report.json
paired_effects.csv
category_metrics.csv
runtime_diagnostics.csv
baseline_comparisons.csv
analysis-report.md
```

Both run-root arguments are required for the paper-facing analysis command. It
must import benchmark parsing from `dilu.runtime.benchmark_case_io` and must
not import `task_benchmark.py`, Gym, NumPy, or either simulation runner module.
Add a subprocess import-isolation test that asserts `gymnasium` and
`evaluate_models_ollama` are absent from `sys.modules`.

- [ ] **Step 6: Add tamper tests**

Mutate independently:

- event payload;
- marker order;
- executed action;
- source-pair fingerprint;
- runtime-case hash;
- predicate hash;
- model/condition ownership.

Each mutation must fail for its intended reason.

Also test the baseline stream with one missing case, one duplicate key, one
extra actor/case key, and one unresolved infrastructure failure; each must
block all baseline comparison output.

- [ ] **Step 7: Verify Task 9**

Run:

```powershell
python -m pytest tests/test_stress_v3_result_validation.py tests/test_stress_v3_analysis.py tests/test_stress_v3_sealing_recompute.py -q
```

Expected: PASS; analysis refuses incomplete fixture coverage.

- [ ] **Step 8: Commit**

```powershell
git add dilu/runtime/stress_v3/result_validation.py dilu/runtime/stress_v3/analysis.py scripts/analyze_stress_v3_results.py tests/test_stress_v3_result_validation.py tests/test_stress_v3_analysis.py
git commit -m "feat(analysis): validate Stress V3 episode streams"
```

---

## Task 10: Retire The Complex Workflow From The Active Path

**Files:**
- Create: `tests/test_stress_v3_active_pipeline_boundary.py`
- Modify: `plan/iclr2027_phase6_implementation_index.md`
- Modify: `plan/iclr2027_simplified_stress_v3_pipeline_design.md` only if
  implementation changes an interface
- Modify: `README.md` only if it currently advertises the old active command
- Keep as deprecated reference: `scripts/run_stress_v3_validation.py`
- Keep as deprecated reference: `dilu/runtime/stress_v3/validation_campaign.py`
- Keep as deprecated reference: `dilu/runtime/stress_v3/validation_store.py`
- Keep as deprecated reference: `dilu/runtime/stress_v3/validation_authorization.py`
- Keep as deprecated reference: `dilu/runtime/stress_v3/sealing.py`

- [ ] **Step 1: Write an import-boundary test**

Parse/import the new active modules and assert they do not depend on:

```text
validation_authorization
validation_campaign
validation_invocations
validation_store
sealing
sealed_access
```

This is an active-path boundary, not a repository-wide deletion.

- [ ] **Step 2: Add exact selector-equivalence as the deletion gate**

Document that old campaign/sealing files may be removed only after:

- full old/new pair-audit equality;
- full selected/rejected ID equality;
- full reason-code equality;
- new runner resume/tamper tests pass.

Do not delete old modules in this implementation pass.

- [ ] **Step 3: Rewrite the active command index**

Replace active commands with:

```powershell
python scripts/build_stress_v3_case_sets.py --candidate-pairs results/secure/stress_v3/stress_v3_0/candidates.json --output-root benchmarks/stress_v3/v1 --write
python evaluate_non_llm_baselines.py --benchmark-case-set benchmarks/stress_v3/v1/candidates_240.json --baselines stress_v3_observable_oracle,stress_v3_privileged_oracle,stress_v3_candidate_shortcut --output-root results/stress_v3/screening_v1 --resume
python scripts/select_stress_v3_cases.py --episodes results/stress_v3/screening_v1/episodes.jsonl --output-root benchmarks/stress_v3/v1
python evaluate_non_llm_baselines.py --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_test_120.json --output-root results/stress_v3/non_llm_test_v1 --resume
python evaluate_models_ollama.py --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_test_120.json --models qwen3:0.6b llama3.2:1b llama3.2:3b qwen3:8b --harness-conditions all --results-root results/stress_v3/main_v1 --resume --quiet
python scripts/analyze_stress_v3_results.py --model-run-root results/stress_v3/main_v1 --baseline-run-root results/stress_v3/non_llm_test_v1 --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_test_120.json --output-root results/stress_v3/main_v1/analysis
```

Label the old authorization/campaign/sealing flow historical and unsupported
for new Stress V3 results.

- [ ] **Step 4: Verify the boundary**

Run:

```powershell
python -m pytest tests/test_stress_v3_active_pipeline_boundary.py tests/test_stress_v3_selection.py -q
rg -n "run_stress_v3_validation.py|prepare_stress_v3_validation_authorization.py|validate_and_seal_stress_v3.py" README.md plan/iclr2027_phase6_implementation_index.md
```

Expected: tests PASS; grep hits only explicitly labeled historical notes.

- [ ] **Step 5: Commit**

```powershell
git add tests/test_stress_v3_active_pipeline_boundary.py plan/iclr2027_phase6_implementation_index.md README.md
git commit -m "docs(protocol): retire the Stress V3 campaign workflow"
```

Omit `README.md` from `git add` if it required no change.

---

## Task 11: Mocked End-To-End Pipeline And Final Verification

**Files:**
- Create: `tests/test_simplified_stress_v3_pipeline.py`
- Create: `plan/iclr2027_simplified_stress_v3_implementation_log.md`
- Modify only as required by failures from the verification suite

- [ ] **Step 1: Write the mocked end-to-end test**

Use deterministic fake episode results and real case/selection/stream code:

```text
candidate case export
  -> 720 mocked screening rows
  -> independent recomputation
  -> 40-case dev + 120-case test export
  -> eight-condition/four-model 3,840-key dry plan
  -> interrupted eight-row mocked model run
  -> resume
  -> valid mocked ordinary non-LLM test stream with full Stress V3 evidence
  -> offline coverage/paired analysis
```

Patch all Gym/Ollama entry points to raise if called.

- [ ] **Step 2: Assert the approved invariants**

Require:

- candidate cases: 240;
- screening keys: 720;
- screening row roles: exactly three;
- dev/test pairs: 20/60;
- dev/test cases: 40/120;
- dev/test identities, seeds, and parameter hashes disjoint;
- formal plan: 3,840 unique keys;
- all eight condition hashes present;
- every evaluation condition binds zero automatic retries and the mocked
  client performs at most one transport attempt;
- every requested non-LLM reference actor has exactly 120 verified test rows,
  with no missing/duplicate/extra key or unresolved failure;
- no old campaign/authorization/sealing import;
- resume does not rerun completed work.

- [ ] **Step 3: Run focused new suites**

```powershell
python -m pytest `
  tests/test_benchmark_case_io.py `
  tests/test_evaluation_plan.py `
  tests/test_evaluation_stream.py `
  tests/test_non_llm_resume.py `
  tests/test_stress_v3_case_sets.py `
  tests/test_stress_v3_screening.py `
  tests/test_stress_v3_baseline_evidence.py `
  tests/test_stress_v3_selection.py `
  tests/test_evaluation_runtime.py `
  tests/test_model_factorial_resume.py `
  tests/test_stress_v3_model_evidence.py `
  tests/test_stress_v3_result_validation.py `
  tests/test_stress_v3_analysis.py `
  tests/test_stress_v3_active_pipeline_boundary.py `
  tests/test_simplified_stress_v3_pipeline.py `
  -q
```

Expected: PASS; zero Gym/Ollama calls.

- [ ] **Step 4: Run Stress V3 and runner regressions**

```powershell
python -m pytest `
  tests/test_stress_v3_schema.py `
  tests/test_stress_v3_generator.py `
  tests/test_stress_v3_runtime_cases.py `
  tests/test_stress_v3_runtime_evidence.py `
  tests/test_stress_v3_predicates.py `
  tests/test_stress_v3_sealing_recompute.py `
  tests/test_task_benchmark.py `
  tests/test_non_llm_baselines.py `
  tests/test_runtime_factorization_integration.py `
  tests/test_reactive_guardrails.py `
  tests/test_timeout_policy.py `
  -q
```

Expected: PASS.

- [ ] **Step 5: Run the supported full repository suite**

```powershell
python -m pytest tests -q
```

Expected: PASS. Do not collect unrelated historical/temp directories.

- [ ] **Step 6: Run static checks on changed files**

```powershell
python -m ruff check `
  dilu/runtime/benchmark_case_io.py `
  dilu/runtime/evaluation_plan.py `
  dilu/runtime/evaluation_stream.py `
  dilu/runtime/evaluation_runtime.py `
  dilu/runtime/_harness_runtime_context.py `
  dilu/runtime/harness_config.py `
  dilu/runtime/ollama_scientific_client.py `
  dilu/runtime/task_benchmark.py `
  dilu/runtime/scientific_runtime.py `
  dilu/driver_agent/driverAgent.py `
  dilu/runtime/stress_v3/__init__.py `
  dilu/runtime/stress_v3/case_sets.py `
  dilu/runtime/stress_v3/screening.py `
  dilu/runtime/stress_v3/episode_evidence.py `
  dilu/runtime/stress_v3/validation_policies.py `
  dilu/runtime/stress_v3/decision_evidence.py `
  dilu/runtime/stress_v3/selection.py `
  dilu/runtime/stress_v3/result_validation.py `
  dilu/runtime/stress_v3/analysis.py `
  evaluate_non_llm_baselines.py `
  evaluate_models_ollama.py `
  scripts/build_stress_v3_case_sets.py `
  scripts/select_stress_v3_cases.py `
  scripts/analyze_stress_v3_results.py `
  tests/test_benchmark_case_io.py `
  tests/test_evaluation_plan.py `
  tests/test_evaluation_stream.py `
  tests/test_non_llm_resume.py `
  tests/test_stress_v3_case_sets.py `
  tests/test_stress_v3_screening.py `
  tests/test_stress_v3_baseline_evidence.py `
  tests/test_stress_v3_selection.py `
  tests/test_evaluation_runtime.py `
  tests/test_model_factorial_resume.py `
  tests/test_stress_v3_model_evidence.py `
  tests/test_stress_v3_result_validation.py `
  tests/test_stress_v3_analysis.py `
  tests/test_stress_v3_active_pipeline_boundary.py `
  tests/test_simplified_stress_v3_pipeline.py

$changedPython = @(
  "dilu/runtime/benchmark_case_io.py",
  "dilu/runtime/evaluation_plan.py",
  "dilu/runtime/evaluation_stream.py",
  "dilu/runtime/evaluation_runtime.py",
  "dilu/runtime/_harness_runtime_context.py",
  "dilu/runtime/harness_config.py",
  "dilu/runtime/ollama_scientific_client.py",
  "dilu/runtime/task_benchmark.py",
  "dilu/runtime/scientific_runtime.py",
  "dilu/driver_agent/driverAgent.py",
  "dilu/runtime/stress_v3/__init__.py",
  "dilu/runtime/stress_v3/case_sets.py",
  "dilu/runtime/stress_v3/screening.py",
  "dilu/runtime/stress_v3/episode_evidence.py",
  "dilu/runtime/stress_v3/validation_policies.py",
  "dilu/runtime/stress_v3/decision_evidence.py",
  "dilu/runtime/stress_v3/selection.py",
  "dilu/runtime/stress_v3/result_validation.py",
  "dilu/runtime/stress_v3/analysis.py",
  "evaluate_non_llm_baselines.py",
  "evaluate_models_ollama.py",
  "scripts/build_stress_v3_case_sets.py",
  "scripts/select_stress_v3_cases.py",
  "scripts/analyze_stress_v3_results.py",
  "tests/test_benchmark_case_io.py",
  "tests/test_evaluation_plan.py",
  "tests/test_evaluation_stream.py",
  "tests/test_non_llm_resume.py",
  "tests/test_stress_v3_case_sets.py",
  "tests/test_stress_v3_screening.py",
  "tests/test_stress_v3_baseline_evidence.py",
  "tests/test_stress_v3_selection.py",
  "tests/test_evaluation_runtime.py",
  "tests/test_model_factorial_resume.py",
  "tests/test_stress_v3_model_evidence.py",
  "tests/test_stress_v3_result_validation.py",
  "tests/test_stress_v3_analysis.py",
  "tests/test_stress_v3_active_pipeline_boundary.py",
  "tests/test_simplified_stress_v3_pipeline.py"
)
python -m black --check $changedPython
python -m compileall -q dilu scripts evaluate_non_llm_baselines.py evaluate_models_ollama.py
git diff --check
```

Expected: PASS. Do not expand this task into unrelated repository-wide legacy
lint cleanup.

- [ ] **Step 7: Perform independent code review**

Use `superpowers:requesting-code-review`. Review specifically:

- policy capability isolation;
- old/new selector equivalence;
- run-root lock and append recovery;
- scientific vs infrastructure failure classification;
- no attempt/authorization/sealing dependency;
- 3,840-key ownership;
- no hidden Gym/Ollama execution in tests.

Fix all P0/P1 findings and rerun Steps 3-6.

- [ ] **Step 8: Record implementation status**

Create `plan/iclr2027_simplified_stress_v3_implementation_log.md` with:

- commit list;
- tests and exact outcomes;
- artifact schemas;
- unresolved P2/P3 risks;
- explicit statement that no real simulation has run;
- exact proposed first screening command.

- [ ] **Step 9: Commit final integration evidence**

```powershell
git add tests/test_simplified_stress_v3_pipeline.py plan/iclr2027_simplified_stress_v3_implementation_log.md
git commit -m "test(evaluation): cover the simplified Stress V3 pipeline"
```

---

## Post-Implementation Real-Run Handoff

Stop after Task 11. Show the owner:

- clean commit SHA and `git status`;
- candidate case-set fingerprint;
- 720-key screening plan summary;
- selected CLI command;
- confirmation that Gym/Ollama have not run;
- expected output paths and stop-on-failure semantics.

Only after a separate explicit authorization should the first real command be
run:

```powershell
python evaluate_non_llm_baselines.py `
  --benchmark-case-set benchmarks/stress_v3/v1/candidates_240.json `
  --baselines stress_v3_observable_oracle,stress_v3_privileged_oracle,stress_v3_candidate_shortcut `
  --output-root results/stress_v3/screening_v1 `
  --resume
```

That command is the complete B1 screening run. If the owner prefers a smaller
operational canary at that point, add a normal case `--limit` invocation in a
different result root; do not change the scientific 720-row selection input or
merge canary rows into it.
