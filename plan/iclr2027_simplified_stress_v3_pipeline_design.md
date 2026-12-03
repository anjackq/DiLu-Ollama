# ICLR 2027 Simplified Stress V3 Simulation Pipeline Design

## Status

- Date: 2026-07-23
- Target: ICLR 2027 DiLu-Ollama evaluation
- Decision: approved in discussion
- Selected options: B1 + D1 + E1 + R1
- Scope: pipeline design only; no Gym or Ollama execution is authorized

## 1. Goal

Run Stress V3 in the same operational style as existing DiLu-Ollama
benchmarks:

```text
benchmark JSON -> standard runner -> episode rows -> offline analysis
```

The design retains one offline non-LLM screening pass to establish that the
selected cases are solvable and resist their candidate-specific shortcut. It
removes campaign authorization, invocation ledgers, private sealing, and the
separate shortcut campaign from the active simulation path.

The scientific boundary remains unchanged: Stress V3 supports paired,
failure-aware evaluation of local language-model driver agents. It does not
establish general autonomous-driving competence.

## 2. Frozen Decisions

### 2.1 B1: one offline screening run

- Generate 120 candidate pairs, or 240 cases.
- Run three non-LLM screening roles on every case:
  - observable oracle;
  - privileged oracle;
  - candidate-specific adversarial shortcut.
- Total screening budget: `3 x 240 = 720` simulator episodes.
- Use the standard non-LLM baseline runner and standard result layout.
- Selection is an offline analysis step, not a live campaign state machine.

### 2.2 D1: ordinary development and test files

The selector exports:

- `20 pairs / 40 cases` for development and smoke debugging;
- `60 pairs / 120 cases` for the formal test benchmark.

The files are ordinary versioned JSON artifacts. They are not encrypted or
sealed. Formal paper claims use only the 120 test cases.

### 2.3 E1: existing DiLu-Ollama entry points

The only simulation entry points are:

- `evaluate_non_llm_baselines.py`;
- `evaluate_models_ollama.py`.

Stress V3 support is added to those runners instead of creating a separate
campaign runner.

### 2.4 R1: simple per-episode resume

- Persist each completed episode to `episodes.jsonl`.
- Resume by the exact episode key.
- Record infrastructure faults separately in `failures.jsonl`.
- Do not use authorization, invocation, attempt, claim, or completion ledgers.
- Support one writer per output root; concurrent writers fail immediately.

## 3. Architecture

### 3.1 Phase A: build the benchmark once

```text
generate candidates
       |
       v
candidates_240.json
       |
       v
evaluate_non_llm_baselines.py
observable oracle + privileged oracle + candidate shortcut
       |
       v
screening/episodes.jsonl  [720 completed rows]
       |
       v
select_stress_v3_cases.py
       |
       +-- stress_v3_dev_40.json
       +-- stress_v3_test_120.json
       +-- selection_report.json
       +-- rejected_pairs.json
       +-- manifest.json
```

### 3.2 Phase B: run ordinary evaluations

Non-LLM behavioral references and the four-model factorial use the same test
case file and the same environment/runtime adapter.

```text
stress_v3_test_120.json
       |
       +-- evaluate_non_llm_baselines.py
       |
       +-- evaluate_models_ollama.py
                    |
                    +-- c000 ... c111
                    |
                    +-- episodes.jsonl
                    +-- failures.jsonl
                    +-- summaries/
```

The main LLM design remains:

```text
4 models x 8 HarnessConfig conditions x 120 test cases = 3,840 episodes
```

### 3.3 Phase C: analyze offline

An offline analyzer checks coverage, hashes, paired membership, replay
validity, and endpoint definitions before producing effect and diagnostic
tables. It does not launch, resume, or authorize simulation.

## 4. Benchmark Data Contract

The generated development and test files use the standard benchmark case-set
envelope:

```text
benchmark_name
version
description
target_env_id
scenario_family
defaults
categories
cases
```

Each case uses the exact fields retained by `load_benchmark_case_set()`:

```text
case_id
category
instruction
seed
time_limit_sec
success_criteria
env_overrides
tags
difficulty
case_group
scenario_spec
stress_v3
```

Stress V3 metadata is nested under `case["stress_v3"]`, matching the existing
runtime compiler:

```text
artifact_type
schema_version
adapter_version
pair_id
template_id
member
decision_snapshot_key
valid_action_ids
valid_semantic_labels
evidence_contract
predicate
```

The benchmark `manifest.json` contains a case-lineage index with `case_id`,
`pair_id`, `member`, source-pair fingerprint, and `runtime_case_sha256`.
Runtime-case hashes are computed from the normalized case payload after a
loader round trip; a self-referential hash is not inserted into the case.

The runner must split this document into capability-specific views:

- simulator view: scenario and event construction;
- evaluator view: predicate, marker, and semantic labels;
- policy view: normal observable driving context only.

The policy view must not expose valid labels, future events, hidden predicate
state, pair-member answers, or privileged oracle data.

The loader contract is part of the benchmark version. A generated case set
must survive `write -> load_benchmark_case_set -> canonical write` without
losing or changing `scenario_spec`, nested `stress_v3`, pair ownership, or
case lineage.

## 5. Screening And Selection

### 5.1 Standard runner integration

The Stress V3 screening policies become named non-LLM policies:

- `stress_v3_observable_oracle`;
- `stress_v3_privileged_oracle`;
- `stress_v3_candidate_shortcut`.

The candidate shortcut policy resolves its fixed action from the case's
screening-only metadata through a typed `StressV3ScreeningCapability`. It is
not added to `PolicyCaseView` and the generic baseline policy never receives
the full case.

The capability contains only:

```text
case_id
policy_role
fixed_action_id          # shortcut only
privileged_plan          # privileged oracle only
```

The runner may construct it only for the three named screening policies.
Observable oracles receive the opaque policy view plus live observations;
privileged oracles receive their typed plan; candidate shortcuts receive only
their fixed action. Model policies and ordinary baselines cannot request or
inspect this capability.

### 5.2 Pair gates

A pair is eligible only when:

1. all six screening episodes contain complete evidence;
2. independent replay is valid for every episode;
3. both oracle roles complete both pair members;
4. both oracle roles remain terminal-safe;
5. the observable oracle selects the correct intent on both members;
6. the candidate-specific shortcut satisfies both rejection conjuncts:

   ```text
   candidate_shortcut_rejected =
       (not all(shortcut.completed for A and B))
       and
       (not all(shortcut.intent_correct for A and B))
   ```

   Thus at least one member must be incomplete and at least one member must
   have incorrect intent. This exactly preserves the current frozen gate; it
   is stricter than negating one combined "complete and correct" expression.

Scientific negative outcomes remain data. Missing trace, invalid replay, or a
simulator exception is an infrastructure failure and blocks selection.

### 5.3 Deterministic quotas

For each of ten categories, select:

- two development pairs;
- six test pairs.

Selection order follows the frozen candidate coverage-role order. The selector
does not rank candidates by a tunable scalar score.

Development and test must have disjoint case IDs, pair IDs, scenario seeds,
and parameter hashes.

## 6. Simulation CLI

### 6.1 Screening

```powershell
python evaluate_non_llm_baselines.py `
  --benchmark-case-set benchmarks/stress_v3/v1/candidates_240.json `
  --baselines stress_v3_observable_oracle,stress_v3_privileged_oracle,stress_v3_candidate_shortcut `
  --output-root results/stress_v3/screening_v1 `
  --resume
```

### 6.2 Selection

```powershell
python scripts/select_stress_v3_cases.py `
  --episodes results/stress_v3/screening_v1/episodes.jsonl `
  --output-root benchmarks/stress_v3/v1
```

### 6.3 Development smoke

```powershell
python evaluate_models_ollama.py `
  --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_dev_40.json `
  --models qwen3:0.6b `
  --harness-conditions c000,c111 `
  --limit 4 `
  --resume
```

### 6.4 Formal factorial

```powershell
python evaluate_models_ollama.py `
  --benchmark-case-set benchmarks/stress_v3/v1/stress_v3_test_120.json `
  --models qwen3:0.6b llama3.2:1b llama3.2:3b qwen3:8b `
  --harness-conditions all `
  --results-root results/stress_v3/main_v1 `
  --resume `
  --quiet
```

`--harness-conditions all` resolves the existing eight immutable conditions
`c000` through `c111`. A comma-separated subset supports smoke and debugging.

## 7. Runtime Output Contract

Each run root contains:

```text
run_manifest.json
episodes.jsonl
failures.jsonl
summaries/
analysis/
```

### 7.1 Run manifest

`run_manifest.json` records:

- benchmark path and content hash;
- requested models and resolved model identities;
- requested conditions and condition hashes;
- runtime configuration hash;
- code revision and dirty-state indicator;
- expected episode count;
- output schema version.

These fields are reproducibility metadata and resume guards. They are not
authorization gates.

### 7.2 Episode key

The unique key is:

```text
model_or_baseline + condition_id + case_id + seed
```

Each completed row includes task, safety, intent, output-contract, fallback,
latency, replay-validity, and error fields. A Stress V3 completed row also
requires the full canonical evidence payload:

```text
stress_v3_trajectory.trace
stress_v3_trajectory.replay_steps
runtime_case_sha256
source_pair_fingerprint
predicate_spec_sha256
first_eligible_snapshot
raw_model_response
proposed_action_id
fallback_modified_action_id
executed_action_id
```

`replay_steps` retain step index, ego lane/x/speed, tracked-vehicle positions,
applied events, derived markers, executed action, completion report, crash,
and terminal-safety state. The selector and analyzer load the benchmark,
reconstruct the typed predicate/replay specification, verify its hash, and
independently recompute replay validity and outcomes. They never trust a
producer-supplied validity boolean.

### 7.3 Failure semantics

Scientific failures are completed results:

- passive stop or refusal;
- wrong maneuver;
- malformed model response;
- fallback execution;
- unsafe action or collision;
- missed task completion.

Infrastructure failures are not completed results:

- Gym or environment exception;
- unavailable Ollama transport;
- missing or malformed trace;
- failed replay construction;
- persistence failure.

Infrastructure failures append a diagnostic row to `failures.jsonl`, stop the
run, and return a non-zero exit code.

### 7.4 Resume behavior

On `--resume`, the runner:

1. rejects an existing non-empty output root unless `--resume` is present;
2. acquires one exclusive run-root lock for the process lifetime;
3. verifies manifest compatibility;
4. resolves any durable append intent at its recorded byte offset;
5. scans and validates completed JSONL rows;
6. rejects corruption before the trailing line;
7. rejects duplicate episode keys;
8. skips valid completed keys;
9. restarts at the first missing key.

Each canonical JSON line is committed with a transient append-intent record,
exclusive file lock, flush, and `fsync`. If a crash makes the commit
ambiguous, resume compares the expected offset and row hash:

- a complete matching row commits and clears the intent;
- an absent or truncated final row rolls back to the expected offset;
- any other byte pattern is corruption and fails closed.

The append intent is storage recovery metadata, not an invocation or
scientific provenance ledger. A live run-root lock blocks a second writer.
`--resume` may reclaim a stale lock only when its recorded process is no
longer alive and the manifest still matches.

Failed infrastructure attempts may run again after the underlying issue is
fixed. No automatic retry occurs inside an episode.

For the simplified standard-runner path, every one of the eight
`HarnessConfig` cells is bound to an evaluation retry policy with
`max_transport_unavailable_retries=0`, zero cooldown, and all retry flags
disabled. Condition IDs `c000` through `c111` remain unchanged, but the full
condition/config hashes include this zero-retry policy. The historical
scientific-campaign client's one pre-accept retry is not used by this active
evaluation path.

## 8. Analysis Contract

The analyzer must fail when it sees:

- benchmark or condition hash drift;
- duplicate episode keys;
- missing members of a counterfactual pair;
- incomplete model-condition coverage;
- invalid replay evidence;
- infrastructure failures presented as completed outcomes.

For the formal factorial, complete coverage is exactly 3,840 unique LLM
episodes. Non-LLM results are analyzed separately and do not alter that
denominator.

The main outputs are:

- coverage report;
- model-specific paired effects;
- category-macro task and safety metrics;
- strict-format, fallback, and latency diagnostics;
- baseline comparisons;
- rejected/missing episode report.

## 9. Migration Boundary

### 9.1 Retain

- Stress V3 candidate generator;
- runtime-case compiler;
- marker and predicate logic;
- policy-view capability separation;
- independent replay validation;
- `HarnessConfig` and eight condition definitions;
- paired statistical analysis;
- standard model and non-LLM runners.

### 9.2 Replace in the active path

- `run_stress_v3_validation.py`;
- `CandidateCampaignStore`;
- invocation and attempt artifacts;
- authorization preparation and verification;
- candidate finalization chain;
- private sealing and sealed-access workflow;
- 1,560-episode shortcut campaign.

The old modules remain deprecated reference code during migration. They may be
deleted only after equivalence tests show that the new screening selector
reproduces the intended pair gates and quotas.

### 9.3 Explicit non-goals

- no new campaign orchestrator;
- no hidden "run all pending" authorization system;
- no per-episode provenance ledger beyond the standard episode row;
- no encrypted or private benchmark store;
- no simulation during implementation and unit-test work;
- no change to the approved 3,840-episode factorial.

## 10. Acceptance Tests

1. The standard baseline runner produces 720 unique screening rows.
2. The selector requires complete 720-row coverage.
3. Selection deterministically produces 20 development and 60 test pairs.
4. Each category contains two development and six test pairs.
5. Development and test identities, seeds, and parameter hashes are disjoint.
6. Loader round-trip tests preserve nested Stress V3 metadata and reproduce
   every case and benchmark hash.
7. Capability tests prove model/ordinary policies cannot access screening
   data and each screening role receives only its declared typed capability.
8. A full shortcut-gate truth table matches the frozen Boolean expression.
9. On identical mocked screening inputs, old and new selectors return exactly
   the same audits, selected IDs, and rejection reasons.
10. Completed rows contain full trace and replay steps; tampering with events,
    markers, actions, lineage, or predicate hash fails independent replay.
11. Scientific failures persist as completed episodes.
12. Infrastructure failures persist only as diagnostics and stop the run.
13. A non-resume run rejects an existing non-empty output root.
14. A live run-root lock blocks a concurrent writer.
15. Resume skips completed rows and resolves complete, absent, and truncated
    append-intent states without accepting ambiguous bytes.
16. Resume rejects duplicate keys, internal corruption, and manifest drift.
17. A dry plan contains exactly 3,840 unique LLM episode keys.
18. All eight conditions preserve existing `HarnessConfig` factor-isolation
    tests.
19. Offline analysis rejects missing, duplicated, wrong-hash, or replay-invalid
    data.
20. Existing Stress V2 and ordinary DiLu-Ollama commands remain compatible.
21. Unit and integration tests use mocks and do not start Gym or Ollama.

## 11. Success Criterion

The migration succeeds when a researcher can:

1. run one familiar non-LLM command to screen candidates;
2. run one selector command to produce fixed development and test JSON files;
3. run familiar DiLu-Ollama model commands with per-episode resume;
4. obtain complete paired analysis from ordinary result files;
5. understand the entire active pipeline without reading authorization,
   sealing, or campaign-ledger code.
