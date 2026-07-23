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
benchmark_version
target_env_id
defaults
categories
cases
```

Each Stress V3 case additionally carries:

```text
case_id
pair_id
member
category
seed
scenario_spec
predicate_spec
required_event_ids
valid_semantic_labels
runtime_case_sha256
```

The runner must split this document into capability-specific views:

- simulator view: scenario and event construction;
- evaluator view: predicate, marker, and semantic labels;
- policy view: normal observable driving context only.

The policy view must not expose valid labels, future events, hidden predicate
state, pair-member answers, or privileged oracle data.

## 5. Screening And Selection

### 5.1 Standard runner integration

The Stress V3 screening policies become named non-LLM policies:

- `stress_v3_observable_oracle`;
- `stress_v3_privileged_oracle`;
- `stress_v3_candidate_shortcut`.

The candidate shortcut policy resolves its fixed action from the case's
screening-only metadata. That metadata is never available to model policies or
ordinary behavioral baselines.

### 5.2 Pair gates

A pair is eligible only when:

1. all six screening episodes contain complete evidence;
2. independent replay is valid for every episode;
3. both oracle roles complete both pair members;
4. both oracle roles remain terminal-safe;
5. the observable oracle selects the correct intent on both members;
6. the candidate-specific shortcut does not complete and correctly solve both
   members.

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
latency, trajectory-summary, replay-validity, and error fields.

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

1. verifies manifest compatibility;
2. scans and validates completed JSONL rows;
3. quarantines a single truncated trailing line;
4. rejects corruption before the trailing line;
5. rejects duplicate episode keys;
6. skips valid completed keys;
7. restarts at the first missing key.

Failed infrastructure attempts may run again after the underlying issue is
fixed. No automatic retry occurs inside an episode.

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
6. A policy-view test proves privileged Stress V3 fields are unavailable.
7. Scientific failures persist as completed episodes.
8. Infrastructure failures persist only as diagnostics and stop the run.
9. Resume skips completed rows and safely handles one truncated trailing row.
10. Resume rejects duplicate keys, internal corruption, and manifest drift.
11. A dry plan contains exactly 3,840 unique LLM episode keys.
12. All eight conditions preserve existing `HarnessConfig` factor-isolation
    tests.
13. Offline analysis rejects missing, duplicated, wrong-hash, or replay-invalid
    data.
14. Existing Stress V2 and ordinary DiLu-Ollama commands remain compatible.
15. Unit and integration tests use mocks and do not start Gym or Ollama.

## 11. Success Criterion

The migration succeeds when a researcher can:

1. run one familiar non-LLM command to screen candidates;
2. run one selector command to produce fixed development and test JSON files;
3. run familiar DiLu-Ollama model commands with per-episode resume;
4. obtain complete paired analysis from ordinary result files;
5. understand the entire active pipeline without reading authorization,
   sealing, or campaign-ledger code.
