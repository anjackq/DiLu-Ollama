# ICLR 2027 Protocol Smoke Implementation Log

## 2026-07-20: Tasks 1-2

### Baseline

- Parent checkpoint: `27c2cd9` (`feat(runtime): add factorized scientific harness`).
- Isolated branch: `feature/iclr2027-protocol-smoke`.
- Clean-worktree baseline: `446 passed`; the ignored local `config.yaml` was generated from `config.example.yaml` for test setup only.

### Implemented

- Added canonical, self-hashed, schema-validated science/runtime/final protocol locks.
- Added explicit dependency re-verification for science lock, S1 preflight, benchmark seal, and smoke PASS artifacts.
- Added fail-closed fingerprints for prompt, config, model, transport, trace, benchmark, and test inputs.
- Added safe relative artifact references plus atomic JSONL read/write support.
- Added the frozen `iclr2027_v1` science specification with four immutable model slots, six component tests, 12 composite gates, annotation rules, and the exact 6,816-episode simulator ledger.
- Added deterministic design-only sensitivity outputs and CLI commands for `sensitivity`, `science-lock`, `runtime-lock`, `freeze`, and `verify`.

### Verification

- Targeted protocol tests: `19 passed`.
- Full repository regression: `465 passed`, with three pre-existing dependency warnings from `pygame/pkg_resources`.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- `sensitivity --dry-run` and `science-lock --dry-run`: zero files written.
- Identity/secret scan over new artifacts: no matches.

### Gates

- Completed: Tasks 1-3.
- Next: Task 4 static preflight gates and artifact schemas.
- Not authorized or executed: real S1 transport probe, Ollama inference, simulator episodes, sealed test access, or confirmatory evaluation.

## 2026-07-20: Task 3

### Implemented

- Added the immutable S0-S5 stage registry and deterministic work keys.
- Resolved exactly 148 direct calls, 176 LLM simulator episodes, and 520 non-LLM simulator episodes into 844 unique work items.
- Added canonical condition interleaving and development-only placeholder case identities; no sealed test content is embedded in the schedule.
- Added checksum-verified campaign checkpoints, versioned restart, completion resume, and retained retry-ID allocation history.
- Added `run_stress_v3_smoke.py` with dry-run and planned-only initialization paths; execution adapters remain disabled.

### Verification

- Task 3 tests: `15 passed`.
- Full dry-run schedule hash: `sha256:6f24ca97a0a8a8616a4066e960629efdcaba40be0b71c75831085484f73fb229`.
- Dry-run output root: not created.
- External Ollama client: not imported or contacted.

## 2026-07-20: Task 4

### Implemented

- Added typed S0 gate, source-state, environment-inventory, resolved-condition, and preflight records.
- Recomputed the complete eight-cell factorial design and verified 12 one-factor cube edges, eight unique config hashes, two policy-content prompt hashes, and mandatory scientific tracing.
- Reserved the four frozen model slots with canonical tags while leaving model digests and all 20 live S1 probes unresolved.
- Added redacted Python/package/OS/hardware inventory and Git revision, dirty-record, code, and test fingerprints without storing local absolute paths or environment secrets.
- Added eight fatal S0 gates for the science lock, factor isolation, hashes, trace contract, source state, environment, model requests, and zero execution.
- Added strict JSON Schemas for the gate record and all five S0 JSON artifacts, plus a source-state binding in the S0 manifest.
- Added fail-closed artifact writing: blocked bundles and existing S0 targets are rejected before destructive overwrite.
- Extended the smoke runner with a non-dry S0 path that creates the campaign checkpoint and six static artifacts only after all S0 gates pass.

### Verification

- Task 4 and smoke CLI tests: `16 passed`.
- Full repository regression: `494 passed`, with the three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- Non-dry S0 CLI test: six static artifacts, four reserved model bindings, zero model calls, zero simulator episodes.
- Identity scan: no user, desktop, dissertation, or absolute-workspace path is persisted; the absolute path string in the test suite is a rejection fixture.

### Gates

- Completed: Tasks 1-4.
- Next: Task 5 native S1 transport probes and runtime lock.
- Not authorized or executed: real S1 transport probe, Ollama inference, Gym/simulator episodes, sealed test access, or confirmatory evaluation.

## 2026-07-20: Task 5

### Implemented

- Added five typed native `/api/chat` probes per reserved model: health, explicit think mode, free output, backend-schema output, and warm latency.
- Bound every probe to its exact model tag/digest, campaign request ID, native endpoint, generation options/seed, effective think mode, stop reason, raw output, token counts, latency decomposition, attempt IDs, and error classification.
- Kept transport, generation, and strict action-contract outcomes separate; free-form output remains diagnostic, while schema rejection or unverified think mode blocks S1 without transport downgrade.
- Added a resumable per-model evidence path. Each canonical five-probe report is written before checkpoint completion, revalidated against the S0 reservation and campaign attempt history on resume, and included in the S1 manifest.
- Added passed and blocked S1 transitions. A runtime lock is generated only after four complete passing model reports; blocked evidence preserves the S0 model reservation and cannot create a runtime lock.
- Froze the live S1 environment, including Ollama, `gymnasium`, and `highway-env` versions, plus the benchmark artifact hash and runtime contract.
- Added the `--authorize-live-s1` hard gate to the smoke runner. Non-dry S1 additionally requires a passed S0 campaign, `--resume`, an existing benchmark artifact, an explicit Ollama version, and the native endpoint.
- Hardened the standalone runtime-lock CLI with duplicate-field-safe JSON reads and non-overwriting output semantics. Native endpoints containing URL credentials are rejected before evidence serialization.

### Verification

- Full repository regression: `506 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- Full S0-S1 dry run: 20 direct model work items, zero simulator episodes, zero sealed-test episodes, and no output directory created.
- Mocked runner recovery test: persisted M1 evidence was reused, only M2-M4 were executed, all 20 work keys completed, and all four reports were manifest-bound before the runtime lock was written.
- CLI authorization test: missing `--authorize-live-s1` fails before transport; no runtime lock or S1 manifest is created.

### Gates

- Completed implementation: Tasks 1-5.
- Next implementation task: Task 6 deterministic S1F fault injection.
- Still owner-gated and not executed: real S1 transport probes, Ollama inference, Gym/simulator episodes, sealed test access, or the 3,840-episode confirmatory campaign.

## 2026-07-21: Task 6

### Implemented

- Added a deterministic S1F fault-injection audit covering the exact 12-branch protocol set: strict-valid, recoverable-but-strict-rejected, invalid, empty, timeout, unavailable action, fixed-IDLE fallback, three ordered shield overrides, transport drift, and trace-write failure.
- Exercised the production scientific transport client, strict action resolver, fixed fallback policy, shield stack, runtime failure taxonomy, and typed trace-write exception through in-process fixtures. The fixtures make zero external model calls and run zero simulator episodes.
- Added immutable, self-hashed audit records with preserved attempt IDs, syntax and action-availability status, fallback/final actions, shield-stage provenance, fail-fast status, and typed error classification.
- Added deterministic non-overwriting `fault_injection_audit.csv` generation. Missing, reordered, duplicated, tampered, or failed mandatory branches block the audit.
- Added an S1F smoke-runner path that requires `--resume`, verifies the scientific lock, model preflight, and runtime-lock dependency chain, and refuses execution unless every S1 probe work item is complete.
- Kept S1F isolated from behavioral stages and left the campaign checkpoint byte-identical after the audit.

### Verification

- Task 6 tests: `4 passed`.
- Related transport, action-resolution, shield, trace, campaign, CLI, and protocol-lock regression tests: `52 passed`.
- Full repository regression: `510 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- S1F dry run: zero model calls, zero simulator episodes, zero sealed-test episodes, and no output directory created.
- The generated audit contains exactly 12 passing branches, zero external model calls, zero simulator episodes, and deterministic row-level evidence hashes.
- Transport-profile drift is blocked before identity inspection or POST; trace-write failure raises before execution and does not enter fallback handling.

### Gates

- Completed implementation: Tasks 1-6.
- Next implementation task: Task 7 S2-S4 behavioral execution and trace wiring.
- Still owner-gated and not executed: real S1 transport probes, Ollama inference, Gym/simulator episodes, sealed test access, or the 3,840-episode confirmatory campaign.
