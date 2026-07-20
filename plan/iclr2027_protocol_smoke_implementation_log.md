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
