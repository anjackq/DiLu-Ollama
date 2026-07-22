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

## 2026-07-21: Task 7

### Implemented

- Froze S2 as Qwen 0.6B/M1 over eight factorial cells and four explicit development counterfactual pairs (64 episodes), and S3 as four model slots over all eight cells and one explicit development pair (64 episodes).
- Froze S3R as 128 direct replays joined with the 64 archived S3 first-snapshot responses. The gate requires 192 unique raw responses, automated syntax status, a metadata-blinded `smoke_determinism` batch, verified 192/192 final labels, and exact syntax plus semantic agreement in all 64 request groups.
- Froze S4 as M1/M2 over endpoint conditions `c000` and `c111`, four cases, and three repeats (48 episodes). The gate recomputes 16 triplicate behavioral groups and four model/endpoint latency groups.
- Added typed immutable snapshot, episode, latency, determinism, and repeatability evidence records. Model behavior may remain invalid, passive, or unsafe without being reclassified as infrastructure failure.
- Added a production trace adapter that validates every decision trace against the scientific schema before joining the first eligible response, strict syntax status, executed action sequence, runtime error class, configuration/prompt/model/transport/trace fingerprints, decision latency, and backend load timing.
- Added a separate S3R adapter that preserves the typed direct `GenerationResult`, raw response, request identity, repeat index, and automated strict syntax status for replay evidence.
- Bound S3/S3R triplicates to the same canonical request fingerprint, model digest, generation seed, benchmark fingerprint, and code revision; equal outputs from different requests now block determinism.
- Split S4 provenance into static endpoint bindings and ordered per-decision request fingerprints. Static system-prompt/config/model/transport/trace bindings remain constant across cases, while case-specific request sequences and simulator seeds are compared only across the three repeats of the same case.
- Joined every episode by the exact `(campaign_id, episode_attempt_id)` owner and checked full structured schedule identity rather than trusting a matching `work_key` alone.
- Added fail-closed checks for missing or misordered traces, transport faults, unclassified errors, fingerprint drift, incomplete annotations, syntax/semantic disagreement, action/task disagreement, latency median CV above 0.25, and campaign-median ratios above 2.0.
- Bound every blinded annotation manifest back to the exact current response IDs and raw-response hashes before accepting labels, and checked fingerprint consistency over each complete 12-episode model/endpoint surface rather than only within individual triplicates.
- Cold starts remain in behavioral agreement and are excluded from latency analysis only when an explicit load boundary or positive backend-reported load duration exists.
- Added non-overwriting `generation_determinism.csv` and `runtime_repeatability.csv` writers and exposed the frozen denominators in the smoke runner dry-run output.
- Updated the schedule placeholders so S2 and S3 case IDs explicitly preserve pair membership. The new deterministic schedule hash is `sha256:286c053181954ea10122a9d02b1190bea3ffb31f849b2a3c476a01f5ddc13395`; no campaign using the earlier placeholder schedule has been executed.
- Added an S1-produced, non-overwriting runtime-binding bundle for all 32 model/condition cells. Every flat binding is paired with a separate authorization artifact and revalidated against the science lock, S0/S1 preflights, parent runtime protocol lock, exact model digest, condition hashes, transport contract, trace schema, benchmark fingerprint, and recorded code fingerprint before use.
- Added a deterministic public-development selection artifact. S2 now maps four predeclared coverage roles to the lexicographically first development pair in the corresponding category; S3 reuses the complete directional pair; S4 uses the A member from each of the four selected pairs. The selector validates exactly 20 public pairs/40 public cases and never reads sealed content.
- Added the plan-compatible `--development-cases` runner option while retaining `--benchmark-artifact` as a compatibility alias. A live S1 invocation must freeze or revalidate the development selection before the first transport probe.

### Verification

- Task 7 focused tests: `23 passed` across stage planning, generation determinism, and production trace adapters.
- S1 binding and development-selection tests: `7 passed`; the wider S1/CLI focused surface is `11 passed`.
- Related schedule, runner, trace, annotation, and fault-injection regression tests: `42 passed`, with the three pre-existing `pygame/pkg_resources` dependency warnings.
- Full repository regression: `618 passed`, with the same three pre-existing dependency warnings.
- Ruff, Black, and `git diff --check`: pass for the Task 7 surface.
- Behavioral dry run: 304 planned work items, 128 direct model calls, 176 LLM simulator episodes, zero non-LLM episodes, zero sealed-test episodes, and no output directory created.
- Fixture gates verify that one semantic disagreement blocks exactly one S3R group; adverse but repeatable model behavior does not trigger an infrastructure block; and high latency is never inferred to be a cold start without observed load evidence.

### Gates

- Completed implementation: Tasks 1-6; Task 7 stage contracts, evidence adapters, annotation joins, and gate computations are implemented and verified.
- Independent code review verdict: request changes. The provenance/ownership blockers were repaired; the remaining blocker is production execution dispatch.
- Resolved Task 7 prerequisites: S1 now produces per-model/per-condition authorized runtime bindings, and the public development-case selection has a deterministic frozen artifact.
- Open Task 7 blocker: the production non-dry S2-S4 stage dispatcher is not yet wired. The audit found that a public Stress V3 causal case is not yet a simulator-ready `run_episode()` case: it lacks the derived `scenario_spec` and `stress_v3.predicate` runtime payload, and simulator outcome markers are not yet emitted into `stress_v3_marker_ids`. The runner therefore continues to fail explicitly instead of executing semantically incomplete cases or returning planned-only success.
- Next implementation task: implement and validate the Stress V3 runtime-case/marker adapter, then connect the dispatcher through `load_smoke_runtime_binding()` and `build_scientific_episode_runtime()` before starting Task 8.
- Still owner-gated and not executed: real S1-S4 transport/behavioral runs, Ollama inference, Gym/simulator episodes, sealed test access, or the 3,840-episode confirmatory campaign.

### Task 7 trust-boundary hardening

- Bound the deterministic development selection to the verified public Stress V3 seal, scientific protocol lock, benchmark version, and exact public development-document hash. A self-consistent replacement assembled from non-development cases is rejected even when its own content hash is recomputed.
- Replaced the selection writer's check-then-write sequence with an exclusive create-new write, preventing concurrent overwrite of the frozen development selection.
- Froze `stress_v3_development_cases.json`, `STRESS_V3_SEAL.json`, `SCIENTIFIC_PROTOCOL_LOCK.json`, and `smoke_development_selection.json` under the campaign root. All four artifacts and their seal/science/benchmark lineage are bound into `S1_MANIFEST.json` before downstream use.
- Added a downstream S1 completion verifier. S1F now requires the passed S1 manifest, four probe reports, runtime lock, public benchmark inputs, full runtime-binding bundle, and byte-level hashes for every referenced artifact before producing a fault-injection audit. It independently rebuilds the selection from the public cases, seal, and scientific lock and loads all 32 binding/authorization pairs through the production verified loader.
- Added an exact S0-to-S1 source-state comparison before campaign resume, selection publication, or any live transport call. Changes to the commit, dirty-file bytes, code fingerprint, or test fingerprint block S1.
- Split S1 completion verification into a dedicated module so all modified production files remain below 400 lines.

### Hardened verification

- Trust-boundary focused tests: `21 passed`.
- Full repository regression: `626 passed`, with the same three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- Behavioral dry run: 324 planned work items, 148 direct model calls, 176 LLM simulator episodes, zero non-LLM episodes, zero sealed-test episodes, and no output directory created.
- No real Ollama inference, Gym/simulator episode, sealed access, or confirmatory evaluation was executed.

## 2026-07-22: Stress V3 candidate-runtime prerequisite closed

- Implemented the simulator-ready Stress V3 runtime-case compiler and
  authoritative marker/replay adapter that previously blocked production
  dispatch.
- Kept policy inputs capability-separated from simulator/evaluator contracts;
  observable and shortcut policies see only the opaque episode identity.
- Added a distinct pre-S1 candidate-validation CLI with a 720-item frozen
  schedule, independent authorization artifact, runtime-config/source binding,
  resumable private storage, and automatic independent selection closeout.
- Deferred Gym-backed imports until authorization, source, runtime, and
  private-output gates pass. Dry runs still create no root and execute no
  simulator episode.
- Verified the integrated repository with `661 passed`; three existing
  dependency deprecation warnings remain.
- This closes the software blocker for requesting the first owner-authorized
  non-LLM candidate invocation. It does not authorize or claim completion of a
  live run, S2-S4 behavioral smoke, sealed access, or any paper-facing result.

## 2026-07-22: Candidate execution gate hardened after independent review

- Repaired the pair-level adversarial-shortcut acceptance rule that otherwise
  made a valid 720-episode candidate selection impossible.
- Independent replay now verifies complete frozen event payloads and derives
  marker transitions from raw simulator state, applied events, and executed
  actions instead of trusting supplied marker IDs.
- Corrected the cut-in recovery event schedule and added replay speed evidence.
- Made closeout safe to resume after complete or partial artifact writes.
- Rebalanced category action exposure against the frozen constant-policy gate;
  no constant action is valid for more than five of the twenty category/member
  contracts.
- Disabled production final sealing until a separately authorized shortcut
  campaign supplies equivalent provenance; unbound legacy row files are no
  longer accepted.
- Verification: focused `68 passed`; full repository `670 passed`; Ruff,
  Black, `compileall`, and `git diff --check` pass.
- No real model call or simulator episode was run. The next live operation is
  still an explicit owner-authorized candidate invocation, not S2-S4 or the
  1,560-episode shortcut matrix.

## 2026-07-22: Pre-S1 candidate canary boundary

- Added a required invocation-level episode cap to the separate pre-S1
  candidate workflow. The first intended canary is one episode and the second
  is the next five, covering one causal pair across A/B and three policy roles.
- Bound each invocation to authorization, source state, runtime binding,
  schedule, completed prefix, and exact ordered work IDs before any Gym-backed
  import or execution.
- Added append-only invocation intent/completion artifacts and schema-v2
  episode artifacts with independently recomputed verified outcomes.
- Recovery after a crash preserves the original invocation budget and work
  set; malformed evidence and provenance drift cannot enter the completed
  ledger.
- Updated the protocol order: 720 candidate episodes precede immutable
  selection; the separately authorized 1,560-episode shortcut campaign must
  complete before final sealing and S1-S5 progression.
- Verification before independent review: canary-focused `41 passed`, complete
  Stress V3 plus non-LLM regression `164 passed`, and full repository
  regression `695 passed`. Scoped static checks pass; repository-wide Ruff and
  Black retain unrelated legacy debt.
- No live authorization, Gym/simulator episode, model request, benchmark
  selection, shortcut result, final seal, or paper-facing evidence was
  produced.

## 2026-07-22: Pre-S1 candidate canary safety review closed

- Independent review first identified five P1 safety gaps; all were repaired
  with Gym-free cap preflight, at-most-once attempt claims, exclusive artifact
  creation, frozen runtime lineage validation, and full invocation provenance.
- A reviewer-generated post-open artifact rewrite also fails closed after
  adding reconciliation and verified reads at every evidence-consumption
  boundary.
- Final reviewer verdict: `Approve`, with no remaining P0/P1.
- Final checks: focused `53 passed`, Stress V3/non-LLM `171 passed`, and full
  repository `702 passed`; three existing dependency warnings remain.
- Scoped Ruff, Black, `compileall`, and diff checks pass; repository-wide
  lint/format checks still report unrelated debt (`61` Ruff, `50` Black).
- The patch remains execution-neutral: no authorization, Gym episode, Ollama
  call, sealed access, benchmark selection, or paper-facing result exists.
