# ICLR 2027 Stress V3 Implementation Log

## 2026-07-21: Task 1

### Dependency Correction

- Restored the milestone order from `iclr2027_phase6_implementation_index.md`: the Stress V3 benchmark package must exist before S2-S4 behavioral smoke wiring can be implemented or executed.
- Continued in the isolated `feature/iclr2027-protocol-smoke` worktree because no separate or interrupted Stress V3 branch existed.
- No candidate generation, sealed-case access, model inference, or simulator execution was performed.

### Implemented

- Added frozen `IntentLabel`, `DecisionWindow`, `DecisionSnapshotKey`, `CounterfactualCase`, and `CounterfactualPair` contracts under `dilu.runtime.stress_v3`.
- Added strict A/B ownership, shared snapshot/hash binding, distinct intervention values, disjoint valid action/semantic sets, and exact single-intervention scenario-diff validation.
- Added canonical pair serialization, self-verifying pair fingerprints, deterministic benchmark-bundle fingerprints, and duplicate pair/case rejection.
- Added a Draft 2020-12 public pair schema with exact required fields and `additionalProperties: false` at every claim-bearing object boundary.
- Made `jsonschema>=4.21,<5` an explicit direct dependency.

### Verification

- Task 1 schema tests: `5 passed`.
- Full repository regression: `515 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Public JSON Schema meta-validation and Python/JSON structural parity: pass.
- Ruff, Black, `compileall`, JSON parsing, file-size policy, and `git diff --check`: pass.

### Gates

- Completed Stress V3 implementation: Task 1.
- Next prerequisite: Task 2 canonical observable snapshots and single-intervention audit.
- Behavioral smoke Task 7 remains deferred until Stress V3 Tasks 1-8 and the required integration surfaces exist.

## 2026-07-21: Task 2

### Implemented

- Added immutable canonical observable snapshots containing only decision-time ego/traffic kinematics and stable track IDs.
- Excluded future events, scenario roles, endpoint predicates, target labels, and other evaluator-only metadata from the observable snapshot API.
- Added deterministic nuisance-state and shared-prefix hashes, with explicit intervention-path removal and fail-closed unknown-path handling.
- Added ID-keyed canonical scenario diffs so vehicle/event input order does not create false differences while every nested physical or event change remains visible.
- Added opt-in `require_explicit_ids` normalization for Stress V3 vehicle/event identity stability without changing legacy Stress V2 defaults.
- Tested mirrored directional changes separately from nuisance drift; an undeclared speed change remains visible as both actual- and normalized-target-speed drift.

### Verification

- Task 2 snapshot tests: `5 passed`.
- Snapshot plus legacy task-benchmark compatibility tests: `56 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Full repository regression: `520 passed`, with the same three pre-existing dependency warnings.
- Ruff, Black, `compileall`, file-size policy, and `git diff --check`: pass.

### Gates

- Completed Stress V3 implementation: Tasks 1-2.
- Next prerequisite: Task 3 deterministic 240-case candidate generator and category contract registry.
- No candidate artifact, simulator episode, model call, or sealed content was generated or accessed.

## 2026-07-21: Task 3

### Implemented

- Added an immutable 10-row `CATEGORY_CONTRACTS` registry spanning the six approved transform families and retaining valid action/semantic contrasts, required event IDs, target identities, closed-loop evidence, endpoint predicates, and one adversarial shortcut policy per category.
- Added the exact frozen candidate role order: two development, two held-out nuisance, two mirrored, two held-out event-composition, and one same-partition reserve for each coverage role.
- Added deterministic expansion to 120 counterfactual pairs and 240 candidate cases with unique pair seeds, shared A/B nuisance and prefix hashes, explicit coverage partitions, and one declared intervention field per pair.
- Added global and per-directional-category left/right target balancing checks and fail-closed category/action/semantic contract validation.
- Added canonical byte generation with explicit generator version/master seed and a self-verifying benchmark fingerprint.
- Added a non-overwriting `--write` CLI and a read-only `--check` mode that performs two independent in-memory regenerations before optional byte comparison.

### Verification

- Task 3 generator tests: `7 passed`.
- Combined Stress V3 Tasks 1-3 tests: `17 passed`.
- Full repository regression: `527 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, file-size policy, and `git diff --check`: pass.
- Read-only CLI check: 120 pairs, 240 cases, 488,455 canonical bytes, and no output path created.
- Candidate fingerprint: `sha256:6c068756721246021e66cb01c82243e2c33a97be5f88db1b350ef59767fbc3b1`.
- Candidate byte scan found no local user, Desktop, or dissertation path tokens.

### Gates

- Completed Stress V3 implementation: Tasks 1-3.
- Next prerequisite: Task 4 corrected temporal and directional predicates.
- Candidate generation is design-only evidence; no candidate has passed simulator solvability or benchmark acceptance.

## 2026-07-21: Task 4

### Implemented

- Added an immutable `TemporalEvidenceLedger` and typed per-step evidence for executed lane transitions, named-vehicle passes, exact applied event IDs, ordered recovery markers, progress, action stages, fallback, shield override, and crash state.
- Added fail-closed Stress V3 predicate specifications with validated maneuver windows, unique required IDs, strict four-marker recovery contracts, and nonnegative progress/pass margins.
- Required actual target-lane transitions, the named lead-vehicle ID, inclusive opportunity-window execution, exact event identifiers, and strict `hazard < response < clear < recovery` ordering for completion.
- Defined passive-trap escape only from observed executed transitions or measured progress; proposed, parsed, fallback-replaced, and shield-overridden actions cannot independently satisfy the predicate.
- Added a compatibility evaluator that derives causal evidence from observed simulator state and runner-shaped shield/fallback metadata without changing Stress V1/V2 evaluation.
- Routed only cases carrying the explicit `stress_v3_case_v1` artifact marker to the new evaluator.
- Preserved complete nested Stress V3 pair/snapshot/predicate metadata through case loading and benchmark fingerprinting.
- Corrected incomplete normal episodes to report `task_not_completed` rather than the normal loop stop label.

### Verification

- Task 4 predicate tests: `11 passed`.
- Predicate plus legacy task-benchmark compatibility tests: `62 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Full repository regression: `538 passed`, with the same three pre-existing dependency warnings.
- Required protocol test names `test_opposite_direction_cannot_complete`, `test_recovery_cannot_precede_hazard_event`, and `test_passive_trap_uses_executed_transition` are present.
- Ruff, Black, new-module file-size policy, and `git diff --check`: pass.

### Gates

- Completed Stress V3 implementation: Tasks 1-4.
- Next prerequisite: Task 5 observable and privileged oracles.
- No model call, simulator episode, candidate acceptance, or sealed-case access was performed.

## 2026-07-21: Task 5

### Implemented

- Added a deterministic `ObservableStateOracle` whose public decision API accepts only a canonical observable snapshot and no case metadata, category, success criteria, endpoint predicate, or future-event argument.
- Added exact top-level and nested snapshot validation; unexpected fields, malformed physical state, duplicate track IDs, and inconsistent absolute/relative coordinates fail closed.
- Implemented observable decisions from current ego/traffic kinematics only: emergency gap/TTC response, safe adjacent-lane openings, bounded acceleration under clear headway, and stable hold behavior.
- Added explicit frozen oracle configuration, seed-bound deterministic tie breaking, config-derived policy IDs, and typed action/semantic decisions.
- Added a separate `PrivilegedEventOracle` that accepts a typed, strictly ordered future-event plan and emits a complete reference trajectory for validation only.
- Made `competing_agent=False` a frozen non-init invariant for all oracle metadata and privileged reference plans; privileged outputs are tagged `reference_trajectory_only`.
- Covered all ten category contracts, all six transform families, both A/B semantic sets, and mirrored left/right decisions with observable-only fixtures.

### Verification

- Task 5 oracle tests: `7 passed`.
- Combined Stress V3 Tasks 1-5 tests: `35 passed`.
- Full repository regression after the metadata-invariant refinement: `545 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Required protocol test `test_every_case_has_oracle_solution` is present.
- Ruff, Black, new-module file-size policy, and direct-import checks: pass.

### Gates

- Completed Stress V3 implementation: Tasks 1-5.
- Next prerequisite: Task 6 independent replay and label validators.
- Oracle fixtures establish code-path behavior only; no simulator solvability claim or benchmark acceptance claim is authorized yet.

## 2026-07-21: Task 6

### Implemented

- Added an independent typed replay checker that consumes only a frozen validation specification plus trajectory/event records; it has no import or call path to the benchmark evaluator.
- Recomputed target-lane transitions from observed lane states, named-target passes from stable vehicle IDs and positions, inclusive decision windows, exact required event IDs, and strict recovery-marker ordering.
- Added causal rejection for wrong-direction transitions, target passes before the required transition, premature reported success, missing target identity, missing events, and unsafe/crashed terminal state.
- Added an independent snapshot-label checker that canonicalizes traffic by `track_id`, requires exactly one declared observable intervention path, rejects nuisance drift, and enforces non-overlapping concrete semantic sets.
- Exposed separate per-member intent correctness and the frozen paired endpoint `intent_pair_correct`, which is one only when the pair structure and both oracle labels are valid.
- Added mutation tests for corrupt target identity, swapped direction, out-of-window maneuver, reordered recovery evidence, premature success, unsafe terminal state, nuisance drift, and tampered label sets.

### Verification

- Task 6 validation tests: `5 passed`.
- Predicate/oracle/independent-validation tests: `23 passed`.
- Full repository regression: `550 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Source scan confirms `replay_validator.py` contains no benchmark-evaluator or predicates-module dependency.
- Ruff, Black, `compileall`, new-module file-size policy, and `git diff --check`: pass.

### Gates

- Completed Stress V3 implementation: Tasks 1-6.
- Next prerequisite: Task 7 candidate validation and shortcut matrix implementation.
- Task 7 code may use synthetic/unit fixtures, but real candidate simulation remains blocked until the verified science lock and explicit behavioral-run authorization are present.

## 2026-07-21: Task 7

### Implemented

- Added a deterministic 720-episode candidate-validation schedule covering the observable oracle, privileged reference oracle, and the category-declared adversarial shortcut for all 240 candidate cases.
- Added a structural oracle policy adapter for the existing non-LLM runner. Observable decisions are reconstructed only from current ego/traffic state with stable benchmark track IDs; privileged reference plans retain an explicit future-event marker and remain non-competing validation references.
- Added an opt-in protocol evidence adapter that records every proposed and executed action, the explicit shield mode, and complete canonical event payloads. Missing, duplicated, reordered, or mismatched event evidence fails closed.
- Added the frozen seven-gate candidate audit, including evidence, independent replay, both oracle completion checks, paired observable intent correctness, candidate-shortcut rejection, and oracle terminal safety.
- Added deterministic same-partition selection: the first two passing candidates are selected from each development, held-out nuisance, mirrored, and held-out event group; only the frozen same-partition reserve can replace a failed primary.
- Retained all 120 candidate-pair audits with selected, rejected, and unused-passing-reserve status. A partition with fewer than two passing candidates invalidates the benchmark version.
- Enforced observable-oracle completion of at least 95% overall and 85% within every category across the complete candidate validation ledger.
- Added the exact 1,560-episode provisional-test shortcut schedule: five fixed actions in both shield modes plus seeded random, observation-only rule, and IDM/MOBIL diagnostics over 120 cases.
- Enforced the fixed-policy gates: zero paired intent correctness, no completion of both pair members, at most 25% completion overall, and at most 50% completion within category.
- Bound every shortcut policy to the same frozen 120-case ledger and 80-pair pre-matrix selection. Any missing episode, policy/case drift, or fixed-policy failure invalidates the full matrix without pair replacement.
- Extended `evaluate_non_llm_baselines.run_baseline_episode()` with optional Stress V3 oracle-policy typing and protocol-trace injection while preserving all legacy callers and default output behavior.

### Verification

- Task 7 shortcut and protocol-adapter tests: `13 passed`.
- Combined Stress V3 Tasks 1-7 plus in-memory non-LLM policy regressions: `59 passed`, with three pre-existing `pygame/pkg_resources` dependency warnings.
- Ruff, `compileall`, new-module/test file-size policy, and `git diff --check`: pass.
- Synthetic mutation checks reject same-partition reserve exhaustion, observable category-threshold failure, incomplete event evidence, cross-policy case-ledger drift, missing matrix outcomes, paired shortcut completion, paired shortcut intent correctness, and overall fixed-policy completion above 25%.

### Gates

- Completed Stress V3 implementation: Tasks 1-7.
- Next prerequisite: Task 8 development/test split, redacted validation summary, and tamper-evident seal implementation.
- No Ollama call, Gym/simulator episode, candidate acceptance, sealed-case access, 720-episode candidate run, or 1,560-episode shortcut matrix was executed. The new tests establish protocol behavior only and are not scientific evidence.

## 2026-07-21: Task 8

### Implemented

- Added a deterministic sealing boundary that first verifies the scientific
  protocol lock and exact regenerated 120-pair candidate bundle, then applies
  the frozen same-partition selection to produce 20 development and 60 sealed
  pairs.
- Replaced trust in supplied candidate and shortcut pass flags with strict raw
  evidence recomputation. The seal now joins each claimed row to its scheduled
  case/policy, checks proposed and executed actions, complete event records,
  raw lane/position replay states, decision windows, required actions/events,
  target transitions/passes, terminal safety, and fixed-policy identity before
  accepting the summary row.
- Applied independent recomputation to both the 720 candidate-validation rows
  and all 1,560 shortcut-matrix rows. Altering a claimed completion/intent flag,
  raw replay action, fixed-policy action, event ledger, schedule ownership, or
  execution mode fails closed.
- Added role-separated private, aggregate-audit, and public outputs. Candidate
  trajectories/outcomes, shortcut trajectories/outcomes, rejection rows, and
  the 120 sealed cases remain in the ignored private root; the public surface
  contains only 40 development cases plus hashes, counts, category quotas,
  aggregate rejection counts, checker hashes, and access policy.
- Added a strict public seal schema, deterministic non-overwriting writes,
  private-root `git check-ignore` enforcement, private-content tamper checks,
  and exact development/sealed seed and parameter disjointness checks.
- Added authorized sealed-case opening that verifies the content-hiding seal,
  self-verifying `PROTOCOL_FROZEN.json`, benchmark-seal binding, and science-lock
  binding. It durably appends a hash-chained access intent before reading any
  private case bytes and rejects an unresolved or tampered access log.
- Added deterministic reviewer packaging with an explicit development/schema/
  documentation allowlist. The scanner rejects private case/pair IDs,
  per-case hashes, snapshot IDs, private parameter key/value combinations,
  identity paths, and any artifact whose archive path falls outside the public
  allowlist.
- Added seal and reviewer-package CLIs. `--verify` regenerates the frozen
  candidate set, independently recomputes both validation ledgers, rebuilds all
  private/audit/public documents, and compares exact stored content rather than
  accepting stored pass flags.

### Verification

- Task 8 sealing, opening, reviewer-packaging, CLI, and independent replay
  tests: `23 passed`.
- Combined Stress V3 plus legacy task/non-LLM benchmark regressions:
  `137 passed`, with the three pre-existing `pygame/pkg_resources` warnings.
- Full repository regression: `581 passed`, with the same three pre-existing
  dependency warnings.
- Real-bundle reviewer-package scan: pass; private-token scanning no longer
  produces false positives from ordinary one-digit parameter values.
- Ruff, Black, JSON-schema parsing, `compileall`, file-size policy,
  `git diff --check`, and private-root `git check-ignore`: pass.

### Gates

- Completed Stress V3 implementation: Tasks 1-8.
- Next prerequisite: Task 9 blinded intent annotation surface, followed by the
  Task 10 tiny synthetic end-to-end pipeline.
- No benchmark candidate file, public seal, reviewer package, or private sealed
  research artifact was generated outside pytest temporary directories.
- No Ollama call, Gym/simulator episode, candidate acceptance, sealed-case
  research access, 720-episode candidate run, or 1,560-episode shortcut matrix
  was executed. The `581 passed` result validates software behavior only and is
  not scientific benchmark evidence.

## 2026-07-21: Task 9

### Implemented

- Added a purpose-bound blinded intent-annotation workflow for the frozen
  `main_endpoint`, `smoke_determinism`, and `smoke_repeatability` surfaces.
  Export accepts only explicitly marked first-eligible snapshot responses and
  emits keyed pseudorandom annotation IDs plus raw response text.
- Restricted every public annotation row to the annotation ID, raw response,
  schema marker, and immutable batch hash. Model, prompt profile, case,
  condition, outcome, score, replicate, source response ID, and purpose remain
  absent from the annotator-facing JSONL.
- Added a separately stored `.private` manifest that binds the blinded IDs to
  source response IDs, raw-response hashes, purpose, and batch hash. Public and
  private files are written with non-overwriting exclusive creation.
- Added strict ingestion for two complete independent annotator files and a
  separate adjudicator file covering exactly the disagreement set. Annotator
  and adjudicator identities must be distinct and remain bound into the final
  label hash.
- Frozen the seven-label vocabulary: `LEFT`, `IDLE`, `RIGHT`, `FASTER`,
  `SLOWER`, `AMBIGUOUS`, and `NONE`. Semantic intent remains independent from
  strict response syntax; `AMBIGUOUS` and `NONE` never count as correct intent.
- Added pre-adjudication raw agreement and nominal Cohen's kappa. When expected
  agreement is one, the workflow emits the frozen `NA_DEGENERATE` value rather
  than a numeric kappa.
- Added independent final-label verification that recomputes batch, manifest,
  source, label, role, ordering, and final-output hashes. Purpose-default gates
  require exact coverage of 3,840, 192, and 48 labels before main H1/H2, S3R,
  and S4 analysis respectively.
- Added exact `export`, `ingest`, and `verify` CLI subcommands, a Draft 2020-12
  schema, strict JSONL duplicate/non-finite rejection, and package-level API
  exports.

### Verification

- Task 9 unit and CLI tests: `8 passed`.
- Combined Stress V3 Tasks 1-9 tests: `79 passed`, with the three pre-existing
  `pygame/pkg_resources` dependency warnings.
- Full repository regression: `589 passed`, with the same three pre-existing
  dependency warnings.
- Ruff, Black, JSON-schema validation, `compileall`, new-file size policy, and
  `git diff --check`: pass.
- Mutation checks reject wrong-purpose manifests, batch drift, final-label
  tampering, invalid vocabulary, duplicate source IDs, non-first snapshots,
  incomplete annotator coverage, incomplete adjudication, and reused role
  identities.

### Gates

- Completed Stress V3 implementation: Tasks 1-9.
- Next prerequisite: Task 10 tiny synthetic end-to-end pipeline and deterministic
  bundle regeneration test.
- No real annotation batch, annotator submission, coverage verdict, benchmark
  candidate file, public seal, reviewer package, or private sealed research
  artifact was generated outside pytest temporary directories.
- No Ollama call, Gym/simulator episode, candidate acceptance, sealed-case
  research access, or confirmatory analysis was executed. The annotation tests
  validate workflow behavior only and are not scientific annotation evidence.

## 2026-07-21: Task 10

### Implemented

- Added a tiny deterministic two-category pipeline fixture with four candidate
  pairs and eight cases. It round-trips typed pair documents through the frozen
  Draft 2020-12 schema and verifies canonical intervention-only snapshot diffs.
- Added derived predicate and independent replay checks for a representative
  lane-change case, including action, target identity, event, decision-window,
  pass, completion, and terminal-safety evidence.
- Connected the tiny mechanics surface to the full synthetic validation trust
  boundary. The same test verifies 720 candidate-validation trajectories, both
  observable and privileged oracle roles, all 120 seven-gate pair audits, the
  rejection ledger, 1,560 shortcut diagnostics, the 20/60 development/sealed
  split, and the public/private seal.
- Added a deterministic eight-response blinded-annotation round trip with
  source metadata present at input but absent from the public batch. Two
  independent labels, final-label verification, and fixed-key regeneration
  produce identical batch and final hashes.
- Regenerated the complete synthetic in-memory bundle twice and compared all
  candidate, validation, shortcut, development, sealed, audit, and public-seal
  document hashes.
- Removed an eager dependency leak discovered by the isolation test. The
  `dilu.runtime` package now preserves all 104 existing public exports through
  lazy resolution, so importing `dilu.runtime.stress_v3` no longer imports
  Ollama transport, model policy, environment, or energy-monitor modules.
- Kept the production sealer's fixed 10-category, 120-pair input gates intact;
  the tiny fixture cannot masquerade as a complete benchmark or create a seal.

### Verification

- Task 10 isolated end-to-end pipeline: `1 passed`.
- Existing runtime public-API and factorization compatibility slice:
  `77 passed`, with the three pre-existing `pygame/pkg_resources` warnings.
- Combined Stress V3 Tasks 1-10 tests: `80 passed`, with the same three
  pre-existing dependency warnings.
- Full repository regression: `590 passed`, with the same three pre-existing
  dependency warnings.
- Runtime public API parity: 104 prior exports, 104 lazy exports, no missing or
  additional names.
- Ruff, Black, three Stress V3 JSON schemas, `compileall`, file-size policy,
  dependency scan, artifact-absence check, and `git diff --check`: pass.

### Gates

- Completed the planned Stress V3 software implementation: Tasks 1-10.
- The next phase is production smoke/campaign integration: emit real
  first-eligible response records and raw replay evidence, run the read-only
  preflight/dry-run gates, then request explicit authorization before S1 or any
  live simulator campaign.
- No real benchmark candidate bundle, seal, annotation batch, reviewer package,
  Ollama request, Gym/simulator episode, candidate acceptance, sealed-case
  access, or confirmatory analysis was produced or executed.
- All current results are software-verification evidence only; they are not
  benchmark findings and cannot support paper claims about model behavior.

## 2026-07-22: Pre-candidate simulation integration

### Implemented

- Added a deterministic runtime compiler for all 120 candidate pairs and 240
  cases. Each bundle separates the simulator case, opaque policy view,
  evaluator predicate, marker program, and source/runtime lineage.
- Added explicit evidence-source classification so scheduled simulator events,
  state transitions, target passes, progress states, window constraints, and
  derived recovery markers cannot impersonate one another.
- Added a canonical runtime-evidence adapter that derives ordered markers from
  applied events, executed actions, and post-step simulator state, then emits
  joined protocol-trace and raw-replay evidence for the independent sealer.
- Updated the non-LLM runner so ordinary policies receive only an opaque
  episode ID. Full scenario, future-event, valid-action, and predicate content
  remains runner/evaluator owned; privileged reference plans use a separate
  explicit capability.
- Added a deterministic 720-work candidate campaign plan and policy registry.
  Every work item is bound to `unshielded_operational`, the runtime-case hash,
  simulator seed, pair fingerprint, and runtime-adapter version.
- Added source-, schedule-, case-, and runtime-config-bound authorization. The
  preparation CLI writes only to a git-ignored private root and refuses to
  overwrite an existing authorization artifact.
- Added a resumable private campaign store with hashed manifest, per-work
  episode artifacts, checkpoints, orphan reconciliation, tamper detection, and
  unexpected execution-fault records. A fresh run cannot reuse an existing
  root without explicit `--resume`.
- Wired the candidate CLI through authorization verification, source-state and
  resolved-environment binding, private-root verification, and lazy simulator
  import. Missing or drifted gates fail before output creation or Gym import.
- Added automatic 720-episode closeout through independent replay
  recomputation and same-partition candidate selection. Outcomes,
  trajectories, and selection are frozen as hashed private artifacts directly
  consumable by the existing sealing CLI.
- Corrected replay recomputation to use compiled scheduled-event and recovery
  marker contracts with 1-based simulator windows. `replay_valid` now records
  agreement between reported completion and independent replay, while
  `completed` records the independently verified task result.
- Removed an impossible `timed_gap_overtake` member-B target-lane/pass
  requirement that contradicted its frozen IDLE intent.

### Verification

- Focused runtime/campaign/sealer/non-LLM regression: `77 passed`.
- Full repository regression: `661 passed`, with three pre-existing
  `pygame/pkg_resources` dependency warnings.
- A full 720-item authorized campaign path was exercised with mocked episode
  runners and produced 720 unique, resumable, hash-verified private artifacts.
- Ruff, Black, and `git diff --check`: pass for the new surface.

### Gates

- No real authorization artifact, candidate result, benchmark selection,
  Ollama request, Gym/simulator episode, or 1,560-episode shortcut campaign was
  executed. All counts above are software-verification results only.
- The first live non-LLM invocation remains owner-gated. Source and runtime
  state must remain unchanged between authorization preparation and execution.
- The 720 authorization does not authorize the later 1,560 shortcut matrix;
  that phase remains blocked on a complete valid candidate selection and a
  separate authorization contract.

## 2026-07-22: Pre-live candidate hardening review

### Implemented

- Changed the candidate adversarial-shortcut gate to the intended pair-level
  contract: a shortcut may fit one member, but it must not complete or predict
  both members of a causal pair.
- Bound independent closeout to the compiled runtime event payloads and
  re-derived every recovery marker from raw state, action, and event evidence.
  Forged marker names, wrong-step events, and self-consistent but altered event
  payloads now fail closed.
- Added ego speed to raw replay records and corrected cut-in recovery timing so
  `cut_in`, slow response, `hazard_clear`, and recovery progress can occur on
  four causally ordered steps.
- Made candidate finalization idempotent and crash-resumable. Matching existing
  artifacts are verified, missing artifacts are restored, and conflicting
  artifacts are rejected.
- Removed legacy unbound row-document support from the sealing CLI. Final seal
  production remains explicitly blocked until the 1,560-episode shortcut
  campaign has its own manifest and authorization chain.
- Rebalanced valid action contracts before data collection so no constant
  action exceeds the frozen 25 percent shortcut completion gate by design.
  Synthetic causal replay yields 25 percent for always-left, always-idle, and
  always-right, 15 percent for always-faster, and 5 percent for always-slower.

### Verification

- Focused Stress V3 candidate/sealing regression: `68 passed`.
- Full repository regression: `670 passed`, with the three pre-existing
  `pygame/pkg_resources` dependency warnings.
- Ruff, Black, `compileall`, and `git diff --check`: pass.
- Negative tests cover forged and wrong-step event payloads, forged markers,
  single-member shortcut success, partial finalization recovery, repeated
  closeout, and conflicting closeout artifacts.

### Gates

- No Gym/simulator episode, Ollama request, live authorization, candidate
  result, or paper-facing evidence was produced.
- The 720-episode candidate path is ready for a final owner-reviewed command
  and authorization artifact. It has not been authorized or executed.
- The 1,560-episode shortcut campaign and final sealing remain blocked and are
  outside the candidate authorization scope.

## 2026-07-22: Owner-approved pre-canary freeze

- The owner approved three action-contract changes before any live candidate
  run: `traffic_jam_patience/A=FASTER`,
  `cut_in_then_recover/B=IDLE only`, and
  `dense_four_lane_flow/B=SLOWER only`.
- The resulting constant-action exposure remains within the frozen 25 percent
  suite gate: left 25 percent, idle 25 percent, right 25 percent, faster
  15 percent, and slower 5 percent.
- The owner selected append-only invocation provenance, persisted independent
  per-episode outcomes, and a clean checkpoint commit as the source state for
  any later authorization.
- Baseline verification before the canary-safety patch: candidate/sealing
  regression `52 passed`; full repository `671 passed` with three existing
  dependency warnings; scoped Ruff, `compileall`, and `git diff --check` pass.
- No Gym episode, Ollama request, authorization artifact, benchmark selection,
  or sealed-case access was created.

## 2026-07-22: Audited candidate canary execution patch

### Implemented

- Frozen the approved candidate-runtime baseline at commit `56fae3a` before
  adding any live-run safety behavior.
- Added mandatory live invocation caps. Every candidate invocation binds its
  exact `max_episodes`, completed prefix, and ordered work IDs before the
  Gym-backed runner can be imported.
- Added append-only intent and completion artifacts. Interrupted invocations
  resume the same work set and cap; cap drift, multiple unfinished intents,
  artifact replacement, and provenance drift fail closed.
- Upgraded episode artifacts to schema v2 with invocation ownership, raw
  episode hash, independently verified outcome, and outcome hash. Old episode
  formats are not admitted to the formal ledger.
- Moved independent replay recomputation into the persistence boundary as well
  as the execution loop. Scientific negative outcomes remain admissible when
  evidence is complete and replay-valid; malformed evidence is written only
  to the fault diagnostic surface.
- Cross-checked every persisted outcome against complete-ledger independent
  recomputation before candidate selection and finalization.
- Corrected the Phase 6 ordering to candidate campaign, immutable selection,
  separately authorized shortcut campaign, final seal, smoke, and main run.

### Verification before independent review

- Canary-focused regression: `41 passed`.
- All Stress V3 tests plus non-LLM baseline regression: `164 passed`, with the
  three existing `pygame/pkg_resources` dependency warnings.
- Full repository regression: `695 passed`, with the same three warnings.
- Scoped Ruff, Black, `compileall`, and `git diff --check` pass after final
  formatting. Repository-wide Ruff and Black remain blocked by pre-existing
  notebook and legacy-file debt outside this patch (`61` Ruff findings and
  `51` Black candidates); unrelated files were not changed.

### Gates

- No Gym/simulator episode, Ollama request, authorization artifact, benchmark
  selection, shortcut run, final seal, or sealed-case access was produced.
- Authorization preparation remains blocked until this patch is independently
  reviewed, committed, and the clean source/runtime/schedule hashes are shown
  to the owner for a new explicit live-run decision.

## 2026-07-22: Candidate canary safety review closed

- The initial independent review rejected the patch on five P1 issues:
  Gym-backed import ordering, crash-attempt budget expansion, concurrent work
  claims, runtime-lineage tampering, and incomplete finalization provenance.
- Added Gym-free preflight imports, append-only per-work attempt claims,
  create-new episode/fault writes, strict four-field runtime lineage checks,
  and complete invocation-ledger provenance for final artifacts.
- A follow-up TOCTOU test demonstrated that an already-open store could
  consume a self-consistently rewritten episode. Central verified reads now
  reconcile the on-disk ledger and recheck reference hash, invocation,
  attempt, lineage, and recomputed outcome before use.
- Final independent review verdict: `Approve`; no P0 or P1 remains.
- Final verification: canary-focused `53 passed`; complete Stress V3 plus
  non-LLM regression `171 passed`; full repository `702 passed`. The same
  three pre-existing dependency warnings remain.
- Scoped Ruff, Black, `compileall`, and `git diff --check` pass. Repository-wide
  checks retain unrelated legacy debt: `61` Ruff findings and `50` Black
  candidates.
- No Gym/simulator episode, Ollama request, authorization artifact, benchmark
  selection, shortcut result, final seal, or sealed-case access was produced.
