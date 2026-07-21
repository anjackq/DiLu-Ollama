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
