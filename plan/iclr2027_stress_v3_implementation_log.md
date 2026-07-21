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
