# Stress V3 Pre-Non-LLM Canary Safety Plan

## Goal

Make the first owner-authorized non-LLM candidate invocation bounded,
append-only, independently recomputed, and fail-closed without starting a real
Gym or Ollama run during implementation.

## Frozen Decisions

- Keep the 25% constant-policy shortcut gate.
- Freeze `traffic_jam_patience/A` to `FASTER`.
- Freeze `cut_in_then_recover/B` to `IDLE` only.
- Freeze `dense_four_lane_flow/B` to `SLOWER` only.
- Persist the invocation cap, ordered work IDs, and verified per-episode outcome.
- Bind the future live authorization to a clean checkpoint commit.

## Tasks

- [x] Verify the pre-canary candidate-runtime baseline.
- [x] Add a required live-only `--max-episodes` bound.
- [x] Add append-only invocation intent and completion artifacts.
- [x] Recompute and validate every episode before persistence.
- [x] Cross-check persisted outcomes during campaign finalization.
- [x] Update protocol ordering and implementation logs.
- [x] Run independent code review and full verification.
- [ ] Prepare artifacts and a dry run; do not execute a simulator episode.

## Final Safety Review

- The first independent review found five P1 issues in import ordering,
  attempt accounting, concurrent claims, lineage validation, and finalization
  provenance. TDD repairs closed all five.
- A second review exposed post-open episode-artifact TOCTOU. Every evidence
  read now rechecks the completed-ledger hash, invocation and attempt binding,
  runtime lineage, and independently recomputed outcome before consumption.
- Final independent verdict: `Approve`; no P0 or P1 remains.
- Final verification: canary-focused `53 passed`, Stress V3 plus non-LLM
  `171 passed`, and full repository `702 passed`, with three existing
  dependency warnings.

## Acceptance Boundary

The first future live invocation may execute at most one episode. A second
explicit resume invocation may execute the next five episodes, completing the
first causal pair across both members and all three policy roles. Any malformed
evidence stops the invocation before the episode enters the completed ledger.

The 720-episode candidate authorization does not authorize the later
1,560-episode shortcut matrix, S1-S5, sealed-case access, or the 3,840-episode
confirmatory evaluation.
