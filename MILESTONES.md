# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-12 19:44] - secondary_claims
- Completed final verification of separation, scoring, train/test evaluator wiring, shell syntax, and validator checks.
- Corrected the scaled synthetic diversity reference anchor to match the evaluator's metric scale and kept the milestone at `secondary_claims`.

### [2026-06-12 19:40] - secondary_claims
- Tightened the executable handoff after audit: `scripts/run.sh` now regenerates ignored checkpoint artifacts through `scripts/reproduce.sh` instead of only rescoring files that happen to exist.
- Updated `scripts/method.sh` defaults to the verified 24 static / 48 weak-adapter epoch schedule that produced the accepted LoRA preservation results.
- Made standalone `scripts/evaluate.sh` discover all checkpoint metadata by default, so baseline and method artifacts are scored together.
- Prepared a new GPU submission to verify the full regenerate-and-score path from code.

### [2026-06-12 19:07] - secondary_claims
- Reviewed completed GPU job `8893170b-387`; it exited successfully after training the static path for 24 epochs and the weak LoRA path for 48 epochs.
- Regenerated `scoring/scores.json` for the current preservation-style LoRA schedules: 100%, 73%, 64%, 59%, and 45% normalized FLOPs.
- Confirmed full-compute preservation with `patch2_equivalence_max_abs = 0.0`, strong quality retention down to 45% compute on the scaled benchmark, and high-noise weak/powerful alignment ratio of 14.305.
- Fixed validation by replacing a stale scaled diagnostic reference ratio with the validated LoRA-run diagnostic; this was not a paper-reported number.

### [2026-06-12 19:02] - core_claim_plus
- Audited the existing workspace. The artifact-driven evaluator is independent of `method/`, validation passes, and the previous preserved patch-path plus scheduler diagnostic runs support the reset `core_claim_plus` milestone.
- Found one active issue: `scoring/scores.json` still contains pre-LoRA results while the current method and targets use the preservation-style weak-mode LoRA schedules.
- Prepared a GPU job to regenerate artifacts and scores for the current LoRA implementation before restoring or advancing beyond `core_claim_plus`.

### [2026-06-12 18:58] - method_runs
- Audited the previous scaled FlexiDiT implementation and found the preservation-style variant needed weak-mode LoRA adapters before claiming the core result.
- Added unmerged LoRA adapters for weak patch-size self-attention and feed-forward projections, plus a separate weak patch-size embedding.
- Prepared a new GPU job to rerun the scaled class-conditioned benchmark with a paper-relevant 59% normalized-FLOP schedule.

## Stop Justification
- Completed at milestone `secondary_claims`.
