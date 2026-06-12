# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 19:02] - core_claim_plus
- Audited the existing workspace. The artifact-driven evaluator is independent of `method/`, validation passes, and the previous preserved patch-path plus scheduler diagnostic runs support the reset `core_claim_plus` milestone.
- Found one active issue: `scoring/scores.json` still contains pre-LoRA results while the current method and targets use the preservation-style weak-mode LoRA schedules.
- Prepared a GPU job to regenerate artifacts and scores for the current LoRA implementation before restoring or advancing beyond `core_claim_plus`.

### [2026-06-12 18:58] - method_runs
- Audited the previous scaled FlexiDiT implementation and found the preservation-style variant needed weak-mode LoRA adapters before claiming the core result.
- Added unmerged LoRA adapters for weak patch-size self-attention and feed-forward projections, plus a separate weak patch-size embedding.
- Prepared a new GPU job to rerun the scaled class-conditioned benchmark with a paper-relevant 59% normalized-FLOP schedule.

## Stop Justification
- Not stopped. A LoRA-based verification job is being submitted.
