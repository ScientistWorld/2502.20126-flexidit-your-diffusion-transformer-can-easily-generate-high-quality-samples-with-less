# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-12 18:58] - method_runs
- Audited the previous scaled FlexiDiT implementation and found the preservation-style variant needed weak-mode LoRA adapters before claiming the core result.
- Added unmerged LoRA adapters for weak patch-size self-attention and feed-forward projections, plus a separate weak patch-size embedding.
- Prepared a new GPU job to rerun the scaled class-conditioned benchmark with a paper-relevant 59% normalized-FLOP schedule.

## Stop Justification
- Not stopped. A LoRA-based verification job is being submitted.
