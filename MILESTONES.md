# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 00:00] - core_claim_plus
- Implemented the paper's FlexiDiT computation in a scaled class-conditioned diffusion setting: flexible patch-size tokenization/de-tokenization, patch-size embeddings, exact powerful-mode preservation, and weak-then-powerful denoising schedules.
- Ran the reproduction job and produced `scoring/scores.json` showing exact full-compute preservation plus a coherent quality/compute curve at 72%, 62%, and 44% normalized FLOPs.
- Verified the environment with `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
