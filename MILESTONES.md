# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-12 00:00] - core_claim_plus
- Implemented the paper's FlexiDiT computation in a scaled class-conditioned diffusion setting: flexible patch-size tokenization/de-tokenization, patch-size embeddings, exact powerful-mode preservation, and weak-then-powerful denoising schedules.
- Ran the reproduction job and produced `scoring/scores.json` showing exact full-compute preservation plus a coherent quality/compute curve at 72%, 62%, and 44% normalized FLOPs.
- Verified the environment with `python validate.py --compare`.

### [2026-06-12 19:00] - secondary_claims
- Added and ran a saved-artifact diagnostic for the paper's scheduler rationale.
- Verified `patch2_equivalence_max_abs = 0.0`, preserving full-compute inference exactly.
- Measured weak-vs-powerful prediction disagreement: high-noise MSE 0.0570, low-noise MSE 0.3340, ratio 5.862, supporting that weak predictions are closer to powerful predictions during early high-noise denoising.

## Stop Justification
- Completed at milestone `secondary_claims`.
