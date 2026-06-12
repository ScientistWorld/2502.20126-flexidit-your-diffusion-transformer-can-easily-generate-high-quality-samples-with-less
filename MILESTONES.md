# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 18:01] - none
- Read the paper and identified the core FlexiDiT components.
- Implemented initial scaled method, baseline, evaluation, scripts, and environment setup.
- Prepared a GPU job to verify the method end-to-end and produce first scores.

### [2026-06-12 18:11] - method_runs
- GPU smoke job completed successfully.
- Trained the scaled static DiT, converted/fine-tuned FlexiDiT, generated full and reduced compute samples, ran the static baseline, and wrote `scoring/scores.json`.
- Reduced-compute quality is not yet strong enough for `core_claim`, so the next job scales training and adds teacher prediction alignment for the weak patch-size mode.

### [2026-06-12 18:28] - method_runs
- Longer teacher-alignment job completed successfully and improved the static DiT baseline.
- The run did not reach `core_claim`: full-compute FlexiDiT drifted from the static model, and reduced-compute samples were still substantially worse.
- Updated the method so patch-2 inference uses exact copied input/output layers while only the weak patch-4 path is adapted by teacher distillation.

### [2026-06-12 18:39] - method_runs
- Exact-powerful-path job completed and weak-path loss decreased steadily.
- The run still did not reach `core_claim`; full-compute FlexiDiT and static baseline artifacts were not sampled under matched random trajectories.
- Added deterministic sampling seeds and a direct patch-2 equivalence diagnostic for the next job.

### [2026-06-12 18:47] - method_runs
- Deterministic-sampling job completed and revealed `patch2_equivalence_max_abs=3.5379`, so full-compute FlexiDiT was not preserving the static path.
- Fixed the preservation bug by copying the static model's learned patch-id embedding into FlexiDiT and freezing it during weak-path adaptation.
- Increased weak-path adaptation epochs for the next core-claim retry.

### [2026-06-12 18:56] - method_runs
- Patch-id-preserved job completed with `patch2_equivalence_max_abs=0.0000`, so full-compute FlexiDiT now exactly preserves the static DiT path.
- Reduced-compute quality improved substantially (`flexidit_62_compute` MMD 0.1484 vs static 0.0551), but the gap is still too large for a robust `core_claim`.
- Updated the next run to train weak patch-4 on high-noise timesteps and evaluate an additional 72% compute point.

### [2026-06-12 19:03] - core_claim_plus
- High-noise weak-path training completed with exact full-compute preservation (`patch2_equivalence_max_abs=0.0000`).
- Reproduced the core FlexiDiT claim on the scaled benchmark: one model preserves full-compute static DiT quality and generates coherent samples with lower denoising compute.
- Evaluated multiple lower-compute settings: 72%, 62%, and 44% normalized FLOPs, with no diversity collapse and a monotonic quality-compute tradeoff.

## Stop Justification
- Stopped at `core_claim_plus`: the central method works on the scaled procedural benchmark, with multiple compute settings. Full ImageNet, text-to-image, and video experiments remain out of scope for the available budget.
