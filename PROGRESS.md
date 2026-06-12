# Progress

## What Works

- Read the FlexiDiT paper and identified the core method: flexible patch-size DiT denoising with early weak steps and later powerful steps.
- Implemented a scaled FlexiDiT reproduction for a procedural class-conditioned image benchmark.
- Added method, baseline, and evaluation scripts. Evaluation reads saved image artifacts and metadata only.
- Completed a GPU smoke run of the actual method end-to-end.

## Results

Smoke-run scores on 64 generated samples:

- `static_dit_100_compute`: MMD 0.1045, spectral distance 0.3108, normalized FLOPs 1.0
- `flexidit_100_compute`: MMD 0.2180, spectral distance 0.2404, normalized FLOPs 1.0
- `flexidit_62_compute`: MMD 0.3953, spectral distance 0.3762, normalized FLOPs 0.625
- `flexidit_44_compute`: MMD 0.5051, spectral distance 0.5402, normalized FLOPs 0.4375

The smoke run demonstrates `method_runs`, but the reduced-compute quality gap is still too large for `core_claim`.

## Remaining

- Run a longer GPU job with more data, more epochs, and weak-mode teacher alignment.
- Inspect whether `flexidit_62_compute` preserves quality closely enough to support the compute-saving claim.
- After a successful run, update milestones and final documentation.

## Issues

- No official FlexiDiT code release was found in the quick search, so this reproduction implements the algorithm from the paper directly.
- The full ImageNet/DiT-XL and T2I/video experiments are too large for the first core-claim job, so the implementation uses a scaled procedural benchmark.
- The first smoke configuration intentionally under-trained the model; it was used only to validate the end-to-end pipeline.

## Deviations from Paper

- The paper uses DiT-XL/2 on ImageNet and larger text/video models. This reproduction uses a small DiT on a procedural class-conditioned 32x32 image distribution to fit the available budget while preserving the FlexiDiT computational steps.
- The paper reports FID, CLIP, VQA, and VBench. This reproduction uses feature MMD, spectral distance, diversity, and normalized FLOPs because full Inception/CLIP/VQA evaluation would require additional large models and datasets for the scaled benchmark.
