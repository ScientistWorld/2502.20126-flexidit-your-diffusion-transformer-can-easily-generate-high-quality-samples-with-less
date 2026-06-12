# Progress

## What Works

- Read the FlexiDiT paper and identified the core method: flexible patch-size DiT denoising with early weak steps and later powerful steps.
- Implemented a scaled FlexiDiT reproduction for a procedural class-conditioned image benchmark.
- Added method, baseline, and evaluation scripts. Evaluation reads saved image artifacts and metadata only.

## Results

No compute-node results yet. The next submitted job will train the small static DiT, convert/fine-tune FlexiDiT, generate samples at full and reduced compute, run the static baseline, and write `scoring/scores.json`.

## Remaining

- Run the GPU job and inspect `scoring/scores.json`.
- If reduced-compute quality collapses or matches a trivial baseline, tune training length/model scale and resubmit.
- After a successful run, update milestones and final documentation.

## Issues

- No official FlexiDiT code release was found in the quick search, so this reproduction implements the algorithm from the paper directly.
- The full ImageNet/DiT-XL and T2I/video experiments are too large for the first core-claim job, so the implementation uses a scaled procedural benchmark.

## Deviations from Paper

- The paper uses DiT-XL/2 on ImageNet and larger text/video models. This reproduction uses a small DiT on a procedural class-conditioned 32x32 image distribution to fit the available budget while preserving the FlexiDiT computational steps.
- The paper reports FID, CLIP, VQA, and VBench. This reproduction uses feature MMD, spectral distance, diversity, and normalized FLOPs because full Inception/CLIP/VQA evaluation would require additional large models and datasets for the scaled benchmark.
