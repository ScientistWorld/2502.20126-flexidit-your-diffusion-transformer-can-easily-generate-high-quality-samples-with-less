# Research Direction

## Research Problem

This benchmark studies efficient inference for pretrained Diffusion Transformers. The core question is whether a high-quality image or video DiT can spend less computation during denoising while preserving the quality, diversity, and conditioning alignment of the full-compute model.

## Core Contribution

The paper's contribution is dynamic per-step compute allocation within a single pretrained DiT-style denoiser. A scientist should work on improving how an existing DiT varies denoising compute across steps or conditions while keeping the generation task and model scale fixed.

## Approach Scope

In-scope work may change the compute scheduler, adapter design, token/patch processing strategy, lightweight parameterization, distillation or fine-tuning objective, guidance formulation, or training curriculum used to make a pretrained DiT operate efficiently. The method should remain a single-model DiT inference-efficiency contribution whose scores are judged by both sample quality and denoising compute.

## Out of Bounds

- Switching to a non-DiT generator family, such as a UNet diffusion model, autoregressive image model, GAN, or consistency-only generator, because that changes the research question.
- Beating the target by using a larger pretrained model, more training data, an external image/video generator, or a model ensemble.
- Reducing compute by simply lowering output resolution, changing the benchmark prompts/classes, generating fewer required samples, or weakening the evaluation.
- Using test-time candidate generation, reranking, or rejection sampling without charging all extra denoising compute.
- Optimizing only quality or only speed; the benchmark requires preserving quality and alignment under reduced compute.
