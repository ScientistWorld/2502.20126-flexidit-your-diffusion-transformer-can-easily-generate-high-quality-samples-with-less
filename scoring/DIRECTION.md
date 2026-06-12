# Research Direction

## Research Problem

This benchmark studies how to reduce diffusion-transformer denoising compute while preserving generated-sample quality. Improvements should address compute allocation during iterative denoising rather than switching to a different generative paradigm.

## Core Contribution

The relevant contribution area is making a single diffusion transformer operate effectively under multiple per-step compute budgets and using that flexibility during sampling.

## Approach Scope

Scientists may change how flexible compute modes are parameterized, initialized, trained, scheduled, or regularized, as long as the result remains a single DiT-style denoising model evaluated under the provided task and compute accounting.

## Out of Bounds

- Replacing the diffusion transformer with a GAN, VAE, autoregressive image model, or non-transformer U-Net.
- Improving scores only by increasing model size, training data, image resolution, or diffusion steps.
- Reporting wall-clock speed as the compute metric.
- Evaluating by regenerating outputs inside `eval/` instead of scoring saved method artifacts.
