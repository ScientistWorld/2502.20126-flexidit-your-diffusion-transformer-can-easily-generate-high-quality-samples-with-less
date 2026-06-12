# Overview

- **Paper ID:** 2502.20126
- **Title:** FlexiDiT: Your Diffusion Transformer Can Easily Generate High-Quality Samples with Less Compute
- **Domain:** Generative Modeling / Efficient Diffusion Transformers
- **TL;DR:** The paper converts pretrained Diffusion Transformers into flexible models that can spend different compute at different denoising steps, preserving generation quality while reducing inference FLOPs.

## Short Summary

FlexiDiT addresses the high inference cost of Diffusion Transformers, whose standard sampling loop applies the same full compute budget at every denoising step. The paper argues that early and late denoising steps have different visual roles, so a single model should be able to operate at different token sequence lengths and allocate compute over time. It introduces flexible patch-size operation for DiTs, either by sharing parameters across patch sizes when original training data is available or by adding patch-size-specific LoRA adapters when the original forward pass must be preserved. Across class-conditioned images, text-conditioned images, and text-conditioned video, the reported result is substantial FLOPs reduction with little or no quality loss.

## Key Results

- Class-conditioned ImageNet with DiT-XL/2 keeps baseline quality when using only the powerful mode: FID-50k 2.25 vs 2.27 for the pretrained DiT-XL/2 baseline.
- Text-to-image results match baseline FID, CLIP, and VQA at lower compute: T2I Transf. reports 14.71 FID / 25.58 CLIP / 63.26 VQAScore at 58% compute vs 14.75 / 25.60 / 63.29 at 100%.
- The abstract reports more than 40% FLOPs reduction for class- and text-conditioned image generation, and up to 75% less compute for video generation without a significant VBench degradation.
