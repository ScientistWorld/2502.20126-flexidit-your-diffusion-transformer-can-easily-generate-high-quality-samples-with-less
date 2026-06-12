# Overview

- **Paper ID:** 2502.20126
- **Title:** FlexiDiT: Your Diffusion Transformer Can Easily Generate High-Quality Samples with Less Compute
- **Domain:** Computer Vision / Diffusion Transformers
- **TL;DR:** FlexiDiT makes one diffusion transformer operate at multiple patch sizes so early denoising steps can use fewer tokens and lower compute without losing much generation quality.

## Short Summary

The paper addresses the high inference cost of diffusion transformers, where every denoising step normally uses the same compute. It modifies DiT patch embedding and de-embedding so the same model can process different patch sizes, then schedules cheaper large-patch denoising at early steps and standard small-patch denoising later. The reported results show large denoising-FLOP reductions for class-conditioned images, text-conditioned images, and text-conditioned videos while maintaining quality metrics.

## Key Results

- DiT-XL/2 on ImageNet keeps similar FID at roughly 60% of full denoising compute.
- Text-to-image models match FID, CLIP, and VQA scores at about 58-69% compute depending on the model.
- Video DiT reaches roughly 25% compute with little VBench degradation in the paper's reported setting.
