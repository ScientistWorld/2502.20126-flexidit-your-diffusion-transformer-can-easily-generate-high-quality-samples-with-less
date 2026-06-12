# Problem Definition

## Research Question

Can diffusion-based image and video generators reduce inference compute substantially while preserving the perceptual quality, distributional fidelity, and conditioning alignment of samples produced by a strong pretrained Diffusion Transformer?

## Why It Matters

High-quality diffusion generation often requires many repeated denoising network evaluations. Reducing per-sample compute without losing quality would lower serving cost, improve latency, and make high-resolution image and video generation more practical.

## Success Criteria

A successful system should generate samples with quality and conditioning metrics comparable to the full-compute pretrained generator while using meaningfully fewer denoising FLOPs. The comparison should hold under the same model family, data, solver settings, prompt/class inputs, and evaluation protocol, and should not trade off diversity or alignment for raw speed.
