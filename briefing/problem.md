# Problem Definition

## Research Question

Modern diffusion transformers spend the same transformer compute at every denoising step, even though early and late steps affect generated images differently. The problem is to reduce inference compute for transformer-based diffusion generation while preserving sample quality, conditioning fidelity, and diversity.

## Why It Matters

Diffusion transformers are expensive to serve because many denoising steps repeatedly process long token sequences. A successful solution makes high-quality image or video generation cheaper without requiring a fleet of separate specialist models.

## Success Criteria

A successful system should generate samples with quality close to the full-compute reference while using materially fewer denoising FLOPs. It should keep the same task setting, conditioning inputs, and model scale constraints, and should not trade away diversity or fidelity for compute savings.
