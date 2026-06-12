# Evaluation Targets

## Primary: synthetic_class_conditioned_generation

Tests whether a class-conditioned diffusion generator maintains sample distribution quality while using less denoising compute.

- **Metric**: `mmd_quality` and `spectral_distance` (lower is better)
- **Constraint metric**: `normalized_flops` (lower is better only when quality remains competitive)
- **Preservation target**: `flexidit_100_compute` should match `static_dit_100_compute`; otherwise the flexible model has broken the original model.
- **Compute targets**: `flexidit_72_compute`, `flexidit_62_compute`, and `flexidit_44_compute` trace the quality-compute curve.
- **Diversity guardrail**: `sample_diversity` (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, or evaluate existing artifacts with `bash scripts/evaluate.sh <metadata.json> ...`
