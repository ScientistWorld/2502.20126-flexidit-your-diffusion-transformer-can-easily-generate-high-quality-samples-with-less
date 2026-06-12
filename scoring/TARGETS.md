# Evaluation Targets

## Primary: synthetic_class_conditioned_generation

Tests whether a class-conditioned diffusion generator maintains sample distribution quality while using less denoising compute.

- **Metric**: `mmd_quality` and `spectral_distance` (lower is better)
- **Constraint metric**: `normalized_flops` (lower is better only when quality remains competitive)
- **Preservation target**: the full-compute submitted method should match the full-compute reference; otherwise compute-adaptive generation has changed the base task.
- **Compute targets**: the reduced-compute entries trace the quality-compute curve with method-reported per-step FLOPs included.
- **Diversity guardrail**: `sample_diversity` (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, or evaluate existing artifacts with `bash scripts/evaluate.sh <metadata.json> ...`

## Secondary: weak_powerful_prediction_alignment

Checks the denoising-schedule rationale behind the benchmark: the lower-compute mode should be closer to the full-compute mode on early high-noise denoising inputs than on late low-noise inputs.

- **Metric**: `low_to_high_mse_ratio` (higher is better; values above 1 mean late-step disagreement is larger than early-step disagreement)
- **Constraint metric**: `patch2_equivalence_max_abs` (lower is better; full-compute mode should remain exactly preserved)
- **Supporting metrics**: `weak_powerful_mse_high_noise` and `weak_powerful_mse_low_noise`
