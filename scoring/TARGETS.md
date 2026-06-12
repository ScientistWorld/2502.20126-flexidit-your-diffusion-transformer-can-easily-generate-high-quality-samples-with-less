# Evaluation Targets

## Primary: synthetic_class_conditioned_generation

Tests whether a class-conditioned diffusion generator maintains sample distribution quality while using less denoising compute.

- **Metric**: `mmd_quality` and `spectral_distance` (lower is better)
- **Constraint metric**: `normalized_flops` (lower is better only when quality remains competitive)
- **Preservation target**: `flexidit_100_compute` should match `static_dit_100_compute`; otherwise the flexible model has broken the original model.
- **Compute targets**: `flexidit_73_compute`, `flexidit_64_compute`, `flexidit_59_compute`, and `flexidit_45_compute` trace the quality-compute curve with unmerged LoRA overhead included.
- **Diversity guardrail**: `sample_diversity` (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, or evaluate existing artifacts with `bash scripts/evaluate.sh <metadata.json> ...`

## Secondary: weak_powerful_prediction_alignment

Checks the denoising-schedule rationale behind the benchmark: the lower-compute mode should be closer to the full-compute mode on early high-noise denoising inputs than on late low-noise inputs.

- **Metric**: `low_to_high_mse_ratio` (higher is better; values above 1 mean late-step disagreement is larger than early-step disagreement)
- **Constraint metric**: `patch2_equivalence_max_abs` (lower is better; full-compute mode should remain exactly preserved)
- **Supporting metrics**: `weak_powerful_mse_high_noise` and `weak_powerful_mse_low_noise`
