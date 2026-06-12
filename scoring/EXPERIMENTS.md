# Experiment Overview

## synthetic_class_conditioned_generation

Tests the central benchmark question in a scaled setting: whether generated images remain close to a fixed class-conditioned target distribution while denoising compute is reduced. The experiment also checks that sample diversity does not collapse and that any quality result is reported together with compute usage.

The full-compute entries test whether a compute-adaptive generator preserves the reference setting. The lower-compute entries trace the quality-compute tradeoff across progressively cheaper generation settings, with all per-step compute accounting reported as normalized FLOPs rather than wall-clock time.

## weak_powerful_prediction_alignment

Tests whether lower-compute and full-compute predictions are better aligned on early high-noise denoising states than on late low-noise states. This checks that compute reductions follow the temporal structure of the generation process while keeping a separate full-compute preservation check.
