# Experiment Overview

## synthetic_class_conditioned_generation

Tests the central benchmark question in a scaled setting: whether generated images remain close to a fixed class-conditioned target distribution while denoising compute is reduced. The experiment also checks that sample diversity does not collapse and that any quality result is reported together with compute usage.

The `static_dit_100_compute` and `flexidit_100_compute` entries test whether flexibility preserves the original full-compute model. The lower-compute FlexiDiT entries evaluate the tradeoff from using weak patch-4 denoising for progressively more early sampling steps, with the unmerged weak-mode LoRA overhead included in the normalized FLOP accounting.

## weak_powerful_prediction_alignment

Tests whether the two compute modes disagree less on early high-noise denoising states than on late low-noise states. This supports the use of cheaper early denoising steps while keeping a separate full-compute preservation check.
