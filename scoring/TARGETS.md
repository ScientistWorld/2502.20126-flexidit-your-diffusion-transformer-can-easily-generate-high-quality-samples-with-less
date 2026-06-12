# Evaluation Targets

## Primary: t2i_quality_at_reduced_compute

Tests whether text-conditioned image generation preserves distributional quality and prompt alignment while lowering denoising compute.
- **Metric:** flops_percent (lower is better)
- **Quality metrics:** fid (lower is better), clip_score (higher is better), vqa_score (higher is better)
- **How to run evaluation:** Generate images for the fixed text-prompt benchmark suite with the same pretrained model family, resolution, sampler, number of denoising steps, guidance protocol, and metric implementations as the reference setting.

## Constraint: t2i_quality_preservation

Tests whether compute savings are not achieved by degrading text-conditioned image quality or alignment relative to the full-compute reference.
- **Metric:** fid (lower is better), clip_score (higher is better), vqa_score (higher is better)
- **How to run evaluation:** Compare reduced-compute samples against the full-compute baseline on the same generated-image benchmark and report all metrics together with denoising FLOPs.

## Primary: imagenet_quality_preservation

Tests whether class-conditioned image generation preserves ImageNet sample fidelity under the paper's standard generation protocol.
- **Metric:** fid_50k (lower is better)
- **Constraint metric:** flops_percent (lower is better)
- **How to run evaluation:** Generate 50,000 ImageNet 256x256 class-conditioned samples with matched labels, sampler, step count, and guidance settings, then compute FID-50k.

## Secondary: human_equal_compute_preference

Tests whether reduced-compute high-resolution image generation is preferred to, or at least competitive with, a baseline that spends similar compute by using fewer denoising steps.
- **Metric:** win_rate (higher is better), loss_rate (lower is better)
- **Constraint metric:** flops_percent (lower is better)
- **How to run evaluation:** Run pairwise human preference evaluation on the fixed prompt set against an approximately equal-compute baseline and aggregate win, tie, and loss rates.

## Secondary: video_quality_at_reduced_compute

Tests whether text-conditioned video generation maintains benchmark quality while reducing denoising compute.
- **Metric:** vbench_average (higher is better)
- **Constraint metric:** flops_percent (lower is better)
- **How to run evaluation:** Generate videos for the fixed MovieGenBench prompt set with matched resolution, frame count, sampler, and step count, then compute the VBench average over the standard dimensions.
