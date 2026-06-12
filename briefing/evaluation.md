# Evaluation

## Metrics

- **FID / distribution quality**: lower is better. The paper primarily reports FID for image generation.
- **CLIP score / VQA score**: higher is better for text-conditioned image generation alignment.
- **VBench score**: higher is better for text-conditioned video generation.
- **Normalized denoising FLOPs**: lower is better and measures the compute constraint. The paper reports compute as a percentage of the full static model denoising FLOPs.
- **Diversity metrics**: sample diversity should remain close to the full-compute reference rather than collapsing.

This reproduction uses a small procedural class-conditioned image benchmark. It evaluates generated samples with a feature-space MMD quality proxy, spectral distance, sample diversity, and normalized denoising FLOPs. The metrics are method-agnostic and read only generated artifacts.

It also records a secondary saved-artifact diagnostic comparing disagreement between the full-compute and lower-compute modes on high-noise versus low-noise denoising inputs. This tests whether the compute-saving schedule is aligned with the temporal structure of the denoising process.

## Baselines and Targets

The main reference is full-compute static DiT inference. The paper's headline target is to preserve quality while reducing denoising FLOPs by more than 40% for image generation; the video setting reports up to 75% savings with little degradation.

## Evaluation Protocol

Generate a fixed number of samples for the benchmark labels, store generated images and metadata, then run `scripts/evaluate.sh`. The evaluator compares generated images against a held-out real sample set from the same task distribution and writes `scoring/scores.json`. Compute is reported from the method's metadata and must count denoising transformer work, not wall-clock time.
