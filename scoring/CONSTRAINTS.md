# Scientist Constraints

## Model

Use the same pretrained Diffusion Transformer family and scale as the benchmark setting being compared. For ImageNet, this means DiT-XL/2 at 256x256. For text-to-image, this means the T2I Transformer / Emu-style DiT settings used by the environment. For text-to-video, this means the Video DiT setting used by the environment. The paper's claim is about reducing inference compute for an existing strong DiT, not improving quality by replacing it with a larger generator.

Do not replace the DiT backbone with a different generator family, a cascade of separate denoisers, or an ensemble of independently trained models. Small auxiliary parameters, adapters, schedulers, or routing logic are allowed only if the base model and evaluation scale remain fixed.

## Data

Use only the training or fine-tuning data made available by the benchmark environment for each setting. Do not add external image, video, caption, preference, or human-labeled datasets to improve generation quality or alignment. Evaluation prompts, labels, and generated samples must not be used for training or model selection except through the prescribed validation protocol.

## Evaluation Protocol

Use the fixed evaluation inputs and metric implementations for each target. Keep resolution, number of generated samples, sampler family, denoising step count, guidance protocol, random seed policy, and prompt/class-label sources matched to the benchmark unless a target explicitly varies one of these factors. Always report denoising FLOPs percent together with quality metrics.

## Compute Accounting

Report theoretical denoising-process FLOPs relative to the full-compute baseline. Do not hide compute in extra denoiser calls, reranking, prompt rewriting beyond the baseline setting, test-time search, or multiple generated candidates unless those costs are included in the reported compute.

## Compliance Checklist

- [ ] Base generator is the benchmark DiT model family and scale for the chosen setting.
- [ ] No larger replacement model, external generator, cascade, or ensemble is used.
- [ ] No external training, fine-tuning, preference, or evaluation data is added.
- [ ] Evaluation prompts/classes, sample counts, resolution, sampler, step count, and metrics match the benchmark protocol.
- [ ] Denoising FLOPs percent includes all denoiser evaluations used to produce the submitted samples.
- [ ] Quality/alignment metrics and compute metrics are reported together for every experiment.
