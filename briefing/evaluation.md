# Evaluation

## Metrics

- **Denoising FLOPs percent:** theoretical denoising-process FLOPs relative to the full-compute baseline; lower is better.
- **FID / FID-50k:** image distribution fidelity; lower is better.
- **CLIP score:** text-image alignment on generated images; higher is better.
- **VQAScore:** prompt faithfulness measured with a VQA model across DrawBench, Pick-a-Pic, Winoground, and TIFA160 prompts; higher is better.
- **Human preference:** win/tie/loss rates against an equal-compute baseline for high-resolution image generation; higher win and lower loss are better.
- **VBench average:** video generation quality across subject/background consistency, temporal flicker, motion, dynamic degree, aesthetics, imaging quality, temporal style, and overall consistency; higher is better.

## Baselines and Targets

The full-compute pretrained generator is the reference baseline for each setting. For class-conditioned ImageNet, the paper reports DiT-XL/2 FID-50k 2.27 and FlexiDiT powerful-only FID-50k 2.25. For text-conditioned image generation, the paper reports T2I Transf. 100% compute at 14.75 FID / 25.60 CLIP / 63.29 VQAScore and a 58% compute setting at 14.71 / 25.58 / 63.26. It reports Emu 100% compute at 26.00 FID / 26.05 CLIP / 70.17 VQAScore and a 52.9% compute setting at 26.10 / 26.07 / 70.09. For video, the paper's headline claim is up to 75% less compute without significant VBench degradation.

## Evaluation Protocol

Evaluate each method against the corresponding full-compute pretrained baseline under matched prompts or class labels, sampler, number of denoising steps, image/video resolution, guidance settings, and metric implementation. The class-conditioned setup uses ImageNet 256x256 generation with 50,000 samples and a 250-step DDPM sampler. The text-to-image setup evaluates MS COCO caption generations for FID and CLIP, and the first 200 prompts from DrawBench, Pick-a-Pic, Winoground, and TIFA160 for VQA alignment. The text-to-video setup uses MovieGenBench prompts, 256-frame videos, and VBench average metrics. Report both quality/alignment metrics and compute so improvements cannot be obtained by ignoring the efficiency constraint.
