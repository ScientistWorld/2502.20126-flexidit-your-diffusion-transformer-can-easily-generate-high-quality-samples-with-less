# Paper's Method

## Key Contribution

The paper introduces FlexiDiT, a way to convert a pretrained Diffusion Transformer into a single flexible denoiser that can run with multiple patch sizes and therefore multiple token sequence lengths during sampling.

## Approach

FlexiDiT changes the tokenization and de-tokenization layers so the same denoising model can process the same latent image or video with different patch sizes. Larger patch sizes produce fewer tokens and lower per-step FLOPs; the original patch size remains the high-compute mode.

When original training data is available, the paper fine-tunes shared model parameters across patch sizes using projected embedding and de-embedding weights, patch-size embeddings, and patch-size-dependent normalization. When the original model's forward pass must remain exactly preserved, it freezes the pretrained model and trains lightweight patch-size-specific LoRA adapters plus new embedding/de-embedding layers for the new patch sizes. For text-to-image and text-to-video settings, the weak patch-size modes are distilled from the original high-compute model's predictions.

At inference time, the scheduler uses lower-compute modes for early denoising steps and switches to the original high-compute mode for later refinement. For conditional generation, the paper also studies guidance where the lower-compute model prediction can serve as the weaker guidance signal.

## Main Claims

- **Primary claim:** A single flexified DiT can reduce inference FLOPs by more than 40% for class-conditioned and text-conditioned image generation without degrading headline quality metrics.
- **Secondary claim:** The same framework extends to text-conditioned video generation, with up to 75% compute reduction and little or no VBench degradation.
- **Secondary claim:** The compute savings are complementary to reducing the number of diffusion steps or changing the solver.
- **Secondary claim:** Flexible patch-size guidance can preserve or improve conditional generation tradeoffs without deploying a separate weaker model.
