# Paper's Method

## Key Contribution

FlexiDiT converts a pre-trained diffusion transformer into one model that can run the same denoising process at multiple patch sizes. Larger patches produce shorter token sequences and cheaper transformer evaluations.

## Approach

The model adds flexible tokenization and de-tokenization so the same latent image can be processed with either the original small patch size or a larger patch size. For class-conditioned models, the paper fine-tunes shared transformer parameters and flexible embedding/de-embedding layers; for models where the original forward pass must be preserved, it freezes the original weights and trains patch-size-specific LoRA adapters and new input/output patch layers by distilling predictions from the original model.

At inference time, the scheduler runs early denoising steps with the larger-patch weak mode and switches to the original-patch powerful mode for the later refinement steps. Conditional generation can also use the weaker mode as a guidance signal.

## Main Claims

- A single flexible DiT can match full-compute generation quality while saving over 40% of denoising FLOPs for class-conditioned and text-conditioned image generation.
- The benefit is complementary to reducing the number of diffusion steps.
- The same framework extends to video diffusion transformers, saving up to 75% denoising FLOPs with little quality loss.
