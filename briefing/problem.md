# Problem Definition

## Research Question

Given a pre-trained class-conditional diffusion transformer, how can
generation quality be kept as high as possible when the total inference
compute of sampling is cut to a fixed fraction of the full cost?

## Why It Matters

Serving diffusion transformers is expensive because every denoising step
processes the full token sequence. A method that keeps quality at a fraction
of the compute, while leaving the original model untouched (same samples at
full compute, same abilities), makes generation cheaper without retraining or
maintaining several separate models.

## Setting

- Data: CIFAR-10 training images (50,000, 10 classes). The CIFAR-10 test set
  is reserved for the hidden evaluation.
- Model: a provided pre-trained patch-2 diffusion transformer (frozen; its
  weights are checked by digest at evaluation time).
- Sampling: a fixed 100-step ancestral DDPM sampler with fixed noise, run by
  the evaluator.
- Compute: counted analytically (multiply-accumulates of every model call),
  normalised by 100 calls of the pre-trained model.

## Success Criteria

At each of the four budgets (0.80, 0.60, 0.45, 0.30 of full compute) the
evaluator's samples should have FID as close as possible to (or better than)
the full-compute model, and well below what the pre-trained model alone
reaches with the same budget (fewer sampling steps). Any budget violation, an
altered pre-trained model or a malformed submission fails the whole
submission.
