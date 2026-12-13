# Research Direction

## Research Problem

Keep the sample quality of a pre-trained diffusion transformer as high as
possible when its sampling compute is cut to a fixed fraction, without
altering the pre-trained model.

## Core Contribution Area

Making one pre-trained diffusion transformer able to run denoising steps at
several compute levels, and deciding how to spend a fixed compute budget
across the denoising trajectory.

## Approach Scope

In scope: how the cheaper modes are parameterised within the provided
interface (patch sizes 4 and 8, adapter ranks within the parameter cap), how
they are initialised and trained on CIFAR-10 training images, and the per-step
plan for each budget.

## Out of Bounds

- Changing, replacing or re-training the pre-trained backbone or its patch-2
  path (rejected by the evaluator).
- Changing the sampler, the number of sampling steps, the noise or the
  compute accounting (owned by the evaluator).
- Training on the CIFAR-10 test images, or using other pre-trained networks.
- Exceeding a budget or the parameter cap (fails the submission).
