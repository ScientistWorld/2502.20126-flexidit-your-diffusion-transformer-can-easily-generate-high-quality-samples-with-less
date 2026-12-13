# Submission interface

This file describes what a submission controls, not how to solve the task.

## Files in `checkpoints/<name>/`

- `plans.json` — `{"budget_80": [...], "budget_60": [...], "budget_45": [...], "budget_30": [...]}`;
  each value is a list of exactly 100 integers, the patch size used at each
  sampling step (first = t=999, last = t=0). Patch 2 runs the pre-trained
  model unchanged; 4 or 8 run the submission's extra modes.
- `modes.pt` (optional) — a `torch.save`d dict of tensors named
  `modes.<patch>.*` matching `data/flexdit.py`'s `Mode` module for patch size
  4 and/or 8: a tokeniser (`embed`), a de-tokeniser (`deembed`), a learned
  mode vector (`token`), and optional low-rank adapters on the four linear
  projections of every transformer block (`lora.<block>.<qkv|proj|fc1|fc2>.<down|up>.weight`,
  one rank per mode). Everything else (attention, MLPs, conditioning, the
  patch-2 path) is the frozen pre-trained backbone.

## Compute accounting

`data/flexdit.py:forward_flops(patch, rank)` counts one model call; a plan's
cost is the sum over its 100 steps divided by 100 patch-2 calls. Per call,
relative to patch 2: patch 4 costs about 0.225 + 0.0011 x rank, patch 8
about 0.057 + 0.0003 x rank. The backbone has 9,740,044 parameters, so the
extra modes may hold at most 974,004.

## What may be changed

Anything that produces those two files: how the extra modes are initialised
and trained (CIFAR-10 training images only), their ranks, and the per-step
plans. `data/flexdit.py` is a copy of the evaluator's model; editing it does
not change how submissions are scored.
