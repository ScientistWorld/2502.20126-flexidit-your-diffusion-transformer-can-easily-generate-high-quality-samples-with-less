# Evaluation

## What is scored

One experiment, `class_conditional_generation_at_compute_budgets`, with one
entry per compute budget for each submission directory `checkpoints/<name>/`:
`<name>_budget_80`, `<name>_budget_60`, `<name>_budget_45`, `<name>_budget_30`.
The metric of every entry is **FID** (lower is better, coefficient -1).
The required submission is `checkpoints/main/`; if it is missing it is scored
as failed.

## Protocol (identical on the train and the hidden test slice)

1. Load the provided pre-trained backbone `data/pretrained/dit_cifar10_ema.pt`;
   its digest must match the one recorded by the evaluator.
2. Load the submission's extra modes from `modes.pt` (only `modes.<4|8>.*`
   tensors are accepted; at most 10% extra parameters relative to the
   backbone).
3. Read `plans.json`: one list of 100 patch sizes per budget (first entry =
   noisiest step). Compute each plan's FLOPs analytically; a plan above its
   budget fails the submission.
4. Generate 10,000 class-balanced samples per budget with the fixed 100-step
   DDPM sampler (posterior variance, clean-image prediction clipped to
   [-1, 1]); the evaluator draws all noise from its own seed, and every
   submission gets the same noise.
5. FID with the standard FID Inception network (pool3, 2048 features)
   against the reference images.

| slice | reference images | noise seed |
|---|---|---|
| train (`scripts/evaluate.sh`, `scripts/evaluate_train.sh`) | 10,000 CIFAR-10 training images (first 1,000 per class) | public |
| hidden test (`scripts/evaluate_test.sh`) | the 10,000 CIFAR-10 test images | private |

Nothing the submission writes besides `modes.pt` and `plans.json` is read:
no samples, scores, FLOP counts or flags. A failed submission (any budget
violation, malformed or missing plan, non-finite or over-cap parameters,
tensors that would replace the backbone, a changed backbone file) receives
FID 500 (the worst value) in every entry.

## Baselines (fixed by the evaluator)

The pre-trained model alone, without extra modes:

- `static_full_compute`: all 100 steps (normalised compute 1.0),
- `static_fewer_steps_budget_<b>`: the same sampler with fewer, evenly
  respaced steps (80/60/45/30) so that compute equals the budget.

`bash scripts/baseline.sh` scores them on the train slice
(`scoring/baselines_train.json`); `--with-baselines` adds them to any run.

## Noise

All submissions are scored with identical sampler noise, so differences
between submissions are paired. Re-training the reference with different
seeds moves its FIDs by the amounts reported in `scoring/TARGETS.md`.
