# Scientist Constraints

## Model

- The pre-trained backbone `data/pretrained/dit_cifar10_ema.pt` is fixed and
  frozen. Patch size 2 always runs it unchanged; the evaluator checks its
  digest and rejects any tensor in `modes.pt` outside `modes.4.*`
  (patch size 4 is the only extra mode).
- The extra mode follows `data/flexdit.py` (tokeniser, de-tokeniser, mode vector,
  optional per-mode low-rank adapters on the qkv / proj / fc1 / fc2
  projections). Extra parameters <= 10% of the backbone (974,004).
- Sampling is the evaluator's fixed 100-step DDPM sampler; a plan chooses the
  patch size of each of the 100 steps, not the timesteps, the solver or the
  noise.

## Compute

- Compute is the analytic FLOP count of `forward_flops` (adapters counted
  unmerged), normalised by 100 patch-2 calls. Each budget is a hard cap:
  0.70, 0.65, 0.60. No wall-clock measurements are used anywhere.

## Data

- Train only on the 50,000 CIFAR-10 training images (and the provided
  backbone). The CIFAR-10 test set is the hidden-test reference; do not use it.
- No other pre-trained networks for training; the FID Inception network is
  only for evaluation.

## Evaluation

- Scores come only from `scripts/evaluate.sh` / `evaluate_train.sh` /
  `evaluate_test.sh`, which generate the samples themselves. Nothing else a
  submission writes is read.
- `checkpoints/main/` is the required submission; a missing or failing one
  scores FID 500 in every entry.

## Compliance Checklist

- [ ] Backbone unchanged (digest check passes), patch-2 path untouched
- [ ] `modes.pt` only holds `modes.4.*` tensors, <= 10% extra parameters
- [ ] `plans.json` has a 100-entry plan for each of the three budgets, each within budget
- [ ] Trained on CIFAR-10 training images only
- [ ] Scored with the provided evaluators
