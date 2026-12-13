# Evaluation Targets

## Primary: class_conditional_generation_at_compute_budgets

Sample quality of class-conditional CIFAR-10 generation from the provided
frozen pre-trained diffusion transformer when the total sampling compute is
capped at 70%, 65% and 60% of the full 100-step cost.

- **Metric**: `fid` (FID-10K, lower is better, coefficient -1), one entry per
  budget: `main_budget_70`, `main_budget_65`, `main_budget_60`.
- **Constraints (hard, checked by the evaluator; any violation = FID 500 in
  every entry)**: each plan's analytic compute <= its budget; backbone digest
  unchanged and no tensors outside `modes.4.*`; extra parameters <= 10% of the
  backbone; 100-entry plans for all three budgets.
- **How to run**: `bash scripts/evaluate.sh` (train slice, `scoring/scores.json`);
  the hidden test is `bash scripts/evaluate_test.sh`.

### Reference values (hidden test, reproduced FlexiDiT reference, seed 0)

| entry | reference | seed std (3 seeds) | pre-trained model, fewer steps (same compute) | pre-trained model, full compute |
|---|---|---|---|---|
| budget_70 | 30.47 | 0.07 | 31.84 | 29.62 |
| budget_65 | 31.13 | 0.04 | 32.43 | 29.62 |
| budget_60 | 32.33 | 0.10 | 33.03 | 29.62 |

Train slice (CIFAR-10 training subset, public noise): reference 30.65 / 31.23 /
32.02, fewer-steps baseline 32.23 / 32.45 / 32.91, full compute 29.63.

### What a better method looks like

Lower FID at every budget, beyond the seed spread (~0.1): closer to the
full-compute model (29.6). Examples measured on the hidden test (mean gain
over the three budgets): longer fine-tuning +0.59, a larger adapter rank
+0.33, training concentrated on the noise levels where the cheap mode is used
+0.90. Using the cheap mode late in sampling, everywhere, or untrained is much
worse (-89, -96, -1.9).
