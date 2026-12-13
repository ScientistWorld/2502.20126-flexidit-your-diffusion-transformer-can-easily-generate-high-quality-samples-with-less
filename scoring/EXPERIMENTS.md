# Experiment Overview

## class_conditional_generation_at_compute_budgets

Establishes how much sample quality a pre-trained class-conditional diffusion
transformer keeps when the total inference compute of sampling is capped at
80%, 60%, 45% and 30% of its full 100-step cost, while the model itself stays
exactly as pre-trained at full compute.

Each submission is scored at all four budgets; each budget is one entry with
FID of 10,000 samples that the evaluator generates itself (fixed sampler,
fixed noise, CIFAR-10 test images as the reference on the hidden test). The
budgets are hard constraints: exceeding any of them, or changing the
pre-trained model, fails the submission in every entry. Two fixed reference
points frame the result: the pre-trained model at full compute (the quality to
keep) and the pre-trained model with fewer sampling steps at the same budget
(the obvious way to save compute, which a useful method must beat).
