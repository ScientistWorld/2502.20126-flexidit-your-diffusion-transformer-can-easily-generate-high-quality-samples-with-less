# Progress

## Current state (iteration 11, hardening)

- **Benchmark**
  - Data: CIFAR-10.
  - Backbone: frozen pre-trained patch-2 DiT, `data/pretrained/dit_cifar10_ema.pt`
    (digest `4546b042…`).
  - Sampling: fixed 100-step DDPM.
  - Budgets: 70 / 65 / 60% of full compute.
  - Metric: FID-10K computed by the evaluator.
  - See `briefing/` and `scoring/`.
- **Reference** (`method/flexidit.py`, `scripts/method.sh`): the paper's
  Sec. 3.2 FlexiDiT, a patch-4 mode with LoRA rank 8 trained by distillation,
  used for the noisiest steps.
  - Hidden test: 30.47 / 31.13 / 32.33.
  - Train slice: 30.65 / 31.23 / 32.02.
- **Fixed baselines**
  - Fewer steps at the same compute: 31.84 / 32.43 / 33.03 (test).
  - Full compute: 29.62.
- **Hardening:** `HARDENING.md` covers seeds, better and weaker variants, the
  shortcut tests, the budget choice and headroom.
- **Validation:** `python validate.py` passes.

## History

- **Iterations 1–9:** built a procedural-blob benchmark with a 64-step schedule
  and self-reported metadata.
- **Iteration 10:** the red-team found that benchmark broken (REDTEAM.md).
- **Iteration 11:** rebuilt and hardened the benchmark (this state).
