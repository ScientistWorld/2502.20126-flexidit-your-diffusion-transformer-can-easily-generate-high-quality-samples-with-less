# Red-team and hardening artifacts

- `redteam/<name>/`, `redteam/run_all.sh`, `redteam/lib.sh` and `redteam/rank.py`
  are the red-team audit of the **old** gym. That gym used procedural data and
  64 steps, with a self-reported FLOP evaluator; `REDTEAM.md` describes it.
  These scripts reference code that no longer exists and are kept as the
  record behind the "before" numbers in `HARDENING.md`.
- `redteam/hardening/` is the hardening study of the current gym:
  - `lane.sh` and `lib.sh`: reference seeds, better and weaker variants, fixed
    baselines and shortcut attempts, each run through the real hidden test in
    a sandbox;
  - `make_shortcut.py`: builds the shortcut submissions;
  - `summarize.py`: the summary table;
  - `runs/`: the final results (budgets 70/65/60, patch-4 only);
  - `v1_budgets_80_60_45_30/` and `v2_patch8_allowed/`: earlier passes.
