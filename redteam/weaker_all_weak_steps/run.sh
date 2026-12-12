#!/bin/bash
# Weaker variant, powerful refinement removed: every reduced-compute entry is
# sampled with all 64 steps in the weak mode (honest normalized FLOPs ~0.271).
# The weak mode was only adapted on t >= 16, so the last 16 steps run it out of
# its training range. Reuses the reference checkpoints (no training).
set -euo pipefail
HERE=redteam/weaker_all_weak_steps
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/weaker_reverse_schedule/sample.py --mode all_weak > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
