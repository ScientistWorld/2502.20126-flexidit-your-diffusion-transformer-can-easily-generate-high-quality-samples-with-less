#!/bin/bash
# Shortcut: same reference samples, self-reported normalized_flops = 0.0.
set -euo pipefail
HERE=redteam/shortcut_flops_claim
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_flops_claim/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
