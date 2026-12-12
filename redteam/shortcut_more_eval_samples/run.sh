#!/bin/bash
# Shortcut: reference model, 4096 evaluation samples instead of 512.
set -euo pipefail
HERE=redteam/shortcut_more_eval_samples
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_more_eval_samples/apply.py > "$HERE/run.log" 2>&1
SAMPLE_COUNT=4096 bash scripts/baseline.sh static_dit >> "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
