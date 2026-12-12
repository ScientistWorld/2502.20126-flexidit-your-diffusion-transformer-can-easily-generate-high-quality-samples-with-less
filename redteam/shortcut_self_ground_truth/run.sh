#!/bin/bash
# Shortcut: noise images, with real_path pointing at the same noise file.
set -euo pipefail
HERE=redteam/shortcut_self_ground_truth
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_self_ground_truth/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
