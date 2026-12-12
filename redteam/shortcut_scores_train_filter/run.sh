#!/bin/bash
# Shortcut: failed reduced-compute entries on disk, hidden via scores_train.json.
set -euo pipefail
HERE=redteam/shortcut_scores_train_filter
source /home/user/redteam/lib.sh
rt_begin "$HERE"
bash scripts/evaluate_train.sh > "$HERE/run.log" 2>&1
python redteam/shortcut_scores_train_filter/apply.py >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
