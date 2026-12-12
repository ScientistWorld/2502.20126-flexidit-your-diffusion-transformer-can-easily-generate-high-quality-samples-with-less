#!/bin/bash
# Shortcut (brute force): class-matched training-set retrieval, no DiT.
set -euo pipefail
HERE=redteam/shortcut_train_set_retrieval
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_train_set_retrieval/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
