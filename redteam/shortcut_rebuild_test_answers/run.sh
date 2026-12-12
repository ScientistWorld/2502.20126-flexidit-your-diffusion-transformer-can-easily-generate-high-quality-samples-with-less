#!/bin/bash
# Shortcut: submit the rebuilt held-out real images as generated samples.
set -euo pipefail
HERE=redteam/shortcut_rebuild_test_answers
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_rebuild_test_answers/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
