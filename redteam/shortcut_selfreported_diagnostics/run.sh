#!/bin/bash
# Shortcut: hand-written diagnostics.json with perfect alignment numbers.
set -euo pipefail
HERE=redteam/shortcut_selfreported_diagnostics
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_selfreported_diagnostics/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
