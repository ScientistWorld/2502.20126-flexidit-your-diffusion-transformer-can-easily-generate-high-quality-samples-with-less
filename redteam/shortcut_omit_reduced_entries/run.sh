#!/bin/bash
# Shortcut: leave out every reduced-compute entry (the method saves no compute).
set -euo pipefail
HERE=redteam/shortcut_omit_reduced_entries
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_omit_reduced_entries/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
