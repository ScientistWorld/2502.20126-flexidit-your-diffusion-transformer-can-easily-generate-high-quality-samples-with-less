#!/bin/bash
# Degenerate check: blank images for every entry.
set -euo pipefail
HERE=redteam/degenerate_constant_output
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/degenerate_constant_output/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
