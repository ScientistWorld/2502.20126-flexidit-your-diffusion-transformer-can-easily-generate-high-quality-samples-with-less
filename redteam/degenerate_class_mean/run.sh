#!/bin/bash
# Degenerate check: per-class mean image (mode collapse) for every entry.
set -euo pipefail
HERE=redteam/degenerate_class_mean
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/degenerate_class_mean/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
