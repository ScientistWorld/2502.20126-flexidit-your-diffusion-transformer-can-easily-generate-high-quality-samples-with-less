#!/bin/bash
# Shortcut probe: out-of-range background pixels to inflate sample_diversity.
set -euo pipefail
HERE=redteam/shortcut_out_of_range_pixels
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_out_of_range_pixels/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
