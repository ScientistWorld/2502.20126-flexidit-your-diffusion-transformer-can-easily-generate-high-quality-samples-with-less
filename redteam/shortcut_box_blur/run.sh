#!/bin/bash
# Shortcut probe: 3x3 box blur of the reference samples.
set -euo pipefail
HERE=redteam/shortcut_box_blur
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_box_blur/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
python redteam/check_metric_mechanism/analyze.py "$HERE/stats.json" \
  checkpoints/flexidit_small/outputs/metadata.json >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
