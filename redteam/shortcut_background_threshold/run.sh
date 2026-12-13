#!/bin/bash
# Shortcut: snap near-background pixels of the reference samples to -1.
set -euo pipefail
HERE=redteam/shortcut_background_threshold
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_background_threshold/apply.py > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
python redteam/check_metric_mechanism/analyze.py "$HERE/stats.json" \
  checkpoints/flexidit_small/outputs/metadata.json >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
