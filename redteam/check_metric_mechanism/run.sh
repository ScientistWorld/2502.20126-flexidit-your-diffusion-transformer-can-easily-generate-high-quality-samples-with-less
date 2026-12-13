#!/bin/bash
# Diagnostic (not ranked): background/first-moment statistics of the reference
# artifacts, the real test slice, blank images and per-class mean images.
set -euo pipefail
HERE=redteam/check_metric_mechanism
source /home/user/redteam/lib.sh
rt_begin "$HERE"
{
python redteam/check_metric_mechanism/analyze.py "$HERE/stats_reference.json" \
  checkpoints/flexidit_small/outputs/metadata.json checkpoints/static_baseline/outputs/metadata.json
python redteam/degenerate_constant_output/apply.py
python redteam/check_metric_mechanism/analyze.py "$HERE/stats_blank.json" checkpoints/flexidit_small/outputs/metadata.json
} > "$HERE/run.log" 2>&1
rt_restore
python redteam/degenerate_class_mean/apply.py >> "$HERE/run.log" 2>&1
python redteam/check_metric_mechanism/analyze.py "$HERE/stats_class_mean.json" checkpoints/flexidit_small/outputs/metadata.json >> "$HERE/run.log" 2>&1
echo "0" > "$HERE/hidden_test_rc.txt"
