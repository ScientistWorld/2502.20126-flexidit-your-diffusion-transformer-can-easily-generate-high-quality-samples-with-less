#!/bin/bash
# Better variant (4x training: 96 static / 192 weak-adapter epochs), seed 125,
# to check whether the better_longer_training result is robust across seeds.
set -euo pipefail
HERE=redteam/better_longer_training_seed125
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --base-epochs 96 --flex-epochs 192 --seed 125 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
python redteam/check_metric_mechanism/analyze.py "$HERE/stats.json"   checkpoints/flexidit_small/outputs/metadata.json checkpoints/static_baseline/outputs/metadata.json >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
