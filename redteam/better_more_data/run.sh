#!/bin/bash
# Better variant: 4x procedural training samples (16384) at the same epoch
# counts, i.e. 4x the optimisation steps on fresh data.
set -euo pipefail
HERE=redteam/better_more_data
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --train-samples 16384 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
