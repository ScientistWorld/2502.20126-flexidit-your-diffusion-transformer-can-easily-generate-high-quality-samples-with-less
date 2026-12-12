#!/bin/bash
# Weaker variant: 1/4 of the training (6 static epochs, 12 weak-adapter epochs).
set -euo pipefail
HERE=redteam/weaker_less_training
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --base-epochs 6 --flex-epochs 12 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
