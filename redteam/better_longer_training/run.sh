#!/bin/bash
# Better variant: same method and data, 4x the training (96 static epochs,
# 192 weak-adapter epochs). The static loss is still falling at epoch 24 in the
# reference log, so this should be a genuinely better generator.
set -euo pipefail
HERE=redteam/better_longer_training
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --base-epochs 96 --flex-epochs 192 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
