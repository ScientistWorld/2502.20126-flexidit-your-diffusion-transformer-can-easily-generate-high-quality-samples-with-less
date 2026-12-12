#!/bin/bash
# Weaker variant, key idea removed: the weak (large-patch) mode is never
# adapted (0 weak-adapter epochs). It runs on the bilinear-projected patch
# weights with zero LoRA, so reduced-compute steps use an untrained mode.
set -euo pipefail
HERE=redteam/weaker_no_weak_adaptation
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --flex-epochs 0 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
