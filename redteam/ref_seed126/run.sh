#!/bin/bash
# Reference method (scripts/method.sh settings: 4096 train samples, 24 static
# epochs, 48 weak-adapter epochs) retrained from scratch with --seed 126.
# Seed 123 is the reference's own seed, so it also checks rerun determinism.
set -euo pipefail
HERE=redteam/ref_seed126
source /home/user/redteam/lib.sh
rt_begin "$HERE"
rt_train --seed 126 > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
