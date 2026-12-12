#!/bin/bash
# Diagnostic (not ranked): quality versus number of weak-first steps on the
# reference checkpoint, 0..64 in steps of 8, scored by the hidden test as
# extra entries sweep_wXX. Shows whether the benchmark has a quality/compute
# trade-off at all. sweep_w00 must equal flexidit_100_compute.
set -euo pipefail
HERE=redteam/check_schedule_sweep
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/weaker_reverse_schedule/sample.py --mode sweep > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
