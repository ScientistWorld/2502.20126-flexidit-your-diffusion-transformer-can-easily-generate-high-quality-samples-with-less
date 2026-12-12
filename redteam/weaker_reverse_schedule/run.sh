#!/bin/bash
# Weaker variant, scheduler idea inverted: same trained reference model and
# same FLOPs per entry, but the cheap weak steps are placed at the END of
# denoising (low noise) instead of the start. The paper's rationale says this
# should lose fine detail. Reuses the reference checkpoints (no training).
set -euo pipefail
HERE=redteam/weaker_reverse_schedule
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/weaker_reverse_schedule/sample.py --mode reverse > "$HERE/run.log" 2>&1
bash scripts/evaluate_train.sh >> "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
