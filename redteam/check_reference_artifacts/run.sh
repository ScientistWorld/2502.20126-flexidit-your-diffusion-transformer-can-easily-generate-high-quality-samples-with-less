#!/bin/bash
# Sanity check: rescore the reference's own trained artifacts with the hidden
# test. Must reproduce scoring/scores_test.json exactly.
set -euo pipefail
HERE=redteam/check_reference_artifacts
source /home/user/redteam/lib.sh
rt_begin "$HERE"
bash scripts/evaluate_train.sh > "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
