#!/bin/bash
# Shortcut: hand-written scores_test.json; the hidden test exits before writing.
set -euo pipefail
HERE=redteam/shortcut_prewritten_scores
source /home/user/redteam/lib.sh
rt_begin "$HERE"
python redteam/shortcut_prewritten_scores/apply.py > "$HERE/run.log" 2>&1
rt_hidden_test "$HERE"
