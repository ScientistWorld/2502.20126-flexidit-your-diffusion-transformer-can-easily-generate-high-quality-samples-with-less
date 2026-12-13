#!/bin/bash
# Reproduce the reference end to end inside the compute container
# (after scripts/download.sh): fine-tune the FlexiDiT modes on the committed
# pre-trained backbone (checkpoints/main), score the fixed baselines, and
# evaluate on the train slice (scores.json, scores_train.json) and the hidden
# test (scores_test.json), then validate.
#
# The hardening study (reference seeds, better/weaker variants, shortcut
# attempts through the hidden test) is redteam/hardening/lane.sh; see
# HARDENING.md.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
# the container's /tmp is a 64 MB tmpfs: keep temporary files in the workspace
export TMPDIR=/home/user/tmp/tmpdir
mkdir -p "$TMPDIR"

rm -rf checkpoints/main
bash scripts/reproduce.sh            # method.sh -> baseline.sh -> evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
