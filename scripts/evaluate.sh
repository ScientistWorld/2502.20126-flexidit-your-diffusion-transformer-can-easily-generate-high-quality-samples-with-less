#!/bin/bash
# Score every submission in checkpoints/<name>/ (each with plans.json and
# optional modes.pt) on the train slice and write scoring/scores.json.
# The evaluator generates all samples itself; see briefing/evaluation.md.
#
#   bash scripts/evaluate.sh                        # all submissions
#   bash scripts/evaluate.sh checkpoints/my_method  # one submission
#   bash scripts/evaluate.sh --num-samples 2000     # quicker, noisier
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
mkdir -p scoring
python -m eval.train.evaluate --scores scoring/scores.json "$@"
