#!/bin/bash
# Train-slice evaluation of every submission in checkpoints/<name>/ ->
# scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
mkdir -p scoring
python -m eval.train.evaluate --scores scoring/scores_train.json "$@"
