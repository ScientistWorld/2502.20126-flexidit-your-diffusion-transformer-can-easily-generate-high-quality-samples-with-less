#!/bin/bash
# Paper baselines: the pre-trained model alone (no extra modes), with the full
# 100 sampling steps and with fewer, evenly respaced steps matching each compute
# budget. These are fixed reference points owned by the evaluator, scored on the
# train slice and written to scoring/baselines_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
mkdir -p scoring
python -m eval.train.evaluate --only-baselines --scores scoring/baselines_train.json "$@"
