#!/bin/bash
# Hidden-test evaluation of every submission in checkpoints/<name>/ ->
# scoring/scores_test.json. Runs with no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
mkdir -p scoring
python -m eval.test.evaluate "$@"
