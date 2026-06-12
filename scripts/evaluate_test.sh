#!/bin/bash
# Held-out test-slice evaluator.
#
# Mirrors scripts/evaluate.sh's metadata contract while writing
# scoring/scores_test.json and requiring the same method entries that
# were scored by scripts/evaluate_train.sh when scores_train.json exists.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  mapfile -t metadata_paths < <(find checkpoints -path "*/outputs/metadata.json" -type f | sort)
  if [ "${#metadata_paths[@]}" -eq 0 ]; then
    echo "No metadata artifacts found under checkpoints/*/outputs/metadata.json" >&2
    exit 1
  fi
  set -- "${metadata_paths[@]}"
fi

required_args=()
if [ -f scoring/scores_train.json ]; then
  required_args=(--require-methods-from scoring/scores_train.json)
fi

python -m eval.test.evaluate --metadata "$@" --scores scoring/scores_test.json "${required_args[@]}"
