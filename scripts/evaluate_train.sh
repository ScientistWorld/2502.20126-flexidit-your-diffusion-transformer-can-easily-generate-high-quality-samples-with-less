#!/bin/bash
# Visible train-slice evaluator.
#
# Mirrors scripts/evaluate.sh's metadata contract while writing
# scoring/scores_train.json instead of scoring/scores.json.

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

python -m eval.train.evaluate --metadata "$@" --scores scoring/scores_train.json
