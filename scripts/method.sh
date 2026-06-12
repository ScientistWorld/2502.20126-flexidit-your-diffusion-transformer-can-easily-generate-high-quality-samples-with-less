#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python -m method.train_sample \
  --out checkpoints/flexidit_small \
  --train-samples "${TRAIN_SAMPLES:-4096}" \
  --sample-count "${SAMPLE_COUNT:-512}" \
  --base-epochs "${BASE_EPOCHS:-24}" \
  --flex-epochs "${FLEX_EPOCHS:-48}" \
  --batch-size "${BATCH_SIZE:-128}"

bash scripts/baseline.sh static_dit
bash scripts/evaluate.sh \
  checkpoints/static_baseline/outputs/metadata.json \
  checkpoints/flexidit_small/outputs/metadata.json
