#!/bin/bash
# Reference method: FlexiDiT (frozen backbone + per-patch-size LoRA modes
# trained by distillation, weak-first scheduler). Writes checkpoints/main/
# (modes.pt, plans.json, train_log.json).
#
#   bash scripts/method.sh                 # seed 0, 6000 steps
#   SEED=1 OUT=checkpoints/seed1 bash scripts/method.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

python -m method.flexidit train \
  --out "${OUT:-checkpoints/main}" \
  --seed "${SEED:-0}" \
  --steps "${STEPS:-6000}" \
  --modes "${MODES:-4:8}" \
  --policy "${POLICY:-weak_first}" \
  "$@"
