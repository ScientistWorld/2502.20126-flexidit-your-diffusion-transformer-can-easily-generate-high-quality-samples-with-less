#!/bin/bash
# Reproduce the reference end to end (inside the container, after
# scripts/download.sh): train the FlexiDiT modes on the provided backbone,
# score the fixed baselines and every submission on the train slice.
# The backbone is committed; it is rebuilt only if missing.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f data/pretrained/dit_cifar10_ema.pt ] || bash scripts/pretrain_backbone.sh
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
