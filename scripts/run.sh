#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export TRAIN_SAMPLES=4096
export SAMPLE_COUNT=512
export BASE_EPOCHS=24
export FLEX_EPOCHS=48
export BATCH_SIZE=128

rm -rf checkpoints/flexidit_small checkpoints/static_baseline
bash scripts/reproduce.sh
