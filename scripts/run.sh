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

export TRAIN_SAMPLES=512
export SAMPLE_COUNT=64
export BASE_EPOCHS=2
export FLEX_EPOCHS=1
export BATCH_SIZE=64

bash scripts/reproduce.sh
