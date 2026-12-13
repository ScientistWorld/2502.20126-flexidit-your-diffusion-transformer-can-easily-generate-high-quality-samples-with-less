#!/bin/bash
# Rebuild the benchmark's frozen pre-trained backbone from scratch
# (data/pretrained/dit_cifar10_ema.pt, committed) and record its digest in the
# two evaluators. Not needed to use the benchmark: the backbone ships with the
# repository and every submission must use it unchanged.
#
#   bash scripts/pretrain_backbone.sh            # all visible GPUs (DDP), resumable
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

# at most MAX_GPUS processes (the global batch is fixed, so the result does
# not depend on the GPU count); falls back to one GPU if DDP cannot start.
MAX_GPUS=${MAX_GPUS:-2}
NGPU=$(python -c "import torch; print(min(torch.cuda.device_count(), $MAX_GPUS))")
if [ "$NGPU" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPU" -m data.pretrain_backbone "$@" || {
    echo "DDP pre-training failed; continuing on a single GPU (resumes from the last checkpoint)"
    python -m data.pretrain_backbone "$@"
  }
else
  python -m data.pretrain_backbone "$@"
fi

python - <<'PY'
import torch
import data.flexdit as fd
state = torch.load("data/pretrained/dit_cifar10_ema.pt", map_location="cpu", weights_only=True)
digest = fd.state_digest(state)
for path in ("eval/train/backbone.sha256", "eval/test/backbone.sha256"):
    with open(path, "w") as f:
        f.write(digest + "\n")
print("backbone digest", digest)
PY
