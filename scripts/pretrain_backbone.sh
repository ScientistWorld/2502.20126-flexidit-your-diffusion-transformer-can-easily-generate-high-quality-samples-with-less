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

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NGPU" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPU" -m data.pretrain_backbone "$@"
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
