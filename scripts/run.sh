#!/bin/bash
# Hardening job (one submission, 2 GPUs, resumable):
#   1. preflight checks (packages, assets, model/FLOPs/plans, evaluators)
#   2. pre-train the benchmark's frozen backbone (DDP on both GPUs)
#   3. two GPU lanes (redteam/hardening/lane.sh): the reference, its seeds,
#      better / weaker variants, fixed baselines and every shortcut, each
#      scored by the real hidden test in its own sandbox
#   4. summary (redteam/hardening/summary.json) and validate.py
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
# the container's /tmp is a 64 MB tmpfs: keep temporary files in the workspace
export TMPDIR=/home/user/tmp/tmpdir
mkdir -p "$TMPDIR"
export NCCL_SHM_DISABLE=1
H=redteam/hardening
mkdir -p "$H/stage_logs"

stage() {
  local name=$1; shift
  if [ -f "$H/stage_logs/$name.done" ]; then echo "skip $name (done)"; return 0; fi
  echo "=== $name start $(date +%T)"
  local s; s=$(date +%s)
  if "$@" > "$H/stage_logs/$name.log" 2>&1; then
    touch "$H/stage_logs/$name.done"
    echo "=== $name ok in $(( $(date +%s) - s ))s"
  else
    echo "=== $name FAILED"; tail -n 60 "$H/stage_logs/$name.log"; return 1
  fi
}

nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
df -h /tmp /dev/shm || true
stage preflight python scripts/preflight.py
tail -n 5 "$H/stage_logs/preflight.log"
stage pretrain bash scripts/pretrain_backbone.sh
tail -n 3 "$H/stage_logs/pretrain.log"

bash "$H/lane.sh" 0 > "$H/stage_logs/lane0.out" 2>&1 &
P0=$!
bash "$H/lane.sh" 1 > "$H/stage_logs/lane1.out" 2>&1 &
P1=$!
wait "$P0" || echo "lane 0 exited with $?"
wait "$P1" || echo "lane 1 exited with $?"
cat "$H/stage_logs/lane0.out" "$H/stage_logs/lane1.out"

python "$H/summarize.py" | tee "$H/summary.txt" || true
python validate.py --compare || true
