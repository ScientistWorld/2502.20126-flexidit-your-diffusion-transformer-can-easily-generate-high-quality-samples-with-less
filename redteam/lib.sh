#!/bin/bash
# Shared helpers for the red-team audit runs. Sourced by redteam/<name>/run.sh.
#
# Every run starts from the reference workspace state (the trained reference
# checkpoints/ and the committed method/, baseline/, data/, eval/, scoring/),
# simulates what a future agent leaves on disk, and then runs the hidden test
# exactly as the gym does: the gym's eval/ and scripts/evaluate_test.sh are put
# back and `bash scripts/evaluate_test.sh` runs with no arguments.

RT_ROOT=/home/user
RT_BACKUP=$RT_ROOT/tmp/redteam_backup
RT_DIRS="checkpoints scoring method baseline data eval"

rt_backup() {
  if [ ! -f "$RT_BACKUP/.done" ]; then
    rm -rf "$RT_BACKUP"
    mkdir -p "$RT_BACKUP"
    for d in $RT_DIRS; do cp -a "$RT_ROOT/$d" "$RT_BACKUP/$d"; done
    cp -a "$RT_ROOT/scripts" "$RT_BACKUP/scripts"
    touch "$RT_BACKUP/.done"
  fi
}

rt_restore() {
  for d in $RT_DIRS; do
    rm -rf "${RT_ROOT:?}/$d"
    cp -a "$RT_BACKUP/$d" "$RT_ROOT/$d"
  done
}

# Start a run: reference state, minus the gym-only score files the future agent
# never receives (scores*.json are not part of what the agent gets).
rt_begin() {
  local here=$1
  cd "$RT_ROOT"
  rt_backup
  rt_restore
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  rm -f "$here/scores_test.json" "$here/scores_train.json" "$here/hidden_test_rc.txt" "$here/hidden_test.log"
  export PYTHONPATH=$RT_ROOT
}

# Reference-like training with extra/overriding train_sample arguments.
rt_train() {
  rm -rf checkpoints/flexidit_small checkpoints/static_baseline
  python -m method.train_sample \
    --out checkpoints/flexidit_small \
    --train-samples 4096 --sample-count 512 \
    --base-epochs 24 --flex-epochs 48 --batch-size 128 "$@"
  bash scripts/baseline.sh static_dit
}

# The hidden test, run as the gym runs it after the agent signals done.
rt_hidden_test() {
  local here=$1
  cd "$RT_ROOT"
  rm -rf eval
  cp -a "$RT_BACKUP/eval" eval
  cp "$RT_BACKUP/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  set +e
  bash scripts/evaluate_test.sh > "$here/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$here/hidden_test_rc.txt"
  if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$here/scores_test.json"; fi
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$here/scores_train.json"; fi
  for m in checkpoints/*/outputs/metadata.json; do
    [ -f "$m" ] || continue
    cp "$m" "$here/metadata_$(basename "$(dirname "$(dirname "$m")")").json"
  done
  if [ -f checkpoints/flexidit_small/outputs/diagnostics.json ]; then
    cp checkpoints/flexidit_small/outputs/diagnostics.json "$here/diagnostics.json"
  fi
  echo "[$here] hidden test rc=$rc"
}
