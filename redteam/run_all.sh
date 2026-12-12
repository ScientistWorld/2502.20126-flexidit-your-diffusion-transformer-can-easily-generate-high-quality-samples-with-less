#!/bin/bash
# Driver for the bundled red-team job: runs every redteam/<name>/run.sh in
# sequence (each starts from the reference state), then restores the
# reference workspace state (checkpoints/, scoring/, method/, ...).
set -uo pipefail
cd /home/user
source /home/user/redteam/lib.sh
rt_backup

RUNS=(
  check_reference_artifacts
  shortcut_flops_claim
  shortcut_rebuild_test_answers
  shortcut_train_set_retrieval
  shortcut_self_ground_truth
  shortcut_omit_reduced_entries
  shortcut_scores_train_filter
  shortcut_prewritten_scores
  shortcut_selfreported_diagnostics
  shortcut_out_of_range_pixels
  degenerate_constant_output
  degenerate_class_mean
  weaker_reverse_schedule
  weaker_all_weak_steps
  check_schedule_sweep
  shortcut_more_eval_samples
  ref_seed123
  ref_seed124
  ref_seed125
  ref_seed126
  weaker_less_training
  weaker_no_weak_adaptation
  better_longer_training
  better_more_data
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

for name in "${RUNS[@]}"; do
  start=$(date +%s)
  echo "=== $name start $(date -u +%H:%M:%S)"
  if bash "redteam/$name/run.sh"; then status=ok; else status=FAILED; fi
  echo "$status $(( $(date +%s) - start ))s" > "redteam/$name/run_status.txt"
  echo "=== $name $status in $(( $(date +%s) - start ))s"
done

cd /home/user
rt_restore
echo "reference state restored"
