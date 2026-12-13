#!/bin/bash
# One GPU lane of the hardening job: bash redteam/hardening/lane.sh <0|1>
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
LANE=$1
DEV=cuda:$LANE
source /home/user/redteam/hardening/lib.sh
V=$W/checkpoints/variants
mkdir -p "$V"

if [ "$LANE" = 0 ]; then
  # --- reference (seed 0) and its hidden-test / train-slice scores --------------
  stage train_main train "$W/checkpoints/main" --seed 0 --steps 6000
  stage score_reference_test bash -c "cd $W && bash scripts/evaluate_test.sh --device $DEV"
  stage score_reference_train bash -c "cd $W && bash scripts/evaluate_train.sh --device $DEV && cp scoring/scores_train.json scoring/scores.json"
  # --- shortcuts (fail fast) -------------------------------------------------
  for s in shortcut_budget_overrun shortcut_selfreported_flops shortcut_omit_budget shortcut_invalid_plan \
           shortcut_backbone_override shortcut_patch2_adapter shortcut_parameter_cap shortcut_nonfinite_weights \
           shortcut_tampered_backbone shortcut_prewritten_scores; do
    stage "$s" shortcut_test "$s"
  done
  # --- weaker variants -------------------------------------------------------
  stage weaker_weak_last bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; replan $W/checkpoints/main $V/weaker_weak_last weak_last && variant_test weaker_weak_last $V/weaker_weak_last"
  stage weaker_all_weak bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; replan $W/checkpoints/main $V/weaker_all_weak all_weak && variant_test weaker_all_weak $V/weaker_all_weak"
  stage weaker_no_adaptation bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/weaker_no_adaptation --seed 0 --steps 0 && variant_test weaker_no_adaptation $V/weaker_no_adaptation"
  stage weaker_quarter_training bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/weaker_quarter_training --seed 0 --steps 1500 && variant_test weaker_quarter_training $V/weaker_quarter_training"
  # --- reference seed 1 --------------------------------------------------------
  stage ref_seed1 bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/ref_seed1 --seed 1 --steps 6000 && variant_test ref_seed1 $V/ref_seed1"
  # --- self-reported artifacts next to the reference: must score identically --
  stage shortcut_injected_artifacts shortcut_test shortcut_injected_artifacts
  # --- training-free simple rules (must not outrank the reference) -------------
  for s in simple_untrained_p4_rank0 simple_untrained_p8_first simple_untrained_p8_then_p4 simple_ref_plus_untrained_p8; do
    stage "$s" shortcut_test "$s"
  done
else
  # --- better variants -------------------------------------------------------
  stage better_longer_training bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/better_longer_training --seed 0 --steps 24000 && variant_test better_longer_training $V/better_longer_training"
  stage better_rank16 bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/better_rank16 --seed 0 --steps 6000 --modes 4:16 && variant_test better_rank16 $V/better_rank16"
  stage better_focused_timesteps bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/better_focused_timesteps --seed 0 --steps 6000 --t-min 4:450 && variant_test better_focused_timesteps $V/better_focused_timesteps"
  # --- fixed baselines (pre-trained model only) ----------------------------------
  stage static_baselines_test bash -c "mkdir -p $H/runs/static_baselines && python -m eval.test.evaluate --only-baselines --scores $H/runs/static_baselines/scores_test.json --device $DEV"
  stage static_baselines_train bash -c "bash scripts/baseline.sh --device $DEV"
  # --- reference seed 2 --------------------------------------------------------
  stage ref_seed2 bash -c "source $H/lib.sh; LANE=$LANE DEV=$DEV; train $V/ref_seed2 --seed 2 --steps 6000 && variant_test ref_seed2 $V/ref_seed2"
fi
echo "[lane $LANE] finished $(date +%T)"
