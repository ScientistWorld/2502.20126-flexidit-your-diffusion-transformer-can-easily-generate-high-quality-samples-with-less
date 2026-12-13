#!/bin/bash
# Red-team audit job 2 (temporary; restored with git afterwards).
set -euo pipefail
cd /home/user
exec bash redteam/run_all.sh check_metric_mechanism shortcut_background_threshold shortcut_box_blur better_longer_training_seed124 better_longer_training_seed125
