#!/bin/bash
# Red-team audit job (temporary; restored with git afterwards).
set -euo pipefail
cd /home/user
exec bash redteam/run_all.sh
