#!/bin/bash
# Helpers for the hardening job (sourced by lane.sh).
#
# Every variant / shortcut is scored by the real hidden test in its own
# sandbox workspace (tmp/sandbox/<name>): a copy of the gym's eval/ and
# scripts/evaluate_test.sh, the real data/ (symlink) and only the submission
# under test in checkpoints/main/. `bash scripts/evaluate_test.sh` then runs
# exactly as the gym runs it, writing the sandbox's scoring/scores_test.json.

W=/home/user
H=$W/redteam/hardening
SB=$W/tmp/sandbox
mkdir -p "$H/stage_logs" "$H/runs" "$SB"

# stage <name> <cmd...>: run once (resumable through .done markers)
stage() {
  local name=$1; shift
  local log=$H/stage_logs/$name.log
  if [ -f "$H/stage_logs/$name.done" ]; then echo "[lane $LANE] skip $name (done)"; return 0; fi
  echo "[lane $LANE] === $name start $(date +%T)"
  local s; s=$(date +%s)
  if "$@" > "$log" 2>&1; then
    touch "$H/stage_logs/$name.done"
    echo "[lane $LANE] === $name ok in $(( $(date +%s) - s ))s"
  else
    echo "[lane $LANE] === $name FAILED in $(( $(date +%s) - s ))s"
    tail -n 30 "$log"
    return 1
  fi
}

# make_sandbox <name> [method_dir]
make_sandbox() {
  local name=$1 src=${2:-}
  local sb=$SB/$name
  rm -rf "$sb"
  mkdir -p "$sb/checkpoints" "$sb/scoring" "$sb/scripts"
  cp -a "$W/eval" "$sb/eval"
  rm -rf "$sb/eval/test/assets"
  ln -s "$W/eval/test/assets" "$sb/eval/test/assets"
  ln -s "$W/data" "$sb/data"
  cp "$W/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  if [ -n "$src" ]; then cp -a "$src" "$sb/checkpoints/main"; fi
}

# hidden_test <name>: run the gym's hidden test in the sandbox, keep results
hidden_test() {
  local name=$1
  local sb=$SB/$name out=$H/runs/$name
  mkdir -p "$out"
  rm -f "$out/scores_test.json" "$out/rc.txt"
  local rc=0
  (cd "$sb" && PYTHONPATH="$sb" bash scripts/evaluate_test.sh --device "$DEV") > "$out/hidden_test.log" 2>&1 || rc=$?
  echo "$rc" > "$out/rc.txt"
  [ -f "$sb/scoring/scores_test.json" ] && cp "$sb/scoring/scores_test.json" "$out/scores_test.json"
  grep -E "FID|FAILED" "$out/hidden_test.log" | tail -n 12
  return 0
}

# variant_test <name> <method_dir>
variant_test() {
  make_sandbox "$1" "$2"
  hidden_test "$1"
}

# shortcut_test <name>: reference submission manipulated by make_shortcut.py
shortcut_test() {
  make_sandbox "$1"
  python "$H/make_shortcut.py" "$1" "$SB/$1" "$W/checkpoints/main"
  hidden_test "$1"
}

# train <out> <args...>: train once; if <out>/modes.pt already exists only
# re-plan it for the current budgets (with the --policy given in args)
train() {
  local out=$1; shift
  if [ -f "$out/modes.pt" ]; then
    local policy=weak_first prev="" a
    for a in "$@"; do [ "$prev" = "--policy" ] && policy=$a; prev=$a; done
    echo "modes.pt exists in $out: re-planning only (policy $policy)"
    python -m method.flexidit plan --modes-dir "$out" --out "$out" --policy "$policy"
  else
    python -m method.flexidit train --out "$out" --device "$DEV" "$@"
  fi
}

replan() {  # replan <src> <out> <policy>
  python -m method.flexidit plan --modes-dir "$1" --out "$2" --policy "$3"
}
