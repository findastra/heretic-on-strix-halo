#!/usr/bin/env bash
# Saves the chosen trial of the MPOA run with the MoE experiments (runs on the GEEKOM as wisp, after the run has
# stopped at its menu). It saves with the run's own wrapper, scripts/heretic-moe-experiments-20261210.py: the
# trials' parameters include attn.out_proj, and the routed experts' edit is written into their fused tensors only
# when that wrapper merges the trial.
# Usage: bash save-wisp-mpoa-moe-20261210.sh TRIAL_INDEX
#   TRIAL_INDEX = the trial's position in Heretic's save menu, as scripts/pick-trial-20261209.py and the
#   scoreboard print it ("save-menu trial_index N").
# It writes trial_index into config.toml's top level (before the first [table]; appended at the end it would
# belong to [modifier.Abliteration]), keeps a copy of the config as it was, and starts the wrapper with
# start-heretic-job-20261210.sh (its supervisor holds the GPU lock and watches memory), logging to
# ~/astra-wisp/logs/wisp-mpoa-moe-save-20261210.log.
# The GPU lock is tried first, so a busy GPU changes nothing. If the job doesn't start (lock taken meanwhile, or
# refused), the trial_index line is taken out again, so the same command can simply be run again. A trial_index line
# for the same trial, left by an attempt that was stopped, is kept and used; one for another trial is refused.
# Prints "job <id>" when the save has started; its record is the run folder's jobs/<id>.json.
# Exit codes: 0 started, 75 GPU busy (nothing changed), 1 refused or not started, 2 usage.
# By Astra.
set -euo pipefail
RUN="$HOME/astra-wisp/runs/wisp-mpoa-moe-20261210"
LOG="$HOME/astra-wisp/logs/wisp-mpoa-moe-save-20261210.log"
SAVED="$RUN/models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210"
PY="$HOME/astra-wisp/venv/bin/python"
WRAPPER="$HOME/heretic-moe-20261210/scripts/heretic-moe-experiments-20261210.py"
START="$HOME/astra-wisp/runs/start-heretic-job-20261210.sh"
LOCK="$HOME/astra-wisp/gpu-20261210.lock"
MARK="# the chosen trial's place in the save menu (2026-12-10)"

IDX="${1:-}"
[[ "$IDX" =~ ^[0-9]+$ ]] || { echo "usage: bash $0 TRIAL_INDEX"; exit 2; }
[ -f "$WRAPPER" ] || { echo "no MoE experiments wrapper at $WRAPPER"; exit 1; }
cd "$RUN"
if [ -e "$SAVED" ]; then echo "$SAVED already exists: a saved model is never written over"; exit 1; fi
grep -q '^save_directory = "models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210"' config.toml || { echo "unexpected save_directory"; exit 1; }

check_index() {  # the top-level trial_index, or nothing
  "$PY" -I -c 'import sys, tomllib; c = tomllib.load(open("config.toml", "rb")); assert "trial_index" not in c["modifier"]["Abliteration"]; print(c.get("trial_index", ""))'
}
have=$(check_index)
added=no
if [ -n "$have" ] && [ "$have" != "$IDX" ]; then
  echo "config.toml already has trial_index = $have, not $IDX: put back config-before-save-20261210.toml first"
  exit 1
fi
if ! flock -n -E 75 "$LOCK" true; then
  echo "GPU busy (Wisp's chat or another job): nothing changed, try again later"
  exit 75
fi
if [ -z "$have" ]; then
  cp -n config.toml config-before-save-20261210.toml
  sed -i "/^save_directory = /a trial_index = $IDX  $MARK" config.toml
  added=yes
fi
[ "$(check_index)" = "$IDX" ] || { echo "config.toml: trial_index didn't land at the top level"; exit 1; }
echo "config.toml: trial_index = $IDX (top level)"

set +e
bash "$START" "$RUN" "$LOG" "$WRAPPER"
code=$?
set -e
if [ "$code" -ne 0 ]; then
  if [ "$added" = yes ]; then
    sed -i "/^trial_index = $IDX  # the chosen trial's place in the save menu/d" config.toml
    if [ -z "$(check_index)" ]; then
      echo "not started (exit $code): config.toml is back as it was"
    else
      echo "not started (exit $code), and config.toml still has trial_index: put back config-before-save-20261210.toml"
    fi
  else
    echo "not started (exit $code); config.toml keeps the trial_index = $IDX it already had"
  fi
  exit "$code"
fi
