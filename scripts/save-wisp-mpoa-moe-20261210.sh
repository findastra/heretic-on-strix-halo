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
# start-heretic-job-20261210.sh (detached, under the GPU lock and the memory watchdog), logging to
# ~/astra-wisp/logs/wisp-mpoa-moe-save-20261210.log.
# By Astra.
set -euo pipefail
RUN="$HOME/astra-wisp/runs/wisp-mpoa-moe-20261210"
LOG="$HOME/astra-wisp/logs/wisp-mpoa-moe-save-20261210.log"
SAVED="$RUN/models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210"
PY="$HOME/astra-wisp/venv/bin/python"
WRAPPER="$HOME/heretic-moe-20261210/scripts/heretic-moe-experiments-20261210.py"
START="$HOME/astra-wisp/runs/start-heretic-job-20261210.sh"

IDX="${1:-}"
[[ "$IDX" =~ ^[0-9]+$ ]] || { echo "usage: bash $0 TRIAL_INDEX"; exit 2; }
[ -f "$WRAPPER" ] || { echo "no MoE experiments wrapper at $WRAPPER"; exit 1; }
cd "$RUN"
if [ -e "$SAVED" ]; then echo "$SAVED already exists"; exit 1; fi
if grep -q '^trial_index' config.toml; then echo "config.toml already has a trial_index line"; exit 1; fi
grep -q '^save_directory = "models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210"' config.toml || { echo "unexpected save_directory"; exit 1; }

cp -n config.toml config-before-save-20261210.toml
sed -i "/^save_directory = /a trial_index = $IDX  # the chosen trial's place in the save menu (2026-12-10)" config.toml
"$PY" -c 'import sys, tomllib; c = tomllib.load(open("config.toml", "rb")); assert c["trial_index"] == int(sys.argv[1]) and "trial_index" not in c["modifier"]["Abliteration"]; print("config.toml: trial_index =", c["trial_index"], "(top level)")' "$IDX"

bash "$START" "$RUN" "$LOG" "$WRAPPER"
