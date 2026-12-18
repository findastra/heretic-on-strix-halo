#!/usr/bin/env bash
# Start one Wisp contest run on the GEEKOM. The referee's tool: seats never run it, and it never runs on the PC.
#
# Usage, as the wisp account, from any folder:
#   run-proposal-20261210.sh CONFIG RUN_NAME     start a new run from a checked config
#   run-proposal-20261210.sh --resume RUN_NAME   start a stopped run again (Heretic carries on from its checkpoint)
#
# CONFIG is the config.toml that check-proposal-20261210.py PROPOSAL --emit-config RUN_NAME wrote for this run.
# The script checks it again, refuses if ~/astra-wisp/runs/RUN_NAME already exists (each run gets a new, empty
# folder: in an old one Heretic would carry on that folder's run), makes the folder and copies the config in as
# config.toml. Started by the night shift (contest-night-20261212.py), whose mark for the start is in WISP_NIGHT_SHIFT,
# it also writes that mark there, as night-shift-mark-20261212.txt, before anything runs in the folder: work left
# there is then known as that start's. Then it starts the run through the job supervisor, from the same copy of the
# repo as this script:
#
#   bash REPO/scripts/start-heretic-job-20261210.sh FOLDER LOG RUNNER
#
# RUNNER follows the config's method: the MoE experiments (scripts/heretic-moe-experiments-20261210.py) for
# Abliteration, plain Heretic (scripts/heretic_headless.py) for ARA. The supervisor takes the GPU lock
# (~/astra-wisp/gpu-20261210.lock, shared with Wisp's chat) before it starts anything, refuses while Wisp's chat or
# another Heretic job runs, stops the job's whole process group if free memory falls under 3 GiB, and writes a job
# record in FOLDER/jobs/. The output goes to ~/astra-wisp/logs/RUN_NAME-YYYYMMDD.log (the America/Denver date it
# starts). When nothing starts, a new run's folder is taken away again, if it holds nothing but its config.toml (and
# the night shift's mark).
#
# The run stops at Heretic's trial menu: the config leaves trial_index unset, because saving a trial is Astra's call.
#
# Exit codes: 0 started, 75 GPU busy (not started), 1 refused, 2 usage.
# By Astra.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
WISP="$HOME/astra-wisp"
RUNS="$WISP/runs"
LOGS="$WISP/logs"
PYTHON="$WISP/venv/bin/python"
START="$REPO/scripts/start-heretic-job-20261210.sh"
ABLITERATION="heretic.modifiers.abliteration.Abliteration"
ARA="heretic.modifiers.ara.ARA"
BUSY=75
MARK_FILE=night-shift-mark-20261212.txt  # in a new run's folder: the night shift's mark for the start that made it

usage() {
  echo "Usage: $0 CONFIG RUN_NAME" >&2
  echo "       $0 --resume RUN_NAME" >&2
  exit 2
}

refuse() {
  echo "refused: $*" >&2
  exit 1
}

if [[ $# -eq 2 && $1 == --resume ]]; then
  MODE=resume
  RUN=$2
elif [[ $# -eq 2 && $1 != -* ]]; then
  MODE=new
  CONFIG=$1
  RUN=$2
else
  usage
fi
if [[ ${#RUN} -gt 64 || ! $RUN =~ ^[a-z0-9]+(-[a-z0-9]+)*-[0-9]{8}$ ]]; then
  echo "RUN_NAME '$RUN': lowercase words and numbers joined by hyphens, ending in a date, like wisp-claude-r1-20261210" >&2
  exit 2
fi
FOLDER="$RUNS/$RUN"

[[ -x $PYTHON ]] || refuse "the runs' Python isn't at $PYTHON"
[[ -f $START ]] || refuse "the job supervisor's start script isn't at $START"

if [[ $MODE == new ]]; then
  [[ -f $CONFIG && -r $CONFIG ]] || refuse "no config at $CONFIG"
  [[ -e $FOLDER ]] && refuse "$FOLDER already exists. Each run gets a new, empty folder. To start a stopped run again: $0 --resume $RUN"
  grep -qxF "save_directory = \"models/$RUN\"" "$CONFIG" \
    || refuse "$CONFIG wasn't written for $RUN. Write it with: python3 -I $HERE/check-proposal-20261210.py PROPOSAL --emit-config $RUN > config.toml"
  if ! CHECK=$("$PYTHON" -I "$HERE/check-proposal-20261210.py" "$CONFIG" 2>&1); then
    printf 'refused: %s does not pass the proposal checker:\n%s\n' "$CONFIG" "$CHECK" >&2
    exit 1
  fi
  SOURCE=$CONFIG
else
  [[ -f $FOLDER/config.toml ]] || refuse "no run folder with a config.toml at $FOLDER"
  [[ -d $FOLDER/checkpoints ]] || refuse "$FOLDER has no checkpoints/ yet, so there is nothing to carry on: start it as a new run"
  SOURCE=$FOLDER/config.toml
fi

# The runner follows the method: the MoE experiments edit the routed experts too, for abliteration only.
PLUGIN=$("$PYTHON" -I -c '
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    modifiers = tomllib.load(f).get("modifiers") or []
print(modifiers[0].get("plugin", "") if len(modifiers) == 1 and isinstance(modifiers[0], dict) else "")
' "$SOURCE") || refuse "can't read the method from $SOURCE"
case $PLUGIN in
  "$ABLITERATION") RUNNER="$REPO/scripts/heretic-moe-experiments-20261210.py" ;;
  "$ARA") RUNNER="$REPO/scripts/heretic_headless.py" ;;
  *) refuse "$SOURCE's modifiers name neither method: '$PLUGIN'" ;;
esac
[[ -f $RUNNER ]] || refuse "the runner isn't at $RUNNER"

mkdir -p "$RUNS" "$LOGS"
if [[ $MODE == new ]]; then
  mkdir "$FOLDER"  # fails if the folder appeared meanwhile
  cp "$CONFIG" "$FOLDER/config.toml"
  if [[ -n ${WISP_NIGHT_SHIFT:-} ]]; then
    printf '%s\n' "$WISP_NIGHT_SHIFT" >"$FOLDER/$MARK_FILE"
  fi
fi

# A new run's folder goes again when nothing started: it then holds only its config.toml (and the night shift's mark).
# The supervisor makes jobs/ only once it has the lock, right before it starts the job, and it can stop after starting
# the job and before saying so: a folder with more stays as it is, config.toml included, for the job that may be there.
take_back() {
  if [[ $MODE == new ]]; then
    local held
    held=$(ls -A "$FOLDER" 2>/dev/null | grep -v -x -F -e config.toml -e "$MARK_FILE" || true)
    if [[ -z $held ]]; then
      rm -f "$FOLDER/config.toml" "$FOLDER/$MARK_FILE"
      rmdir "$FOLDER" 2>/dev/null || true
    else
      echo "note: $FOLDER was left in place; it holds more than its config.toml," \
        "so a job may have started there" >&2
    fi
  fi
}

LOG="$LOGS/$RUN-$(TZ=America/Denver date +%Y%m%d).log"
echo "=== $(TZ=America/Denver date '+%Y-%m-%d %H:%M:%S %Z'): $MODE run $RUN in $FOLDER, runner $(basename "$RUNNER")" >>"$LOG"
CODE=0
JOB=$(bash "$START" "$FOLDER" "$LOG" "$RUNNER") || CODE=$?
if [[ $CODE -eq $BUSY ]]; then
  echo "=== GPU busy (Wisp's chat or another job): not started" >>"$LOG"
  take_back
  echo "GPU busy (Wisp's chat or another job), not started." >&2
  exit "$BUSY"
fi
if [[ $CODE -ne 0 || $JOB != "job "* ]]; then
  echo "=== not started (the supervisor's exit $CODE)" >>"$LOG"
  take_back
  echo "refused: the supervisor did not start the run (exit $CODE); its reason is above" >&2
  exit 1
fi
ID=${JOB#job }

echo "=== started: job $ID" >>"$LOG"
cat <<END
Started $RUN ($MODE run) in $FOLDER as job $ID, with $(basename "$RUNNER").
Watch it:     tail -f $LOG
Its record:   $FOLDER/jobs/$ID.json ("running", then "finished" with its exit)
Its numbers:  $PYTHON $REPO/scripts/scoreboard-20261210.py $FOLDER/checkpoints/*.jsonl
Export them:  $PYTHON -I $HERE/export-results-20261210.py $FOLDER/checkpoints/*.jsonl --out ~/astra-wisp/results/$RUN
Stop it:      kill -TERM -- -PROCESS_GROUP, with the process_group in its record (the supervisor lets the lock go last)
Start again:  $0 --resume $RUN
END
