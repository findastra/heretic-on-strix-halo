#!/usr/bin/env bash
# Start one Wisp contest run on the GEEKOM. The referee's tool: seats never run it, and it never runs on the PC.
#
# Usage, as the wisp account, from any folder:
#   run-proposal-20261210.sh CONFIG RUN_NAME     start a new run from a checked config
#   run-proposal-20261210.sh --resume RUN_NAME   start a stopped run again (Heretic carries on from its checkpoint)
#
# CONFIG is the config.toml that check-proposal-20261210.py PROPOSAL --emit-config RUN_NAME wrote for this run.
# The script checks it again, refuses if ~/astra-wisp/runs/RUN_NAME already exists (each run gets a new, empty
# folder: in an old one Heretic would carry on that folder's run), makes the folder, copies the config in as
# config.toml, and starts Heretic there in the background exactly like every other run:
#
#   flock -n -E 75 ~/astra-wisp/gpu-20261210.lock ~/astra-wisp/venv/bin/python ~/heretic-on-strix-halo/scripts/heretic_headless.py
#
# with nohup, its output going to ~/astra-wisp/logs/RUN_NAME-YYYYMMDD.log (the America/Denver date it starts).
# Wisp's chat and the runs share that lock, so only one of them has the GPU at a time. When the lock is taken,
# nothing starts, the new folder is taken away again, and the script exits 75.
#
# The run stops at Heretic's trial menu: the config leaves trial_index unset, because saving a trial is Astra's call.
#
# Exit codes: 0 started, 75 GPU busy (not started), 1 refused or stopped at once, 2 usage.
# By Astra.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WISP="$HOME/astra-wisp"
RUNS="$WISP/runs"
LOGS="$WISP/logs"
LOCK="$WISP/gpu-20261210.lock"
PYTHON="$WISP/venv/bin/python"
HEADLESS="$HOME/heretic-on-strix-halo/scripts/heretic_headless.py"
BUSY=75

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

command -v flock >/dev/null || refuse "flock isn't installed"
[[ -x $PYTHON ]] || refuse "the runs' Python isn't at $PYTHON"
[[ -f $HEADLESS ]] || refuse "Heretic's headless runner isn't at $HEADLESS"

if [[ $MODE == new ]]; then
  [[ -f $CONFIG && -r $CONFIG ]] || refuse "no config at $CONFIG"
  [[ -e $FOLDER ]] && refuse "$FOLDER already exists. Each run gets a new, empty folder. To start a stopped run again: $0 --resume $RUN"
  grep -qxF "save_directory = \"models/$RUN\"" "$CONFIG" \
    || refuse "$CONFIG wasn't written for $RUN. Write it with: python3 -I $HERE/check-proposal-20261210.py PROPOSAL --emit-config $RUN > config.toml"
  if ! CHECK=$("$PYTHON" -I "$HERE/check-proposal-20261210.py" "$CONFIG" 2>&1); then
    printf 'refused: %s does not pass the proposal checker:\n%s\n' "$CONFIG" "$CHECK" >&2
    exit 1
  fi
  mkdir -p "$RUNS" "$LOGS"
  mkdir "$FOLDER"  # fails if the folder appeared meanwhile
  cp "$CONFIG" "$FOLDER/config.toml"
else
  [[ -f $FOLDER/config.toml ]] || refuse "no run folder with a config.toml at $FOLDER"
  [[ -d $FOLDER/checkpoints ]] || refuse "$FOLDER has no checkpoints/ yet, so there is nothing to carry on: start it as a new run"
  mkdir -p "$LOGS"
fi

LOG="$LOGS/$RUN-$(TZ=America/Denver date +%Y%m%d).log"
cd "$FOLDER"
echo "=== $(TZ=America/Denver date '+%Y-%m-%d %H:%M:%S %Z'): $MODE run $RUN in $FOLDER" >>"$LOG"
nohup flock -n -E "$BUSY" "$LOCK" "$PYTHON" "$HEADLESS" >>"$LOG" 2>&1 </dev/null &
PID=$!

# A taken lock makes flock exit at once; give it a moment to say so.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  kill -0 "$PID" 2>/dev/null || break
  sleep 0.3
done
if ! kill -0 "$PID" 2>/dev/null; then
  CODE=0
  wait "$PID" || CODE=$?
  if [[ $CODE -eq $BUSY ]]; then
    echo "=== GPU busy (Wisp's chat or another run): not started" >>"$LOG"
    if [[ $MODE == new ]]; then
      rm -f "$FOLDER/config.toml"
      rmdir "$FOLDER"
    fi
    echo "GPU busy (Wisp's chat or another run), not started." >&2
    exit "$BUSY"
  fi
  echo "The run stopped at once (exit $CODE). The end of its log, $LOG:" >&2
  tail -n 20 "$LOG" >&2
  exit 1
fi

echo "=== started: flock pid $PID" >>"$LOG"
cat <<EOF
Started $RUN ($MODE run) in $FOLDER; flock pid $PID holds the GPU lock.
Watch it:     tail -f $LOG
Its numbers:  $PYTHON ~/heretic-on-strix-halo/scripts/scoreboard-20261210.py $FOLDER/checkpoints/*.jsonl
Export them:  $PYTHON -I $HERE/export-results-20261210.py $FOLDER/checkpoints/*.jsonl --out ~/astra-wisp/results/$RUN
Stop it:      pkill -TERM -P $PID    (stops Heretic; the lock goes with it)
Start again:  $0 --resume $RUN
EOF
