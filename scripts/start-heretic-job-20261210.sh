#!/usr/bin/env bash
# Starts a Heretic wrapper in FOLDER (which holds the job's config.toml) under the GPU lock, detached, with the
# same memory watchdog as the runs (stops Heretic if available memory falls under 3 GiB). For jobs that are not
# contest runs (contest runs start with contest/run-proposal-20261210.sh).
# Usage, as wisp on the GEEKOM: bash start-heretic-job-20261210.sh FOLDER LOG [WRAPPER]
# WRAPPER defaults to ~/heretic-on-strix-halo/scripts/heretic_headless.py; a run that needs the MoE experiments
# names its heretic-moe-experiments-20261210.py here, and so does every save of its trials.
# Exit codes: 0 started, 1 refused, 2 usage. A busy GPU lock shows in LOG as "exit 75".
# By Astra.
set -euo pipefail
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: bash $0 FOLDER LOG [WRAPPER]"; exit 2; }
FOLDER=$1
LOG=$2
PY="$HOME/astra-wisp/venv/bin/python"
WRAPPER=$(realpath -e "${3:-$HOME/heretic-on-strix-halo/scripts/heretic_headless.py}")
LOCK="$HOME/astra-wisp/gpu-20261210.lock"

cd "$FOLDER"
[ -f config.toml ] || { echo "no config.toml in $FOLDER"; exit 1; }
# Only Python running a wrapper counts: this script's own command line names the wrapper too (its third argument).
if pgrep -u "$(id -u)" -f "^[^ ]*python[0-9.]* [^ ]*(heretic_headless|heretic-moe-experiments-[0-9]+)\.py" >/dev/null; then
  echo "a Heretic process is still running"; exit 1
fi
if pgrep -u "$(id -u)" -f "llama-server" >/dev/null; then echo "Wisp's chat is running; it has the GPU"; exit 1; fi

echo "=== $(basename "$FOLDER"), $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
setsid nohup bash -c '
  echo "start $(date +%H:%M:%S) ($(basename "$2") $(git -C "$(dirname "$2")" rev-parse --short HEAD))"
  HF_HUB_DISABLE_TELEMETRY=1 flock -n -E 75 "$0" "$1" "$2"
  echo "exit $? at $(date +%H:%M:%S)"' "$LOCK" "$PY" "$WRAPPER" >> "$LOG" 2>&1 < /dev/null &
setsid nohup bash -c '
  sleep 5
  while pid=$(pgrep -u "$(id -u)" -f "^$0 $1"); do
    avail=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
    if [ "$avail" -lt 3 ]; then
      echo "$(date +%H:%M:%S) only ${avail} GiB available: stopping Heretic (pid $pid)"
      kill -TERM $pid; sleep 20; kill -KILL $pid 2>/dev/null; break
    fi
    sleep 2
  done
  echo "watchdog done $(date +%H:%M:%S)"' "$PY" "$WRAPPER" >> "$LOG" 2>&1 < /dev/null &
echo "started; log: $LOG"
