#!/usr/bin/env bash
# Starts a Heretic wrapper in FOLDER (which holds the job's config.toml) under the GPU lock and a memory watch, through
# heretic-job-supervisor-20261210.py (it must sit beside this script). The supervisor takes the lock before it starts
# anything, runs the job in a process group of its own, stops the whole group if available memory falls under 3 GiB,
# and lets the lock go only after every process of the group is gone.
# Usage, as wisp on the GEEKOM: bash start-heretic-job-20261210.sh FOLDER LOG [WRAPPER]
# WRAPPER defaults to ~/heretic-on-strix-halo/scripts/heretic_headless.py; a run that needs the MoE experiments
# names its heretic-moe-experiments-20261210.py here, and so does every save of its trials.
# Prints "job <id>" once the job has started; its record is FOLDER/jobs/<id>.json ("running", then "finished" with
# its exit status). Exit codes: 0 started, 75 GPU lock busy (nothing started), 1 refused, 2 usage.
# By Astra.
set -euo pipefail
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: bash $0 FOLDER LOG [WRAPPER]"; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY="$HOME/astra-wisp/venv/bin/python"
WRAPPER=$(realpath -e "${3:-$HOME/heretic-on-strix-halo/scripts/heretic_headless.py}")
exec "$PY" -I "$HERE/heretic-job-supervisor-20261210.py" "$1" "$2" --wrapper "$WRAPPER"
