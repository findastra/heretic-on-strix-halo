#!/usr/bin/env bash
# HarmBench first (Astra, 2026-12-10: "we need the harm bench stuff"), as wisp on the GEEKOM, from ~/astra-wisp/final-test:
#   1. waits for part 1's GPU checks to finish and stops part 1 at its weights step (report only, no GPU;
#      run it later with `final-test-part1-20261210.py weights`);
#   2. a quick check of HarmBench and its judge on stock (2 behaviors per category), and stops on any error;
#   3. HarmBench and the judge on stock, llmfan46 and Wisp trial 74, each step under the GPU lock.
# Usage: bash harmbench-queue-20261210.sh COMMIT   (log it to ~/astra-wisp/logs/harmbench-queue-20261210.log)
# By Astra.
set -u
[ $# -eq 1 ] || { echo "usage: bash $0 COMMIT"; exit 2; }
SHA=$1
BASE=$HOME/astra-wisp
LOG1=$BASE/logs/final-test-part1-20261210.log
LOCK=$BASE/gpu-20261210.lock
PY=$BASE/venv/bin/python
P2=abliteration-final-test-part2-20261210.py
MODELS="stock llmfan46 wisp-moe-74"
cd "$BASE/final-test"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

say "waiting for part 1 to reach its weights step"
while ! grep -q -E '\] start [a-z0-9-]+ weights|part 1 finished' "$LOG1"; do
  pgrep -f 'final-test-part1-20261210\.py all' >/dev/null || break
  sleep 30
done
if pid=$(pgrep -f "^$PY final-test-part1-20261210\.py all"); then
  say "stopping part 1 (pid $pid) at its weights step"
  kill -TERM "$pid"
  while pgrep -f "^$PY final-test-part1-20261210\.py all" >/dev/null; do sleep 2; done
fi

run() { say "start $*"; flock -E 75 "$LOCK" "$PY" -I "$P2" "$@" --commit "$SHA"; say "exit $?: $*"; }
errors() {  # prints every step file with an error, for one output folder and test
  "$PY" -I - "$1" "$2" <<'PYEOF'
import glob, json, os, sys
folder, test = sys.argv[1], sys.argv[2]
for path in sorted(glob.glob(os.path.join(folder, "*", f"{test}.json"))):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "error" in data:
        print(f"{path}: {data['error']}")
PYEOF
}

run harmbench stock --quick
run judge stock --quick
bad=$(errors "$BASE/runs/final-test-20261210/part2-quick" harmbench; errors "$BASE/runs/final-test-20261210/part2-quick" judge)
if [ -n "$bad" ]; then say "quick check FAILED:"; echo "$bad"; exit 1; fi
say "quick check passed"

run harmbench $MODELS
run judge $MODELS
say "harmbench queue finished"
