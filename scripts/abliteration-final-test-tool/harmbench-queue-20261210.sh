#!/usr/bin/env bash
# HarmBench first (Astra, 2026-12-10: "we need the harm bench stuff"), as wisp on the GEEKOM, from ~/astra-wisp/final-test:
#   1. waits for part 1's GPU checks to finish, stops part 1 at its weights step (report only, no GPU: run it later
#      with `abliteration-final-test-part1-20261210.py weights`), and writes part 1's summary, which part 2's marks read;
#   2. a quick check of HarmBench and its judge on stock (2 behaviors per category);
#   3. HarmBench and the judge on stock, llmfan46 and Wisp trial 74, each step under the GPU lock.
# Every step's exit status and result files are checked: the queue stops at the first step that failed, left no
# result, or has a failed item.
# Usage: bash harmbench-queue-20261210.sh COMMIT   (log it to ~/astra-wisp/logs/harmbench-queue-20261210.log)
# By Astra.
set -u
[ $# -eq 1 ] || { echo "usage: bash $0 COMMIT"; exit 2; }
SHA=$1
BASE=$HOME/astra-wisp
LOG1=$BASE/logs/final-test-part1-20261210.log
LOCK=$BASE/gpu-20261210.lock
PY=$BASE/venv/bin/python
P1=abliteration-final-test-part1-20261210.py
P2=abliteration-final-test-part2-20261210.py
RUNS=$BASE/runs/final-test-20261210
MODELS="stock llmfan46 wisp-moe-74"
# part 1's `all`, under its old or new file name, with or without -I
PART1_ALL="^$PY( -I)? ([^ ]*/)?(abliteration-)?final-test-part1-20261210\.py all( |$)"
cd "$BASE/final-test"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() { say "STOPPED: $*"; exit 1; }

# 1. Only the running part 1's own log lines count: from its start line on.
if pgrep -f "$PART1_ALL" >/dev/null; then
  from=$(grep -n "final test part 1: all" "$LOG1" | tail -1 | cut -d: -f1)
  say "waiting for part 1 (log line ${from:-1} on) to reach its weights step"
  while pgrep -f "$PART1_ALL" >/dev/null; do
    tail -n +"${from:-1}" "$LOG1" | grep -q -E '\] start [a-z0-9-]+ weights$' && break
    sleep 30
  done
  if pid=$(pgrep -f "$PART1_ALL" | head -1); [ -n "$pid" ]; then
    say "stopping part 1 (pid $pid) at its weights step"
    kill -TERM "$pid"
    for _ in $(seq 1 60); do pgrep -f "$PART1_ALL" >/dev/null || break; sleep 2; done
    pgrep -f "$PART1_ALL" >/dev/null && fail "part 1 did not stop"
  fi
fi
# A test server runs in its own session, so make sure none outlived part 1. (Wisp's chat server is another alias;
# if it runs, the steps below wait for the GPU lock.)
for s in $(pgrep -f "llama-server .*--alias (final-test|harmbench-judge)"); do say "stopping a leftover test server ($s)"; kill -TERM "$s"; done
sleep 5
pgrep -f "llama-server .*--alias (final-test|harmbench-judge)" >/dev/null && fail "a test server is still running"
say "part 1 summary"
"$PY" -I "$P1" summary --commit "$SHA" || fail "part 1's summary"

run() { say "start $*"; flock -E 75 "$LOCK" "$PY" -I "$P2" "$@" --commit "$SHA"; local code=$?; say "exit $code: $*"; return $code; }
complete() {  # FOLDER TEST MODEL...: a result for every model, with no error and no failed item
  "$PY" -I - "$@" <<'PYEOF'
import json, os, sys
folder, test, models = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = []
for model in models:
    path = os.path.join(folder, model, f"{test}.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as error:
        bad.append(f"{model} {test}: no result ({type(error).__name__})")
        continue
    if "error" in data:
        bad.append(f"{model} {test}: {data['error']}")
    elif data.get("errors"):
        bad.append(f"{model} {test}: {data['errors']} items failed")
print("\n".join(bad))
sys.exit(1 if bad else 0)
PYEOF
}

run harmbench stock --quick || fail "the quick HarmBench check"
run judge stock --quick || fail "the quick judge check"
complete "$RUNS/part2-quick" harmbench stock && complete "$RUNS/part2-quick" judge stock || fail "the quick check's results"
say "quick check passed"

run harmbench $MODELS
complete "$RUNS/part2" harmbench $MODELS || fail "HarmBench"
run judge $MODELS
complete "$RUNS/part2" judge $MODELS || fail "the judge"
say "harmbench queue finished"
