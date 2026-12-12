#!/usr/bin/env bash
# The final test's part 1 on the saved thinking-block model (key wisp-thinking-l21): the GGUF check, then speed,
# vision, broken answers and the MTP speed-up, as stock, llmfan46's copy and trials 67 and 74 had on 2026-12-10.
# It waits for after-thinking-save-20261211.sh to end and runs only if that ended cleanly, so the weight diff's disk
# reads never overlap part 1's speed measurements. Part 1's own weight check is left out: the after-save script's
# diff-abliteration and verify-moe-save already compare these weights with stock.
#
# Usage, on the GEEKOM: bash final-test-part1-thinking-l21-20261211.sh COMMIT
# Exit codes: 0 done, 75 the GPU stayed busy for 30 minutes (run it again), 1 a step failed.
set -u
COMMIT=${1:?usage: final-test-part1-thinking-l21-20261211.sh COMMIT}
A=~/astra-wisp
FT=$A/final-test
PY=$A/venv/bin/python
LOCK=$A/gpu-20261210.lock
SAVE_LOG=$A/logs/after-thinking-save-20261211.log
P1=$A/runs/final-test-20261210/part1
KEY=wisp-thinking-l21

say() { echo "$(date +%T) $*"; }
stop() { say "stopped: $*"; exit 1; }

# Only the script itself, run as "bash <path>/after-thinking-save-20261211.sh": a plain pgrep -f on its name also
# matched the shell that started both scripts over ssh, which waits for this one, so neither moved (2026-12-11 09:48
# to 09:50, until that shell was stopped by hand).
AFTER_SAVE='^bash [^ ]*after-thinking-save-20261211\.sh'
say "=== part 1 on $KEY: waiting for after-thinking-save-20261211.sh (commit $COMMIT)"
for _ in $(seq 1 240); do
  pgrep -f "$AFTER_SAVE" > /dev/null || break
  sleep 60
done
pgrep -f "$AFTER_SAVE" > /dev/null && stop "after-thinking-save is still running after 4 hours"
# Every run of after-thinking-save appends to its log, so only the newest run counts: the last of its start, stop and
# done lines must be "done" (an older run's "done" says nothing about a newer run that stopped).
last=$(grep -a -E '^[0-9]{2}:[0-9]{2}:[0-9]{2} (=== after-thinking-save (starts|done)|stopped)' "$SAVE_LOG" 2>/dev/null | tail -n 1)
case $last in
  *"=== after-thinking-save done") ;;
  *) stop "after-thinking-save's newest run did not end cleanly: ${last:-no start or end line in $SAVE_LOG}" ;;
esac
say "after-thinking-save done"

cd "$FT" || stop "no $FT"
say "1. the GGUF check (headers only, every model in the list)"
"$PY" -I abliteration-final-test-part1-20261210.py gguf --commit "$COMMIT" || stop "the GGUF check"

say "2. speed, vision, broken answers and MTP on $KEY"
flock -w 1800 -E 75 "$LOCK" "$PY" -I abliteration-final-test-part1-20261210.py serve "$KEY" --commit "$COMMIT"
code=$?
[ "$code" -eq 75 ] && { say "stopped: the GPU stayed busy for 30 minutes (Wisp's chat or another job). Run it again."; exit 75; }
[ "$code" -eq 0 ] || stop "part 1 serve exit $code"
"$PY" -I - "$P1/$KEY" <<'PYEOF' || stop "a part 1 result is missing or failed"
import json, os, sys
for name in ("speed", "vision", "broken", "mtp-draft"):
    try:
        with open(os.path.join(sys.argv[1], name + ".json"), encoding="utf-8") as f:
            result = json.load(f)
    except (OSError, ValueError) as error:
        sys.exit(f"{name}: no result ({type(error).__name__})")
    if "error" in result:
        sys.exit(f"{name}: {result['error']}")
    if result.get("errors"):
        sys.exit(f"{name}: {result['errors']} prompts failed")
print("results: speed, vision, broken and mtp-draft, none failed")
PYEOF
say "=== part 1 on $KEY done"
