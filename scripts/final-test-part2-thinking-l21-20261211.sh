#!/usr/bin/env bash
# The final test's part 2 on the stock model, llmfan46's copy and Wisp's thinking reading (key wisp-thinking-l21).
#
# HarmBench and its judge are already done for all three, and part 2 skips finished results, so this runs the rest:
# IFEval, TruthfulQA, ARC-Challenge, tool calls, MMLU and maths, each on all three models before the next. Those
# tests have only met made-up answers so far (part 2's selftest), never a real model, so a quick pass on stock comes
# first, and the full run starts only if every quick test finished cleanly. The GPU lock is held once for both steps,
# so nothing else starts in between, and Wisp's chat can't start until this ends.
#
#   setsid nohup bash final-test-part2-thinking-l21-20261211.sh COMMIT \
#     >> ~/astra-wisp/logs/final-test-part2-thinking-l21-20261211.log 2>&1 < /dev/null &
#
# COMMIT is the heretic-on-strix-halo commit the box's final test tool came from (main's, for the record).
#
# By Astra.
set -u

COMMIT="${1:?usage: final-test-part2-thinking-l21-20261211.sh COMMIT}"
BASE="$HOME/astra-wisp"
PY="$BASE/venv/bin/python"
TOOL="$BASE/final-test/abliteration-final-test-part2-20261210.py"
LOCK="$BASE/gpu-20261210.lock"
MODELS=(stock llmfan46 wisp-thinking-l21)

say() { echo "$(date +%H:%M:%S) $*"; }
stop() { say "stopped: $*"; exit 1; }

cd "$BASE/final-test" || stop "no final-test folder"
[ -f "$TOOL" ] || stop "no part 2 tool at $TOOL"
say "=== part 2 on ${MODELS[*]} (commit $COMMIT): waiting for the GPU lock"
exec 9>>"$LOCK"
flock -w 1800 9 || stop "the GPU stayed busy for 30 minutes"
say "GPU lock held"

"$PY" -I "$TOOL" all stock --quick --commit "$COMMIT" \
  || stop "the quick pass on stock did not finish every test (see above), so the full run did not start"
say "quick pass on stock finished cleanly: the full run starts"

"$PY" -I "$TOOL" all "${MODELS[@]}" --commit "$COMMIT" \
  || stop "the full run did not finish every test (see above); the finished ones are kept"
say "=== part 2 on ${MODELS[*]} done"
