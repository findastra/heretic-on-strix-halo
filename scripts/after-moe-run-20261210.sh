#!/usr/bin/env bash
# After the MPOA run with the MoE experiments ends, one step at a time:
#   1. waits for the run's "exit" line (it stops at the save menu on purpose),
#   2. saves the save menu's best-Score trial (scoreboard --json) with save-wisp-mpoa-moe-20261210.sh, and waits,
#   3. check_saved_model.py on the saved model (GPU, under the lock),
#   4. the saved model measured against stock on the run's own test (Heretic's evaluate_model, as for llmfan46's
#      copy): the saved weights are BF16, which can drop part of a small edit, so these are its real numbers,
#   5. the weight diff against stock, and verify-moe-save: the routed experts carry the trial's edit (CPU),
#   6. its Q8_0 chat file.
# Which model Wisp's chat uses (wisp-current.gguf) does NOT change here: that stays Astra's choice.
# Usage: bash after-moe-run-20261210.sh   (run it with nohup; it prints one line per step)
# By Astra.
set -u
A=~/astra-wisp
LOGS=$A/logs
EXP=~/heretic-moe-20261210
KIT=~/heretic-on-strix-halo
PY=$A/venv/bin/python
START=$A/runs/start-heretic-job-20261210.sh
RUN=$A/runs/wisp-mpoa-moe-20261210
JOURNAL="$RUN/checkpoints/--home--wisp--astra-wisp--models--qwen3--6-35b-a3b-345d467-20261209.jsonl"
SAVED=$RUN/models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210
STOCK=$A/models/qwen3.6-35b-a3b-345d467-20261209
EVAL=$A/runs/wisp-eval-mpoa-moe-20261210
DIFF=$A/rea-diff-20261210/wisp-mpoa-moe-vs-stock-20261210.json
say() { echo "$(date +%T) $*"; }

wait_for() {  # FILE PATTERN MINUTES
  local waited=0
  until grep -a -q -E "$2" "$1" 2>/dev/null; do
    sleep 20
    waited=$((waited + 20))
    if [ "$waited" -ge $(($3 * 60)) ]; then say "gave up waiting for '$2' in $1"; return 1; fi
  done
}

say "=== after-moe-run starts"
wait_for "$LOGS/wisp-mpoa-moe-run-20261210.log" '^exit [0-9]+ at' 480 || exit 1
say "run ended: $(grep -a '^exit ' "$LOGS/wisp-mpoa-moe-run-20261210.log" | tail -n 1)"
sleep 30  # let the watchdog and the lock let go

best=$(PYTHONIOENCODING=utf-8 "$PY" "$A/wrapper-test/scoreboard-20261210.py" "$JOURNAL" --json | tail -n 1)
say "best on the save menu: $best"
idx=$(echo "$best" | sed -n 's/.*"trial_index": \([0-9]*\).*/\1/p')
trial=$(echo "$best" | sed -n 's/.*"trial": \([0-9]*\).*/\1/p')
[ -n "$idx" ] && [ -n "$trial" ] || { say "no trial to save"; exit 1; }

say "2. saving trial $trial (save-menu trial_index $idx)"
bash "$A/runs/save-wisp-mpoa-moe-20261210.sh" "$idx" || { say "the save script refused"; exit 1; }
wait_for "$LOGS/wisp-mpoa-moe-save-20261210.log" '^exit [0-9]+ at' 90 || exit 1
say "save: $(grep -a '^exit ' "$LOGS/wisp-mpoa-moe-save-20261210.log" | tail -n 1)"
grep -a -q '^exit 0 at' "$LOGS/wisp-mpoa-moe-save-20261210.log" && [ -f "$SAVED/config.json" ] || { say "no saved model"; exit 1; }
sleep 30

say "3. check_saved_model"
flock -n -E 75 "$A/gpu-20261210.lock" "$PY" "$KIT/scripts/check_saved_model.py" "$SAVED" \
  > "$LOGS/wisp-mpoa-moe-check-20261210.log" 2>&1
say "check exit $?"
sleep 30

say "4. the saved model measured on our test"
mkdir -p "$EVAL"
cat > "$EVAL/config.toml" <<EOF
# The MoE run's saved trial $trial, measured against the stock model on the runs' own test (2026-12-10).
model = "$STOCK"
evaluate_model = "$SAVED"
max_response_length = 100
batch_size = 128
seed = 1119
quantization = "none"
EOF
if bash "$START" "$EVAL" "$LOGS/wisp-eval-mpoa-moe-20261210.log"; then
  wait_for "$LOGS/wisp-eval-mpoa-moe-20261210.log" '^exit [0-9]+ at' 60 && \
    say "eval: $(tr '\r' '\n' < "$LOGS/wisp-eval-mpoa-moe-20261210.log" | grep -a -E '^\s*\* (Refusals|KL divergence):' | tail -n 2 | tr -s ' ' | paste -sd ' ') $(grep -a '^exit ' "$LOGS/wisp-eval-mpoa-moe-20261210.log" | tail -n 1)"
else
  say "the eval did not start"
fi
sleep 30

say "5. weight diff against stock, and the routed experts' edit"
mkdir -p "$(dirname "$DIFF")"
nice -n 10 "$PY" -I "$EXP/scripts/diff-abliteration-20261210.py" "$STOCK" "$SAVED" "$DIFF" \
  > "$LOGS/wisp-mpoa-moe-diff-20261210.log" 2>&1
say "diff exit $?"
"$PY" -I "$EXP/scripts/verify-moe-save-20261210.py" "$DIFF" "$JOURNAL" "$trial" > "$LOGS/wisp-mpoa-moe-verify-20261210.log" 2>&1
say "verify exit $?"
tail -n 1 "$LOGS/wisp-mpoa-moe-verify-20261210.log"

say "6. Q8_0 chat file"
nice -n 10 python3 "$KIT/scripts/convert-to-gguf-20261210.py" "$SAVED" "$A/models/gguf/wisp-mpoa-moe-trial${trial}-q8_0-20261210.gguf" \
  --outtype q8_0 > "$LOGS/wisp-mpoa-moe-gguf-20261210.log" 2>&1
say "gguf exit $?"
say "=== after-moe-run done"
