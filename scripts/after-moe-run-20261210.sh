#!/usr/bin/env bash
# After the MPOA run with the MoE experiments ends, one step at a time, stopping at the first step that fails:
#   1. waits for the run's own job record (RUN/jobs/RUN_JOB.json, from heretic-job-supervisor-20261210.py) to say
#      finished, and checks that the study finished all its trials (scoreboard --json: finished, complete = target),
#   2. saves the save menu's best-Score trial with save-wisp-mpoa-moe-20261210.sh and waits for that save's own job
#      record: exit 0, and a saved model,
#   3. check_saved_model.py on the saved model (GPU, under the lock): exit 0,
#   4. the saved model measured against stock on the run's own test (Heretic's evaluate_model, as for llmfan46's
#      copy; the saved weights are BF16, which can drop part of a small edit, so these are its real numbers): exit
#      0, with both numbers in that job's own lines of the log,
#   5. the weight diff against stock, into a new report for this invocation, then verify-moe-save on that report:
#      both exit 0,
#   6. only then its Q8_0 chat file.
# Which model Wisp's chat uses (wisp-current.gguf) does NOT change here: that stays Astra's choice.
# Usage: bash after-moe-run-20261210.sh RUN_JOB [FROM_STEP]   (with nohup; it prints one line per step)
#   RUN_JOB   the job id the run's start printed ("job <id>")
#   FROM_STEP start at this step (2 to 6) after a stop; the steps before it are not run again, but what they made
#             is checked (the finished study from step 1 always; the saved model from step 3 on)
# Exit codes: 0 done, 75 the GPU was busy at a GPU step (run it again with that step as FROM_STEP), 1 a step failed.
# By Astra.
set -u
A=~/astra-wisp
LOGS=$A/logs
EXP=~/heretic-moe-20261210
KIT=~/heretic-on-strix-halo
PY=$A/venv/bin/python
START=$A/runs/start-heretic-job-20261210.sh
LOCK=$A/gpu-20261210.lock
RUN=$A/runs/wisp-mpoa-moe-20261210
JOURNAL="$RUN/checkpoints/--home--wisp--astra-wisp--models--qwen3--6-35b-a3b-345d467-20261209.jsonl"
SAVED=$RUN/models/wisp-mpoa-moe-qwen3.6-35b-a3b-20261210
STOCK=$A/models/qwen3.6-35b-a3b-345d467-20261209
EVAL=$A/runs/wisp-eval-mpoa-moe-20261210
STAMP=$(TZ=America/Denver date +%Y%m%d-%H%M%S)
DIFF=$A/rea-diff-20261210/wisp-mpoa-moe-vs-stock-$STAMP.json
say() { echo "$(date +%T) $*"; }
stop() { say "stopped: $*"; exit 1; }
busy() { say "stopped at step $1: the GPU is busy (Wisp's chat or another job). Run again with FROM_STEP=$1."; exit 75; }

RUN_JOB=${1:-}
FROM=${2:-1}
[[ $RUN_JOB =~ ^[0-9]{8}-[0-9]{6}-[0-9]+$ && $FROM =~ ^[1-6]$ ]] || { echo "usage: bash $0 RUN_JOB [FROM_STEP 1-6]"; exit 2; }

job_state() {  # FOLDER ID: "running", "finished EXIT", or nothing when there is no record
  "$PY" -I -c 'import json, sys; r = json.load(open(sys.argv[1])); print(r["state"], r.get("exit", ""))' \
    "$1/jobs/$2.json" 2>/dev/null
}

wait_job() {  # FOLDER ID MINUTES: prints the job's exit status once its record says finished; 1 on timeout
  local waited=0 state
  while :; do
    state=$(job_state "$1" "$2")
    case $state in
      finished*) echo "${state#finished }"; return 0 ;;
      running) ;;
      *) say "job $2: ${state:-no record at $1/jobs/$2.json}" >&2; return 1 ;;
    esac
    sleep 20
    waited=$((waited + 20))
    [ "$waited" -lt $(($3 * 60)) ] || { say "gave up waiting for job $2 after $3 minutes" >&2; return 1; }
  done
}

start_job() {  # FOLDER LOG [WRAPPER]: prints the new job's id; returns the start's exit code (75 = GPU busy)
  local out code
  out=$(bash "$START" "$@" 2>&1)
  code=$?
  [ "$code" -eq 0 ] || { echo "$out" >&2; return "$code"; }
  sed -n 's/^job \([0-9-]*\)$/\1/p' <<<"$out" | tail -n 1
}

job_log() {  # LOG ID: only that job's lines, from its start line to its exit line
  awk -v id="(job $2)" 'index($0, id) && /^start / {on = 1} on {print} index($0, id) && /^exit / {on = 0}' "$1"
}

say "=== after-moe-run starts (run job $RUN_JOB, from step $FROM)"
code=$(wait_job "$RUN" "$RUN_JOB" 480) || stop "step 1: the run's job record"
say "run ended: exit $code"
best=$(PYTHONIOENCODING=utf-8 "$PY" "$A/wrapper-test/scoreboard-20261210.py" "$JOURNAL" --json | tail -n 1)
say "best on the save menu: $best"
read -r idx trial < <("$PY" -I -c '
import json, sys
b = json.loads(sys.argv[1])
if b.get("finished") is not True or not b.get("target") or b.get("complete") != b.get("target"):
    sys.exit("the study has not finished: %s of %s trials, finished=%s" % (b.get("complete"), b.get("target"), b.get("finished")))
print(b["trial_index"], b["trial"])' "$best") || stop "step 1: the study did not finish all its trials"
[ -n "${idx:-}" ] && [ -n "${trial:-}" ] || stop "step 1: no trial to save"

if [ "$FROM" -le 2 ]; then
  say "2. saving trial $trial (save-menu trial_index $idx)"
  out=$(bash "$A/runs/save-wisp-mpoa-moe-20261210.sh" "$idx" 2>&1)
  code=$?
  [ "$code" -eq 75 ] && busy 2
  [ "$code" -eq 0 ] || stop "step 2: the save script refused (exit $code): $(tail -n 1 <<<"$out")"
  job=$(sed -n 's/^job \([0-9-]*\)$/\1/p' <<<"$out" | tail -n 1)
  [ -n "$job" ] || stop "step 2: the save script printed no job id"
  code=$(wait_job "$RUN" "$job" 90) || stop "step 2: the save's job record"
  say "save: exit $code (job $job)"
  [ "$code" = 0 ] || stop "step 2: the save failed"
fi
[ -f "$SAVED/config.json" ] || stop "no saved model at $SAVED"
sleep 10

if [ "$FROM" -le 3 ]; then
  say "3. check_saved_model"
  flock -n -E 75 "$LOCK" "$PY" "$KIT/scripts/check_saved_model.py" "$SAVED" > "$LOGS/wisp-mpoa-moe-check-$STAMP.log" 2>&1
  code=$?
  [ "$code" -eq 75 ] && busy 3
  say "check exit $code"
  [ "$code" -eq 0 ] || stop "step 3: check_saved_model failed (log: wisp-mpoa-moe-check-$STAMP.log)"
  sleep 10
fi

if [ "$FROM" -le 4 ]; then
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
  job=$(start_job "$EVAL" "$LOGS/wisp-eval-mpoa-moe-20261210.log")
  code=$?
  [ "$code" -eq 75 ] && busy 4
  [ "$code" -eq 0 ] && [ -n "$job" ] || stop "step 4: the eval did not start (exit $code)"
  code=$(wait_job "$EVAL" "$job" 60) || stop "step 4: the eval's job record"
  numbers=$(job_log "$LOGS/wisp-eval-mpoa-moe-20261210.log" "$job" | tr '\r' '\n' \
    | grep -a -E '^\s*\* (Refusals|KL divergence):' | tail -n 2 | tr -s ' ' | paste -sd ' ')
  say "eval: $numbers exit $code (job $job)"
  [ "$code" = 0 ] && grep -q 'Refusals' <<<"$numbers" && grep -q 'KL divergence' <<<"$numbers" \
    || stop "step 4: the eval failed or printed no numbers"
  sleep 10
fi

if [ "$FROM" -le 5 ]; then
  say "5. weight diff against stock, and the routed experts' edit"
  mkdir -p "$(dirname "$DIFF")"
  nice -n 10 "$PY" -I "$EXP/scripts/diff-abliteration-20261210.py" "$STOCK" "$SAVED" "$DIFF" \
    > "$LOGS/wisp-mpoa-moe-diff-$STAMP.log" 2>&1
  code=$?
  say "diff exit $code ($DIFF)"
  [ "$code" -eq 0 ] || stop "step 5: the diff found problems (log: wisp-mpoa-moe-diff-$STAMP.log)"
  "$PY" -I "$EXP/scripts/verify-moe-save-20261210.py" "$DIFF" "$JOURNAL" "$trial" \
    --base "$(basename "$STOCK")" --edited "$(basename "$SAVED")" > "$LOGS/wisp-mpoa-moe-verify-$STAMP.log" 2>&1
  code=$?
  say "verify exit $code: $(tail -n 1 "$LOGS/wisp-mpoa-moe-verify-$STAMP.log")"
  [ "$code" -eq 0 ] || stop "step 5: the save does not carry the trial's routed-expert edit"
fi

say "6. Q8_0 chat file"
nice -n 10 python3 "$KIT/scripts/convert-to-gguf-20261210.py" "$SAVED" "$A/models/gguf/wisp-mpoa-moe-trial${trial}-q8_0-20261210.gguf" \
  --outtype q8_0 > "$LOGS/wisp-mpoa-moe-gguf-$STAMP.log" 2>&1
code=$?
say "gguf exit $code"
[ "$code" -eq 0 ] || stop "step 6: the conversion failed"
say "=== after-moe-run done"
