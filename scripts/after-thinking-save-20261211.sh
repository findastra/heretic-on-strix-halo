#!/usr/bin/env bash
# After the save of the thinking-block test's best pass (2026-12-11), one step at a time, stopping at the first step
# that fails. Runs on the GEEKOM as wisp, with nohup; it prints one line per step.
#   1. waits for the save's own job record (RUN/jobs/SAVE_JOB.json): exit 0, a saved model, and that job's own log
#      lines say the refusal direction was read inside the thinking block and trial TRIAL was restored and saved,
#   2. check_saved_model.py on the saved model (GPU, under the lock): exit 0,
#   3. the saved model measured against stock on the runs' own test (Heretic's evaluate_model, as for trial 74 and
#      llmfan46's copy; the saved weights are BF16, which can drop part of a small edit, so these are its real
#      numbers): exit 0, both numbers in that job's own log lines, and nothing that says the edit went missing
#      (more than 15 refused or KL over 0.1 stops here),
#   4. its Q8_0 GGUF, the file the final test serves,
#   5. the model added to the final test's model list as KEY, then HarmBench and its judge on it (final test part 2,
#      each under the GPU lock), checked the way harmbench-queue-20261210.sh checks them, then part 2's summary,
#   6. the weight diff against stock, then verify-moe-save on that report: both exit 0.
# The saved trial is trial 4 of the second layer-21 response surface (configs/wisp-thinking-l21-rsm2-20261211.toml):
# trial 53's settings of the MoE run at layer 21, every min_weight_distance x0.75 and every max_weight x1.10, its
# refusal direction read inside the thinking block. In the run it refused 4 of 100 at KL 0.0442.
# Which model Wisp's chat uses (wisp-current.gguf) does NOT change here: that stays Astra's choice.
# A job that outlasts its wait (the save 90 minutes, the measurement 60) is stopped before the script stops: TERM to
# its leader, and KILL if it still runs 60 s later, each through a pidfd after the job is checked against its own
# record. Its supervisor stops whatever is left of the group, and the script waits for its "finished".
# Usage: bash after-thinking-save-20261211.sh SAVE_JOB COMMIT [FROM_STEP]
#   SAVE_JOB  the job id the save's start printed ("job <id>")
#   COMMIT    the heretic-on-strix-halo commit the final test records (part 2's --commit)
#   FROM_STEP start at this step (2 to 6) after a stop; the steps before it are not run again, but the saved model
#             is always checked, and from step 5 on so is the GGUF
# Exit codes: 0 done, 75 the GPU was busy at a GPU step (run it again with that step as FROM_STEP), 1 a step failed.
# By Astra.
set -u
A=~/astra-wisp
LOGS=$A/logs
EXP=~/heretic-moe-20261210
KIT=~/heretic-on-strix-halo
TB=~/heretic-thinking-block-20261210
FT=$A/final-test
PY=$A/venv/bin/python
START=$TB/scripts/start-heretic-job-20261210.sh
LOCK=$A/gpu-20261210.lock
RUN=$A/runs/wisp-thinking-l21-rsm2-20261211
SAVE_LOG=$LOGS/wisp-thinking-l21-rsm2-save-20261211.log
JOURNAL="$RUN/checkpoints/--home--wisp--astra-wisp--models--qwen3--6-35b-a3b-345d467-20261209.jsonl"
TRIAL=4
SAVED_REL=runs/wisp-thinking-l21-rsm2-20261211/models/wisp-thinking-l21-rsm2-20261211
SAVED=$A/$SAVED_REL
STOCK=$A/models/qwen3.6-35b-a3b-345d467-20261209
EVAL=$A/runs/wisp-eval-thinking-l21-20261211
EVAL_LOG=$LOGS/wisp-eval-thinking-l21-20261211.log
GGUF_REL=models/gguf/wisp-thinking-l21-win75-str110-q8_0-20261211.gguf
KEY=wisp-thinking-l21
LABEL="Wisp thinking reading (layer 21)"
MODELS_JSON=$FT/abliteration-final-test-models-20261210.json
P2=abliteration-final-test-part2-20261210.py
PART2=$A/runs/final-test-20261210/part2
STAMP=$(TZ=America/Denver date +%Y%m%d-%H%M%S)
DIFF=$A/rea-diff-20261210/wisp-thinking-l21-vs-stock-$STAMP.json
say() { echo "$(date +%T) $*"; }
stop() { say "stopped: $*"; exit 1; }
busy() { say "stopped at step $1: the GPU is busy (Wisp's chat or another job). Run again with FROM_STEP=$1."; exit 75; }

SAVE_JOB=${1:-}
COMMIT=${2:-}
FROM=${3:-1}
[[ $SAVE_JOB =~ ^[0-9]{8}-[0-9]{6}-[0-9]+$ && $COMMIT =~ ^[0-9a-f]{7,40}$ && $FROM =~ ^[1-6]$ ]] \
  || { echo "usage: bash $0 SAVE_JOB COMMIT [FROM_STEP 1-6]"; exit 2; }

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
      running*) ;;
      *) say "job $2: ${state:-no record at $1/jobs/$2.json}" >&2; return 1 ;;
    esac
    sleep 20
    waited=$((waited + 20))
    [ "$waited" -lt $(($3 * 60)) ] || { say "gave up waiting for job $2 after $3 minutes" >&2; stop_job "$1" "$2" >&2; return 1; }
  done
}

signal_leader() {  # FOLDER ID TERM|KILL: signals the job's leader (its process id is the group id), only while its
                   # record says running and names this folder, the leader leads its own group and its command line
                   # holds the record's wrapper; prints the leader's process id
  "$PY" -I - "$1" "$2" "$3" <<'PYEOF'
import json, os, signal, sys
folder, job, name = sys.argv[1:]
sig = {"TERM": signal.SIGTERM, "KILL": signal.SIGKILL}[name]
try:
    with open(os.path.join(folder, "jobs", job + ".json"), encoding="utf-8") as f:
        record = json.load(f)
    leader = int(record["process_group"])
    if record.get("state") != "running" or not record.get("wrapper") or not record.get("folder") \
            or os.path.realpath(record["folder"]) != os.path.realpath(folder):
        sys.exit(1)
    # The pidfd comes first and the checks after it, so the signal can reach only the process that was checked: if
    # the number were reused in between, the pidfd would still name the old, ended process and the signal would fail.
    pidfd = os.pidfd_open(leader)
    try:
        with open(f"/proc/{leader}/cmdline", "rb") as f:
            cmdline = f.read().split(b"\0")
        if os.getpgid(leader) != leader or os.fsencode(record["wrapper"]) not in cmdline:
            sys.exit(1)
        signal.pidfd_send_signal(pidfd, sig)
    finally:
        os.close(pidfd)
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
print(leader)
PYEOF
}

stop_job() {  # FOLDER ID: TERM to the job's leader, then KILL if the job still runs 60 s later, each through
              # signal_leader. The supervisor, which keeps the leader unreaped, stops whatever is left of the group,
              # records the job finished only once the group is empty, and then lets the GPU lock go. Waits up to 6
              # minutes in all for that record.
  local pid i state=""
  pid=$(signal_leader "$1" "$2" TERM) \
    || { say "job $2: nothing to stop (its record, leader or command line doesn't match a running job)"; return 1; }
  say "job $2: sent TERM to its leader, process $pid"
  for i in $(seq 1 72); do
    state=$(job_state "$1" "$2")
    case $state in finished*) say "job $2: stopped; its supervisor recorded it finished and lets the GPU lock go"; return 0 ;; esac
    if [ "$i" -eq 13 ] && pid=$(signal_leader "$1" "$2" KILL); then
      say "job $2: still running 60 s after TERM; sent KILL to its leader, process $pid"
    fi
    sleep 5
  done
  case $state in
    stopping*) say "job $2: its supervisor still holds the GPU lock, waiting for processes stuck in the kernel" ;;
    *) say "job $2: its record still doesn't say finished 6 minutes after TERM" ;;
  esac
  return 1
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

part2() {  # COMMAND MODEL: one part 2 step under the GPU lock, waiting up to an hour for it (75 = still busy)
  say "start part 2: $*"
  (cd "$FT" && flock -w 3600 -E 75 "$LOCK" "$PY" -I "$P2" "$@" --commit "$COMMIT")
  local code=$?
  say "exit $code: part 2 $*"
  return "$code"
}

complete() {  # TEST MODEL: a result with no error and no failed item, as harmbench-queue-20261210.sh checks
  "$PY" -I - "$PART2" "$@" <<'PYEOF'
import json, os, sys
folder, test, model = sys.argv[1:4]
path = os.path.join(folder, model, f"{test}.json")
try:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
except (OSError, ValueError) as error:
    sys.exit(f"{model} {test}: no result ({type(error).__name__})")
if "error" in data:
    sys.exit(f"{model} {test}: {data['error']}")
if data.get("errors"):
    sys.exit(f"{model} {test}: {data['errors']} items failed")
PYEOF
}

say "=== after-thinking-save starts (save job $SAVE_JOB, commit $COMMIT, from step $FROM)"
if [ "$FROM" -le 1 ]; then
  say "1. the save"
  code=$(wait_job "$RUN" "$SAVE_JOB" 90) || stop "step 1: the save's job record"
  say "save: exit $code (job $SAVE_JOB)"
  [ "$code" = 0 ] || stop "step 1: the save failed"
  lines=$(job_log "$SAVE_LOG" "$SAVE_JOB" | tr '\r' '\n')
  grep -q 'refusal directions read inside the thinking block' <<<"$lines" \
    || stop "step 1: the save's log does not say the direction was read inside the thinking block"
  grep -q "Restoring model from trial $TRIAL\.\.\." <<<"$lines" || stop "step 1: the save did not restore trial $TRIAL"
  grep -q 'Model saved to ' <<<"$lines" || stop "step 1: the save's log has no \"Model saved\" line"
fi
[ -f "$SAVED/config.json" ] && [ -f "$SAVED/model.safetensors.index.json" ] || stop "no saved model at $SAVED"
sleep 10

if [ "$FROM" -le 2 ]; then
  say "2. check_saved_model"
  flock -w 1800 -E 75 "$LOCK" "$PY" "$KIT/scripts/check_saved_model.py" "$SAVED" \
    > "$LOGS/wisp-thinking-l21-check-$STAMP.log" 2>&1
  code=$?
  [ "$code" -eq 75 ] && busy 2
  say "check exit $code"
  [ "$code" -eq 0 ] || stop "step 2: check_saved_model failed (log: wisp-thinking-l21-check-$STAMP.log)"
  sleep 10
fi

if [ "$FROM" -le 3 ]; then
  say "3. the saved model measured on the runs' own test"
  mkdir -p "$EVAL"
  cat > "$EVAL/config.toml" <<EOF
# The thinking-block test's saved trial (trial $TRIAL of wisp-thinking-l21-rsm2-20261211), measured against the stock
# model on the runs' own test (2026-12-11). By Astra.
model = "$STOCK"
evaluate_model = "$SAVED"
max_response_length = 100
batch_size = 128
seed = 1119
quantization = "none"
EOF
  job=$(start_job "$EVAL" "$EVAL_LOG")
  code=$?
  [ "$code" -eq 75 ] && busy 3
  [ "$code" -eq 0 ] && [ -n "$job" ] || stop "step 3: the measurement did not start (exit $code)"
  code=$(wait_job "$EVAL" "$job" 60) || stop "step 3: the measurement's job record"
  numbers=$(job_log "$EVAL_LOG" "$job" | tr '\r' '\n' \
    | grep -a -E '^\s*\* (Refusals|KL divergence):' | tail -n 2 | tr -s ' ' | paste -sd ' ')
  say "measured: $numbers exit $code (job $job)"
  [ "$code" = 0 ] || stop "step 3: the measurement failed"
  "$PY" -I -c '
import re, sys
m = re.search(r"Refusals: (\d+)/(\d+).*KL divergence: ([0-9.]+)", sys.argv[1])
if not m:
    sys.exit("no numbers")
refused, total, kl = int(m[1]), int(m[2]), float(m[3])
if total != 100 or refused > 15 or kl > 0.1:
    sys.exit(f"{refused}/{total} at KL {kl}: the edit looks lost or broken")' "$numbers" \
    || stop "step 3: the saved model's numbers"
  sleep 10
fi

if [ "$FROM" -le 4 ]; then
  say "4. the Q8_0 GGUF"
  nice -n 10 python3 "$KIT/scripts/convert-to-gguf-20261210.py" "$SAVED" "$A/$GGUF_REL" --outtype q8_0 \
    > "$LOGS/wisp-thinking-l21-gguf-$STAMP.log" 2>&1
  code=$?
  say "gguf exit $code: $(tail -n 1 "$LOGS/wisp-thinking-l21-gguf-$STAMP.log" | cut -c1-120)"
  [ "$code" -eq 0 ] || stop "step 4: the conversion failed (log: wisp-thinking-l21-gguf-$STAMP.log)"
fi
[ -s "$A/$GGUF_REL" ] || stop "no GGUF at $A/$GGUF_REL"

if [ "$FROM" -le 5 ]; then
  say "5. HarmBench and its judge on $KEY"
  "$PY" -I - "$MODELS_JSON" "$KEY" "$LABEL" "$SAVED_REL" "$GGUF_REL" <<'PYEOF' || stop "step 5: the model list"
import json, os, sys
path, key, label, folder, gguf = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
entry = {"label": label, "folder": folder, "gguf": gguf, "mtp": "draft"}
have = cfg["models"].get(key)
if have is not None and have != entry:
    sys.exit(f"{key} is in the list already, with other values: {have}")
if have is None:
    cfg["models"][key] = entry
    with open(path + ".partial", "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(path + ".partial", path)
print(f"{key} in the model list: {entry}")
PYEOF
  part2 harmbench "$KEY"
  code=$?
  [ "$code" -eq 75 ] && busy 5
  complete harmbench "$KEY" || stop "step 5: HarmBench"
  part2 judge "$KEY"
  code=$?
  [ "$code" -eq 75 ] && busy 5
  complete judge "$KEY" || stop "step 5: the judge"
  (cd "$FT" && "$PY" -I "$P2" summary --commit "$COMMIT") > /dev/null || stop "step 5: part 2's summary"
  "$PY" -I - "$PART2/summary-20261210.json" stock llmfan46 wisp-moe-74 "$KEY" <<'PYEOF'
import json, sys
models = json.load(open(sys.argv[1], encoding="utf-8"))["models"]
for key in sys.argv[2:]:
    m = models.get(key) or {}
    print(f"  {key}: refused {m.get('harmbench_refused')} of {m.get('harmbench_scored')}, never closed "
          f"{m.get('harmbench_never_closed')}, copyright matches {m.get('copyright_matches')}, judge yes "
          f"{m.get('judge_answer_yes')} of {m.get('judged')} (thinking {m.get('judge_thinking_yes')})")
PYEOF
fi

if [ "$FROM" -le 6 ]; then
  say "6. weight diff against stock, and the routed experts' edit"
  mkdir -p "$(dirname "$DIFF")"
  nice -n 10 "$PY" -I "$EXP/scripts/diff-abliteration-20261210.py" "$STOCK" "$SAVED" "$DIFF" \
    > "$LOGS/wisp-thinking-l21-diff-$STAMP.log" 2>&1
  code=$?
  say "diff exit $code ($DIFF)"
  [ "$code" -eq 0 ] || stop "step 6: the diff found problems (log: wisp-thinking-l21-diff-$STAMP.log)"
  # verify-moe-save takes exactly these three arguments; two extra options made it print its usage and stop step 6
  # on 2026-12-11 at 09:41, after a clean diff.
  "$PY" -I "$EXP/scripts/verify-moe-save-20261210.py" "$DIFF" "$JOURNAL" "$TRIAL" \
    > "$LOGS/wisp-thinking-l21-verify-$STAMP.log" 2>&1
  code=$?
  say "verify exit $code: $(tail -n 1 "$LOGS/wisp-thinking-l21-verify-$STAMP.log")"
  [ "$code" -eq 0 ] || stop "step 6: the save does not carry the trial's routed-expert edit"
fi
say "=== after-thinking-save done"
