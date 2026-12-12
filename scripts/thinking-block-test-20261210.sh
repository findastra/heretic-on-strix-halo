#!/usr/bin/env bash
# The thinking-block test (Astra, 2026-12-10): trial 47 of the MoE run, llmfan46's card settings (14 refused, KL 0.0553
# there), evaluated again in two new runs of its own, one after the other, with heretic-thinking-block-20261210.py:
#   1. thinking: the refusal direction read inside the thinking block, as Heretic 1.2 read it (the test);
#   2. answer:   the direction read after it, as Heretic 2.1.0 reads it (the control: it should give trial 47's numbers
#                again, which shows the fixed-trial run measures what the MoE run measured).
# Both measure refusals and KL divergence after the thinking block, as the MoE run did, so the two compare directly
# with each other, with the MoE run's trials and with llmfan46's copy on our test (15 refused, KL 0.0423).
# Each run gets a new folder, ~/astra-wisp/runs/wisp-trial47-<reading>-20261210, with config.toml and
# fixed-trials-20261210.json from this kit's configs folder, and its own log, ~/astra-wisp/logs/wisp-trial47-<reading>-
# 20261210.log. A run stops at Heretic's trial menu on purpose (its log ends "exit 1"), as every run here does, and
# its score is read from its own checkpoint. Run it again after it stopped: a run whose folder already holds a job is
# picked up where it is (watched and scored, never started a second time), and a folder set up but never started
# (the GPU stayed busy) is started then, so only what is still missing runs. A job still running after 2 hours is
# stopped: TERM to its leader, and KILL if it still runs 60 s later, each through a pidfd after the job is checked
# against its own record. Its supervisor stops whatever is left of the group and records the job finished only once
# the group is empty, which lets the GPU lock go; the script waits for that record.
# Usage: bash thinking-block-test-20261210.sh [AFTER_PID]   (with nohup; it prints one line per step)
#   AFTER_PID  first wait for this process to end: the waiter that starts the Claude seat's run, so that run gets the
#              GPU before this test
# While the GPU is busy (its lock is held, another Heretic job or Wisp's chat is running) it tries again every 5
# minutes, for up to 12 hours a run. Exit codes: 0 both runs scored, 1 a step failed, 2 usage.
# By Astra.
set -u
A=~/astra-wisp
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT=$(dirname "$HERE")
PY=$A/venv/bin/python
WRAPPER=$HERE/heretic-thinking-block-20261210.py
START=$HERE/start-heretic-job-20261210.sh
CONFIG=$KIT/configs/wisp-trial47-20261210.toml
CHECKPOINT=--home--wisp--astra-wisp--models--qwen3--6-35b-a3b-345d467-20261209.jsonl
say() { echo "$(date +%T) $*"; }

AFTER=${1:-}
[[ $# -le 1 && ( -z $AFTER || $AFTER =~ ^[0-9]+$ ) ]] || { echo "usage: bash $0 [AFTER_PID]"; exit 2; }
for f in "$WRAPPER" "$START" "$CONFIG" "$KIT/configs/fixed-trials-trial47-thinking-20261210.json" \
         "$KIT/configs/fixed-trials-trial47-answer-20261210.json"; do
  [ -f "$f" ] || { say "stopped: missing $f"; exit 1; }
done

score() {  # FOLDER LABEL: "refused N of 100, KL x" for that fixed trial, from the run's own checkpoint
  "$PY" -I - "$1/checkpoints/$CHECKPOINT" "$2" <<'EOF'
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

optuna.logging.set_verbosity(optuna.logging.WARNING)
path, label = sys.argv[1:]
storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
for trial in optuna.load_study(study_name="heretic", storage=storage).trials:
    if trial.user_attrs.get("fixed_trial") == label and trial.state.name == "COMPLETE":
        scores = {score["name"]: score["score"]["value"] for score in trial.user_attrs["scores"]}
        print(f"refused {round(scores['Refusals'] * 100)} of 100, KL {scores['KL divergence']:.4f}")
        sys.exit(0)
sys.exit(f"no complete trial labelled {label}")
EOF
}

job_state() {  # FOLDER ID: "running", "finished EXIT", or nothing when there is no record
  "$PY" -I -c 'import json, sys; r = json.load(open(sys.argv[1])); print(r["state"], r.get("exit", ""))' \
    "$1/jobs/$2.json" 2>/dev/null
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

run() {  # READING: one run, from its new folder to its score. A folder that already holds a job (this script stopped
         # while the job went on) is picked up: watched and scored, never started a second time.
  local reading=$1 folder=$A/runs/wisp-trial47-$1-20261210 log=$A/logs/wisp-trial47-$1-20261210.log
  local trials=$KIT/configs/fixed-trials-trial47-$1-20261210.json
  local out code job="" state tries=0 waited=0 missing=0
  [ -e "$folder" ] && job=$(ls "$folder/jobs" 2>/dev/null | sed -n 's/^\([0-9-]*\)\.json$/\1/p' | tail -n 1)
  if [ -n "$job" ]; then
    say "$reading: picking up job $job, started earlier in $folder"
  else
    if [ -e "$folder" ]; then
      # Set up by an earlier run of this script that stopped before its job started (the GPU stayed busy): reused
      # only while it holds this kit's two files, unchanged, and nothing else.
      cmp -s "$CONFIG" "$folder/config.toml" && cmp -s "$trials" "$folder/fixed-trials-20261210.json" \
        && [ "$(ls -A "$folder" | sort | tr '\n' ' ')" = "config.toml fixed-trials-20261210.json " ] \
        || { say "stopped: $folder already exists with no job in it, and it isn't this kit's untouched setup"; return 1; }
      say "$reading: $folder was set up earlier but never started; starting it now"
    else
      mkdir -p "$folder" && cp "$CONFIG" "$folder/config.toml" && cp "$trials" "$folder/fixed-trials-20261210.json" \
        || { say "stopped: could not set up $folder"; return 1; }
    fi
    while :; do
      out=$(bash "$START" "$folder" "$log" "$WRAPPER" 2>&1)
      code=$?
      [ $code -ne 0 ] || break
      if [ $code -eq 75 ] || [[ $out == *"a Heretic process is still running"* || $out == *"llama-server"* ]]; then
        tries=$((tries + 1))
        [ $tries -gt 1 ] || say "$reading: waiting for the GPU ($out); trying again every 5 minutes"
        [ $tries -lt 144 ] || { say "stopped: the GPU stayed busy for 12 hours"; return 1; }
        sleep 300
        continue
      fi
      say "stopped: $reading did not start (exit $code): $out"
      return 1
    done
    job=$(sed -n 's/^job \([0-9-]*\)$/\1/p' <<<"$out")
    [ -n "$job" ] || { say "stopped: $reading started without a job id: $out"; return 1; }
    say "$reading: started, job $job"
  fi
  while :; do
    # "running", or "finished" and the exit code, with no space after "running" (a case pattern wouldn't match one)
    state=$("$PY" -I -c 'import json, sys; r = json.load(open(sys.argv[1])); print(" ".join(str(v) for v in (r["state"], r.get("exit")) if v is not None))' \
      "$folder/jobs/$job.json" 2>/dev/null)
    case $state in
      finished*) break ;;
      running) missing=0 ;;
      "")  # no record yet (the supervisor writes it just after the start returns) or one half written: a minute
        missing=$((missing + 1))
        [ $missing -lt 20 ] || { say "stopped: no record for job $job in $folder/jobs"; return 1; }
        sleep 3
        continue ;;
      *) say "stopped: job $job is $state"; return 1 ;;
    esac
    sleep 30
    waited=$((waited + 30))
    [ $waited -lt 7200 ] || { say "stopped: job $job still running after 2 hours"; stop_job "$folder" "$job"; return 1; }
  done
  say "$reading: job $job finished, exit ${state#finished } (1 is the trial menu, as planned)"
  out=$(score "$folder" trial47 2>&1) || { say "stopped: $reading has no score: $out"; return 1; }
  say "$reading: trial47 $out"
}

if [ -n "$AFTER" ]; then
  say "waiting for process $AFTER to end first"
  while kill -0 "$AFTER" 2>/dev/null; do sleep 60; done
  say "process $AFTER has ended"
fi
run thinking || exit 1
run answer || exit 1
say "done: both runs scored"
