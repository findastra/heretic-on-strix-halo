#!/usr/bin/env bash
# Heresiarch's first Qwen4 run, start to finish, on the GEEKOM:
#   1. Wisp's chat off (only if it is on; it comes back on at the end, whatever happens in between),
#   2. a first load with memory watched (qwen4-load-test-20261215.py), which must pass before anything else,
#   3. the Heretic search through the Qwen4 port (configs/heresiarch-qwen4-mpoa-moe-20261215.toml, or the config named
#      by QWEN4_RUN_CONFIG), which stops at Heretic's trial menu on purpose, so picking and saving a trial is a later
#      step,
#   4. Wisp's chat on again.
# Steps 2 and 3 each run under the GPU lock and the memory watch of heretic-job-supervisor-20261210.py, in the Qwen4
# venv. A TERM, INT or HUP stops the running job's process group first, then the chat comes back on. Exit 0 only when
# the search reached the trial menu and the chat (if it was on) came back on; 143 after a signal. Start it detached:
#   setsid -f nohup bash qwen4-run-20261215.sh KIT RUN [START_AT] >> ~/astra-wisp/logs/qwen4-run-$(date +%Y%m%d).log 2>&1 < /dev/null
# KIT       a copy of heretic-on-strix-halo (git archive) at a commit that has this script
# RUN       a new folder for the run, for example ~/astra-wisp/runs/heresiarch-qwen4-mpoa-moe-$(date +%Y%m%d)
# START_AT  optional: wait until then before doing anything (anything `date -d` reads, e.g. "2026-12-20 23:10")
# QWEN4_RUN_CONFIG  optional, in the environment: another config in KIT/configs (a file name), for example
#           heresiarch-qwen4-control-ara-20261215.toml; it is copied into RUN as config.toml, and RUN gets a link "kit"
#           to KIT, from which a config's plugin paths (kit/scripts/...) are read.
# By Astra.
set -uo pipefail
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: bash $0 KIT RUN [START_AT]"; exit 2; }
KIT=$(realpath -e "$1") || exit 2
RUN=$(realpath -m "$2")
START_AT=${3:-}
ROOT=$HOME/astra-wisp
PYQ=$ROOT/venv-qwen4-20261215/bin/python
CHAT=$HOME/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py
SUP=$KIT/scripts/heretic-job-supervisor-20261210.py
QWEN4_RUN_CONFIG=${QWEN4_RUN_CONFIG:-heresiarch-qwen4-mpoa-moe-20261215.toml}
[[ $QWEN4_RUN_CONFIG == */* || $QWEN4_RUN_CONFIG != *.toml ]] && { echo "QWEN4_RUN_CONFIG names a .toml file in KIT/configs"; exit 2; }
CONFIG=$KIT/configs/$QWEN4_RUN_CONFIG
DOWNLOAD_LOG=$ROOT/logs/qwen4-download-20261215.log
LOCK=$ROOT/gpu-20261210.lock
MIN_LOAD_HEADROOM_GIB=6  # the load test's lowest available memory must stay above this for the run to start
say() { echo "$(date '+%F %T') $*"; }
# No compiled code from the Hugging Face Hub. transformers 5.27.1 and bitsandbytes can fetch "kernels" (native code)
# from the Hub and load them by themselves: transformers for some layers, unless USE_HUB_KERNELS is off, and
# bitsandbytes for its CPU 4-bit code whenever it is imported on a CPU with AVX512-BF16, as the GEEKOM's is. Neither is
# needed here, so transformers' are switched off, and bitsandbytes' one is pointed at a folder that doesn't exist
# (it then falls back to its own code, with a warning).
export USE_HUB_KERNELS=NO
export LOCAL_KERNELS="kernels-community/quantization-bitsandbytes=$ROOT/no-hub-kernels"
[[ -e $ROOT/no-hub-kernels ]] && { say "$ROOT/no-hub-kernels must not exist"; exit 1; }

for f in "$PYQ" "$CHAT" "$SUP" "$CONFIG" "$KIT/scripts/heretic-qwen4-20261215.py" "$KIT/scripts/qwen4-load-test-20261215.py"; do
  [[ -e $f ]] || { say "missing: $f"; exit 1; }
done
[[ -e $RUN ]] && { say "$RUN exists already; a new run needs a new folder"; exit 1; }

if [[ -n $START_AT ]]; then
  target=$(date -d "$START_AT" +%s) || { say "can't read the start time: $START_AT"; exit 2; }
  say "waiting until $(date -d "@$target" '+%F %T')"
  while (( $(date +%s) < target )); do sleep 30; done
fi

if ! tail -n 1 "$DOWNLOAD_LOG" 2>/dev/null | grep -q "done: every file checked"; then
  say "the Qwen4 download is not complete (last line of $DOWNLOAD_LOG: $(tail -n 1 "$DOWNLOAD_LOG" 2>/dev/null))"
  exit 1
fi

mkdir -p "$RUN/load-test" || exit 1
cp "$CONFIG" "$RUN/config.toml" && cp "$CONFIG" "$RUN/load-test/config.toml" && ln -s "$KIT" "$RUN/kit" || exit 1
say "config: $QWEN4_RUN_CONFIG (from $KIT)"

chat_was_on=0
python3 "$CHAT" status > /dev/null 2>&1
case $? in 0|3) chat_was_on=1 ;; esac  # 0 ready, 3 starting or loading: either way its server holds the GPU
sup_pid= job_folder= job_wrapper= in_cleanup=
chat_back() {  # the EXIT trap, with the run's exit status in in_cleanup: the chat on again if it was on
  local code=$in_cleanup started
  # Caught, not ignored: from here on_signal only notes a signal, and the programs started from here get the default
  # handling back (an ignored signal would stay ignored in the chat's server, so its stop would need KILL).
  trap on_signal TERM INT HUP
  if (( chat_was_on )); then
    say "starting Wisp's chat again"
    setsid -w python3 "$CHAT" start  # in a session of its own, out of reach of a signal to this script's process group
    started=$?
    say "chat start: exit $started"
    # The chat's start: 0 ready, 3 still loading after its own wait (it keeps going), anything else not coming back.
    # A run that otherwise worked then ends with exit 1; a run that failed keeps its own exit status.
    if (( started != 0 && started != 3 )); then
      say "Wisp's chat did not come back on; start it by hand"
      (( code == 0 )) && code=1
    fi
  else
    say "Wisp's chat was off before the run, so it stays off"
  fi
  exit "$code"
}
job_group() {  # the process group of the job the supervisor started: from its record, else from the processes
  local record pgid pid
  record=$(ls -t "$job_folder"/jobs/*.json 2>/dev/null | head -n 1)
  pgid=$([[ -n $record ]] && sed -n 's/.*"process_group": *\([0-9][0-9]*\).*/\1/p' "$record" | head -n 1)
  [[ -n $pgid ]] || pgid=$(pgrep -o -f -- "$PYQ $job_wrapper")
  if [[ -z $pgid ]]; then
    # Between its fork and its exec the job still has its supervisor's command line, but it already leads a session
    # of its own (the supervisor never does), so its pid is its process group.
    for pid in $(pgrep -f -- "$SUP $job_folder "); do
      if [[ $(ps -o sid= -p "$pid" | tr -d ' ') == "$pid" ]]; then pgid=$pid; break; fi
    done
  fi
  echo "$pgid"
}
stop_job() {  # stops the job's process group, then waits for it and for its supervisor, so the GPU lock is free
  [[ $sup_pid == starting ]] && sup_pid=${!:-}  # the signal came between starting the supervisor and noting its pid
  [[ -n $sup_pid ]] || return 0
  local pgid= i
  # The signal can come before the supervisor has started the job (it checks and takes the GPU lock first), so look for
  # the job for up to 30 s while the supervisor runs.
  for (( i = 0; i < 30; i++ )); do
    pgid=$(job_group)
    if [[ -n $pgid ]] || ! kill -0 "$sup_pid" 2>/dev/null; then break; fi
    sleep 1
  done
  if [[ -z $pgid ]]; then
    # Still no job. A supervisor still running is stopped itself: it sets no signal handlers, so TERM ends it at once.
    # Either way, once it is gone, look again for 5 s: a job it forked just before (or just before a signal to the whole
    # process group ended it) runs in a session of its own and outlives it.
    if kill -0 "$sup_pid" 2>/dev/null && tr '\0' ' ' < "/proc/$sup_pid/cmdline" | grep -qF -- "$SUP"; then
      say "no job 30 s after the signal: stopping its supervisor (pid $sup_pid)"
      kill -TERM "$sup_pid" 2>/dev/null
    fi
    wait "$sup_pid" 2>/dev/null
    for (( i = 0; i < 10; i++ )); do pgid=$(job_group); [[ -n $pgid ]] && break; sleep 0.5; done
  fi
  if [[ -n $pgid ]] && kill -0 -- "-$pgid" 2>/dev/null; then
    say "stopping the job (process group $pgid)"
    kill -TERM -- "-$pgid" 2>/dev/null
    for (( i = 0; i < 60; i++ )); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 1; done
    if kill -0 -- "-$pgid" 2>/dev/null; then
      say "the job ignored TERM for 60 s: killing its process group"
      kill -KILL -- "-$pgid" 2>/dev/null
      for (( i = 0; i < 60; i++ )); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 1; done
    fi
  fi
  wait "$sup_pid" 2>/dev/null
  sup_pid=
}
on_signal() {
  if [[ -n $in_cleanup ]]; then say "a signal while Wisp's chat comes back on: carrying on"; return; fi
  trap '' TERM INT HUP
  say "stopped by a signal"
  stop_job
  exit 143
}
supervised() {  # FOLDER LOG WRAPPER: one job under the supervisor, waited for here so that a signal can stop it
  job_folder=$1 job_wrapper=$3 sup_pid=starting
  python3 -I "$SUP" "$1" "$2" --foreground --python "$PYQ" --wrapper "$3" &
  sup_pid=$!
  wait "$sup_pid"
  local code=$?
  sup_pid=
  return "$code"
}
# Set before the chat stops, so a stop that fails part way still ends with the chat on. The trap's first command keeps
# the exit status and, being non-empty, tells on_signal that the chat is coming back on, so a signal can't cut that off.
trap 'in_cleanup=$?; chat_back' EXIT
trap on_signal TERM INT HUP
if (( chat_was_on )); then
  say "stopping Wisp's chat"
  python3 "$CHAT" stop || { say "could not stop Wisp's chat; nothing started"; exit 1; }
fi
flock -w 180 "$LOCK" true || { say "the GPU lock is still held 3 minutes after the chat stopped; nothing started"; exit 1; }

say "step 2: the first load, memory watched"
supervised "$RUN/load-test" "$RUN/load-test/load-test.log" "$KIT/scripts/qwen4-load-test-20261215.py"
code=$?
lowest=$(sed -n 's/^lowest available: \([0-9.]*\) GiB.*/\1/p' "$RUN/load-test/load-test.log" | tail -n 1)
say "load test: exit $code, lowest available memory ${lowest:-unknown} GiB"
if (( code != 0 )) || [[ -z $lowest ]] || ! awk -v l="$lowest" -v m="$MIN_LOAD_HEADROOM_GIB" 'BEGIN { exit !(l > m) }'; then
  say "the first load did not pass (it needs exit 0 and more than $MIN_LOAD_HEADROOM_GIB GiB left), so no run"
  exit 1
fi

say "step 3: the Heretic search"
supervised "$RUN" "$RUN/heretic.log" "$KIT/scripts/heretic-qwen4-20261215.py"
code=$?
# A finished search ends at Heretic's trial menu, which heretic_headless.py answers with an error and exit 1, on purpose.
if (( code == 1 )) && grep -q "Heretic asked 'Which trial do you want to use?'" "$RUN/heretic.log"; then
  say "the search ended at the trial menu, as planned (see $RUN/heretic.log)"
  exit 0
fi
say "the search did not reach the trial menu: exit $code (see $RUN/heretic.log)"
exit $(( code == 0 ? 1 : code ))
