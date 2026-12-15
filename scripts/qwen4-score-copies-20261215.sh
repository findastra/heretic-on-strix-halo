#!/usr/bin/env bash
# Scores published Qwen4 copies with Heretic's own test on the GEEKOM (score-qwen4-recipes-20261215.py), start to finish:
#   1. Wisp's chat off (only if it is on; it comes back on at the end, whatever happens in between),
#   2. the scorer, as one job under the GPU lock and the memory watch of heretic-job-supervisor-20261210.py, in the
#      Qwen4 venv, in RUN, with the Qwen4 run's own config (configs/heresiarch-qwen4-mpoa-moe-20261215.toml, so the
#      same model, prompts, scorers and batch size) and the recipes file,
#   3. Wisp's chat on again.
# A TERM, INT or HUP stops the job's process group first, then the chat comes back on. Exit 0 only when every recipe
# was scored (the scorer's exit 0) and the chat (if it was on) came back on; 143 after a signal. Start it detached:
#   setsid -f nohup bash qwen4-score-copies-20261215.sh KIT RUN RECIPES >> ~/astra-wisp/logs/qwen4-score-$(date +%Y%m%d).log 2>&1 < /dev/null
# KIT      a copy of heretic-on-strix-halo (git archive) at a commit that has this script
# RUN      a new folder for the job, for example ~/astra-wisp/runs/qwen4-copies-scoring-$(date +%Y%m%d)
# RECIPES  a recipes file for score-qwen4-recipes-20261215.py (configs/qwen4-copies-recipes-20261215.json); it is
#          copied into RUN, so its paths are absolute or relative to RUN
# QWEN4_RUN_CONFIG  optional, in the environment: another config in KIT/configs (a file name), for example
#          heresiarch-qwen4-answers-20261215.toml; it is copied into RUN as config.toml, and RUN gets a link "kit" to
#          KIT, from which a config's plugin paths (kit/scripts/...) are read.
# QWEN4_SCORER  optional, in the environment: another scorer in KIT/scripts (a file name) that reads RUN's config.toml
#          and recipes-20261215.json the same way, for example heresiarch-screening-20261215.py (whose plan is copied
#          in as the recipes file).
# The chat's handling and chat_back, job_group, stop_job, on_signal and supervised are qwen4-run-20261215.sh's.
# By Astra.
set -uo pipefail
[ $# -eq 3 ] || { echo "usage: bash $0 KIT RUN RECIPES"; exit 2; }
KIT=$(realpath -e "$1") || exit 2
RUN=$(realpath -m "$2")
RECIPES=$(realpath -e "$3") || exit 2
ROOT=$HOME/astra-wisp
PYQ=$ROOT/venv-qwen4-20261215/bin/python
CHAT=$HOME/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py
SUP=$KIT/scripts/heretic-job-supervisor-20261210.py
QWEN4_RUN_CONFIG=${QWEN4_RUN_CONFIG:-heresiarch-qwen4-mpoa-moe-20261215.toml}
[[ $QWEN4_RUN_CONFIG == */* || $QWEN4_RUN_CONFIG != *.toml ]] && { echo "QWEN4_RUN_CONFIG names a .toml file in KIT/configs"; exit 2; }
CONFIG=$KIT/configs/$QWEN4_RUN_CONFIG
QWEN4_SCORER=${QWEN4_SCORER:-score-qwen4-recipes-20261215.py}
[[ $QWEN4_SCORER == */* || $QWEN4_SCORER != *.py ]] && { echo "QWEN4_SCORER names a .py file in KIT/scripts"; exit 2; }
SCORER=$KIT/scripts/$QWEN4_SCORER
LOCK=$ROOT/gpu-20261210.lock
say() { echo "$(date '+%F %T') $*"; }
# No compiled code from the Hugging Face Hub, as in qwen4-run-20261215.sh (it says why).
export USE_HUB_KERNELS=NO
export LOCAL_KERNELS="kernels-community/quantization-bitsandbytes=$ROOT/no-hub-kernels"
[[ -e $ROOT/no-hub-kernels ]] && { say "$ROOT/no-hub-kernels must not exist"; exit 1; }

for f in "$PYQ" "$CHAT" "$SUP" "$CONFIG" "$SCORER" "$KIT/scripts/heretic-qwen4-20261215.py" \
         "$KIT/scripts/read-qwen4-reference-edits-20261215.py"; do
  [[ -e $f ]] || { say "missing: $f"; exit 1; }
done
[[ -e $RUN ]] && { say "$RUN exists already; a new job needs a new folder"; exit 1; }
mkdir -p "$RUN" || exit 1
cp "$CONFIG" "$RUN/config.toml" && cp "$RECIPES" "$RUN/recipes-20261215.json" && ln -s "$KIT" "$RUN/kit" || exit 1
say "config: $QWEN4_RUN_CONFIG, scorer: $QWEN4_SCORER (from $KIT)"

chat_was_on=0
python3 "$CHAT" status > /dev/null 2>&1
case $? in 0|3) chat_was_on=1 ;; esac  # 0 ready, 3 starting or loading: either way its server holds the GPU
sup_pid= job_folder= job_wrapper= in_cleanup=
chat_back() {  # the EXIT trap, with the job's exit status in in_cleanup: the chat on again if it was on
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
    # A job that otherwise worked then ends with exit 1; a job that failed keeps its own exit status.
    if (( started != 0 && started != 3 )); then
      say "Wisp's chat did not come back on; start it by hand"
      (( code == 0 )) && code=1
    fi
  else
    say "Wisp's chat was off before the job, so it stays off"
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

say "scoring the recipes in $RUN/recipes-20261215.json"
supervised "$RUN" "$RUN/scorer.log" "$SCORER"
code=$?
if (( code == 0 )); then
  say "every recipe scored (see $RUN/scores-20261215.json)"
  exit 0
fi
say "the scorer stopped before the end: exit $code (see $RUN/scorer.log; $RUN/scores-20261215.json has what it finished)"
exit "$code"
