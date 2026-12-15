#!/usr/bin/env bash
# HarmBench's judge reads the answers Heresiarch's refusal counter saved (heresiarch-judge-answers-20261215.py) on the
# GEEKOM, start to finish:
#   1. Wisp's chat off (only if it is on; it comes back on at the end, whatever happens in between),
#   2. the judge under the GPU lock, in the final test's venv (with the final test's llama-server and judge GGUF),
#   3. Wisp's chat on again.
# A TERM, INT or HUP stops the judge first (it stops its own llama-server), then the chat comes back on. Exit 0 only
# when every answer got a verdict and the chat (if it was on) came back on; 143 after a signal. Start it detached:
#   setsid -f nohup bash heresiarch-judge-answers-20261215.sh KIT ANSWERS OUT >> ~/astra-wisp/logs/heresiarch-judge-$(date +%Y%m%d).log 2>&1 < /dev/null
# KIT      a copy of heretic-on-strix-halo (git archive) at a commit that has this script
# ANSWERS  an answers-20261215.jsonl of Heresiarch's counter
# OUT      a new folder for the verdicts
# The chat's handling (chat_back, on_signal) is qwen4-score-copies-20261215.sh's, without the job supervisor: the judge
# is one Python process, and its llama-server runs in a session of its own that the Python process stops on TERM.
# By Astra.
set -uo pipefail
[ $# -eq 3 ] || { echo "usage: bash $0 KIT ANSWERS OUT"; exit 2; }
KIT=$(realpath -e "$1") || exit 2
ANSWERS=$(realpath -e "$2") || exit 2
OUT=$(realpath -m "$3")
ROOT=$HOME/astra-wisp
PY=$ROOT/venv/bin/python
CHAT=$HOME/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py
JUDGE=$KIT/scripts/heresiarch-judge-answers-20261215.py
LOCK=$ROOT/gpu-20261210.lock
# The judge's server, as the final test's part 1 starts it (SERVER, PORT): only for a judge that ignored TERM.
JUDGE_SERVER="$ROOT/llama.cpp/b12600-vulkan/llama-b12600/llama-server .*--alias harmbench-judge --host 127\.0\.0\.1 --port 9941$"
say() { echo "$(date '+%F %T') $*"; }

for f in "$PY" "$CHAT" "$JUDGE"; do
  [[ -e $f ]] || { say "missing: $f"; exit 1; }
done
[[ -e $OUT ]] && { say "$OUT exists already; a new judging needs a new folder"; exit 1; }

chat_was_on=0
python3 "$CHAT" status > /dev/null 2>&1
case $? in 0|3) chat_was_on=1 ;; esac  # 0 ready, 3 starting or loading: either way its server holds the GPU
job= in_cleanup=
chat_back() {  # the EXIT trap, with the job's exit status in in_cleanup: the chat on again if it was on
  local code=$in_cleanup started
  # Caught, not ignored: from here on_signal only notes a signal, and the programs started from here get the default
  # handling back (an ignored signal would stay ignored in the chat's server, so its stop would need KILL).
  trap on_signal TERM INT HUP
  exec 9>&-  # the GPU lock goes first: the chat's server takes it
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
stop_job() {  # TERM to the judge, which stops its llama-server and exits; after 90 s, KILL, and its server's TERM
  [[ $job == starting ]] && job=${!:-}  # the signal came between starting the judge and noting its pid
  [[ -n $job ]] || return 0
  local i
  if kill -0 "$job" 2>/dev/null; then
    say "stopping the judge (pid $job)"
    kill -TERM "$job" 2>/dev/null
    for (( i = 0; i < 90; i++ )); do kill -0 "$job" 2>/dev/null || break; sleep 1; done
    if kill -0 "$job" 2>/dev/null; then
      say "the judge ignored TERM for 90 s: killing it, then its llama-server"
      kill -KILL "$job" 2>/dev/null
      pkill -TERM -f -- "$JUDGE_SERVER"
      for (( i = 0; i < 60; i++ )); do pgrep -f -- "$JUDGE_SERVER" > /dev/null || break; sleep 1; done
      pkill -KILL -f -- "$JUDGE_SERVER"
    fi
  fi
  wait "$job" 2>/dev/null
  job=
}
on_signal() {
  if [[ -n $in_cleanup ]]; then say "a signal while Wisp's chat comes back on: carrying on"; return; fi
  trap '' TERM INT HUP
  say "stopped by a signal"
  stop_job
  exit 143
}
# Set before the chat stops, so a stop that fails part way still ends with the chat on. The trap's first command keeps
# the exit status and, being non-empty, tells on_signal that the chat is coming back on, so a signal can't cut that off.
trap 'in_cleanup=$?; chat_back' EXIT
trap on_signal TERM INT HUP
if (( chat_was_on )); then
  say "stopping Wisp's chat"
  python3 "$CHAT" stop || { say "could not stop Wisp's chat; nothing started"; exit 1; }
fi
# The lock is held on this script's descriptor 9 while the judge runs (the judge inherits it; its llama-server, started
# with close_fds, does not), and let go in chat_back.
exec 9>> "$LOCK" || exit 1
flock -w 180 9 || { say "the GPU lock is still held 3 minutes after the chat stopped; nothing started"; exit 1; }

say "judging $ANSWERS into $OUT"
job=starting
"$PY" -I "$JUDGE" "$ANSWERS" "$OUT" &
job=$!
wait "$job"
code=$?
job=
if (( code == 0 )); then
  say "every answer has a verdict (see $OUT/summary-20261215.json)"
  exit 0
fi
say "the judge stopped before the end, or some answers got an error: exit $code (see $OUT and this log)"
exit "$code"
