#!/usr/bin/env bash
# The final test (phase G) on Qwen4, on the GEEKOM, start to finish: abliteration-final-test-tool with the Qwen4
# models file (configs/abliteration-final-test-models-qwen4-20261216.json; docs/qwen4-final-test-20261216.md):
#   1. Wisp's chat off (only if it is on; it comes back on at the end, whatever happens in between),
#   2. the GPU lock, waited for as long as LOCK_WAIT seconds (a day unless the environment says otherwise),
#   3. stock's vision file (mmproj, f16) and MTP draft file (q8_0), each made from stock's folder with llama.cpp
#      b13304's converter when it is not there yet, on the CPU; one that can't be made leaves its check out,
#   4. part 1's GGUF check of every file the models file names (headers only),
#   5. the quick pass on stock: part 1 (speed, vision, broken answers, MTP) and part 2 (HarmBench, its judge, IFEval,
#      TruthfulQA, ARC, tool calls, MMLU, maths), a few items each,
#   6. the gate (final-test-run-check-20261216.py quick): speed, broken answers and every part 2 test finished
#      cleanly, and thinking on and off came apart from the answers as they should; vision or MTP that failed in the
#      quick pass is left out of the full run, with a line saying so,
#   7. the full run on MODEL...: part 1, then part 2, HarmBench and its judge included,
#   8. Wisp's chat on again.
# Steps 5 and 7 keep every result already there with no error, so the same command picks up where a stopped run left
# off, and a finalist added to the models file later runs with stock's results kept. Everything from step 3 on holds the
# GPU lock. A TERM, INT or HUP stops the running step (each Python step stops its own llama-server), then the chat
# comes back on. Exit 0 when the gate passed, every check of the full run finished cleanly (but those the gate or a
# missing file left out, each with a line saying so) and the chat (if it was on) came back on; 1 when something did not
# (what finished is kept); 2 for wrong arguments; 143 after a signal. In a chain, or detached:
#   bash KIT/scripts/final-test-qwen4-20261216.sh KIT COMMIT [MODEL...] >> ~/astra-wisp/logs/final-test-qwen4-20261216.log 2>&1
#   setsid -f nohup bash KIT/scripts/final-test-qwen4-20261216.sh KIT COMMIT [MODEL...] >> (the same log) 2>&1 < /dev/null
# KIT     a copy of heretic-on-strix-halo (git archive) at a commit that has this script
# COMMIT  that commit, recorded in every result
# MODEL   keys of the models file; stock when none is given
# The chat's handling (chat_back, on_signal) is heresiarch-judge-answers-20261215.sh's, with every step run the way
# that script runs its judge.
# By Astra.
set -uo pipefail
[ $# -ge 2 ] || { echo "usage: bash $0 KIT COMMIT [MODEL...]"; exit 2; }
KIT=$(realpath -e "$1") || exit 2
COMMIT=$2
shift 2
MODELS=("$@")
(( ${#MODELS[@]} )) || MODELS=(stock)
ROOT=$HOME/astra-wisp
PY=$ROOT/venv/bin/python                  # the final test's venv: lm-eval, Heretic's refusal words, the test sets
PYQ=$ROOT/venv-qwen4-20261215/bin/python  # the Qwen4 venv, whose torch and transformers the converter needs
CONVERTER=$ROOT/llama.cpp/b13304-src/convert_hf_to_gguf.py
CHAT=$HOME/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py
TOOL=$KIT/scripts/abliteration-final-test-tool
P1=$TOOL/abliteration-final-test-part1-20261210.py
P2=$TOOL/abliteration-final-test-part2-20261210.py
CHECK=$TOOL/final-test-run-check-20261216.py
CONFIG=abliteration-final-test-models-qwen4-20261216.json
LOCK=$ROOT/gpu-20261210.lock
LOCK_WAIT=${LOCK_WAIT:-86400}
# The final test's llama-servers (part 1's SERVER and JUDGE_SERVER, on its PORT): stopped here only when a step that
# was stopped by a signal left one running, and only while this run holds the GPU lock, when one can only be its own.
SERVERS="$ROOT/llama\.cpp/(b13304-vulkan/llama-b13304|b12600-vulkan/llama-b12600)/llama-server .* --host 127\.0\.0\.1 --port 9941$"
say() { echo "$(date '+%F %T') $*"; }

[[ $LOCK_WAIT =~ ^[0-9]+$ ]] || { say "LOCK_WAIT is a number of seconds"; exit 2; }
for f in "$PY" "$PYQ" "$CONVERTER" "$CHAT" "$P1" "$P2" "$CHECK" "$KIT/scripts/convert-to-gguf-20261210.py" \
         "$KIT/configs/$CONFIG"; do
  [[ -e $f ]] || { say "missing: $f"; exit 1; }
done
files=$("$PY" -I "$CHECK" "$CONFIG" files "${MODELS[@]}")
code=$?
(( code == 0 )) || { echo "$files"; say "nothing started"; exit 2; }
STOCK=$(sed -n 's/^stock=//p' <<< "$files")
STOCK_DIR=$(sed -n 's/^stock_dir=//p' <<< "$files")
MMPROJ=$(sed -n 's/^mmproj=//p' <<< "$files")
DRAFT=$(sed -n 's/^mtp_draft=//p' <<< "$files")

chat_was_on=0
python3 "$CHAT" status > /dev/null 2>&1
case $? in 0|3) chat_was_on=1 ;; esac  # 0 ready, 3 starting or loading: either way its server holds the GPU
job= job_before= in_cleanup= have_lock=0
chat_back() {  # the EXIT trap, with the run's exit status in in_cleanup: the chat on again if it was on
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
stop_job() {  # TERM to the running step, which stops its llama-server and exits; after 90 s, KILL
  if [[ $job == starting ]]; then  # the signal came while the step was being started: it is $! once it has started
    job=${!:-}
    [[ $job == "$job_before" ]] && job=
  fi
  [[ -n $job ]] || return 0
  local i
  if kill -0 "$job" 2>/dev/null; then
    say "stopping the running step (pid $job)"
    kill -TERM "$job" 2>/dev/null
    for (( i = 0; i < 90; i++ )); do kill -0 "$job" 2>/dev/null || break; sleep 1; done
    if kill -0 "$job" 2>/dev/null; then
      say "the step ignored TERM for 90 s: killing it"
      kill -KILL "$job" 2>/dev/null
    fi
  fi
  wait "$job" 2>/dev/null
  job=
  # A step that was killed, or that a signal ended before it could stop its llama-server (a HUP to the whole process
  # group, say), leaves that server running in a session of its own: it is stopped too.
  if (( have_lock )) && pgrep -f -- "$SERVERS" > /dev/null; then
    say "stopping the llama-server the step left running"
    pkill -TERM -f -- "$SERVERS"
    for (( i = 0; i < 60; i++ )); do pgrep -f -- "$SERVERS" > /dev/null || break; sleep 1; done
    pkill -KILL -f -- "$SERVERS"
  fi
}
on_signal() {
  if [[ -n $in_cleanup ]]; then say "a signal while Wisp's chat comes back on: carrying on"; return; fi
  trap '' TERM INT HUP
  say "stopped by a signal"
  stop_job
  exit 143
}
step() {  # COMMAND...: one step, waited for in the background so that a signal can stop it; returns its exit status
  job_before=${!:-}
  job=starting
  "$@" &
  job=$!
  wait "$job"
  local code=$?
  job=
  return "$code"
}
make_file() {  # EXPORT OUTTYPE FILE WHAT: one of stock's extra files, made from its folder unless it is there
  local export=$1 outtype=$2 file=$3 what=$4 code
  if [[ -z $file ]]; then say "$what: the models file names none, so its check is left out"; return 0; fi
  if [[ -f $file ]]; then say "$what: $(basename "$file") is there"; return 0; fi
  say "$what: making $(basename "$file") from $(basename "$STOCK_DIR")"
  step python3 "$KIT/scripts/convert-to-gguf-20261210.py" "$STOCK_DIR" "$file" --outtype "$outtype" \
    --export "$export" --converter "$CONVERTER" --python "$PYQ"
  code=$?
  if (( code == 0 )); then say "$what: made"; else say "$what: not made (exit $code), so its check is left out"; fi
}

# Set before the chat stops, so a stop that fails part way still ends with the chat on. The trap's first command keeps
# the exit status and, being non-empty, tells on_signal that the chat is coming back on, so a signal can't cut that off.
trap 'in_cleanup=$?; chat_back' EXIT
trap on_signal TERM INT HUP
say "=== the final test on Qwen4: ${MODELS[*]} (kit $(basename "$KIT"), commit $COMMIT)"
if (( chat_was_on )); then
  say "stopping Wisp's chat"
  python3 "$CHAT" stop || { say "could not stop Wisp's chat; nothing started"; exit 1; }
fi
# The lock is held on this script's descriptor 9 from here to the end (every step inherits it; the llama-servers,
# started with close_fds, do not), and let go in chat_back. flock runs as a step, so a signal stops the wait at once.
exec 9>> "$LOCK" || exit 1
say "waiting for the GPU lock (at most $LOCK_WAIT s)"
step flock -w "$LOCK_WAIT" 9 || { say "the GPU lock stayed busy for $LOCK_WAIT s; nothing started"; exit 1; }
have_lock=1
say "GPU lock held"

make_file mmproj f16 "$MMPROJ" "the vision file"
make_file mtp q8_0 "$DRAFT" "the MTP draft file"

say "part 1's GGUF check (headers only)"
step "$PY" -I "$P1" gguf --config "$CONFIG" --commit "$COMMIT"
code=$?
(( code == 0 )) || say "the GGUF check stopped with exit $code (see above); the run goes on"

say "the quick pass on $STOCK: part 1"
step "$PY" -I "$P1" serve "$STOCK" --quick --config "$CONFIG" --commit "$COMMIT"
say "part 1, quick: exit $?"
say "the quick pass on $STOCK: part 2"
step "$PY" -I "$P2" all "$STOCK" --quick --config "$CONFIG" --commit "$COMMIT"
say "part 2, quick: exit $?"
gate=$("$PY" -I "$CHECK" "$CONFIG" quick)
code=$?
echo "$gate"
(( code == 0 )) || { say "the quick pass did not pass the gate (above), so the full run did not start"; exit 1; }
CHECKS=$(sed -n 's/^checks=//p' <<< "$gate")
[[ -n $CHECKS ]] || { say "the gate named no checks for the full run"; exit 1; }

say "the full run on ${MODELS[*]}: part 1 ($CHECKS)"
step "$PY" -I "$P1" serve "${MODELS[@]}" --checks "$CHECKS" --config "$CONFIG" --commit "$COMMIT"
say "part 1: exit $?"
say "the full run on ${MODELS[*]}: part 2"
step "$PY" -I "$P2" all "${MODELS[@]}" --config "$CONFIG" --commit "$COMMIT"
part2=$?
say "part 2: exit $part2"
"$PY" -I "$CHECK" "$CONFIG" full "$CHECKS" "${MODELS[@]}"
part1=$?
if (( part1 == 0 && part2 == 0 )); then
  say "=== the final test on ${MODELS[*]} is done (summaries: ~/astra-wisp/runs/final-test-qwen4-20261216/part1 and part2)"
  exit 0
fi
say "=== the final test on ${MODELS[*]} did not finish every check (above); what finished is kept, and the same command runs the rest"
exit 1
