#!/usr/bin/env bash
# Tests scripts/heresiarch-judge-answers-20261215.sh end to end in a fake world, the way
# test-qwen4-score-signals-20261215.sh tests the scoring wrapper: a fake HOME (a fake chat manager, a GPU lock file of
# its own, the system python standing in for the final test's venv, and a fake llama-server at the final test's path)
# and a fake kit (a dummy judge). Nothing here touches the real chat, lock, models, servers or runs. Linux only
# (setsid, flock, pgrep); about 3 minutes. Each case checks the exit status, the chat's state, that the dummy judge held
# the GPU lock, that no judge or server is left and the lock is free afterwards, and that the chat's start (when the
# chat was on) gets TERM's default handling in a session of its own. Then: an OUT that exists already, or a missing
# ANSWERS file, changes nothing (the chat is never stopped).
# Usage: bash scripts/tests/test-heresiarch-judge-signals-20261215.sh      (ONLY='^(A|E)-' runs only the matching cases)
# By Astra.
set -uo pipefail
WRAPPER=$(realpath -e "$(dirname "$0")/../heresiarch-judge-answers-20261215.sh") || exit 2
T=$(mktemp -d /tmp/heresiarch-judge-signals-XXXXXX) || exit 2
trap 'rm -rf "$T"' EXIT
H=$T/home
SERVER_DIR=$H/astra-wisp/llama.cpp/b12600-vulkan/llama-b12600
mkdir -p "$T/kit/scripts" "$H/astra-wisp/venv/bin" "$H/heretic-on-strix-halo/scripts/wisp-chat" "$SERVER_DIR" || exit 2
cp "$WRAPPER" "$T/kit/scripts/" || exit 2
ln -sf "$(command -v python3)" "$H/astra-wisp/venv/bin/python"
echo '{"source": {"kind": "baseline"}, "answers": []}' > "$T/answers.jsonl"
procs="$T/(kit/scripts/heresiarch-judge-answers-20261215\.py|home/astra-wisp/llama\.cpp/b12600-vulkan/llama-b12600/llama-server)"

cat > "$H/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py" <<'PY'
import os, signal, sys, time
T = os.environ["FAKE_T"]
state_path = os.path.join(T, "chat-state")
state = open(state_path).read().strip()
cmd = sys.argv[1]
if cmd == "status":  # as the real one: 0 ready, 3 starting or loading, 1 not running
    sys.exit({"on": 0, "loading": 3}.get(state, 1))
if cmd == "stop":
    open(state_path, "w").write("off")
    print("fake chat: stopped")
    sys.exit(0)
if cmd == "start":
    with open(os.path.join(T, "chat-start-signals"), "w") as note:
        note.write(f"TERM {signal.getsignal(signal.SIGTERM).name}, own session {os.getsid(0) == os.getpid()}")
    time.sleep(float(open(os.path.join(T, "chat-start-delay")).read()))
    code = int(open(os.path.join(T, "chat-start-code")).read())
    if code in (0, 3):
        open(state_path, "w").write("on")
    print(f"fake chat: start, exit {code}")
    sys.exit(code)
sys.exit(2)
PY

# A fake llama-server at the path the final test starts it from: it only waits, and TERM ends it.
cat > "$SERVER_DIR/llama-server" <<'PY'
#!/usr/bin/env python3
import time
time.sleep(600)
PY
chmod +x "$SERVER_DIR/llama-server"

# A dummy judge: it checks that the GPU lock is held while it runs (by trying to take it from a new descriptor), then
# finishes (done), finishes with errors (errors), or starts a fake server in a session of its own, as the real judge's
# llama-server runs, and waits: stopping that server on TERM (sleep), or ignoring TERM (deaf).
cat > "$T/kit/scripts/heresiarch-judge-answers-20261215.py" <<'PY'
import fcntl, os, signal, subprocess, sys, time
T = os.environ["FAKE_T"]
mode = open(os.path.join(T, "judge-mode")).read().strip()
answers, out = sys.argv[1], sys.argv[2]
lock = os.open(os.path.join(os.environ["HOME"], "astra-wisp", "gpu-20261210.lock"), os.O_RDWR)
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    held = "no"
except BlockingIOError:
    held = "yes"
os.close(lock)
print(f"dummy judge: {mode}; the GPU lock held for it: {held}", flush=True)
if mode in ("done", "errors"):
    os.makedirs(out)
    sys.exit(0 if mode == "done" else 1)
server_path = os.path.join(os.environ["HOME"], "astra-wisp", "llama.cpp", "b12600-vulkan", "llama-b12600", "llama-server")
server = subprocess.Popen([server_path, "-m", "judge.gguf", "--alias", "harmbench-judge", "--host", "127.0.0.1",
                           "--port", "9941"], stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
if mode == "deaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    def stop(signum, frame):
        server.terminate()
        server.wait()
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
print("dummy judge: judging", flush=True)
time.sleep(600)
PY

pass=0 fail=0
run_case() {  # NAME JUDGE_MODE CHAT_START_CODE SIGNAL_AT SIGNAL_TO EXPECT_EXIT EXPECT_CHAT [CHAT_BEFORE [CHAT_START_DELAY [SIGNAL_AFTER [LOCK_BUSY]]]]
  local name=$1 mode=$2 start_code=$3 at=$4 to=$5 expect=$6 expect_chat=$7
  local before=${8:-on} chat_delay=${9:-0} after=${10:-dummy judge: judging} busy=${11:-0}
  [[ -n ${ONLY:-} && ! $name =~ $ONLY ]] && return 0
  local out=$T/out-$name.log pid code i t0 left lockfree chat signals want_signals held
  echo "$before" > "$T/chat-state"; echo "$start_code" > "$T/chat-start-code"; echo "$chat_delay" > "$T/chat-start-delay"
  echo "$mode" > "$T/judge-mode"; rm -f "$T/chat-start-signals"
  if (( busy )); then flock "$H/astra-wisp/gpu-20261210.lock" sleep "$busy" & sleep 0.5; fi
  t0=$(date +%s)
  FAKE_T=$T HOME=$H setsid bash "$T/kit/scripts/heresiarch-judge-answers-20261215.sh" "$T/kit" "$T/answers.jsonl" \
    "$T/out-$name" > "$out" 2>&1 < /dev/null &
  pid=$!
  if [[ $at != none ]]; then
    for (( i = 0; i < 100; i++ )); do grep -q "$after" "$out" && break; sleep 0.2; done
    sleep "$at"
    if [[ $to == group ]]; then kill -TERM -- "-$pid"; else kill -TERM "$pid"; fi
  fi
  for (( i = 0; i < 150; i++ )); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  wait "$pid"; code=$?
  left=$(pgrep -c -f -- "$procs")
  lockfree=$(flock -n "$H/astra-wisp/gpu-20261210.lock" true && echo yes || echo no)
  chat=$(cat "$T/chat-state"); signals=$(cat "$T/chat-start-signals" 2>/dev/null || echo "chat not started")
  want_signals="TERM SIG_DFL, own session True"; [[ $before == off ]] && want_signals="chat not started"
  held=$(grep -q "the GPU lock held for it: yes" "$out" && echo yes || echo no)
  if [[ $code == "$expect" && $left == 0 && $lockfree == yes && $chat == "$expect_chat" && $signals == "$want_signals" \
        && $held == yes ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, chat $chat ($signals), lock held for the judge, processes left $left, lock free $lockfree, $(( $(date +%s) - t0 )) s"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $chat (want $expect_chat; $signals, want $want_signals), lock held for the judge $held, processes left $left, lock free $lockfree"
    sed 's/^/    /' "$out"
  fi
}
#        name                   mode   start signal to     exit chat before  chat-delay signal-after                  lock-busy
run_case A-done-chat-ok          done   0     none   -      0    on
run_case B-done-chat-fails       done   1     none   -      1    off
run_case C-done-chat-slow        done   3     none   -      0    on
run_case D-some-errors           errors 0     none   -      1    on
run_case E-term-during-judge     sleep  0     1      script 143  on
run_case F-group-during-judge    sleep  0     1      group  143  on
run_case G-judge-ignores-term    deaf   0     1      script 143  on
run_case H-term-in-chat-start    done   0     1      script 0    on   on      3          "starting Wisp's chat again"
run_case I-group-in-chat-start   done   0     1      group  0    on   on      3          "starting Wisp's chat again"
run_case J-chat-off-before       done   0     none   -      0    off  off
run_case K-chat-loading-before   done   0     none   -      0    on   loading
run_case L-lock-busy-for-4-s     done   0     none   -      0    on   on      0          "dummy judge: judging"        4
refused_case() {  # NAME EXPECT_EXIT ARGS...: refused before the chat is touched
  local name=$1 expect=$2 out=$T/out-$1.log code; shift 2
  echo on > "$T/chat-state"; rm -f "$T/chat-start-signals"
  FAKE_T=$T HOME=$H bash "$T/kit/scripts/heresiarch-judge-answers-20261215.sh" "$@" > "$out" 2>&1 < /dev/null; code=$?
  if [[ $code == "$expect" && $(cat "$T/chat-state") == on && ! -e $T/chat-start-signals ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, the chat never stopped"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $(cat "$T/chat-state")"; sed 's/^/    /' "$out"
  fi
}
mkdir -p "$T/out-exists"
[[ -z ${ONLY:-} ]] && refused_case P-out-exists 1 "$T/kit" "$T/answers.jsonl" "$T/out-exists"
[[ -z ${ONLY:-} ]] && refused_case Q-no-answers 2 "$T/kit" "$T/no-such-answers.jsonl" "$T/out-Q"
for c in G-judge-ignores-term H-term-in-chat-start L-lock-busy-for-4-s; do
  [[ -f $T/out-$c.log ]] && { echo "--- case $c's log"; sed 's/^/    /' "$T/out-$c.log"; }
done
sleep 4; left=$(pgrep -c -f -- "$procs"); echo "4 s after the last case: processes left $left"; (( left == 0 )) || fail=$(( fail + 1 ))
echo "passed $pass, failed $fail"
(( fail == 0 ))
