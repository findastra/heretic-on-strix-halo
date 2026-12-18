#!/usr/bin/env bash
# Tests scripts/final-test-qwen4-20261216.sh end to end in a fake world, the way test-heresiarch-judge-signals-20261215.sh
# tests the judge wrapper: a fake HOME (a fake chat manager, a GPU lock file of its own, the system python standing in
# for both venvs, fake llama-servers at the final test's two paths, a converter that is only a file) and a fake kit
# (dummy parts 1 and 2, a dummy run check and a dummy converter wrapper). Nothing here touches the real chat, lock,
# models, servers or runs. Linux only (setsid, flock, pgrep); about 3 minutes. Each case checks the exit status, the
# chat's state, that every step held the GPU lock, that the steps ran in order (quick pass on stock, then the gate, then
# the full run on the models asked for), that no step or server is left and the lock is free afterwards, and that the
# chat's start (when the chat was on) gets TERM's default handling in a session of its own. Then: an unknown model or a
# missing kit file changes nothing (the chat is never stopped).
# Usage: bash scripts/tests/test-final-test-qwen4-signals-20261216.sh      (ONLY='^(A|E)-' runs only the matching cases)
# By Astra.
set -uo pipefail
SCRIPT=$(realpath -e "$(dirname "$0")/../final-test-qwen4-20261216.sh") || exit 2
T=$(mktemp -d /tmp/final-test-qwen4-signals-XXXXXX) || exit 2
trap 'rm -rf "$T"' EXIT
H=$T/home
TOOL=$T/kit/scripts/abliteration-final-test-tool
NEW=$H/astra-wisp/llama.cpp/b13304-vulkan/llama-b13304
OLD=$H/astra-wisp/llama.cpp/b12600-vulkan/llama-b12600
mkdir -p "$TOOL" "$T/kit/configs" "$H/astra-wisp/venv/bin" "$H/astra-wisp/venv-qwen4-20261215/bin" \
  "$H/astra-wisp/llama.cpp/b13304-src" "$H/heretic-on-strix-halo/scripts/wisp-chat" "$NEW" "$OLD" \
  "$H/astra-wisp/models/gguf" || exit 2
cp "$SCRIPT" "$T/kit/scripts/" || exit 2
ln -sf "$(command -v python3)" "$H/astra-wisp/venv/bin/python"
ln -sf "$(command -v python3)" "$H/astra-wisp/venv-qwen4-20261215/bin/python"
touch "$H/astra-wisp/llama.cpp/b13304-src/convert_hf_to_gguf.py" "$T/kit/configs/abliteration-final-test-models-qwen4-20261216.json"
MMPROJ=$H/astra-wisp/models/gguf/mmproj-test.gguf
DRAFT=$H/astra-wisp/models/gguf/mtp-test.gguf
procs="$T/(dummy-step\.py|kit/scripts/|home/astra-wisp/llama\.cpp/)"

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
    code = int(open(os.path.join(T, "chat-start-code")).read())
    if code in (0, 3):
        open(state_path, "w").write("on")
    print(f"fake chat: start, exit {code}")
    sys.exit(code)
sys.exit(2)
PY

# Fake llama-servers at the paths the final test starts them from: they only wait, and TERM ends them.
for d in "$NEW" "$OLD"; do
  printf '#!/usr/bin/env python3\nimport time\ntime.sleep(600)\n' > "$d/llama-server"
  chmod +x "$d/llama-server"
done

# The dummy steps (parts 1 and 2, the converter wrapper). Each checks that the GPU lock is held while it runs (by trying
# to take it from a new descriptor) and prints its step's name and arguments. Then it finishes, or, when the case names
# its step in sleep-at or deaf-at, starts a fake server in a session of its own (as part 1 starts llama-server, with
# the final test's host and port last) and waits: stopping that server on TERM (sleep-at), or ignoring TERM (deaf-at).
cat > "$T/dummy-step.py" <<'PY'
import fcntl, os, signal, subprocess, sys, time
T, kind, args = os.environ["FAKE_T"], sys.argv[1], sys.argv[2:]
if kind == "convert":
    step = "convert-" + args[args.index("--export") + 1]
elif args[0] in ("gguf", "summary"):
    step = f"{kind}-{args[0]}"
else:
    step = f"{kind}-{'quick' if '--quick' in args else 'full'}"
lock = os.open(os.path.join(os.environ["HOME"], "astra-wisp", "gpu-20261210.lock"), os.O_RDWR)
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    held = "no"
except BlockingIOError:
    held = "yes"
os.close(lock)
print(f"dummy step {step}: {' '.join(os.path.basename(a) for a in args)}; the GPU lock held for it: {held}", flush=True)
read = lambda name: open(os.path.join(T, name)).read().strip() if os.path.exists(os.path.join(T, name)) else ""
if step in read("fail-at").split():
    sys.exit(1)
if step not in (read("sleep-at"), read("deaf-at")):
    if kind == "convert":
        open(args[1], "w").close()
    sys.exit(0)
server = os.path.join(os.environ["HOME"], "astra-wisp", "llama.cpp", "b13304-vulkan", "llama-b13304", "llama-server")
proc = subprocess.Popen([server, "-m", "model.gguf", "--host", "127.0.0.1", "--port", "9941"],
                        stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
if step == read("deaf-at"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    def stop(signum, frame):
        proc.terminate()
        proc.wait()
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
print(f"dummy step {step}: waiting", flush=True)
time.sleep(600)
PY
for f in abliteration-final-test-part1-20261210.py:part1 abliteration-final-test-part2-20261210.py:part2; do
  printf 'import os, sys\nos.execv(sys.executable, [sys.executable, os.path.join(os.environ["FAKE_T"], "dummy-step.py"), "%s", *sys.argv[1:]])\n' \
    "${f#*:}" > "$TOOL/${f%%:*}"
done
printf 'import os, sys\nos.execv(sys.executable, [sys.executable, os.path.join(os.environ["FAKE_T"], "dummy-step.py"), "convert", *sys.argv[1:]])\n' \
  > "$T/kit/scripts/convert-to-gguf-20261210.py"

# The dummy run check: the files (exit 2 for a model called nosuch), the gate (gate-mode: pass, or stop) and the full
# run's part 1 check (full-mode: done, or not).
cat > "$TOOL/final-test-run-check-20261216.py" <<PY
import os, sys
T = os.environ["FAKE_T"]
read = lambda name: open(os.path.join(T, name)).read().strip() if os.path.exists(os.path.join(T, name)) else ""
config, command, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
print(f"dummy check {command}: {' '.join(rest)}", flush=True)
if command == "files":
    if "nosuch" in rest:
        sys.exit(2)
    print("stock=stock\nstock_dir=$H/astra-wisp/models/qwen4\nmmproj=$MMPROJ\nmtp_draft=$DRAFT")
elif command == "quick":
    print("gate: passed" if read("gate-mode") == "pass" else "gate: not passed")
    print("checks=speed,vision,broken,mtp")
    sys.exit(0 if read("gate-mode") == "pass" else 1)
elif command == "full":
    sys.exit(0 if read("full-mode") == "done" else 1)
PY

lock_holder() {  # SECONDS: holds the fake GPU lock from a process of its own, which TERM ends
  python3 -c 'import fcntl, sys, time; f = open(sys.argv[1], "a"); fcntl.flock(f, fcntl.LOCK_EX); time.sleep(float(sys.argv[2]))' \
    "$H/astra-wisp/gpu-20261210.lock" "$1" &
  holder=$!
  sleep 0.5
}

pass=0 fail=0
run_case() {  # NAME EXPECT_EXIT EXPECT_CHAT EXPECT_ORDER [VAR=VALUE...] -- [MODEL...]
  # Settings: chat (on, off or loading before), start (the chat start's exit), sleep_at, deaf_at, fail_at, gate (pass
  # or stop), full (done or not), files (made: mmproj and draft there before), busy (seconds the lock is busy first),
  # lock_wait (LOCK_WAIT), signal_at (seconds after signal_after, a pattern, appears in the log; none for no signal),
  # signal_to (script or group). EXPECT_ORDER is the steps' order, as space-separated step names.
  local name=$1 expect=$2 expect_chat=$3 expect_order=$4; shift 4
  local chat=on start=0 sleep_at= deaf_at= fail_at= gate=pass full=done files= busy=0 lock_wait=86400 signal_at=none
  local signal_after=": waiting$" signal_to=script
  while (( $# )) && [[ $1 != -- ]]; do local "$1"; shift; done
  shift
  [[ -n ${ONLY:-} && ! $name =~ $ONLY ]] && return 0
  local out=$T/out-$name.log pid code i t0 left lockfree chat_now signals want_signals order nolock
  echo "$chat" > "$T/chat-state"; echo "$start" > "$T/chat-start-code"
  echo "$sleep_at" > "$T/sleep-at"; echo "$deaf_at" > "$T/deaf-at"; echo "$fail_at" > "$T/fail-at"
  echo "$gate" > "$T/gate-mode"; echo "$full" > "$T/full-mode"; rm -f "$T/chat-start-signals" "$MMPROJ" "$DRAFT"
  [[ $files == made ]] && touch "$MMPROJ" "$DRAFT"
  holder=
  (( busy )) && lock_holder "$busy"
  t0=$(date +%s)
  FAKE_T=$T HOME=$H LOCK_WAIT=$lock_wait setsid bash "$T/kit/scripts/final-test-qwen4-20261216.sh" \
    "$T/kit" abc1234 "$@" > "$out" 2>&1 < /dev/null &
  pid=$!
  if [[ $signal_at != none ]]; then
    for (( i = 0; i < 100; i++ )); do grep -q -- "$signal_after" "$out" && break; sleep 0.2; done
    sleep "$signal_at"
    if [[ $signal_to == group ]]; then kill -TERM -- "-$pid"; else kill -TERM "$pid"; fi
  fi
  for (( i = 0; i < 150; i++ )); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  wait "$pid"; code=$?
  [[ -n $holder ]] && { kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null; }
  left=$(pgrep -c -f -- "$procs")
  lockfree=$(flock -n "$H/astra-wisp/gpu-20261210.lock" true && echo yes || echo no)
  chat_now=$(cat "$T/chat-state"); signals=$(cat "$T/chat-start-signals" 2>/dev/null || echo "chat not started")
  want_signals="TERM SIG_DFL, own session True"; [[ $chat == off ]] && want_signals="chat not started"
  order=$(sed -n 's/^dummy \(step\|check\) \([a-z0-9-]*\):.*/\2/p' "$out" | grep -v '^files$' | awk '!seen[$0]++' | xargs)
  nolock=$(grep -c "the GPU lock held for it: no" "$out")
  if [[ $code == "$expect" && $left == 0 && $lockfree == yes && $chat_now == "$expect_chat" && $signals == "$want_signals" \
        && $order == "$expect_order" && $nolock == 0 ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, chat $chat_now ($signals), steps: ${order:-none}, processes left $left, lock free $lockfree, $(( $(date +%s) - t0 )) s"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $chat_now (want $expect_chat; $signals, want $want_signals), steps: ${order:-none} (want ${expect_order:-none}), steps without the lock $nolock, processes left $left, lock free $lockfree"
    sed 's/^/    /' "$out"
  fi
}
ALL="convert-mmproj convert-mtp part1-gguf part1-quick part2-quick quick part1-full part2-full full"
QUICK="convert-mmproj convert-mtp part1-gguf part1-quick part2-quick quick"
#        name                        exit chat steps                               settings                                                -- models
run_case A-stock-done                0    on   "$ALL"                              --
run_case B-two-models                0    on   "$ALL"                              -- stock finalist
run_case C-files-there               0    on   "${ALL#convert-mmproj convert-mtp }" files=made --
run_case D-files-not-made            0    on   "$ALL"                              "fail_at=convert-mmproj convert-mtp" --
run_case E-gate-stops                1    on   "$QUICK"                            gate=stop --
run_case F-full-not-done             1    on   "$ALL"                              full=not --
run_case G-quick-step-fails          0    on   "$ALL"                              fail_at=part2-quick --
run_case H-term-in-quick             143  on   "convert-mmproj convert-mtp part1-gguf part1-quick" sleep_at=part1-quick signal_at=1 --
run_case I-group-in-full             143  on   "${ALL% part2-full full}"           sleep_at=part1-full signal_at=1 signal_to=group --
run_case J-step-ignores-term         143  on   "convert-mmproj convert-mtp part1-gguf part1-quick part2-quick" deaf_at=part2-quick signal_at=1 --
run_case K-term-in-conversion        143  on   "convert-mmproj"                    sleep_at=convert-mmproj signal_at=1 --
run_case L-chat-off-before           0    off  "$ALL"                              chat=off --
run_case M-chat-loading-before       0    on   "$ALL"                              chat=loading --
run_case N-chat-does-not-come-back   1    off  "$ALL"                              start=1 --
run_case O-lock-busy-for-4-s         0    on   "$ALL"                              busy=4 --
run_case P-lock-stays-busy           1    on   ""                                  busy=8 lock_wait=2 --
run_case Q-term-in-lock-wait         143  on   ""                                  busy=30 signal_at=1 "signal_after=waiting for the GPU lock" --
refused_case() {  # NAME EXPECT_EXIT MODEL...: refused before the chat is touched
  local name=$1 expect=$2 out=$T/out-$1.log code; shift 2
  echo on > "$T/chat-state"; rm -f "$T/chat-start-signals"
  FAKE_T=$T HOME=$H bash "$T/kit/scripts/final-test-qwen4-20261216.sh" "$T/kit" abc1234 "$@" > "$out" 2>&1 < /dev/null; code=$?
  if [[ $code == "$expect" && $(cat "$T/chat-state") == on && ! -e $T/chat-start-signals ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, the chat never stopped"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $(cat "$T/chat-state")"; sed 's/^/    /' "$out"
  fi
}
if [[ -z ${ONLY:-} ]]; then
  refused_case R-unknown-model 2 stock nosuch
  mv "$TOOL/abliteration-final-test-part2-20261210.py" "$T/part2.py"
  refused_case S-missing-tool-file 1
  mv "$T/part2.py" "$TOOL/abliteration-final-test-part2-20261210.py"
  FAKE_T=$T HOME=$H bash "$T/kit/scripts/final-test-qwen4-20261216.sh" > "$T/out-U.log" 2>&1 < /dev/null; code=$?
  if [[ $code == 2 ]]; then pass=$(( pass + 1 )); echo "PASS U-no-arguments: exit 2"; else fail=$(( fail + 1 )); echo "FAIL U-no-arguments: exit $code"; fi
fi
for c in J-step-ignores-term H-term-in-quick Q-term-in-lock-wait; do
  [[ -f $T/out-$c.log ]] && { echo "--- case $c's log"; sed 's/^/    /' "$T/out-$c.log"; }
done
sleep 4; left=$(pgrep -c -f -- "$procs"); echo "4 s after the last case: processes left $left"; (( left == 0 )) || fail=$(( fail + 1 ))
echo "passed $pass, failed $fail"
(( fail == 0 ))
