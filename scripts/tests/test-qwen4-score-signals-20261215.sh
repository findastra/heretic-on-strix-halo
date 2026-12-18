#!/usr/bin/env bash
# Tests scripts/qwen4-score-copies-20261215.sh end to end in a fake world, the way test-qwen4-run-signals-20261215.sh
# tests the run script: a fake HOME (a fake chat manager, a GPU lock file of its own, the system python standing in for
# the Qwen4 venv) and a fake kit (a stand-in supervisor and a dummy scorer). Nothing here touches the real chat, lock,
# models or runs. Linux only (setsid, flock, pgrep, /proc); about 2 minutes. Each case checks the exit status, the
# chat's state, that no scorer or supervisor is left and the lock is free, and that the chat's start (when the chat
# was on) gets TERM's default handling in a session of its own. Then: a RUN that exists already, a missing recipes
# file, or a QWEN4_SCORER that is not a file name in KIT/scripts changes nothing (the chat is never stopped); the
# recipes file and the run's config reach RUN; and QWEN4_SCORER starts the scorer it names there.
# Usage: bash scripts/tests/test-qwen4-score-signals-20261215.sh      (ONLY='^(L|M)-' runs only the matching cases)
# By Astra.
set -uo pipefail
RUN_SCRIPT=$(realpath -e "$(dirname "$0")/../qwen4-score-copies-20261215.sh") || exit 2
T=$(mktemp -d /tmp/qwen4-score-signals-XXXXXX) || exit 2
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/kit/scripts" && cp "$RUN_SCRIPT" "$T/kit/scripts/" || exit 2
H=$T/home
procs="$T/kit/scripts/(score-qwen4-recipes-20261215|heresiarch-screening-20261215|heretic-job-supervisor-20261210)\.py"
mkdir -p "$H/astra-wisp/venv-qwen4-20261215/bin" "$H/heretic-on-strix-halo/scripts/wisp-chat" \
  "$T/kit/configs" "$T/kit/scripts"
ln -sf "$(command -v python3)" "$H/astra-wisp/venv-qwen4-20261215/bin/python"
echo 'n_trials = 1' > "$T/kit/configs/heresiarch-qwen4-mpoa-moe-20261215.toml"
echo '{"recipes": []}' > "$T/recipes.json"
touch "$T/kit/scripts/heretic-qwen4-20261215.py" "$T/kit/scripts/read-qwen4-reference-edits-20261215.py"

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

cat > "$T/kit/scripts/heretic-job-supervisor-20261210.py" <<'PY'
# A stand-in for heretic-job-supervisor-20261210.py --foreground, as far as the script relies on it: it takes the
# (fake) GPU lock, waits sup-delay seconds before the scoring job (its checks, made slow), starts the job in a session of
# its own that keeps the lock, writes a record naming the job's process group, polls, sets no signal handler, and
# returns the job's exit status.
import fcntl, json, os, subprocess, sys, time
folder, log = sys.argv[1], sys.argv[2]
python, wrapper = sys.argv[sys.argv.index("--python") + 1], sys.argv[sys.argv.index("--wrapper") + 1]
lock = os.open(os.path.join(os.environ["HOME"], "astra-wisp", "gpu-20261210.lock"), os.O_RDWR | os.O_CREAT, 0o644)
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
search = os.path.basename(wrapper).startswith("score-qwen4")
fake = lambda name: float(open(os.path.join(os.environ["FAKE_T"], name)).read())
if search:
    time.sleep(fake("sup-delay"))
os.makedirs(os.path.join(folder, "jobs"), exist_ok=True)
gap = fake("exec-gap") if search else 0
if gap:  # a slow exec: the job leads its own session but still has this command line for `gap` seconds
    os.set_inheritable(lock, True)
    pid = os.fork()
    if pid == 0:
        os.setsid()
        out = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        os.dup2(out, 1); os.dup2(out, 2)
        time.sleep(gap)
        os.chdir(folder)
        os.execv(python, [python, wrapper])
    time.sleep(gap + 0.5)  # the record only after the exec, as subprocess.Popen returns only then
    with open(os.path.join(folder, "jobs", "test.json"), "w") as record:
        json.dump({"job": "test", "process_group": pid, "state": "running"}, record, indent=1)
    sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
with open(log, "a") as out:
    job = subprocess.Popen([python, wrapper], cwd=folder, stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock,))
with open(os.path.join(folder, "jobs", "test.json"), "w") as record:
    json.dump({"job": "test", "process_group": job.pid, "state": "running"}, record, indent=1)
while job.poll() is None:
    time.sleep(1)
sys.exit(job.returncode)
PY

cat > "$T/kit/scripts/score-qwen4-recipes-20261215.py" <<'PY'
import os, sys, time
mode = open(os.path.join(os.environ["FAKE_T"], "search-mode")).read().strip()
print(f"dummy scorer: {mode}", flush=True)
if mode == "done":
    print("found recipes:", os.path.exists("recipes-20261215.json"), "config:", os.path.exists("config.toml"), flush=True)
    sys.exit(0)
if mode == "fail":
    sys.exit(2)
time.sleep(600)
PY

cat > "$T/kit/scripts/heresiarch-screening-20261215.py" <<'PY2'
import os
print("dummy screening: found plan:", os.path.exists("recipes-20261215.json"), "config:", os.path.exists("config.toml"),
      flush=True)
PY2

pass=0 fail=0
run_case() {  # NAME CHAT_START_CODE SEARCH_MODE SUP_DELAY SIGNAL_AT SIGNAL_TO EXPECT_EXIT EXPECT_CHAT [EXEC_GAP [CHAT_BEFORE [CHAT_START_DELAY [SIGNAL_AFTER]]]]
  local name=$1 start_code=$2 mode=$3 delay=$4 at=$5 to=$6 expect=$7 expect_chat=$8 gap=${9:-0}
  local before=${10:-on} chat_delay=${11:-0} after=${12:-scoring the recipes}
  [[ -n ${ONLY:-} && ! $name =~ $ONLY ]] && return 0
  local run=$T/run-$name out=$T/out-$name.log pid code i t0 left lockfree chat signals want_signals
  echo "$before" > "$T/chat-state"; echo "$start_code" > "$T/chat-start-code"; echo "$chat_delay" > "$T/chat-start-delay"
  echo "$mode" > "$T/search-mode"; echo "$delay" > "$T/sup-delay"; echo "$gap" > "$T/exec-gap"; rm -f "$T/chat-start-signals"
  t0=$(date +%s)
  FAKE_T=$T HOME=$H QWEN4_SCORER=${CASE_SCORER:-} setsid bash "$T/kit/scripts/qwen4-score-copies-20261215.sh" "$T/kit" "$run" "$T/recipes.json" > "$out" 2>&1 < /dev/null &
  pid=$!
  if [[ $at != none ]]; then
    for (( i = 0; i < 100; i++ )); do grep -q "$after" "$out" && break; sleep 0.2; done
    sleep "$at"
    if [[ $to == group ]]; then kill -TERM -- "-$pid"; else kill -TERM "$pid"; fi
  fi
  for (( i = 0; i < 120; i++ )); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  wait "$pid"; code=$?
  left=$(pgrep -c -f -- "$procs")
  lockfree=$(flock -n "$H/astra-wisp/gpu-20261210.lock" true && echo yes || echo no)
  chat=$(cat "$T/chat-state"); signals=$(cat "$T/chat-start-signals" 2>/dev/null || echo "chat not started")
  want_signals="TERM SIG_DFL, own session True"; [[ $before == off ]] && want_signals="chat not started"
  if [[ $code == "$expect" && $left == 0 && $lockfree == yes && $chat == "$expect_chat" && $signals == "$want_signals" ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, chat $chat ($signals), processes left $left, lock free $lockfree, $(( $(date +%s) - t0 )) s"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $chat (want $expect_chat; $signals, want $want_signals), processes left $left, lock free $lockfree"
    sed 's/^/    /' "$out"
  fi
}
#        name                   start mode  delay signal to     exit chat gap before  chat-delay signal-after
run_case A-done-chat-ok          0    done  0     none   -      0    on
run_case B-done-chat-fails       1    done  0     none   -      1    off
run_case C-done-chat-slow        3    done  0     none   -      0    on
run_case G-fail-chat-fails       1    fail  0     none   -      2    off
run_case D-term-during-job       0    sleep 0     2      script 143  on
run_case I-group-during-job      0    sleep 0     2      group  143  on
run_case E-term-before-job       0    sleep 8     1      script 143  on
run_case H-group-before-job      0    sleep 8     1      group  143  on
run_case F-supervisor-stuck      0    sleep 60    1      script 143  on
run_case J-group-in-exec-gap     0    sleep 0     1      group  143  on   3
run_case K-term-in-exec-gap      0    sleep 0     1      script 143  on   3
run_case L-term-in-chat-start    0    done  0     1      script 0    on   0   on      3          "starting Wisp's chat again"
run_case M-group-in-chat-start   0    done  0     1      group  0    on   0   on      3          "starting Wisp's chat again"
run_case N-chat-loading-before   0    done  0     none   -      0    on   0   loading
run_case O-chat-off-before       0    done  0     none   -      0    off  0   off
CASE_SCORER=heresiarch-screening-20261215.py \
run_case S-other-scorer         0    done  0     none   -      0    on
if grep -q "found recipes: True config: True" "$T/run-A-done-chat-ok/scorer.log" 2>/dev/null \
   && cmp -s "$T/recipes.json" "$T/run-A-done-chat-ok/recipes-20261215.json"; then
  pass=$(( pass + 1 )); echo "PASS the recipes file and the config reach RUN, and the scorer runs there"
else
  fail=$(( fail + 1 )); echo "FAIL the recipes file or the config did not reach RUN"
fi
if [[ -z ${ONLY:-} || S-other-scorer =~ $ONLY ]]; then
  if grep -q "dummy screening: found plan: True config: True" "$T/run-S-other-scorer/scorer.log" 2>/dev/null \
     && grep -q "scorer: heresiarch-screening-20261215.py" "$T/out-S-other-scorer.log"; then
    pass=$(( pass + 1 )); echo "PASS QWEN4_SCORER starts the scorer it names, in RUN, with the plan and the config"
  else
    fail=$(( fail + 1 )); echo "FAIL QWEN4_SCORER did not start the scorer it names in RUN"
  fi
fi
refused_case() {  # NAME EXPECT_EXIT ARGS...: refused before the chat is touched
  local name=$1 expect=$2 out=$T/out-$1.log code; shift 2
  echo on > "$T/chat-state"; rm -f "$T/chat-start-signals"
  FAKE_T=$T HOME=$H QWEN4_SCORER=${CASE_SCORER:-} bash "$T/kit/scripts/qwen4-score-copies-20261215.sh" "$@" > "$out" 2>&1 < /dev/null
  code=$?
  if [[ $code == "$expect" && $(cat "$T/chat-state") == on && ! -e $T/chat-start-signals ]]; then
    pass=$(( pass + 1 )); echo "PASS $name: exit $code, the chat never stopped"
  else
    fail=$(( fail + 1 )); echo "FAIL $name: exit $code (want $expect), chat $(cat "$T/chat-state")"; sed 's/^/    /' "$out"
  fi
}
[[ -z ${ONLY:-} ]] && refused_case P-run-exists 1 "$T/kit" "$T/run-A-done-chat-ok" "$T/recipes.json"
[[ -z ${ONLY:-} ]] && refused_case Q-no-recipes 2 "$T/kit" "$T/run-Q" "$T/no-such-recipes.json"
[[ -z ${ONLY:-} ]] && CASE_SCORER=../score-qwen4-recipes-20261215.py \
  refused_case R-scorer-with-a-path 2 "$T/kit" "$T/run-R" "$T/recipes.json"
for c in E-term-before-job F-supervisor-stuck L-term-in-chat-start M-group-in-chat-start N-chat-loading-before; do
  [[ -f $T/out-$c.log ]] && { echo "--- case $c's log"; sed 's/^/    /' "$T/out-$c.log"; }
done
sleep 4; left=$(pgrep -c -f -- "$procs"); echo "4 s after the last case: processes left $left"; (( left == 0 )) || fail=$(( fail + 1 ))
echo "passed $pass, failed $fail"
(( fail == 0 ))
