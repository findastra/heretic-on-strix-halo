#!/usr/bin/env bash
# Tests the night shift, contest/contest-night-20261212.py, with stand-ins that answer as the real ones do: the run
# script, the job supervisor (by its real name, so the night shift finds it by its command line), a Heretic runner,
# and the chat kit, whose chat is a process named llama-server on the chat's port. All in throwaway HOMEs: the night
# shift signals only programs that carry its own start's mark, and starts or stops a chat only through the chat kit
# of its HOME, so nothing real is touched (not Wisp's chat, not the GPU lock, not a run, not the real queue). Before
# it starts anything it does look at every Heretic job and llama-server on the computer, whoever runs it, so the tests
# need none running but Wisp's chat (a llama-server on the chat's port, which the night shift leaves to the chat kit).
# Linux only (pidfds and /proc), with Python 3.11 or newer as python3.
# Usage, from anywhere in the repo:  bash contest/tests/test-contest-night-20261212.sh
# Exit codes: 0 every check passed, 1 a check failed.
# By Astra.
set -u
export TZ=America/Denver
unset WISP_NIGHT_SHIFT
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/contest-night-test-XXXXXX")
TAG=$(basename "$T")  # in the command line of every program the tests start, even one started with relative paths
cleanup() { pkill -f "$TAG" 2>/dev/null; sleep 0.5; rm -rf "$T"; }
trap cleanup EXIT
mkdir -p "$T/repo/contest" "$T/repo/scripts/wisp-chat"
cp "$REPO/contest/contest-night-20261212.py" "$T/repo/contest/"
NIGHTPY=$T/repo/contest/contest-night-20261212.py
FAILS=0

# --- stand-ins ------------------------------------------------------------------------------------------------------
# The chat kit: the same commands and exit codes as scripts/wisp-chat/wisp-chat-server-20261210.py (status 0 on, 1
# not answering; stop 0; start 75 while the GPU is busy, 3 while still loading). Its chat is a real process,
# ~/bin/llama-server (python3 under that name), with -m GGUF --port 9931 and --mmproj unless --text-only, as the real
# one runs. "server" says whether that process is up; every start is written to ~/fake-chat-calls. With ~/fake-router
# it runs as the chat kit does in router mode: the chat is a router (--models-preset, --port 9931, no -m) with two
# model servers on other ports, whose environment says LLAMA_SERVER_ROUTER_PORT=9931, and the model and text-only
# setting go to the kit's settings file; stop ends the model servers too, even when the router is gone, as #16's kit
# does, or with ~/fake-stop-leaves-models only the server on the chat's port, as main's kit does. With
# ~/fake-no-answer a start leaves a server that never answers and says 3, as the real start does after its wait; with
# ~/fake-stop-fails a stop stops the chat but exits 1; with ~/fake-stop-kills-night a stop kills its caller (the night
# shift) right after stopping the chat.
cat > "$T/repo/scripts/wisp-chat/wisp-chat-server-20261210.py" <<'EOF'
import json, os, signal, subprocess, sys, time
home = os.path.expanduser("~"); w = os.path.join(home, "astra-wisp")
on, busy, pidfile = (os.path.join(home, n) for n in ("fake-chat-on", "fake-busy", "fake-chat-pid"))
router, modelsfile = os.path.join(home, "fake-router"), os.path.join(home, "fake-model-pids")
log = os.path.join(w, "logs", "wisp-chat-server-20261210.log")
def flag(name):
    return os.path.exists(os.path.join(home, name))
def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False
def server():
    try:
        pid = int(open(pidfile).read())
    except (OSError, ValueError):
        return None
    return pid if alive(pid) else None
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "status":
    sys.exit(0 if os.path.exists(on) and server() else 1)
if cmd == "server":
    print("up" if server() else "down"); sys.exit(0)
if cmd == "stop":
    pids = [server()]
    if not flag("fake-stop-leaves-models"):
        try:
            pids += [int(p) for p in open(modelsfile).read().split()]
        except (OSError, ValueError):
            pass
    for pid in [p for p in pids if p and alive(p)]:
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not alive(pid):
                break
            time.sleep(0.1)
    if os.path.exists(on):
        os.remove(on)
    open(log, "a").write("fake chat stopped\n")
    if flag("fake-stop-kills-night"):
        os.kill(os.getppid(), signal.SIGKILL)
    sys.exit(1 if flag("fake-stop-fails") else 0)
if cmd == "start":
    open(os.path.join(home, "fake-chat-calls"), "a").write(" ".join(args) + "\n")
    if os.path.exists(busy):
        sys.exit(75)
    if server():
        print("already running"); sys.exit(0 if os.path.exists(on) else 1)
    rest = [a for a in args[1:] if a != "--text-only"]
    gguf = rest[0] if rest else os.path.join(w, "models", "wisp-current.gguf")
    sleeper = [os.path.join(home, "bin", "llama-server"), "-c", "import time; time.sleep(3600)"]
    quiet = dict(start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(router):
        os.makedirs(os.path.join(w, "chat"), exist_ok=True)
        json.dump({"gguf": gguf, "text_only": "--text-only" in args, "voice": True},
                  open(os.path.join(w, "chat", "wisp-chat-settings-20261212.json"), "w"))
        command = sleeper + ["--models-preset", os.path.join(w, "chat", "wisp-chat-models-20261212.ini"),
                             "--models-max", "2", "--host", "127.0.0.1", "--port", "9931"]
        models = [subprocess.Popen(sleeper + ["--model", gguf, "--host", "127.0.0.1", "--port", str(port), "--alias",
                                              name], env=dict(os.environ, LLAMA_SERVER_ROUTER_PORT="9931"), **quiet)
                  for port, name in ((9942, "wisp"), (9943, "wisp-voice-asr"))]
        open(modelsfile, "w").write(" ".join(str(m.pid) for m in models))
    else:
        command = sleeper + ["-m", gguf, "--port", "9931"]
        if "--text-only" not in args:
            command += ["--mmproj", os.path.join(w, "models", "mmproj-20261212.gguf")]
    proc = subprocess.Popen(command, **quiet)
    open(pidfile, "w").write(str(proc.pid))
    open(log, "a").write("fake chat started\n")
    if flag("fake-no-answer"):
        sys.exit(3)
    open(on, "w").close(); sys.exit(0)
sys.exit(2)
EOF
# Heretic: one finished trial every 0.5 s in the run's journal (Optuna's journal records), until n_trials are done,
# then exit 1, as a real contest run ends: after its last trial Heretic asks which trial to save, and with no console
# that question ends the job with exit 1 (ChatGPT's and Claude's round-1 runs both did). With ~/fake-crash it exits 1
# at once, before any trial; with ~/fake-slow a trial takes a minute; with ~/fake-worker it first starts a worker in
# its own process group (its pid in ~/fake-worker-pid), which a signal to the leader alone doesn't reach.
cat > "$T/repo/fake-runner-20261212.py" <<'EOF'
import json, os, subprocess, sys, time, tomllib
home = os.path.expanduser("~")
if os.path.exists(os.path.join(home, "fake-crash")):
    sys.exit(1)
folder = sys.argv[1]
if os.path.exists(os.path.join(home, "fake-worker")):
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)", folder],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(os.path.join(home, "fake-worker-pid"), "w").write(str(worker.pid))
pause = 60 if os.path.exists(os.path.join(home, "fake-slow")) else 0.5
n = tomllib.load(open(os.path.join(folder, "config.toml"), "rb"))["n_trials"]
os.makedirs(os.path.join(folder, "checkpoints"), exist_ok=True)
path = os.path.join(folder, "checkpoints", "fake-model.jsonl")
lines = open(path).read().splitlines() if os.path.exists(path) else []
with open(path, "a") as j:
    if not lines:
        j.write(json.dumps({"op_code": 0, "study_name": "heretic"}) + "\n")
    trial = sum(1 for l in lines if json.loads(l)["op_code"] == 4)
    done = sum(1 for l in lines if json.loads(l)["op_code"] == 6)
    while done < n:
        time.sleep(pause)
        j.write(json.dumps({"op_code": 4, "study_id": 0, "state": 0}) + "\n")
        j.write(json.dumps({"op_code": 6, "trial_id": trial, "state": 1}) + "\n"); j.flush()
        trial += 1; done += 1
sys.exit(1)
EOF
# The job supervisor, by its real name: writes the job record as the real one does (folder and wrapper as real
# paths, and the night shift's mark from WISP_NIGHT_SHIFT as "night_shift"), runs the leader (python3 WRAPPER FOLDER)
# in the run's folder, in a session of its own, and once the leader ends, stops what is left of its group (TERM)
# before it reaps the leader and records "finished" with its exit. With ~/fake-ack-lost it stops right after writing
# the record, and with ~/fake-no-record right after starting the job, before the record: as the real one would if it
# died before its "ok" (the job runs on, unsupervised).
cat > "$T/repo/scripts/heretic-job-supervisor-20261210.py" <<'EOF'
import json, os, signal, subprocess, sys, time
home = os.path.expanduser("~")
folder, job, runner = os.path.realpath(sys.argv[1]), sys.argv[2], os.path.realpath(sys.argv[3])
os.makedirs(os.path.join(folder, "jobs"), exist_ok=True)
path = os.path.join(folder, "jobs", job + ".json")
def write(rec):
    json.dump(rec, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
def left(group):
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == group:
            continue
        try:
            fields = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(fields[2]) == group and fields[0] != "Z":
            found.append(int(name))
    return found
leader = subprocess.Popen([sys.executable, runner, folder], cwd=folder, start_new_session=True,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if os.path.exists(os.path.join(home, "fake-no-record")):
    os._exit(0)
rec = {"job": job, "state": "running", "folder": folder, "wrapper": runner, "process_group": leader.pid,
       "started": time.strftime("%Y-%m-%d %H:%M:%S")}
if os.environ.get("WISP_NIGHT_SHIFT"):
    rec["night_shift"] = os.environ["WISP_NIGHT_SHIFT"]
write(rec)
if os.path.exists(os.path.join(home, "fake-ack-lost")):
    os._exit(0)
os.waitid(os.P_PID, leader.pid, os.WEXITED | os.WNOWAIT)  # ended but not reaped, so the group id stays the group's
if left(leader.pid):
    os.killpg(leader.pid, signal.SIGTERM)
    for _ in range(50):
        if not left(leader.pid):
            break
        time.sleep(0.1)
code = leader.wait()
rec.update(state="finished", exit=code, stopped_for_memory=False, survivors=0); write(rec)
EOF
# The run script: the same arguments, refusals, "Started ... as job ID," line and exit codes as
# run-proposal-20261210.sh, and like it, it writes the night shift's mark into a new run's folder. It answers busy
# (75) while a llama-server of this home runs, as the real supervisor does, or with ~/fake-busy; ~/fake-refuse makes
# the supervisor refuse (1); ~/fake-kill-night makes it kill its caller (the night shift) once the job has started,
# before saying so; and with ~/fake-ack-lost or ~/fake-no-record (its supervisor stopping before its "ok") it says
# what the real one says then: refused, exit 1, the folder left in place.
cat > "$T/repo/contest/run-proposal-20261210.sh" <<'EOF'
#!/usr/bin/env bash
RUNS="$HOME/astra-wisp/runs"; R=$(cd "$(dirname "$0")/.." && pwd)
if [[ $1 == --resume ]]; then RUN=$2; FOLDER=$RUNS/$RUN
  [[ -d $FOLDER/checkpoints ]] || { echo "refused: $FOLDER has no checkpoints/ yet" >&2; exit 1; }
else CONFIG=$1; RUN=$2; FOLDER=$RUNS/$RUN
  [[ -e $FOLDER ]] && { echo "refused: $FOLDER already exists." >&2; exit 1; }
fi
if [[ -e $HOME/fake-busy ]]; then
  echo "busy: the GPU lock is held (Wisp's chat or another job); nothing started" >&2
  echo "GPU busy (Wisp's chat or another job), not started." >&2; exit 75
fi
if pgrep -f "^$HOME/bin/llama-server " > /dev/null; then
  echo "busy: a llama-server (Wisp's chat or a test) is running; it has the GPU; nothing started" >&2
  echo "GPU busy (Wisp's chat or another job), not started." >&2; exit 75
fi
if [[ -e $HOME/fake-refuse ]]; then
  echo "refused: no wrapper at /nowhere" >&2
  echo "refused: the supervisor did not start the run (exit 1); its reason is above" >&2; exit 1
fi
mkdir -p "$FOLDER"; [[ ${CONFIG:-} ]] && cp "$CONFIG" "$FOLDER/config.toml"
[[ ${CONFIG:-} && ${WISP_NIGHT_SHIFT:-} ]] && echo "$WISP_NIGHT_SHIFT" > "$FOLDER/night-shift-mark-20261212.txt"
JOB=$(date +%Y%m%d-%H%M%S)-$RANDOM
setsid python3 -I "$R/scripts/heretic-job-supervisor-20261210.py" "$FOLDER" "$JOB" "$R/fake-runner-20261212.py" \
  < /dev/null > /dev/null 2>&1 &
for _ in $(seq 1 25); do [[ -f $FOLDER/jobs/$JOB.json ]] && break; sleep 0.2; done
[[ -e $HOME/fake-kill-night ]] && kill -KILL "$PPID"
if [[ -e $HOME/fake-ack-lost || -e $HOME/fake-no-record ]]; then
  echo "refused: the job did not start: the supervisor stopped" >&2
  echo "note: $FOLDER was left in place; it holds more than its config.toml, so a job may have started there" >&2
  echo "refused: the supervisor did not start the run (exit 1); its reason is above" >&2; exit 1
fi
echo "Started $RUN (run) in $FOLDER as job $JOB, with fake-runner-20261212.py."
EOF

# --- helpers ----------------------------------------------------------------------------------------------------------
new_home() {  # a fresh HOME for the night shift and the stand-ins
  export HOME=$T/$1
  W=$HOME/astra-wisp; CHATLOG=$W/logs/wisp-chat-server-20261210.log; STATE=$W/contest-night/state-20261212.json
  mkdir -p "$W/logs" "$W/contest-queue" "$W/models" "$HOME/bin" "$HOME/x"
  touch "$W/models/wisp-current.gguf" "$W/models/other-20261212.gguf"
  ln -s "$(command -v python3)" "$HOME/bin/llama-server"
}
night() { python3 -I "$NIGHTPY" "$1" --now "$2" 2>&1 | sed 's/^/      /'; }
kit() { python3 -I "$T/repo/scripts/wisp-chat/wisp-chat-server-20261210.py" "$@"; }
check() { if [[ "$2" == "$3" ]]; then echo "  ok    $1"; else echo "  FAIL  $1: got '$2', want '$3'"; FAILS=$((FAILS + 1)); fi; }
check_has() { if [[ "$2" == *"$3"* ]]; then echo "  ok    $1"; else echo "  FAIL  $1: '$2' lacks '$3'"; FAILS=$((FAILS + 1)); fi; }
chat_is() { kit status > /dev/null 2>&1 && echo on || echo off; }
field() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$STATE" "$1"; }
count() { python3 -I -c 'import json, sys; print(len(json.load(open(sys.argv[1]))[sys.argv[2]]))' "$STATE" "$1"; }
state_set() {  # state_set KEY JSON (null removes KEY); makes the state file if there is none yet
  python3 -I -c 'import json, os, sys
p, k, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); s = json.load(open(p)) if os.path.exists(p) else {}
os.makedirs(os.path.dirname(p), exist_ok=True)
s.pop(k, None) if v is None else s.__setitem__(k, v); json.dump(s, open(p + ".t", "w")); os.replace(p + ".t", p)' "$STATE" "$1" "$2"
}
cur_rec() { echo "$W/runs/$(field run)/jobs/$(field job).json"; }
rec_get() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2"; }
rec_set() {  # rec_set RECORD KEY JSON
  python3 -I -c 'import json, os, sys
p = sys.argv[1]; r = json.load(open(p)); r[sys.argv[2]] = json.loads(sys.argv[3])
json.dump(r, open(p + ".t", "w")); os.replace(p + ".t", p)' "$1" "$2" "$3"
}
kill_supervisor() { pkill -KILL -f "heretic-job-supervisor-20261210.py $W/runs/$1 "; sleep 0.5; }
kill_group() { kill "-$2" -- "-$(rec_get "$1" process_group)"; sleep 0.5; }
wait_finished() { for _ in $(seq 1 50); do [[ $(rec_get "$1" state) == finished ]] && return; sleep 0.2; done; }
trials() { python3 -I -c 'import json, sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)["op_code"] == 6))' "$W/runs/$1/checkpoints/fake-model.jsonl"; }
queue_config() { printf 'n_trials = %s\nsave_directory = "models/%s"\n' "$3" "$2" > "$W/contest-queue/$1-$2.toml"; }
queued_names() { ls "$W/contest-queue" | grep -E '\.toml$' | tr '\n' ' '; }
age_chat_log() { touch -d "$1" "$CHATLOG"; }
runs() { ls "$W/runs" 2>/dev/null | wc -l; }
last_start() { grep '^start' "$HOME/fake-chat-calls" | tail -n 1; }
starts() { grep -c '^start' "$HOME/fake-chat-calls"; }
status_of() { python3 -I "$NIGHTPY" status --now "$1"; }
outcome_of() { python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["outcomes"].get(sys.argv[2]))' "$(status_of "$2")" "$1"; }
alive() {  # yes while the process runs (not a zombie)
  python3 -I -c 'import sys
try:
    state = open(f"/proc/{sys.argv[1]}/stat").read().rsplit(")", 1)[1].split()[0]
except (OSError, IndexError):
    state = "Z"
print("no" if state == "Z" else "yes")' "$1"
}
model_servers() { pgrep -f "$HOME/bin/llama-server .*--port 994" | wc -l; }
starting_run() { python3 -I -c 'import json, sys; print((json.load(open(sys.argv[1])).get("starting") or {}).get("run"))' "$STATE"; }
runner_pid() { pgrep -f "fake-runner-20261212.py $W/runs/$1\$" | head -n 1; }  # the run's job leader, or nothing
last_refusal() { python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1]))["refused"]; print(r[-1]["why"] if r else None)' "$STATE"; }
relative_server() {  # another llama-server, started from its own folder with relative paths only, on port 9941: its pid in OTHER
  (cd "$HOME/bin" && exec ./llama-server -c 'import time; time.sleep(600)' -m ../astra-wisp/models/other-20261212.gguf \
    --port 9941 --alias "$TAG") < /dev/null > /dev/null 2>&1 &
  OTHER=$!; sleep 0.5
}

new_home h1
kit start --text-only "$W/models/other-20261212.gguf" > /dev/null

echo "1. In the day, nothing starts, even with the chat idle"
age_chat_log "2026-12-12 09:00"; queue_config 01 wisp-long-r2-20261212 1000
night tick "2026-12-12 15:00"
check "chat" "$(chat_is)" on; check "runs" "$(runs)" 0

echo "2. 22:05, the chat answered 10 minutes ago: the run waits"
age_chat_log "2026-12-12 21:55"; night tick "2026-12-12 22:05"
check "chat" "$(chat_is)" on; check "runs" "$(runs)" 0

echo "3. 22:40, the chat idle for 45 minutes: the chat stops, its settings are kept, and the run starts"
night tick "2026-12-12 22:40"; sleep 1
check "chat" "$(chat_is)" off; check "night's run" "$(field run)" wisp-long-r2-20261212
check "job" "$(rec_get "$(cur_rec)" state)" running; check "the config moved to started/" "$(ls "$W/contest-queue")" started
check "chat settings" "$(python3 -I -c 'import json, os, sys; s = json.load(open(sys.argv[1]))["chat_settings"]; print(s["text_only"], os.path.basename(s["gguf"]))' "$STATE")" "True other-20261212.gguf"

echo "4. 23:00, the run is going: nothing changes"
night tick "2026-12-12 23:00"; check "night's run" "$(field run)" wisp-long-r2-20261212

echo "5. 07:00: the run stops to carry on later, and the chat comes back as it was"
sleep 2; night tick "2026-12-13 07:00"
check "carries on" "$(field resume)" wisp-long-r2-20261212; check "night's run" "$(field run)" None
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
check "failed" "$(count failed)" 0
T1=$(trials wisp-long-r2-20261212); check "some trials done" "$([[ $T1 -gt 0 ]] && echo yes)" yes

echo "6. The next night, 22:30, the chat idle: the same run carries on"
age_chat_log "2026-12-13 21:00"; night tick "2026-12-13 22:30"; sleep 2
check "chat" "$(chat_is)" off; check "night's run" "$(field run)" wisp-long-r2-20261212; check "carries on" "$(field resume)" None
check "more trials" "$([[ $(trials wisp-long-r2-20261212) -gt $T1 ]] && echo yes)" yes

echo "7. 23:00, chat-now: the run stops to carry on later, and the chat starts"
night chat-now "2026-12-13 23:00"
check "chat" "$(chat_is)" on; check "carries on" "$(field resume)" wisp-long-r2-20261212; check "night's run" "$(field run)" None
check "the ask is done once the chat is on" "$(field chat_first_until)" None

echo "8. 23:15, the chat answered 10 minutes ago: the run waits; 06:30, under an hour left: nothing starts"
age_chat_log "2026-12-13 23:05"; night tick "2026-12-13 23:15"
check "night's run" "$(field run)" None
age_chat_log "2026-12-14 05:00"; night tick "2026-12-14 06:30"
check "night's run" "$(field run)" None; check "chat" "$(chat_is)" on

echo "9. A short run finishes at night (exit 1 at the save question, as real runs end), then the chat comes back"
state_set resume null; F9=$(count failed); queue_config 02 wisp-short-r2-20261212 4
age_chat_log "2026-12-14 21:00"; night tick "2026-12-14 22:20"; sleep 4; night tick "2026-12-14 22:35"
check "finished" "$(python3 -I -c 'import json, sys; print(" ".join("{} {}/{} exit {}".format(f["run"], f["trials"], f["n_trials"], f["exit"]) for f in json.load(open(sys.argv[1]))["finished"]))' "$STATE")" "wisp-short-r2-20261212 4/4 exit 1"
check "not failed" "$(count failed)" "$F9"
check "chat" "$(chat_is)" on

echo "10. A refused config goes to refused/ and the next is tried at the next tick; after two refusals in a night, nothing more starts that night"
mkdir -p "$W/runs/wisp-dup-r2-20261212"; queue_config 03 wisp-dup-r2-20261212 4; queue_config 05 wisp-next-r2-20261212 4
age_chat_log "2026-12-14 21:00"; night tick "2026-12-14 23:00"
check "refused/" "$(ls "$W/contest-queue/refused" | tr '\n' ' ')" "03-wisp-dup-r2-20261212.toml "
check "night's run" "$(field run)" None
night tick "2026-12-14 23:15"; check "night's run" "$(field run)" wisp-next-r2-20261212
sleep 3; mkdir -p "$W/runs/wisp-dup2-r2-20261212"; queue_config 06 wisp-dup2-r2-20261212 4; queue_config 07 wisp-after-r2-20261212 4
night tick "2026-12-14 23:30"
check "refused/" "$(ls "$W/contest-queue/refused" | tr '\n' ' ')" "03-wisp-dup-r2-20261212.toml 06-wisp-dup2-r2-20261212.toml "
check "chat" "$(chat_is)" on
night tick "2026-12-14 23:45"
check "the next config waits for tomorrow night" "$(queued_names)" "07-wisp-after-r2-20261212.toml "; check "night's run" "$(field run)" None
rm -f "$W/contest-queue/07-wisp-after-r2-20261212.toml"

echo "11. The GPU is busy, the chat off: the night waits, and the morning leaves the chat off"
kit stop > /dev/null; touch "$HOME/fake-busy"; queue_config 04 wisp-later-r2-20261212 4
night tick "2026-12-15 22:30"; night tick "2026-12-16 07:15"
check "runs started" "$(ls "$W/runs" | grep -c later)" 0; check "chat" "$(chat_is)" off
rm -f "$HOME/fake-busy" "$W/contest-queue/04-wisp-later-r2-20261212.toml"

echo "12. Another Heretic job, then another llama-server: the night waits and leaves the chat on"
kit start > /dev/null; age_chat_log "2026-12-16 20:00"; queue_config 08 wisp-boot-r2-20261212 1000
echo 'import time; time.sleep(600)' > "$HOME/x/heretic_headless.py"
python3 "$HOME/x/heretic_headless.py" & OTHER=$!; sleep 0.5
night tick "2026-12-16 22:30"
check "chat" "$(chat_is)" on; check "runs started" "$(ls "$W/runs" | grep -c boot)" 0
kill "$OTHER"; wait "$OTHER" 2>/dev/null
"$HOME/bin/llama-server" -c 'import time; time.sleep(600)' --port 9941 & OTHER=$!; sleep 0.5
night tick "2026-12-16 22:45"
check "chat" "$(chat_is)" on; check "runs started" "$(ls "$W/runs" | grep -c boot)" 0
kill "$OTHER"; wait "$OTHER" 2>/dev/null

echo "13. The computer restarts during a run (its job began in an earlier boot): it carries on at the next tick, and isn't counted as failed"
night tick "2026-12-16 23:00"; sleep 1
REC=$(cur_rec); kill_supervisor wisp-boot-r2-20261212; kill_group "$REC" KILL; touch -d @0 "$REC"
state_set boot '"an-earlier-boot"'
night tick "2026-12-16 23:15"; sleep 1
check "night's run" "$(field run)" wisp-boot-r2-20261212; check "carries on" "$(field resume)" None
check "failed" "$(count failed)" 0; check "hold" "$(field held_until)" None

echo "14. The job and its supervisor die (no restart): it carries on another night; nothing more starts tonight"
sleep 1; REC=$(cur_rec); kill_supervisor wisp-boot-r2-20261212; kill_group "$REC" KILL
night tick "2026-12-16 23:30"
check "carries on" "$(field resume)" wisp-boot-r2-20261212; check_has "hold" "$(field held_why)" "stopped by someone else"
check "failed" "$(count failed)" 0
night tick "2026-12-16 23:45"; check "night's run" "$(field run)" None
night unpause "2026-12-16 23:50"; night tick "2026-12-17 00:00"
check "after unpause, it carries on" "$(field run)" wisp-boot-r2-20261212

echo "15. Its supervisor dies but the job runs on (unsupervised): nothing watches its memory, so the next tick stops it; it carries on another night, and 07:00 brings the chat back"
sleep 1; REC=$(cur_rec); kill_supervisor wisp-boot-r2-20261212; rec_set "$REC" state '"unsupervised"'
night tick "2026-12-17 00:15"
check "night's run" "$(field run)" None; check "carries on" "$(field resume)" wisp-boot-r2-20261212
check_has "hold" "$(field held_why)" "supervisor"
night tick "2026-12-17 07:00"
check "chat" "$(chat_is)" on
check "the same model, with pictures" "$(last_start)" "start $W/models/wisp-current.gguf"; check "failed" "$(count failed)" 0

echo "16. Someone else stops the run with a signal: it carries on another night; nothing more starts tonight"
age_chat_log "2026-12-17 21:00"; night tick "2026-12-17 22:30"; sleep 2.5
REC=$(cur_rec); kill_group "$REC" TERM; wait_finished "$REC"
night tick "2026-12-17 22:45"
check "carries on" "$(field resume)" wisp-boot-r2-20261212; check_has "hold" "$(field held_why)" "stopped by someone else"
check "failed" "$(count failed)" 0

echo "17. Carried on, then ended on its own with no trial more: failed, and the chat comes back"
night unpause "2026-12-17 22:50"; touch "$HOME/fake-crash"; night tick "2026-12-17 23:00"; sleep 1
night tick "2026-12-17 23:15"; rm -f "$HOME/fake-crash"
check "failed" "$(count failed)" 1; check "carries on" "$(field resume)" None; check "chat" "$(chat_is)" on

echo "18. The memory watch stops a run: failed, and nothing more starts tonight"
queue_config 09 wisp-mem-r2-20261212 1000; age_chat_log "2026-12-17 21:00"; night tick "2026-12-17 23:30"; sleep 1
REC=$(cur_rec); kill_group "$REC" KILL; wait_finished "$REC"; rec_set "$REC" stopped_for_memory true
night tick "2026-12-17 23:45"
check "failed" "$(count failed)" 2; check_has "hold" "$(field held_why)" "memory"; check "carries on" "$(field resume)" None

echo "19. A refused carry-on keeps its place; after three refusals in a row it is given up"
state_set resume '"wisp-mem-r2-20261212"'; night unpause "2026-12-17 23:50"; touch "$HOME/fake-refuse"
night tick "2026-12-18 00:00"
check "keeps its place" "$(field resume)" wisp-mem-r2-20261212; check "refused in a row" "$(field resume_refused)" 1
night tick "2026-12-18 00:15"
check "keeps its place" "$(field resume)" wisp-mem-r2-20261212; check "refused in a row" "$(field resume_refused)" 2
check "two refusals tonight: the chat comes back" "$(chat_is)" on
age_chat_log "2026-12-18 21:00"; night tick "2026-12-18 22:30"; rm -f "$HOME/fake-refuse"
check "given up" "$(field resume)" None; check "failed" "$(count failed)" 3; check "chat" "$(chat_is)" on

echo "20. The chat isn't back by 09:00: the night shift stops trying"
queue_config 10 wisp-late-r2-20261212 1000; age_chat_log "2026-12-19 21:00"; night tick "2026-12-19 23:00"; sleep 1
touch "$HOME/fake-busy"; night tick "2026-12-20 07:00"
check "carries on" "$(field resume)" wisp-late-r2-20261212; check "chat" "$(chat_is)" off; check "still trying" "$(field chat_stopped)" True
night tick "2026-12-20 08:30"; night tick "2026-12-20 09:05"
check "stopped trying" "$(field chat_stopped)" None
rm -f "$HOME/fake-busy"; night tick "2026-12-20 09:20"
check "the chat stays off" "$(chat_is)" off
check_has "attention" "$(status_of "2026-12-20 09:25")" "didn't come back after the night"

echo "21. chat-now while the GPU is busy: no run starts while it is asked; the ask ends at 07:00"
touch "$HOME/fake-busy"; night chat-now "2026-12-20 23:00"
check "chat" "$(chat_is)" off; check_has "asked for" "$(status_of "2026-12-20 23:05")" '"chat_asked_for": true'
age_chat_log "2026-12-20 21:00"; night tick "2026-12-20 23:30"; check "night's run" "$(field run)" None
rm -f "$HOME/fake-busy"; night tick "2026-12-21 07:30"
check "chat" "$(chat_is)" off; check "night's run" "$(field run)" None

echo "22. A chat that runs but doesn't answer, idle: stopped for the night's run like any chat"
kit start > /dev/null; rm -f "$HOME/fake-chat-on"; age_chat_log "2026-12-21 21:00"
night tick "2026-12-21 22:30"; sleep 1
check "chat server" "$(kit server)" down; check "night's run" "$(field run)" wisp-late-r2-20261212

echo "23. pause: the run stops to carry on later, nothing more starts tonight, and the chat comes back at 07:00"
night pause "2026-12-21 22:45"
check "night's run" "$(field run)" None; check "carries on" "$(field resume)" wisp-late-r2-20261212
check "hold" "$(field held_why)" "paused by Astra"
night tick "2026-12-21 23:00"; check "night's run" "$(field run)" None
night tick "2026-12-22 07:00"; check "chat" "$(chat_is)" on; check "hold" "$(field held_why)" None

echo "24. status, with each run's outcome (a carry-on's refusals are attempts, not outcomes)"
OUT=$(status_of "2026-12-22 07:05")
check "carries on" "$(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["carries_on"]["run"])' "$OUT")" wisp-late-r2-20261212
check "counts: finished, failed, refused, queued" "$(python3 -I -c 'import json, sys; s = json.loads(sys.argv[1]); print(len(s["finished"]), len(s["failed"]), len(s["refused"]), len(s["queue"]))' "$OUT")" "2 3 5 0"
check "outcomes" "$(python3 -I -c 'import json, sys; o = json.loads(sys.argv[1])["outcomes"]; print(", ".join(f"{r} {o[r]}" for r in sorted(o)))' "$OUT")" "wisp-boot-r2-20261212 failed, wisp-dup-r2-20261212 refused, wisp-dup2-r2-20261212 refused, wisp-late-r2-20261212 carries on, wisp-mem-r2-20261212 failed, wisp-next-r2-20261212 finished, wisp-short-r2-20261212 finished"

echo "25. An unreadable state file is set aside, and nothing new starts until 07:00"
printf '{not json' > "$STATE"; night tick "2026-12-22 22:30"
check "set aside" "$(ls "$W/contest-night" | grep -c unreadable)" 1; check_has "hold" "$(field held_why)" "unreadable"
check "night's run" "$(field run)" None; check_has "attention" "$(status_of "2026-12-22 22:35")" "set aside"

echo "26. A tick while another holds the lock leaves at once; wrong arguments exit 2"
flock "$W/contest-night/tick-20261212.lock" sleep 3 & sleep 0.5
OUT=$(python3 -I "$NIGHTPY" tick --now "2026-12-22 23:30" 2>&1); CODE=$?
check "exit" "$CODE" 0; check "message" "$OUT" "another tick is still at work"
wait
python3 -I "$NIGHTPY" tock > /dev/null 2>&1; check "exit for wrong arguments" "$?" 2

echo "27. The night the clocks go back: idle time is real time (01:50 MDT to 02:05 MST is 75 minutes, not 15)"
new_home h2; kit start > /dev/null; queue_config 01 wisp-dst-r2-20261212 1000
touch -d "@$(date -d '2026-11-01 07:50 UTC' +%s)" "$CHATLOG"; night tick "2026-11-01 02:05"; sleep 1
check "night's run" "$(field run)" wisp-dst-r2-20261212; check "chat" "$(chat_is)" off
night chat-now "2026-11-01 02:10"; check "chat" "$(chat_is)" on; check "carries on" "$(field resume)" wisp-dst-r2-20261212

echo "28. Router mode: the chat's model servers are the chat's, its settings come from the kit, and the morning restores them"
new_home h3; touch "$HOME/fake-router"; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-router-r2-20261212 1000; age_chat_log "2026-12-23 21:00"; night tick "2026-12-23 22:30"; sleep 1
check "night's run (model servers aren't another llama-server)" "$(field run)" wisp-router-r2-20261212
check "chat" "$(chat_is)" off; check "model servers stopped" "$(model_servers)" 0
check "chat settings" "$(python3 -I -c 'import json, os, sys; s = json.load(open(sys.argv[1]))["chat_settings"]; print(s["text_only"], os.path.basename(s["gguf"]))' "$STATE")" "True other-20261212.gguf"
sleep 1; night tick "2026-12-24 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
echo "   ... and model servers left by a router that died count as the chat, stuck: stopped before a run, its settings kept"
kill -KILL "$(cat "$HOME/fake-chat-pid")"; sleep 0.5
check "model servers left" "$(model_servers)" 2
age_chat_log "2026-12-24 21:00"; night tick "2026-12-24 22:30"; sleep 1
check "the run carries on" "$(field run)" wisp-router-r2-20261212
check "left model servers stopped" "$(model_servers)" 0
night tick "2026-12-25 07:00"
check "the morning restores the kit's settings" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"

echo "29. A process given the number of the job's gone leader (the number reused) isn't taken for the job, and gets no signal"
new_home h4; queue_config 01 wisp-reuse-r2-20261212 1000; age_chat_log "2026-12-26 21:00"
night tick "2026-12-26 22:30"; sleep 1
REC=$(cur_rec); check "night's run" "$(field run)" wisp-reuse-r2-20261212
setsid python3 -c 'import time; time.sleep(600)' "$T/repo/fake-runner-20261212.py" < /dev/null > /dev/null 2>&1 & DECOY=$!
sleep 0.5; kill_supervisor wisp-reuse-r2-20261212; kill_group "$REC" KILL
rec_set "$REC" process_group "$DECOY"; state_set leader "$DECOY"  # as if the leader's number had gone to the decoy
night tick "2026-12-26 22:45"
check "not taken for the night's job" "$(field run)" None; check "carries on" "$(field resume)" wisp-reuse-r2-20261212
night tick "2026-12-27 07:00"
check "the other process got no signal" "$(alive "$DECOY")" yes
kill "$DECOY"; wait "$DECOY" 2>/dev/null

echo "30. Its supervisor gone, the job's leader stops at 07:00 but a worker of its group runs on: the night shift stops the worker too"
new_home h5; touch "$HOME/fake-worker"; queue_config 01 wisp-worker-r2-20261212 1000; age_chat_log "2026-12-27 21:00"
night tick "2026-12-27 22:30"; sleep 1
WORKER=$(cat "$HOME/fake-worker-pid"); check "a worker runs" "$(alive "$WORKER")" yes
kill_supervisor wisp-worker-r2-20261212; night tick "2026-12-28 07:00"
check "the worker is gone" "$(alive "$WORKER")" no; check "carries on" "$(field resume)" wisp-worker-r2-20261212
check "night's run" "$(field run)" None
echo "   ... and when its leader ends with no supervisor left, the next tick stops what is left of its group"
age_chat_log "2026-12-28 21:00"; night tick "2026-12-28 22:30"; sleep 1
REC=$(cur_rec); WORKER=$(cat "$HOME/fake-worker-pid")
kill_supervisor wisp-worker-r2-20261212; kill -KILL "$(rec_get "$REC" process_group)"; sleep 0.5
check "the worker outlives its leader" "$(alive "$WORKER")" yes
night tick "2026-12-28 22:45"
check "the worker is gone" "$(alive "$WORKER")" no; check "carries on" "$(field resume)" wisp-worker-r2-20261212
check_has "hold" "$(field held_why)" "stopped by someone else"
rm -f "$HOME/fake-worker"

echo "31. The tick dies right after the run script started the job: the next tick finds the job by its mark, records it and files its config"
new_home h6; queue_config 01 wisp-crash-r2-20261212 1000; age_chat_log "2026-12-29 21:00"; touch "$HOME/fake-kill-night"
night tick "2026-12-29 22:30"; rm -f "$HOME/fake-kill-night"; sleep 1
check "not on record yet" "$(field run)" None; check "still in the queue" "$(queued_names)" "01-wisp-crash-r2-20261212.toml "
night tick "2026-12-29 22:45"
check "night's run" "$(field run)" wisp-crash-r2-20261212; check "job" "$(rec_get "$(cur_rec)" state)" running
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-crash-r2-20261212.toml
check "refused" "$(count refused)" 0
night tick "2026-12-30 07:00"; check "07:00 stops it as the night's own" "$(field resume)" wisp-crash-r2-20261212

echo "32. The tick dies after recording the job but before moving its config: the next tick moves it, and it isn't tried again"
new_home h7; queue_config 01 wisp-file-r2-20261212 4; age_chat_log "2026-12-30 21:00"
night tick "2026-12-30 22:30"; MARK=$(field mark)
mv "$W/contest-queue/started/01-wisp-file-r2-20261212.toml" "$W/contest-queue/"
state_set starting "{\"run\": \"wisp-file-r2-20261212\", \"kind\": \"new\", \"config\": \"$W/contest-queue/01-wisp-file-r2-20261212.toml\", \"mark\": \"$MARK\", \"at\": \"2026-12-30 22:30\"}"
sleep 4; night tick "2026-12-30 22:45"
check "the config is in started/" "$(ls "$W/contest-queue/started")" 01-wisp-file-r2-20261212.toml
check "finished" "$(count finished)" 1; check "refused" "$(count refused)" 0; check "queue" "$(queued_names)" ""

echo "33. The chat is owed back from before it is stopped: the tick dies right after the stop, and 07:00 still brings it back as it was"
new_home h8; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null; queue_config 01 wisp-owed-r2-20261212 1000
age_chat_log "2026-12-31 21:00"; touch "$HOME/fake-stop-kills-night"; night tick "2026-12-31 22:30"
rm -f "$HOME/fake-stop-kills-night"
check "chat" "$(chat_is)" off; check "owed back" "$(field chat_stopped)" True
night tick "2026-12-31 22:45"; sleep 1; check "night's run" "$(field run)" wisp-owed-r2-20261212
night tick "2027-01-01 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
echo "   ... and when the chat kit's stop says it failed but the chat is off, the chat is owed back all the same"
age_chat_log "2027-01-01 21:00"; touch "$HOME/fake-stop-fails"; night tick "2027-01-01 22:30"; rm -f "$HOME/fake-stop-fails"
check "chat" "$(chat_is)" off; check "owed back" "$(field chat_stopped)" True
night tick "2027-01-01 22:45"; sleep 1; check "night's run" "$(field run)" wisp-owed-r2-20261212
night tick "2027-01-02 07:00"; check "chat" "$(chat_is)" on

echo "34. At 07:00 another llama-server runs: the chat owed back waits for it, then comes back"
age_chat_log "2027-01-02 21:00"; night tick "2027-01-02 22:30"; sleep 1; check "night's run" "$(field run)" wisp-owed-r2-20261212
"$HOME/bin/llama-server" -c 'import time; time.sleep(600)' --port 9941 < /dev/null > /dev/null 2>&1 & OTHER=$!; sleep 0.5
STARTS=$(starts); night tick "2027-01-03 07:00"
check "chat" "$(chat_is)" off; check "no start tried" "$(starts)" "$STARTS"; check "still owed" "$(field chat_stopped)" True
kill "$OTHER"; wait "$OTHER" 2>/dev/null
night tick "2027-01-03 07:15"; check "chat" "$(chat_is)" on

echo "35. The chat is owed back until it answers: a start still loading whose server then dies is started again"
age_chat_log "2027-01-03 21:00"; night tick "2027-01-03 22:30"; sleep 1
touch "$HOME/fake-no-answer"; night tick "2027-01-04 07:00"
check "still owed" "$(field chat_stopped)" True; check "chat server" "$(kit server)" up
kill -KILL "$(cat "$HOME/fake-chat-pid")"; sleep 0.5; rm -f "$HOME/fake-no-answer"
night tick "2027-01-04 07:15"
check "started again" "$(chat_is)" on; check "no longer owed" "$(field chat_stopped)" None
echo "   ... and a chat that runs but never answers stays owed until 09:00, when the night shift stops trying and says so"
age_chat_log "2027-01-04 21:00"; night tick "2027-01-04 22:30"; sleep 1
touch "$HOME/fake-no-answer"; night tick "2027-01-05 07:00"; night tick "2027-01-05 07:15"
check "still owed while it doesn't answer" "$(field chat_stopped)" True
night tick "2027-01-05 09:05"
check "stopped trying" "$(field chat_stopped)" None
check_has "attention" "$(status_of "2027-01-05 09:10")" "didn't come back after the night"
rm -f "$HOME/fake-no-answer"; kit stop > /dev/null

echo "36. Router mode: a chat still loading that loses its router has its model servers stopped, and is started again"
new_home h9; touch "$HOME/fake-router"; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-orphans-r2-20261212 1000; age_chat_log "2027-01-05 21:00"; night tick "2027-01-05 22:30"; sleep 1
check "night's run" "$(field run)" wisp-orphans-r2-20261212
touch "$HOME/fake-no-answer"; night tick "2027-01-06 07:00"; check "still owed" "$(field chat_stopped)" True
kill -KILL "$(cat "$HOME/fake-chat-pid")"; sleep 0.5; rm -f "$HOME/fake-no-answer"
check "model servers left" "$(model_servers)" 2
night tick "2027-01-06 07:15"
check "chat" "$(chat_is)" on; check "only the new model servers" "$(model_servers)" 2
check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"

echo "37. Carried on, then cut short before a trial more: by a restart it carries on; by someone else's signal it carries on with a hold; neither is failed"
new_home h10; queue_config 01 wisp-cut-r2-20261212 1000; age_chat_log "2027-01-06 21:00"; night tick "2027-01-06 22:30"; sleep 1
night tick "2027-01-07 07:00"; check "carries on" "$(field resume)" wisp-cut-r2-20261212
touch "$HOME/fake-slow"; age_chat_log "2027-01-07 21:00"; night tick "2027-01-07 22:30"; sleep 0.5
check "carried on" "$(field run)" wisp-cut-r2-20261212
REC=$(cur_rec); kill_supervisor wisp-cut-r2-20261212; kill_group "$REC" KILL; touch -d @0 "$REC"
state_set boot '"an-earlier-boot"'
night tick "2027-01-07 22:45"
check "failed" "$(count failed)" 0; check "hold" "$(field held_until)" None; check "carried on again" "$(field run)" wisp-cut-r2-20261212
sleep 0.5; REC=$(cur_rec); kill_group "$REC" TERM; wait_finished "$REC"
night tick "2027-01-07 23:00"
check "failed" "$(count failed)" 0; check "carries on" "$(field resume)" wisp-cut-r2-20261212
check_has "hold" "$(field held_why)" "stopped by someone else"
echo "   ... and status gives each run's outcome: a carry-on's refusal is an attempt, not an outcome"
night unpause "2027-01-07 23:05"; touch "$HOME/fake-refuse"; night tick "2027-01-07 23:15"; rm -f "$HOME/fake-refuse"
check "refused, it keeps its place" "$(field resume)" wisp-cut-r2-20261212
check "its outcome after the refusal" "$(outcome_of wisp-cut-r2-20261212 "2027-01-07 23:20")" "carries on"
night tick "2027-01-07 23:30"; sleep 0.5
check "its outcome once it carries on" "$(outcome_of wisp-cut-r2-20261212 "2027-01-07 23:35")" running
night tick "2027-01-08 07:00"; rm -f "$HOME/fake-slow"
check "its outcome after 07:00" "$(outcome_of wisp-cut-r2-20261212 "2027-01-08 07:05")" "carries on"

echo "38. The job supervisor stops after writing the job's record but before its \"ok\", so the run script calls it a refusal: the job is the night's all the same, and its config isn't refused"
new_home h11; queue_config 01 wisp-ack-r2-20261212 1000; age_chat_log "2027-01-08 21:00"; touch "$HOME/fake-ack-lost"
night tick "2027-01-08 22:30"; rm -f "$HOME/fake-ack-lost"; sleep 1
check "night's run" "$(field run)" wisp-ack-r2-20261212; check "job" "$(rec_get "$(cur_rec)" state)" running
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-ack-r2-20261212.toml
check "refused" "$(count refused)" 0
night tick "2027-01-09 07:00"; check "07:00 stops it as the night's own" "$(field resume)" wisp-ack-r2-20261212
echo "   ... and when it stops before writing the record, the job is the night's all the same, known by its mark; stopped by someone else, it carries on another night, and nothing else starts"
new_home h12; queue_config 01 wisp-norec-r2-20261212 1000; age_chat_log "2027-01-09 21:00"; touch "$HOME/fake-no-record"
night tick "2027-01-09 22:30"; rm -f "$HOME/fake-no-record"; sleep 1
check "refused" "$(count refused)" 0; check "night's run" "$(field run)" wisp-norec-r2-20261212; check "no record" "$(field job)" None
check "no start left unsettled" "$(starting_run)" None
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-norec-r2-20261212.toml
queue_config 02 wisp-other-r2-20261212 4
kill -TERM "$(runner_pid wisp-norec-r2-20261212)"; sleep 1
night tick "2027-01-09 22:45"
check "it carries on another night" "$(field resume)" wisp-norec-r2-20261212; check_has "hold" "$(field held_why)" "stopped by someone else"
check "refused" "$(count refused)" 0; check "failed" "$(count failed)" 0; check "nothing else starts" "$(runs)" 1

echo "39. A chat kit whose stop leaves the model servers of a router that died (as main's does): nothing starts, the chat stays owed, and it isn't started beside them"
new_home h13; touch "$HOME/fake-router" "$HOME/fake-stop-leaves-models"; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
kill -KILL "$(cat "$HOME/fake-chat-pid")"; sleep 0.5; check "model servers left" "$(model_servers)" 2
queue_config 01 wisp-models-r2-20261212 1000; age_chat_log "2027-01-10 21:00"; night tick "2027-01-10 22:30"; sleep 1
check "night's run" "$(field run)" None; check "model servers" "$(model_servers)" 2; check "owed back" "$(field chat_stopped)" True
check_has "it says why" "$(field note)" "model servers"
STARTS=$(starts); night tick "2027-01-11 07:00"
check "no start tried" "$(starts)" "$STARTS"; check "model servers" "$(model_servers)" 2; check "still owed" "$(field chat_stopped)" True
echo "   ... and once the chat kit stops them (as #16's does), the chat comes back as it was"
rm -f "$HOME/fake-stop-leaves-models"; night tick "2027-01-11 07:15"
check "chat" "$(chat_is)" on; check "only the new model servers" "$(model_servers)" 2
check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"

echo "40. A start cut short after the run script made the run's folder, before any job began: the empty folder is taken back, and the run starts instead of being refused"
new_home h14; queue_config 01 wisp-empty-r2-20261212 4; age_chat_log "2027-01-11 21:00"; mkdir -p "$W/runs/wisp-empty-r2-20261212"
state_set starting "{\"run\": \"wisp-empty-r2-20261212\", \"kind\": \"new\", \"config\": \"$W/contest-queue/01-wisp-empty-r2-20261212.toml\", \"mark\": \"20270111-223000-0badf00d\", \"at\": \"2027-01-11 22:30\", \"jobs\": [], \"fresh\": true}"
night tick "2027-01-11 22:45"; sleep 1
check "night's run" "$(field run)" wisp-empty-r2-20261212; check "refused" "$(count refused)" 0
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-empty-r2-20261212.toml
echo "   ... and so is one holding its config.toml and an empty jobs/ (the supervisor stopped before starting the job)"
sleep 3; queue_config 02 wisp-jobs-r2-20261212 4; mkdir -p "$W/runs/wisp-jobs-r2-20261212/jobs"
cp "$W/contest-queue/02-wisp-jobs-r2-20261212.toml" "$W/runs/wisp-jobs-r2-20261212/config.toml"
state_set starting "{\"run\": \"wisp-jobs-r2-20261212\", \"kind\": \"new\", \"config\": \"$W/contest-queue/02-wisp-jobs-r2-20261212.toml\", \"mark\": \"20270111-224500-0badf00d\", \"at\": \"2027-01-11 22:45\", \"jobs\": [], \"fresh\": true}"
night tick "2027-01-11 23:00"; sleep 1
check "night's run" "$(field run)" wisp-jobs-r2-20261212; check "refused" "$(count refused)" 0; check "finished" "$(count finished)" 1

echo "41. A config that can't be moved to started/ stays owed the move: its run isn't tried again (and refused) meanwhile, and it moves once it can"
new_home h15; queue_config 01 wisp-move-r2-20261212 4; age_chat_log "2027-01-12 21:00"
mkdir -p "$W/contest-queue/started"; chmod 555 "$W/contest-queue/started"
night tick "2027-01-12 22:30"; sleep 4; night tick "2027-01-12 22:45"
check "finished" "$(count finished)" 1; check "refused" "$(count refused)" 0
check "its outcome" "$(outcome_of wisp-move-r2-20261212 "2027-01-12 22:50")" finished
check "still in the queue's folder" "$(queued_names)" "01-wisp-move-r2-20261212.toml "
OUT=$(status_of "2027-01-12 22:50"); check_has "status says so" "$OUT" "couldn't be moved to started/"
check "not in status's queue" "$(python3 -I -c 'import json, sys; print(len(json.loads(sys.argv[1])["queue"]))' "$OUT")" 0
chmod 755 "$W/contest-queue/started"; night tick "2027-01-12 23:00"
check "moved once it can" "$(ls "$W/contest-queue/started")" 01-wisp-move-r2-20261212.toml; check "queue" "$(queued_names)" ""

echo "42. The chat kit's stop ends the router but fails while its model servers are left: the chat stays owed, and 07:00 brings it back as it was"
new_home h16; touch "$HOME/fake-router"; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-partial-r2-20261212 1000; age_chat_log "2027-01-13 21:00"; touch "$HOME/fake-stop-leaves-models" "$HOME/fake-stop-fails"
night tick "2027-01-13 22:30"; rm -f "$HOME/fake-stop-leaves-models" "$HOME/fake-stop-fails"; sleep 0.5
check "the router is gone" "$(kit server)" down; check "model servers left" "$(model_servers)" 2
check "still owed" "$(field chat_stopped)" True; check "night's run" "$(field run)" None
night tick "2027-01-14 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
check "only the new model servers" "$(model_servers)" 2

echo "43. Another llama-server, started from its own folder with relative paths only, on another port, is seen for what it is: the chat isn't stopped for a run beside it, and at 07:00 the chat owed back waits for it"
new_home h17; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-rel-r2-20261212 1000; age_chat_log "2027-01-14 21:00"
relative_server; night tick "2027-01-14 22:30"
check "chat" "$(chat_is)" on; check "runs started" "$(runs)" 0
kill "$OTHER"; wait "$OTHER" 2>/dev/null
night tick "2027-01-14 22:45"; sleep 1; check "night's run" "$(field run)" wisp-rel-r2-20261212
relative_server; STARTS=$(starts); night tick "2027-01-15 07:00"
check "the run stops to carry on" "$(field resume)" wisp-rel-r2-20261212
check "no start tried" "$(starts)" "$STARTS"; check "chat" "$(chat_is)" off; check "still owed" "$(field chat_stopped)" True
kill "$OTHER"; wait "$OTHER" 2>/dev/null
night tick "2027-01-15 07:15"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
echo "   ... and so is a Heretic job started from its own folder: the night's run waits, and the chat isn't stopped"
echo 'import time; time.sleep(600)' > "$HOME/x/heretic_headless.py"; age_chat_log "2027-01-15 21:00"
(cd "$HOME/x" && exec python3 heretic_headless.py "$TAG") < /dev/null > /dev/null 2>&1 & OTHER=$!; sleep 0.5
night tick "2027-01-15 22:30"
check "chat" "$(chat_is)" on; check "night's run" "$(field run)" None; check "carries on" "$(field resume)" wisp-rel-r2-20261212
kill "$OTHER"; wait "$OTHER" 2>/dev/null

echo "44. The job supervisor stops after starting the job, before writing its record, and the job runs on: the night shift takes it on by its mark; with no supervisor left to watch its memory, the next tick stops it, it carries on another night, nothing more starts that night, and 07:00 brings the chat back as it was"
new_home h18; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-adopt-r2-20261212 1000; queue_config 02 wisp-behind-r2-20261212 4; age_chat_log "2027-01-16 21:00"
touch "$HOME/fake-no-record"; night tick "2027-01-16 22:30"; rm -f "$HOME/fake-no-record"; sleep 1
LEADER=$(runner_pid wisp-adopt-r2-20261212)
check "night's run" "$(field run)" wisp-adopt-r2-20261212; check "known by its leader" "$(field leader)" "$LEADER"
check "no start left unsettled" "$(starting_run)" None; check "refused" "$(count refused)" 0
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-adopt-r2-20261212.toml
night tick "2027-01-16 22:45"
check "the next tick stops it" "$(alive "$LEADER")" no; check "it carries on" "$(field resume)" wisp-adopt-r2-20261212
check "night's run" "$(field run)" None; check "failed" "$(count failed)" 0; check_has "hold" "$(field held_why)" "supervisor"
night tick "2027-01-16 23:00"; check "nothing more starts tonight" "$(runs)" 1
night tick "2027-01-17 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
echo "   ... and chat-now stops such a job too: here a carry-on whose supervisor stopped before writing its record"
age_chat_log "2027-01-17 21:00"; touch "$HOME/fake-no-record"; night tick "2027-01-17 22:30"; rm -f "$HOME/fake-no-record"; sleep 1
LEADER=$(runner_pid wisp-adopt-r2-20261212)
check "carried on, known by its mark" "$(field run)" wisp-adopt-r2-20261212; check "as a carry-on" "$(field started_kind)" resume
night chat-now "2027-01-17 23:00"
check "chat-now stops it" "$(alive "$LEADER")" no; check "chat" "$(chat_is)" on
check "it carries on" "$(field resume)" wisp-adopt-r2-20261212; check "failed" "$(count failed)" 0

echo "45. The job supervisor stops before writing the record, and the job leaves a checkpoint and ends before the night shift looks: the run carries on from its checkpoint instead of being refused"
new_home h19; queue_config 01 wisp-brief-r2-20261212 2; age_chat_log "2027-01-18 21:00"
touch "$HOME/fake-no-record"; night tick "2027-01-18 22:30"; rm -f "$HOME/fake-no-record"
check "refused" "$(count refused)" 0; check "it carries on" "$(field resume)" wisp-brief-r2-20261212
check "the config moved to started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" 01-wisp-brief-r2-20261212.toml
check "its outcome" "$(outcome_of wisp-brief-r2-20261212 "2027-01-18 22:35")" "carries on"
night tick "2027-01-18 22:45"; sleep 1; night tick "2027-01-18 23:00"
check "then it finishes" "$(count finished)" 1

echo "46. A start is noted, then cut short before its run script runs, and the same run name is started by hand with another config: the hand-started job's record doesn't carry the start's mark, so it isn't taken for the night's, and the queued config isn't filed in started/"
new_home h20; queue_config 01 wisp-hand-r2-20261212 4; age_chat_log "2027-01-19 21:00"
state_set starting "{\"run\": \"wisp-hand-r2-20261212\", \"kind\": \"new\", \"config\": \"$W/contest-queue/01-wisp-hand-r2-20261212.toml\", \"mark\": \"20270119-223000-0badf00d\", \"at\": \"2027-01-19 22:30\", \"jobs\": [], \"fresh\": true}"
printf 'n_trials = 3\nsave_directory = "models/wisp-hand-r2-20261212"\n' > "$HOME/x/by-hand.toml"
bash "$T/repo/contest/run-proposal-20261210.sh" "$HOME/x/by-hand.toml" wisp-hand-r2-20261212 > /dev/null 2>&1
wait_finished "$(ls "$W"/runs/wisp-hand-r2-20261212/jobs/*.json)"
night tick "2027-01-19 22:45"
check "not taken for the night's" "$(field run)" None; check "finished" "$(count finished)" 0
check "not filed in started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" ""
check_has "refused: its name is taken" "$(last_refusal)" "already exists"
echo "   ... nor is work left without a record in a folder the start didn't make (no mark of its own there)"
new_home h21; queue_config 01 wisp-hand-r2-20261212 4; age_chat_log "2027-01-20 21:00"
state_set starting "{\"run\": \"wisp-hand-r2-20261212\", \"kind\": \"new\", \"config\": \"$W/contest-queue/01-wisp-hand-r2-20261212.toml\", \"mark\": \"20270120-223000-0badf00d\", \"at\": \"2027-01-20 22:30\", \"jobs\": [], \"fresh\": true}"
printf 'n_trials = 3\nsave_directory = "models/wisp-hand-r2-20261212"\n' > "$HOME/x/by-hand.toml"
bash "$T/repo/contest/run-proposal-20261210.sh" "$HOME/x/by-hand.toml" wisp-hand-r2-20261212 > /dev/null 2>&1
HREC=$(ls "$W"/runs/wisp-hand-r2-20261212/jobs/*.json); wait_finished "$HREC"; rm -f "$HREC"
night tick "2027-01-20 22:45"
check "not carried on" "$(field resume)" None; check "night's run" "$(field run)" None
check "not filed in started/" "$(ls "$W/contest-queue/started" 2>/dev/null)" ""
check_has "refused: its name is taken" "$(last_refusal)" "already exists"

echo "47. The night's job supervisor is killed while its job runs on: nothing watches the job's memory, so the next tick stops it; it carries on another night, nothing more starts that night (the queue untouched), and 07:00 brings the chat back as it was"
new_home h22; kit start --text-only "$W/models/other-20261212.gguf" > /dev/null
queue_config 01 wisp-nosup-r2-20261212 1000; queue_config 02 wisp-waits-r2-20261212 4; age_chat_log "2027-01-21 21:00"
night tick "2027-01-21 22:30"; sleep 1
check "night's run" "$(field run)" wisp-nosup-r2-20261212; check "chat" "$(chat_is)" off
LEADER=$(runner_pid wisp-nosup-r2-20261212); SUP=$(pgrep -f "heretic-job-supervisor-20261210.py $W/runs/wisp-nosup-r2-20261212 ")
check "its own supervisor stand-in, and only that" "$(echo "$SUP" | wc -w)" 1
kill -KILL "$SUP"; sleep 0.5
check "the job runs on without it" "$(alive "$LEADER")" yes
night tick "2027-01-21 22:45"
check "the next tick stops the job" "$(alive "$LEADER")" no; check "night's run" "$(field run)" None
check "it carries on" "$(field resume)" wisp-nosup-r2-20261212; check "failed" "$(count failed)" 0; check "refused" "$(count refused)" 0
check_has "hold" "$(field held_why)" "supervisor"; check "the queue is untouched" "$(queued_names)" "02-wisp-waits-r2-20261212.toml "
check "the chat stays off for the night" "$(chat_is)" off
night tick "2027-01-21 23:00"; check "nothing more starts tonight" "$(runs)" 1; check "night's run" "$(field run)" None
night tick "2027-01-22 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
check "the hold ends at 07:00" "$(field held_why)" None

echo "48. Nothing left running"
for h in h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20 h21 h22; do HOME=$T/$h kit stop > /dev/null; done; sleep 1
check "stand-ins running" "$(pgrep -f "$TAG" | wc -l)" 0

echo
if [[ $FAILS -eq 0 ]]; then echo "All checks passed."; exit 0; fi
echo "$FAILS check(s) failed. The night shift's logs:"; cat "$T"/h*/astra-wisp/logs/contest-night-*.log | sed 's/^/  /'
exit 1
