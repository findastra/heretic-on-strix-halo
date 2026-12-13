#!/usr/bin/env bash
# Tests the night shift, contest/contest-night-20261212.py, with stand-ins that answer as the real ones do: the run
# script, the job supervisor (by its real name, so the night shift finds it by its command line), a Heretic runner,
# and the chat kit, whose chat is a process named llama-server on the chat's port. All in throwaway HOMEs: the night
# shift only looks at programs under its own HOME, so nothing real is touched (not Wisp's chat, not the GPU lock,
# not a run, not the real queue). Linux only (pidfds and /proc), with Python 3.11 or newer as python3.
# Usage, from anywhere in the repo:  bash contest/tests/test-contest-night-20261212.sh
# Exit codes: 0 every check passed, 1 a check failed.
# By Astra.
set -u
export TZ=America/Denver
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/contest-night-test-XXXXXX")
cleanup() { pkill -f "$T/" 2>/dev/null; sleep 0.5; rm -rf "$T"; }
trap cleanup EXIT
mkdir -p "$T/repo/contest" "$T/repo/scripts/wisp-chat"
cp "$REPO/contest/contest-night-20261212.py" "$T/repo/contest/"
NIGHTPY=$T/repo/contest/contest-night-20261212.py
FAILS=0

# --- stand-ins ------------------------------------------------------------------------------------------------------
# The chat kit: the same commands and exit codes as scripts/wisp-chat/wisp-chat-server-20261210.py (status 0 on, 1
# not answering; stop 0; start 75 while the GPU is busy). Its chat is a real process, ~/bin/llama-server (python3
# under that name), with -m GGUF --port 9931 and --mmproj unless --text-only, as the real one runs. "server" says
# whether that process is up; every start is written to ~/fake-chat-calls. With ~/fake-router it runs as the chat kit
# does in router mode: the chat is a router (--models-preset, --port 9931, no -m) with two model servers on other
# ports, whose environment says LLAMA_SERVER_ROUTER_PORT=9931, and the model and text-only setting go to the kit's
# settings file; stop ends the model servers too, even when the router is gone.
cat > "$T/repo/scripts/wisp-chat/wisp-chat-server-20261210.py" <<'EOF'
import json, os, signal, subprocess, sys, time
home = os.path.expanduser("~"); w = os.path.join(home, "astra-wisp")
on, busy, pidfile = (os.path.join(home, n) for n in ("fake-chat-on", "fake-busy", "fake-chat-pid"))
router, modelsfile = os.path.join(home, "fake-router"), os.path.join(home, "fake-model-pids")
log = os.path.join(w, "logs", "wisp-chat-server-20261210.log")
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
    open(log, "a").write("fake chat stopped\n"); sys.exit(0)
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
    open(pidfile, "w").write(str(proc.pid)); open(on, "w").close()
    open(log, "a").write("fake chat started\n"); sys.exit(0)
sys.exit(2)
EOF
# Heretic: one finished trial every 0.5 s in the run's journal (Optuna's journal records), until n_trials are done,
# then exit 1, as a real contest run ends: after its last trial Heretic asks which trial to save, and with no console
# that question ends the job with exit 1 (ChatGPT's and Claude's round-1 runs both did). With ~/fake-crash it exits 1
# at once, before any trial.
cat > "$T/repo/fake-runner-20261212.py" <<'EOF'
import json, os, sys, time, tomllib
if os.path.exists(os.path.join(os.path.expanduser("~"), "fake-crash")):
    sys.exit(1)
folder = sys.argv[1]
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
        time.sleep(0.5)
        j.write(json.dumps({"op_code": 4, "study_id": 0, "state": 0}) + "\n")
        j.write(json.dumps({"op_code": 6, "trial_id": trial, "state": 1}) + "\n"); j.flush()
        trial += 1; done += 1
sys.exit(1)
EOF
# The job supervisor, by its real name: writes the job record as the real one does (folder and wrapper as real
# paths), runs the leader (python3 WRAPPER FOLDER) in a session of its own, and records "finished" with the leader's
# exit once it ends.
cat > "$T/repo/scripts/heretic-job-supervisor-20261210.py" <<'EOF'
import json, os, subprocess, sys, time
folder, job, runner = os.path.realpath(sys.argv[1]), sys.argv[2], os.path.realpath(sys.argv[3])
os.makedirs(os.path.join(folder, "jobs"), exist_ok=True)
path = os.path.join(folder, "jobs", job + ".json")
def write(rec):
    json.dump(rec, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
leader = subprocess.Popen([sys.executable, runner, folder], cwd=folder, start_new_session=True,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
rec = {"job": job, "state": "running", "folder": folder, "wrapper": runner, "process_group": leader.pid,
       "started": time.strftime("%Y-%m-%d %H:%M:%S")}
write(rec)
code = leader.wait()
rec.update(state="finished", exit=code, stopped_for_memory=False, survivors=0); write(rec)
EOF
# The run script: the same arguments, refusals, "Started ... as job ID," line and exit codes as
# run-proposal-20261210.sh. ~/fake-busy makes it answer busy (75), ~/fake-refuse makes the supervisor refuse (1).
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
if [[ -e $HOME/fake-refuse ]]; then
  echo "refused: no wrapper at /nowhere" >&2
  echo "refused: the supervisor did not start the run (exit 1); its reason is above" >&2; exit 1
fi
mkdir -p "$FOLDER"; [[ ${CONFIG:-} ]] && cp "$CONFIG" "$FOLDER/config.toml"
JOB=$(date +%Y%m%d-%H%M%S)-$RANDOM
setsid python3 -I "$R/scripts/heretic-job-supervisor-20261210.py" "$FOLDER" "$JOB" "$R/fake-runner-20261212.py" \
  < /dev/null > /dev/null 2>&1 &
for _ in $(seq 1 25); do [[ -f $FOLDER/jobs/$JOB.json ]] && break; sleep 0.2; done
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
state_set() {  # state_set KEY JSON (null removes KEY)
  python3 -I -c 'import json, os, sys
p, k, v = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); s = json.load(open(p))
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
status_of() { python3 -I "$NIGHTPY" status --now "$1"; }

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

echo "13. The computer restarts during a run: it carries on at the next tick, and isn't counted as failed"
night tick "2026-12-16 23:00"; sleep 1
REC=$(cur_rec); kill_supervisor wisp-boot-r2-20261212; kill_group "$REC" KILL; touch -d @0 "$REC"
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

echo "15. Its supervisor dies but the job runs on (unsupervised): still the night's run; 07:00 stops it all the same"
sleep 1; REC=$(cur_rec); kill_supervisor wisp-boot-r2-20261212; rec_set "$REC" state '"unsupervised"'
night tick "2026-12-17 00:15"; check "night's run" "$(field run)" wisp-boot-r2-20261212
night tick "2026-12-17 07:00"
check "carries on" "$(field resume)" wisp-boot-r2-20261212; check "chat" "$(chat_is)" on
check "the same model, with pictures" "$(last_start)" "start $W/models/wisp-current.gguf"; check "failed" "$(count failed)" 0

echo "16. Someone else stops the run with a signal: it carries on another night; nothing more starts tonight"
age_chat_log "2026-12-17 21:00"; night tick "2026-12-17 22:30"; sleep 2.5
REC=$(cur_rec); kill_group "$REC" TERM; wait_finished "$REC"
night tick "2026-12-17 22:45"
check "carries on" "$(field resume)" wisp-boot-r2-20261212; check_has "hold" "$(field held_why)" "stopped by someone else"
check "failed" "$(count failed)" 0

echo "17. Carried on, then ended with no trial more: failed, and the chat comes back"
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

echo "24. status"
OUT=$(status_of "2026-12-22 07:05")
check "carries on" "$(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["carries_on"]["run"])' "$OUT")" wisp-late-r2-20261212
check "counts: finished, failed, refused, queued" "$(python3 -I -c 'import json, sys; s = json.loads(sys.argv[1]); print(len(s["finished"]), len(s["failed"]), len(s["refused"]), len(s["queue"]))' "$OUT")" "2 3 5 0"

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
check "chat" "$(chat_is)" off; check "model servers stopped" "$(pgrep -f "$HOME/bin/llama-server .*--port 994" | wc -l)" 0
check "chat settings" "$(python3 -I -c 'import json, os, sys; s = json.load(open(sys.argv[1]))["chat_settings"]; print(s["text_only"], os.path.basename(s["gguf"]))' "$STATE")" "True other-20261212.gguf"
sleep 1; night tick "2026-12-24 07:00"
check "chat" "$(chat_is)" on; check "the same model, text only" "$(last_start)" "start --text-only $W/models/other-20261212.gguf"
echo "   ... and model servers left by a router that died count as the chat, stuck: stopped before a run"
kill -KILL "$(cat "$HOME/fake-chat-pid")"; sleep 0.5
check "model servers left" "$(pgrep -f "$HOME/bin/llama-server .*--port 994" | wc -l)" 2
age_chat_log "2026-12-24 21:00"; night tick "2026-12-24 22:30"; sleep 1
check "the run carries on" "$(field run)" wisp-router-r2-20261212
check "left model servers stopped" "$(pgrep -f "$HOME/bin/llama-server .*--port 994" | wc -l)" 0
night tick "2026-12-25 07:00"

echo "29. Nothing left running"
kit stop > /dev/null; HOME=$T/h1 kit stop > /dev/null; HOME=$T/h2 kit stop > /dev/null; sleep 1
check "stand-ins running" "$(pgrep -f "$T/" | wc -l)" 0

echo
if [[ $FAILS -eq 0 ]]; then echo "All checks passed."; exit 0; fi
echo "$FAILS check(s) failed. The night shift's logs:"; cat "$T"/h*/astra-wisp/logs/contest-night-*.log | sed 's/^/  /'
exit 1
