#!/usr/bin/env bash
# Tests the night shift, contest/contest-night-20261212.py, with stand-ins: a fake run script, Heretic runner, job
# supervisor and chat kit, in a throwaway HOME. Nothing real is touched: not Wisp's chat, not the GPU lock, not a run,
# not the real queue. Linux only (the night shift uses pidfds and /proc), with Python 3.11 or newer as python3.
# Usage, from anywhere in the repo:  bash contest/tests/test-contest-night-20261212.sh
# Exit codes: 0 every check passed, 1 a check failed.
# By Astra.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/contest-night-test-XXXXXX")
cleanup() { pkill -f "$T/" 2>/dev/null; sleep 0.5; rm -rf "$T"; }
trap cleanup EXIT
export HOME=$T/home
W=$HOME/astra-wisp
mkdir -p "$W/logs" "$W/contest-queue" "$T/repo/contest" "$T/repo/scripts/wisp-chat"
cp "$REPO/contest/contest-night-20261212.py" "$T/repo/contest/"
NIGHTPY=$T/repo/contest/contest-night-20261212.py
CHATLOG=$W/logs/wisp-chat-server-20261210.log
STATE=$W/contest-night/state-20261212.json
FAILS=0

# --- stand-ins ------------------------------------------------------------------------------------------------------
# The chat kit: same commands and exit codes as scripts/wisp-chat/wisp-chat-server-20261210.py (status never says 75;
# start says 75 while another program holds the GPU). "On" is a file; the chat writes to its log when it starts or stops.
cat > "$T/repo/scripts/wisp-chat/wisp-chat-server-20261210.py" <<'EOF'
import os, sys
home = os.path.expanduser("~"); on = os.path.join(home, "fake-chat-on"); busy = os.path.join(home, "fake-busy")
log = os.path.join(home, "astra-wisp", "logs", "wisp-chat-server-20261210.log")
cmd = sys.argv[1]
if cmd == "status":
    sys.exit(0 if os.path.exists(on) else 1)
if cmd == "stop":
    if os.path.exists(on): os.remove(on)
    open(log, "a").write("fake chat stopped\n"); sys.exit(0)
if cmd == "start":
    if os.path.exists(busy): sys.exit(75)
    open(on, "w").close(); open(log, "a").write("fake chat started\n"); sys.exit(0)
sys.exit(2)
EOF
# Heretic: one finished trial every 0.5 s in the run's journal (Optuna's journal records), until n_trials are done.
cat > "$T/repo/fake-runner-20261212.py" <<'EOF'
import json, os, sys, time, tomllib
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
EOF
# The job supervisor: writes the job record, runs the leader in a session (and process group) of its own, and records
# "finished" with the leader's exit once it ends.
cat > "$T/repo/fake-supervisor-20261212.py" <<'EOF'
import json, os, subprocess, sys
folder, job, runner = sys.argv[1:]
os.makedirs(os.path.join(folder, "jobs"), exist_ok=True)
path = os.path.join(folder, "jobs", job + ".json")
leader = subprocess.Popen([sys.executable, runner, folder], start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
rec = {"job": job, "state": "running", "folder": folder, "wrapper": os.path.realpath(runner), "process_group": leader.pid}
json.dump(rec, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
code = leader.wait()
rec.update(state="finished", exit=code); json.dump(rec, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
EOF
# The run script: same arguments, refusals, "Started ... as job ID," line and exit codes as run-proposal-20261210.sh.
cat > "$T/repo/contest/run-proposal-20261210.sh" <<'EOF'
#!/usr/bin/env bash
RUNS="$HOME/astra-wisp/runs"; R=$(cd "$(dirname "$0")/.." && pwd)
if [[ $1 == --resume ]]; then RUN=$2; FOLDER=$RUNS/$RUN
  [[ -d $FOLDER/checkpoints ]] || { echo "refused: $FOLDER has no checkpoints/ yet" >&2; exit 1; }
else CONFIG=$1; RUN=$2; FOLDER=$RUNS/$RUN
  [[ -e $FOLDER ]] && { echo "refused: $FOLDER already exists." >&2; exit 1; }
fi
[[ -e $HOME/fake-busy ]] && { echo "GPU busy (Wisp's chat or another job), not started." >&2; exit 75; }
mkdir -p "$FOLDER"; [[ ${CONFIG:-} ]] && cp "$CONFIG" "$FOLDER/config.toml"
JOB=$(date +%Y%m%d-%H%M%S)-$RANDOM
setsid python3 "$R/fake-supervisor-20261212.py" "$FOLDER" "$JOB" "$R/fake-runner-20261212.py" < /dev/null > /dev/null 2>&1 &
for _ in $(seq 1 25); do [[ -f $FOLDER/jobs/$JOB.json ]] && break; sleep 0.2; done
echo "Started $RUN (run) in $FOLDER as job $JOB, with fake-runner-20261212.py."
EOF

# --- helpers ----------------------------------------------------------------------------------------------------------
night() { python3 -I "$NIGHTPY" "$1" --now "$2" 2>&1 | sed 's/^/      /'; }
check() { if [[ "$2" == "$3" ]]; then echo "  ok    $1"; else echo "  FAIL  $1: got '$2', want '$3'"; FAILS=$((FAILS + 1)); fi; }
chat_is() { [[ -e $HOME/fake-chat-on ]] && echo on || echo off; }
field() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$STATE" "$1"; }
count() { python3 -I -c 'import json, sys; print(len(json.load(open(sys.argv[1]))[sys.argv[2]]))' "$STATE" "$1"; }
job_state() { python3 -I -c 'import glob, json, sys; r = [json.load(open(p)) for p in glob.glob(sys.argv[1] + "/jobs/*.json")]; print(sorted((x["job"], x["state"]) for x in r)[-1][1] if r else None)' "$W/runs/$1"; }
trials() { python3 -I -c 'import json, sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)["op_code"] == 6))' "$W/runs/$1/checkpoints/fake-model.jsonl"; }
queue_config() { printf 'n_trials = %s\nsave_directory = "models/%s"\n' "$3" "$2" > "$W/contest-queue/$1-$2.toml"; }
age_chat_log() { touch -d "$1" "$CHATLOG"; }
runs() { ls "$W/runs" 2>/dev/null | wc -l; }

echo "1. In the day, nothing starts, even with the chat idle"
touch "$HOME/fake-chat-on"; echo start > "$CHATLOG"; age_chat_log "2026-12-12 09:00"
queue_config 01 wisp-long-r2-20261212 1000
night tick "2026-12-12 15:00"
check "chat" "$(chat_is)" on; check "runs" "$(runs)" 0

echo "2. 22:05, the chat answered 10 minutes ago: the run waits"
age_chat_log "2026-12-12 21:55"; night tick "2026-12-12 22:05"
check "chat" "$(chat_is)" on; check "runs" "$(runs)" 0

echo "3. 22:40, the chat idle for 45 minutes: the chat stops and the run starts"
night tick "2026-12-12 22:40"; sleep 1
check "chat" "$(chat_is)" off; check "night's run" "$(field run)" wisp-long-r2-20261212
check "job" "$(job_state wisp-long-r2-20261212)" running; check "the config moved to started/" "$(ls "$W/contest-queue")" started

echo "4. 23:00, the run is going: nothing changes"
night tick "2026-12-12 23:00"; check "night's run" "$(field run)" wisp-long-r2-20261212

echo "5. 07:00: the run stops to carry on later, and the chat comes back"
sleep 2; night tick "2026-12-13 07:00"
check "job" "$(job_state wisp-long-r2-20261212)" finished; check "carries on" "$(field resume)" wisp-long-r2-20261212
check "chat" "$(chat_is)" on; check "failed" "$(count failed)" 0
T1=$(trials wisp-long-r2-20261212); check "some trials done" "$([[ $T1 -gt 0 ]] && echo yes)" yes

echo "6. The next night, 22:30, the chat idle: the same run carries on"
age_chat_log "2026-12-13 21:00"; night tick "2026-12-13 22:30"; sleep 2
check "chat" "$(chat_is)" off; check "night's run" "$(field run)" wisp-long-r2-20261212; check "carries on" "$(field resume)" None
check "more trials" "$([[ $(trials wisp-long-r2-20261212) -gt $T1 ]] && echo yes)" yes

echo "7. 23:00, chat-now: the run stops to carry on later, and the chat starts"
python3 -I "$NIGHTPY" chat-now --now "2026-12-13 23:00" 2>&1 | sed 's/^/      /'
check "chat" "$(chat_is)" on; check "carries on" "$(field resume)" wisp-long-r2-20261212; check "night's run" "$(field run)" None
check "chat asked for, then on" "$(field chat_first)" False

echo "8. 23:15, the chat answered 10 minutes ago: the run waits; 06:30, under an hour left: nothing starts"
age_chat_log "2026-12-13 23:05"; night tick "2026-12-13 23:15"
check "night's run" "$(field run)" None
age_chat_log "2026-12-14 05:00"; night tick "2026-12-14 06:30"
check "night's run" "$(field run)" None; check "chat" "$(chat_is)" on

echo "9. A short run finishes at night, then the chat comes back"
python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); s.pop("resume", None); json.dump(s, open(sys.argv[1], "w"))' "$STATE"
queue_config 02 wisp-short-r2-20261212 4
age_chat_log "2026-12-14 21:00"; night tick "2026-12-14 22:20"; sleep 4; night tick "2026-12-14 22:35"
check "finished" "$(python3 -I -c 'import json, sys; print(" ".join("{} {}/{}".format(f["run"], f["trials"], f["n_trials"]) for f in json.load(open(sys.argv[1]))["finished"]))' "$STATE")" "wisp-short-r2-20261212 4/4"
check "chat" "$(chat_is)" on

echo "10. A refused config hands over to the next in the same tick; with none left, the chat comes back in that tick"
mkdir -p "$W/runs/wisp-dup-r2-20261212"; queue_config 03 wisp-dup-r2-20261212 4; queue_config 05 wisp-next-r2-20261212 4
age_chat_log "2026-12-14 21:00"; night tick "2026-12-14 23:00"; sleep 1
check "refused/" "$(ls "$W/contest-queue/refused" | tr '\n' ' ')" "03-wisp-dup-r2-20261212.toml "
check "night's run" "$(field run)" wisp-next-r2-20261212
sleep 3; mkdir -p "$W/runs/wisp-dup2-r2-20261212"; queue_config 06 wisp-dup2-r2-20261212 4
night tick "2026-12-14 23:15"
check "refused/" "$(ls "$W/contest-queue/refused" | tr '\n' ' ')" "03-wisp-dup-r2-20261212.toml 06-wisp-dup2-r2-20261212.toml "
check "chat" "$(chat_is)" on

echo "11. Another program holds the GPU, the chat off: the night waits, and the morning leaves the chat off"
rm -f "$HOME/fake-chat-on"; touch "$HOME/fake-busy"; queue_config 04 wisp-later-r2-20261212 4
night tick "2026-12-15 22:30"; night tick "2026-12-16 07:15"
check "runs started" "$(ls "$W/runs" | grep -c later)" 0; check "chat" "$(chat_is)" off
rm -f "$HOME/fake-busy" "$W/contest-queue/04-wisp-later-r2-20261212.toml"

echo "12. The computer restarts during a run: the run carries on, and isn't counted as failed"
queue_config 07 wisp-boot-r2-20261212 1000
night tick "2026-12-16 22:30"; sleep 1
python3 -I - "$W/runs/wisp-boot-r2-20261212" <<'EOF'
import glob, json, os, signal, sys, time
path = glob.glob(sys.argv[1] + "/jobs/*.json")[0]
rec = json.load(open(path))
os.killpg(rec["process_group"], signal.SIGKILL); time.sleep(1)  # the job dies with no "finished" record ...
rec.update(state="running", started="2000-01-01 00:00:00")      # ... and its record says it started before the boot
json.dump(rec, open(path, "w"))
EOF
night tick "2026-12-16 22:45"; sleep 1
check "carries on" "$(field resume)" None; check "night's run" "$(field run)" wisp-boot-r2-20261212; check "failed" "$(count failed)" 0
python3 -I "$NIGHTPY" chat-now --now "2026-12-16 23:00" 2>&1 | sed 's/^/      /'
check "chat" "$(chat_is)" on; check "carries on" "$(field resume)" wisp-boot-r2-20261212
age_chat_log "2026-12-16 23:00"; night tick "2026-12-16 23:15"
check "night's run" "$(field run)" None

echo "13. status"
OUT=$(python3 -I "$NIGHTPY" status --now "2026-12-16 23:20")
check "carries on" "$(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["carries_on"]["run"])' "$OUT")" wisp-boot-r2-20261212
check "counts: finished, failed, refused, queued" "$(python3 -I -c 'import json, sys; s = json.loads(sys.argv[1]); print(len(s["finished"]), len(s["failed"]), len(s["refused"]), len(s["queue"]))' "$OUT")" "2 0 2 0"

echo "14. A tick while another holds the lock leaves at once; wrong arguments exit 2"
mkdir -p "$W/contest-night"; flock "$W/contest-night/tick-20261212.lock" sleep 3 & sleep 0.5
OUT=$(python3 -I "$NIGHTPY" tick --now "2026-12-16 23:30" 2>&1); CODE=$?
check "exit" "$CODE" 0; check "message" "$OUT" "another tick is still at work"
wait
python3 -I "$NIGHTPY" tock > /dev/null 2>&1; check "exit for wrong arguments" "$?" 2

echo "15. Nothing left running"
sleep 1; check "stand-ins running" "$(pgrep -f "$T/" | wc -l)" 0

echo
if [[ $FAILS -eq 0 ]]; then echo "All checks passed."; exit 0; fi
echo "$FAILS check(s) failed. The night shift's log:"; cat "$W"/logs/contest-night-*.log | sed 's/^/  /'
exit 1
