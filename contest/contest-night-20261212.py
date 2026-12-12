#!/usr/bin/env python3
"""The Wisp contest's night shift, on the GEEKOM: contest runs at night, Wisp's chat in the day.

Usage, as the wisp account:  python3 -I contest-night-20261212.py tick | status | chat-now

tick      What cron runs every 15 minutes. In the night window, 22:00 to 07:00 America/Denver, it carries on the
          run it stopped earlier, or else starts the queue's next run, while at least an hour of the night is left.
          Wisp's chat still wins: while the chat has answered anything in the last 30 minutes, nothing starts;
          otherwise the night shift stops the chat first and starts it again once the night's runs are done. At
          07:00 it stops the run it started (Heretic carries on from its checkpoint the next night, losing at most
          the trial in progress) and starts the chat again. A run the computer restarted under carries on the same
          way. It only stops a run it started, and only starts a chat it stopped or that Astra asked for: a run
          started by hand, or a chat that was off already, it leaves alone.
status    Prints the night shift's state as one JSON object: the window, the chat, the night's run and its trials,
          the run waiting to carry on, the queue, and the runs that finished, failed or were refused at night.
chat-now  For Astra, at night: stops the night's run now (it carries on later) and starts the chat. If a tick is at
          work, it waits for that first. The run carries on once the chat has been idle for 30 minutes, if an hour
          of the night is left.

The queue is ~/astra-wisp/contest-queue/NN-RUN.toml: one config per run, written by the proposal checker
(check-proposal-20261210.py PROPOSAL --emit-config RUN), lowest NN first. A config moves to started/ when its run
starts, or to refused/ when run-proposal-20261210.sh refuses it, and then the next one starts in the same tick.
Every run starts through run-proposal-20261210.sh, so the job supervisor, its GPU lock and its checks apply as for a
run started by hand, and a stop goes only to the job's leader, through a pidfd, after the job is checked against its
own record.

The chat counts as idle when its log (~/astra-wisp/logs/wisp-chat-server-20261210.log) hasn't changed for 30
minutes: llama-server writes there when it answers, starts or stops, and not when the chat page is merely open.

State: ~/astra-wisp/contest-night/state-20261212.json. Log: ~/astra-wisp/logs/contest-night-YYYYMMDD.log
(America/Denver date). Exit codes: 0 done, 1 something failed (the log says what), 2 usage.

--now "YYYY-MM-DD HH:MM" after the command sets the time, for tests only.

By Astra.
"""
import datetime
import fcntl
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BASE = os.path.join(os.path.expanduser("~"), "astra-wisp")
RUNS = os.path.join(BASE, "runs")
LOGS = os.path.join(BASE, "logs")
QUEUE = os.path.join(BASE, "contest-queue")
NIGHT = os.path.join(BASE, "contest-night")
STATE = os.path.join(NIGHT, "state-20261212.json")
TICK_LOCK = os.path.join(NIGHT, "tick-20261212.lock")
CHAT_LOG = os.path.join(LOGS, "wisp-chat-server-20261210.log")
RUN_PROPOSAL = os.path.join(HERE, "run-proposal-20261210.sh")
CHAT = os.path.join(REPO, "scripts", "wisp-chat", "wisp-chat-server-20261210.py")
DENVER = ZoneInfo("America/Denver")
NIGHT_START = datetime.time(22, 0)
NIGHT_END = datetime.time(7, 0)
MIN_LEFT = datetime.timedelta(hours=1)  # no run starts or carries on with less of the night left
CHAT_IDLE = datetime.timedelta(minutes=30)
QUEUED = re.compile(r"(\d{2,4})-([a-z0-9]+(?:-[a-z0-9]+)*-\d{8})\.toml")
STARTED_JOB = re.compile(r" as job (\S+?),")
BUSY = 75
# The Optuna journal records Heretic's study uses (optuna.storages.journal), as contest/export-results-20261210.py
# reads them.
CREATE_STUDY, CREATE_TRIAL, SET_TRIAL_STATE_VALUES = 0, 4, 6
COMPLETE = 1


def say(now, message):
    line = f"{now:%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, f"contest-night-{now:%Y%m%d}.log"), "a", encoding="utf-8") as log:
        log.write(line + "\n")


def load_state():
    try:
        with open(STATE, encoding="utf-8") as f:
            state = json.load(f)
    except FileNotFoundError:
        state = {}
    for key in ("finished", "failed", "refused"):
        state.setdefault(key, [])
    return state


def save_state(state):
    os.makedirs(NIGHT, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, STATE)


def note(now, state, message):
    """Logs a waiting message once, not every 15 minutes."""
    if state.get("note") != message:
        say(now, message)
        state["note"] = message
        save_state(state)


def in_window(now):
    return now.time() >= NIGHT_START or now.time() < NIGHT_END


def window_end(now):
    end = now.replace(hour=NIGHT_END.hour, minute=NIGHT_END.minute, second=0, microsecond=0)
    return end if now < end else end + datetime.timedelta(days=1)


def run_folder(run):
    return os.path.join(RUNS, run)


def record(folder, job):
    try:
        with open(os.path.join(folder, "jobs", job + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def trials_done(folder):
    """The run's finished trials, counted in its Heretic journal as the exporter counts them; None if unreadable."""
    journals = glob.glob(os.path.join(folder, "checkpoints", "*.jsonl"))
    if len(journals) != 1:
        return None
    try:
        with open(journals[0], "rb") as f:
            data = f.read()
    except OSError:
        return None
    data = data[: data.rfind(b"\n") + 1]  # whole records only: Heretic may be writing the last one
    studies, target, trial_study, states = [], None, [], []
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            return None
        code = entry.get("op_code")
        if code == CREATE_STUDY:
            studies.append(entry.get("study_name"))
            if target is None and studies[-1] == "heretic":
                target = len(studies) - 1
        elif code == CREATE_TRIAL:
            study = entry.get("study_id")
            if isinstance(study, int) and 0 <= study < len(studies):
                trial_study.append(study)
                states.append(entry.get("state", 0))
        elif code == SET_TRIAL_STATE_VALUES:
            trial = entry.get("trial_id")
            if isinstance(trial, int) and 0 <= trial < len(states):
                states[trial] = entry.get("state", states[trial])
    if target is None:
        return None
    return sum(1 for study, state in zip(trial_study, states) if study == target and state == COMPLETE)


def n_trials(folder):
    try:
        with open(os.path.join(folder, "config.toml"), "rb") as f:
            value = tomllib.load(f).get("n_trials")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return value if isinstance(value, int) and value > 0 else None


def signal_leader(folder, job, sig):
    """Signals the job's leader (its process id is the group id) through a pidfd, only while its record says running
    and names this folder, the leader leads its own group and its command line holds the record's wrapper. The pidfd
    is opened before the checks, so the signal can reach only the process that was checked. True when sent."""
    rec = record(folder, job)
    try:
        leader = int(rec["process_group"])
        if rec.get("state") != "running" or not rec.get("wrapper") or not rec.get("folder") \
                or os.path.realpath(rec["folder"]) != os.path.realpath(folder):
            return False
        pidfd = os.pidfd_open(leader)
        try:
            with open(f"/proc/{leader}/cmdline", "rb") as f:
                cmdline = f.read().split(b"\0")
            if os.getpgid(leader) != leader or os.fsencode(rec["wrapper"]) not in cmdline:
                return False
            signal.pidfd_send_signal(pidfd, sig)
        finally:
            os.close(pidfd)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def stop_job(now, folder, job):
    """TERM to the job's leader, then KILL if it still runs 60 s later. The supervisor, which keeps the leader
    unreaped, stops whatever is left of the group and records the job finished once the group is empty. Waits up to
    6 minutes for that record; True once it says finished."""
    if not signal_leader(folder, job, signal.SIGTERM):
        rec = record(folder, job)
        return bool(rec) and rec.get("state") == "finished"
    say(now, f"job {job}: sent TERM to its leader")
    for i in range(72):
        rec = record(folder, job)
        if rec and rec.get("state") == "finished":
            return True
        if i == 12 and signal_leader(folder, job, signal.SIGKILL):
            say(now, f"job {job}: still running 60 s after TERM; sent KILL to its leader")
        time.sleep(5)
    return False


def chat(command, timeout):
    try:
        return subprocess.run([sys.executable, "-I", CHAT, command], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def chat_state():
    """The chat kit's status: "on", "loading", "off" (not running, or not answering properly) or "unknown"."""
    result = chat("status", 60)
    code = result.returncode if result else None
    return {0: "on", 3: "loading", 1: "off"}.get(code, "unknown")


def chat_idle_for(now):
    """How long since the chat's log last changed, or None when it has no log."""
    try:
        changed = os.stat(CHAT_LOG).st_mtime
    except FileNotFoundError:
        return None
    return now - datetime.datetime.fromtimestamp(changed, DENVER)


def queued():
    try:
        names = os.listdir(QUEUE)
    except FileNotFoundError:
        return []
    items = []
    for name in names:
        match = QUEUED.fullmatch(name)
        if match and os.path.isfile(os.path.join(QUEUE, name)):
            items.append((int(match.group(1)), name, match.group(2)))
    return sorted(items)


def file_away(config, folder_name):
    """Moves a queued config into contest-queue/FOLDER_NAME/, beside any earlier one of the same name."""
    target = os.path.join(QUEUE, folder_name)
    os.makedirs(target, exist_ok=True)
    os.replace(config, os.path.join(target, os.path.basename(config)))


def started_before_boot(rec):
    """True when the job's record says it started before this computer last started, so it can't still be running.
    The record's "started" is local time, and so is the boot time read here."""
    try:
        started = datetime.datetime.strptime(rec["started"], "%Y-%m-%d %H:%M:%S")
        with open("/proc/stat", encoding="ascii") as f:
            boot = next(int(line.split()[1]) for line in f if line.startswith("btime "))
    except (KeyError, TypeError, ValueError, OSError, StopIteration):
        return False
    return started < datetime.datetime.fromtimestamp(boot)


def settle(now, state):
    """Brings the state up to date with the night's own job. True while that job is running."""
    run, job = state.get("run"), state.get("job")
    if not run or not job:
        return False
    folder = run_folder(run)
    rec = record(folder, job)
    restarted = False
    if rec and rec.get("state") in ("running", "stopping"):
        if not started_before_boot(rec):
            return True
        restarted = True  # the computer restarted during the run: its record can't say so itself
    done, total = trials_done(folder), n_trials(folder)
    code = rec.get("exit") if rec else None
    stopped = state.pop("stopping", False) or restarted
    entry = {"run": run, "at": f"{now:%Y-%m-%d %H:%M}", "trials": done, "n_trials": total, "exit": code}
    if (total is not None and done is not None and done >= total) or (code == 0 and not stopped):
        say(now, f"{run}: finished, {done} of {total} trials")
        state["finished"].append(entry)
        state.pop("resume", None)
    elif stopped:
        say(now, f"{run}: stopped after {done} of {total} trials{' (the computer restarted)' if restarted else ''}; "
                 "it carries on from its checkpoint later")
        state["resume"] = run
    else:
        say(now, f"{run}: ended on its own (exit {code}) after {done} of {total} trials, so it isn't carried on; "
                 f"its log is in ~/astra-wisp/logs/")
        state["failed"].append(entry)
        state.pop("resume", None)
    state["run"] = state["job"] = None
    save_state(state)
    return False


def chat_back(now, state, asked=False):
    """Starts the chat if the night shift stopped it, or if Astra asked for it (chat-now)."""
    if not (asked or state.get("chat_stopped") or state.get("chat_first")):
        return 0
    if chat_state() in ("on", "loading"):
        state["chat_stopped"] = state["chat_first"] = False
        save_state(state)
        if asked:
            say(now, "Wisp's chat is already on")
        return 0
    result = chat("start", 600)
    if result is not None and result.returncode in (0, 3):
        state["chat_stopped"] = state["chat_first"] = False
        state["note"] = None
        save_state(state)
        say(now, "Wisp's chat is on" if result.returncode == 0 else "Wisp's chat is starting (still loading)")
        return 0
    code = result.returncode if result is not None else "timeout"
    note(now, state, f"Wisp's chat didn't start (exit {code}); the next tick tries again")
    return 1


def start_run(args):
    """("started", job), ("busy", None) or ("refused", the run script's last words)."""
    try:
        result = subprocess.run(["bash", RUN_PROPOSAL, *args], stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return "refused", "run-proposal-20261210.sh took over 15 minutes"
    if result.returncode == 0:
        match = STARTED_JOB.search(result.stdout)
        if match:
            return "started", match.group(1)
        return "refused", "run-proposal-20261210.sh said it started, but named no job"
    if result.returncode == BUSY:
        return "busy", None
    last = " ".join((result.stderr or result.stdout).strip().splitlines()[-3:])
    return "refused", f"exit {result.returncode}: {last}"[:400]


def start_night_run(now, state, kind, run, config):
    """Starts (or carries on) one run, stopping the chat first if it has been idle 30 minutes. Returns "started",
    "waiting" (the chat is in use or the GPU busy: the next tick tries again), "refused" or "failed"."""
    chat_now_state = chat_state()
    if chat_now_state in ("on", "loading"):
        idle = chat_idle_for(now)
        if idle is not None and idle < CHAT_IDLE:
            note(now, state, f"Wisp's chat answered {int(idle.total_seconds() // 60)} minutes ago, so {run} waits "
                             "until it has been idle for 30")
            return "waiting"
        result = chat("stop", 120)
        if result is None or result.returncode != 0:
            note(now, state, "couldn't stop Wisp's chat, so nothing starts")
            return "failed"
        state["chat_stopped"] = True
        save_state(state)
        say(now, "stopped Wisp's chat for the night's run")
    elif chat_now_state != "off":
        note(now, state, "couldn't tell whether Wisp's chat is on, so nothing starts")
        return "failed"
    outcome, detail = start_run(["--resume", run] if kind == "resume" else [config, run])
    if outcome == "started":
        state.update(run=run, job=detail, note=None)
        if kind == "resume":
            state.pop("resume", None)
        else:
            file_away(config, "started")
        save_state(state)
        say(now, f"{'carried on' if kind == 'resume' else 'started'} {run} as job {detail}")
        return "started"
    if outcome == "busy":
        note(now, state, f"the GPU is busy, so {run} waits")
        return "waiting"
    say(now, f"{run} refused: {detail}")
    entry = {"run": run, "at": f"{now:%Y-%m-%d %H:%M}", "why": detail}
    state["refused"].append(entry)
    if kind == "resume":
        state.pop("resume", None)
    else:
        file_away(config, "refused")
    save_state(state)
    return "refused"


def tick(now):
    state = load_state()
    running = settle(now, state)
    if in_window(now):
        if running:
            return 0
        if state.get("chat_first"):  # Astra asked for the chat (chat-now): it comes before any run
            return chat_back(now, state)
        if window_end(now) - now >= MIN_LEFT:
            work = [("resume", state["resume"], None)] if state.get("resume") else []
            work += [("new", run, os.path.join(QUEUE, name)) for _, name, run in queued()]
            for kind, run, config in work:
                outcome = start_night_run(now, state, kind, run, config)
                if outcome != "refused":  # a refused run hands over to the next one
                    return 1 if outcome == "failed" else 0
        return chat_back(now, state)
    if running:
        say(now, f"{state['run']}: the night is over, so it stops and carries on the next night")
        state["stopping"] = True
        save_state(state)
        if not stop_job(now, run_folder(state["run"]), state["job"]):
            note(now, state, f"job {state['job']}: its record doesn't say finished yet; the next tick looks again")
            return 1
        settle(now, state)
    return chat_back(now, state)


def chat_now(now):
    state = load_state()
    state["chat_first"] = True  # until the chat is on, every tick starts it before any run
    save_state(state)
    if settle(now, state):
        say(now, f"Astra wants the chat: {state['run']} stops and carries on later")
        state["stopping"] = True
        save_state(state)
        if not stop_job(now, run_folder(state["run"]), state["job"]):
            note(now, state, f"job {state['job']}: its record doesn't say finished yet; the chat starts once it does")
            return 1
        settle(now, state)
    return chat_back(now, state, asked=True)


def status(now):
    state = load_state()
    run = state.get("run")
    night_run = None
    if run:
        rec = record(run_folder(run), state.get("job") or "")
        night_run = {"run": run, "job": state.get("job"), "state": rec.get("state") if rec else None,
                     "trials_done": trials_done(run_folder(run)), "n_trials": n_trials(run_folder(run))}
    resume = state.get("resume")
    idle = chat_idle_for(now)
    print(json.dumps({
        "now": f"{now:%Y-%m-%d %H:%M}", "night": in_window(now), "window": "22:00 to 07:00 America/Denver",
        "chat": chat_state(), "chat_idle_minutes": None if idle is None else int(idle.total_seconds() // 60),
        "chat_stopped_by_night": bool(state.get("chat_stopped")), "chat_asked_for": bool(state.get("chat_first")),
        "night_run": night_run,
        "carries_on": None if not resume else {"run": resume, "trials_done": trials_done(run_folder(resume)),
                                               "n_trials": n_trials(run_folder(resume))},
        "queue": [name for _, name, _ in queued()],
        "finished": state["finished"], "failed": state["failed"], "refused": state["refused"]}))
    return 0


def main(argv):
    args = argv[1:]
    now = None
    if len(args) == 3 and args[1] == "--now":
        try:
            now = datetime.datetime.strptime(args[2], "%Y-%m-%d %H:%M").replace(tzinfo=DENVER)
        except ValueError:
            args = []
        else:
            args = args[:1]
    if len(args) != 1 or args[0] not in ("tick", "status", "chat-now"):
        print("Usage: python3 -I contest-night-20261212.py tick | status | chat-now", file=sys.stderr)
        return 2
    if args[0] == "status":
        return status(now or datetime.datetime.now(DENVER))
    os.makedirs(NIGHT, exist_ok=True)
    with open(TICK_LOCK, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args[0] == "tick":
                print("another tick is still at work", file=sys.stderr)
                return 0
            print("the night shift is busy for a moment (at most about 20 minutes); waiting for it", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        now = now or datetime.datetime.now(DENVER)
        return tick(now) if args[0] == "tick" else chat_now(now)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
