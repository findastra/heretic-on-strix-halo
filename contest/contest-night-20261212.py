#!/usr/bin/env python3
"""The Wisp contest's night shift, on the GEEKOM: contest runs at night, Wisp's chat in the day.

Usage, as the wisp account:  python3 -I contest-night-20261212.py tick | status | chat-now | pause | unpause

tick      What cron runs every 15 minutes. In the night window, 22:00 to 07:00 America/Denver, it carries on the
          run it stopped earlier, or else starts the queue's next run, while at least an hour of the night is left.
          Wisp's chat still wins: while the chat has answered anything in the last 30 minutes, nothing starts;
          otherwise the night shift stops the chat first and starts it again once the night's runs are done, with
          the same model and the same pictures setting. At 07:00 it stops the run it started (Heretic carries on
          from its checkpoint the next night, losing at most the trial in progress) and starts the chat again; if
          the chat isn't back by 09:00, it stops trying and says so. It stops only a run it started, and starts only
          a chat it stopped or that Astra asked for: a run started by hand, or a chat that was off already, it
          leaves alone. While another Heretic job or another llama-server of this account runs, nothing starts
          (the model servers Wisp's chat starts in router mode are part of the chat, not others).
status    Prints the night shift's state as one JSON object: the window, the chat, the night's run and its trials,
          the run waiting to carry on, the queue, the runs that finished, failed or were refused at night, any hold,
          and "attention": one line for each thing Astra should hear about.
chat-now  For Astra: stops the night's run now (it carries on later) and starts the chat. If a tick is at work, it
          waits for that first. The ask lasts until the chat is on, or for at least two hours (at night, until
          07:00). The run carries on once the chat has been idle for 30 minutes, if an hour of the night is left.
pause     Stops the night's run (it carries on another night) and starts nothing more until the next 07:00 (by
          day, that skips the coming night). It doesn't start the chat (chat-now does); a chat the night shift
          stopped comes back at 07:00.
unpause   Lifts the hold, whether pause or the night shift set it, so the next tick goes on.

The queue is ~/astra-wisp/contest-queue/NN-RUN.toml: one config per run, written by the proposal checker
(check-proposal-20261210.py PROPOSAL --emit-config RUN), lowest NN first; a name that doesn't fit, such as a
.part file still being copied, is skipped. A config moves to started/ when its run starts, or to refused/ when
run-proposal-20261210.sh refuses it, and the next one is tried at the next tick. After two refusals in a night,
nothing more starts that night. A run that carries on keeps its place, and the queue waits behind it: a refused
carry-on is tried again, and only after three refusals in a row is it given up as failed.

Every run starts through run-proposal-20261210.sh, so the job supervisor, its GPU lock and its checks apply as for a
run started by hand, and a stop goes only to the job's leader, through a pidfd, after the job is checked against its
own record. A job counts as running while its supervisor or any process of its group is alive, whatever its record
says. When the night's run ends without the night shift stopping it:
- all its trials done, or exit 0: finished;
- stopped by the job supervisor's memory watch: failed, and nothing more starts that night;
- carried on, then ended without finishing a single trial more: failed;
- gone because the computer restarted (its record was last written before this boot): it carries on at the next tick;
- stopped by a signal from someone else, or gone with its supervisor and no "finished" record: it carries on another
  night, and nothing more starts that night, so the night shift doesn't fight whoever stopped it;
- any other exit: failed, and the queue's next run may start.

The chat counts as idle when its log (~/astra-wisp/logs/wisp-chat-server-20261210.log) hasn't changed for 30
minutes: llama-server writes there when it answers, starts or stops, and not when the chat page is merely open or
the chat kit checks its health. The log's age is read before the chat kit is asked anything.

State: ~/astra-wisp/contest-night/state-20261212.json, written atomically (an unreadable one is set aside, and
nothing new starts until 07:00). Log: ~/astra-wisp/logs/contest-night-YYYYMMDD.log (America/Denver date); an error
is logged there too. Exit codes: 0 done, 1 something failed (the log says what), 2 usage.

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
import traceback
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "astra-wisp")
RUNS = os.path.join(BASE, "runs")
LOGS = os.path.join(BASE, "logs")
QUEUE = os.path.join(BASE, "contest-queue")
NIGHT = os.path.join(BASE, "contest-night")
STATE = os.path.join(NIGHT, "state-20261212.json")
TICK_LOCK = os.path.join(NIGHT, "tick-20261212.lock")
CHAT_LOG = os.path.join(LOGS, "wisp-chat-server-20261210.log")
RUN_PROPOSAL = os.path.join(HERE, "run-proposal-20261210.sh")
CHAT = os.path.join(REPO, "scripts", "wisp-chat", "wisp-chat-server-20261210.py")
CHAT_SETTINGS = os.path.join(BASE, "chat", "wisp-chat-settings-20261212.json")  # the chat kit's, in router mode
DENVER = ZoneInfo("America/Denver")
NIGHT_START = datetime.time(22, 0)
NIGHT_END = datetime.time(7, 0)
MIN_LEFT = datetime.timedelta(hours=1)  # no run starts or carries on with less of the night left
CHAT_IDLE = datetime.timedelta(minutes=30)
CHAT_BACK_FOR = datetime.timedelta(hours=2)  # after 07:00, how long the night shift keeps starting the chat it stopped
ASKED_FOR = datetime.timedelta(hours=2)  # the least time a chat-now lasts
MAX_REFUSALS = 2  # refusals in one night before nothing more starts that night
MAX_CARRY_ON_REFUSALS = 3  # refusals in a row before a run that carries on is given up
DAY = 86400
CHAT_PORT = b"9931"
ROUTER_MARK = b"LLAMA_SERVER_ROUTER_PORT=" + CHAT_PORT  # in each model server's environment, in router mode
QUEUED = re.compile(r"(\d{2,4})-([a-z0-9]+(?:-[a-z0-9]+)*-\d{8})\.toml")
STARTED_JOB = re.compile(r" as job (\S+?),")
# A Heretic job's command line, as scripts/heretic-job-supervisor-20261210.py looks for one.
HERETIC = re.compile(rb"^[^ ]*python[0-9.]* [^ ]*(heretic_headless|heretic-moe-experiments-[0-9]+|"
                     rb"heretic-thinking-block-[0-9]+)\.py")
SUPERVISOR = b"heretic-job-supervisor"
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


def shown(stamp):
    return datetime.datetime.fromtimestamp(stamp, DENVER).strftime("%Y-%m-%d %H:%M")


def ago(at, now):
    """Seconds from an entry's "at" (YYYY-MM-DD HH:MM, America/Denver) to now, or None."""
    try:
        then = datetime.datetime.strptime(at, "%Y-%m-%d %H:%M").replace(tzinfo=DENVER)
    except (TypeError, ValueError):
        return None
    return now.timestamp() - then.timestamp()


def in_window(now):
    return now.time() >= NIGHT_START or now.time() < NIGHT_END


def window_end(now):
    """The next 07:00 (today's before 07:00, tomorrow's after)."""
    end = now.replace(hour=NIGHT_END.hour, minute=NIGHT_END.minute, second=0, microsecond=0)
    return end if now < end else end + datetime.timedelta(days=1)


def left_tonight(now):
    """Seconds of real time until the next 07:00 (right on the nights the clocks change)."""
    return window_end(now).timestamp() - now.timestamp()


def load_state(now, readonly=False):
    try:
        with open(STATE, encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict):
            raise ValueError("not a JSON object")
    except FileNotFoundError:
        state = {}
    except (OSError, ValueError) as error:
        why = str(error)[:200]
        if readonly:
            state = {"unreadable": why}
        else:
            aside = f"{STATE}.unreadable-{now:%Y%m%d-%H%M%S}"
            os.replace(STATE, aside)
            say(now, f"the state file was unreadable ({why}); it was set aside as {os.path.basename(aside)}, and "
                     "nothing new starts until 07:00")
            state = {"held_until": int(window_end(now).timestamp()),
                     "held_why": "the night shift's state file was unreadable and was set aside",
                     "set_aside": {"at": int(now.timestamp()), "file": os.path.basename(aside)}}
    for key in ("finished", "failed", "refused"):
        if not isinstance(state.get(key), list):
            state[key] = []
    return state


def save_state(state):
    os.makedirs(NIGHT, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STATE)
    folder = os.open(NIGHT, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def note(now, state, message):
    """Logs a waiting message once, not every 15 minutes."""
    if state.get("note") != message:
        say(now, message)
        state["note"] = message
        save_state(state)


def held(now, state):
    until = state.get("held_until")
    return isinstance(until, (int, float)) and now.timestamp() < until


def hold(now, state, why):
    """Nothing more starts until 07:00, and a chat the night shift stopped stays off until then."""
    state["held_until"] = int(window_end(now).timestamp())
    state["held_why"] = why


def asked_for_chat(now, state):
    until = state.get("chat_first_until")
    return isinstance(until, (int, float)) and now.timestamp() < until


def refusals_tonight(now, state):
    tally = state.get("refusals") or {}
    return tally.get("count", 0) if tally.get("night") == int(window_end(now).timestamp()) else 0


def count_refusal(now, state):
    state["refusals"] = {"night": int(window_end(now).timestamp()), "count": refusals_tonight(now, state) + 1}


def run_folder(run):
    return os.path.join(RUNS, run)


def record(folder, job):
    try:
        with open(os.path.join(folder, "jobs", job + ".json"), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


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


def processes():
    """This account's processes, as (pid, process group, state letter, argv as bytes)."""
    uid, found = os.getuid(), []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != uid:
                continue
            with open(f"/proc/{entry}/stat", "rb") as f:
                stat = f.read()
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmdline = f.read()
            fields = stat[stat.rfind(b")") + 2:].split()
            found.append((int(entry), int(fields[2]), fields[0], cmdline.rstrip(b"\0").split(b"\0") if cmdline else []))
        except (OSError, ValueError, IndexError):
            continue
    return found


def mine(argv):
    """True when a program runs from this account's home: one of its arguments is a path under it. Keeps the checks
    to the programs of the home the night shift works for."""
    home = os.fsencode(HOME + os.sep)
    return any(a.startswith(home) for a in argv)


def group_alive(rec, procs):
    """True while a live process is in the job's group, and the group's leader, if alive, still runs the job's
    wrapper. (A group id isn't given to a new process while the group has members.)"""
    try:
        group, wrapper = int(rec["process_group"]), os.fsencode(rec["wrapper"])
    except (KeyError, TypeError, ValueError):
        return False
    members = [(pid, argv) for pid, pgid, state, argv in procs if pgid == group and state != b"Z"]
    leaders = [argv for pid, argv in members if pid == group]
    return bool(members) and (not leaders or (bool(wrapper) and wrapper in leaders[0]))


def supervisor_alive(folder, procs):
    """True while a job supervisor runs for this folder. (Its job id names the process that started it and left at
    once, so the supervisor is found by its command line: the script, then the folder.)"""
    target = os.path.realpath(folder)
    for pid, pgid, state, argv in procs:
        if state == b"Z" or not any(os.path.basename(a).startswith(SUPERVISOR) for a in argv[1:3]):
            continue
        if any(a.startswith(b"/") and os.path.realpath(os.fsdecode(a)) == target for a in argv[2:]):
            return True
    return False


def job_live(folder, rec, procs):
    if rec and rec.get("state") == "finished":
        return False  # the supervisor writes "finished" only once the job's group is gone
    return bool(rec and group_alive(rec, procs)) or supervisor_alive(folder, procs)


def written_before_boot(folder, job):
    """True when the job's record was last written before this computer last started."""
    try:
        changed = os.stat(os.path.join(folder, "jobs", job + ".json")).st_mtime
        with open("/proc/stat", encoding="ascii") as f:
            boot = next(int(line.split()[1]) for line in f if line.startswith("btime "))
    except (OSError, ValueError, StopIteration):
        return False
    return changed < boot


def signal_leader(folder, job, sig):
    """Signals the job's leader (its process id is the group id) through a pidfd, only while its record says running
    (or unsupervised) and names this folder, the leader leads its own group and its command line holds the record's
    wrapper. The pidfd is opened before the checks, so the signal can reach only the process that was checked. True
    when sent."""
    rec = record(folder, job)
    try:
        leader = int(rec["process_group"])
        if rec.get("state") not in ("running", "unsupervised") or not rec.get("wrapper") or not rec.get("folder") \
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
    6 minutes for the job to be gone (1 minute when its leader can't be signaled, as while its supervisor is already
    stopping it); True once it is."""
    if not job_live(folder, record(folder, job), processes()):
        return True
    sent = signal_leader(folder, job, signal.SIGTERM)
    if sent:
        say(now, f"job {job}: sent TERM to its leader")
    for i in range(72 if sent else 12):
        if not job_live(folder, record(folder, job), processes()):
            return True
        if sent and i == 12 and signal_leader(folder, job, signal.SIGKILL):
            say(now, f"job {job}: still running 60 s after TERM; sent KILL to its leader")
        time.sleep(5)
    return not job_live(folder, record(folder, job), processes())


def on_port(argv, port):
    return any(a == b"--port" and b == port for a, b in zip(argv, argv[1:]))


def chat_server(procs):
    """The command line of this home's llama-server on the chat's port, or None."""
    home = os.fsencode(HOME + os.sep)
    for pid, pgid, state, argv in procs:
        if state != b"Z" and argv and argv[0].startswith(home) and os.path.basename(argv[0]) == b"llama-server" \
                and on_port(argv, CHAT_PORT):
            return argv
    return None


def chat_model_server(pid):
    """True when pid is one of the model servers Wisp's chat starts in router mode: its environment names the chat's
    port as its router's. (The router itself has no such variable: the chat kit leaves llama.cpp's own out.)"""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return ROUTER_MARK in f.read().split(b"\0")
    except OSError:
        return False


def chat_model_servers(procs):
    """The pids of the chat's model servers among the programs of this home."""
    return [pid for pid, pgid, state, argv in procs
            if state != b"Z" and argv and mine(argv) and os.path.basename(argv[0]) == b"llama-server"
            and chat_model_server(pid)]


def chat_settings(argv):
    """The model and the pictures setting the chat runs with: read from its command line, or in router mode (its
    models come from a preset file) from the settings the chat kit writes at each start (CHAT_SETTINGS)."""
    if b"--models-preset" in argv:
        try:
            with open(CHAT_SETTINGS, encoding="utf-8") as f:
                saved = json.load(f)
            gguf = saved.get("gguf")
            return {"gguf": gguf if isinstance(gguf, str) else None, "text_only": saved.get("text_only") is True}
        except (OSError, ValueError, AttributeError):
            return {"gguf": None, "text_only": False}  # the chat's defaults
    gguf = None
    for a, b in zip(argv, argv[1:]):
        if a in (b"-m", b"--model"):
            gguf = os.fsdecode(b)
    return {"gguf": gguf, "text_only": b"--mmproj" not in argv}


def others_on_gpu(procs):
    """Another Heretic job, or a llama-server other than the chat's (its router on the chat's port, or one of its
    model servers), among the programs of this home. (The job supervisor answers "busy" while any runs; this check
    saves stopping the chat for nothing.)"""
    for pid, pgid, state, argv in procs:
        if state == b"Z" or not argv or not mine(argv):
            continue
        if HERETIC.search(b" ".join(argv)):
            return "another Heretic job"
        if os.path.basename(argv[0]) == b"llama-server" and not on_port(argv, CHAT_PORT) \
                and not chat_model_server(pid):
            return "another llama-server"
    return None


def chat(args, timeout):
    try:
        return subprocess.run([sys.executable, "-I", CHAT, *args], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def chat_state(procs=None):
    """The chat kit's status: "on", "loading", "off", "stuck" (its server runs but doesn't answer properly, or only
    its model servers are left) or "unknown"."""
    result = chat(["status"], 60)
    code = result.returncode if result else None
    if code == 1:
        procs = processes() if procs is None else procs
        return "stuck" if chat_server(procs) or chat_model_servers(procs) else "off"
    return {0: "on", 3: "loading"}.get(code, "unknown")


def chat_idle_for(now):
    """How long since the chat's log last changed, in real time, or None when it has no log."""
    try:
        changed = os.stat(CHAT_LOG).st_mtime
    except FileNotFoundError:
        return None
    return datetime.timedelta(seconds=now.timestamp() - changed)


def chat_start_args(state):
    settings = state.get("chat_settings") or {}
    args = ["start"]
    if settings.get("text_only"):
        args.append("--text-only")
    if isinstance(settings.get("gguf"), str) and os.path.isfile(settings["gguf"]):
        args.append(settings["gguf"])
    return args


def done_with_chat(state):
    for key in ("chat_stopped", "chat_back_until", "chat_settings", "chat_first_until"):
        state.pop(key, None)
    save_state(state)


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


def next_work(state):
    """("resume", RUN, None) for the run that carries on, else ("new", RUN, CONFIG) for the queue's first, else None."""
    if state.get("resume"):
        return "resume", state["resume"], None
    items = queued()
    return ("new", items[0][2], os.path.join(QUEUE, items[0][1])) if items else None


def file_away(now, config, folder_name):
    """Moves a queued config into contest-queue/FOLDER_NAME/, beside any earlier one of the same name."""
    target = os.path.join(QUEUE, folder_name)
    try:
        os.makedirs(target, exist_ok=True)
        os.replace(config, os.path.join(target, os.path.basename(config)))
    except OSError as error:
        say(now, f"couldn't move {os.path.basename(config)} to {folder_name}/ ({error.strerror})")


def settle(now, state):
    """Brings the state up to date with the night's own job. True while that job is running."""
    run, job = state.get("run"), state.get("job")
    if not run or not job:
        return False
    folder = run_folder(run)
    rec = record(folder, job)
    if job_live(folder, rec, processes()):
        return True
    done, total = trials_done(folder), n_trials(folder)
    finished = bool(rec) and rec.get("state") == "finished"
    code = rec.get("exit") if finished else None
    ours = bool(state.pop("stopping", False))
    start = state.get("resume_from")
    no_progress = state.get("started_kind") == "resume" and isinstance(start, int) and isinstance(done, int) \
        and done <= start
    night = in_window(now)
    entry = {"run": run, "at": f"{now:%Y-%m-%d %H:%M}", "trials": done, "n_trials": total, "exit": code}
    carry_on = False
    if (total is not None and done is not None and done >= total) or (finished and code == 0 and not ours):
        say(now, f"{run}: finished, {done} of {total} trials")
        state["finished"].append(entry)
    elif finished and rec.get("stopped_for_memory"):
        say(now, f"{run}: the job supervisor stopped it for memory after {done} of {total} trials; it doesn't carry "
                 "on until Astra has looked" + (", and nothing more starts tonight" if night else ""))
        state["failed"].append(dict(entry, why="stopped by the job supervisor for memory"))
        if night:
            hold(now, state, f"{run} was stopped for memory")
    elif ours:
        say(now, f"{run}: stopped after {done} of {total} trials; it carries on from its checkpoint later")
        carry_on = True
    elif no_progress:
        say(now, f"{run}: carried on, then ended without finishing a single trial more ({done} of {total}), so it "
                 "counts as failed; its log is in ~/astra-wisp/logs/")
        state["failed"].append(dict(entry, why="ended without a trial more after carrying on"))
    elif not finished and written_before_boot(folder, job):
        say(now, f"{run}: the computer restarted during the run, after {done} of {total} trials; it carries on "
                 "from its checkpoint")
        carry_on = True
    elif not finished or (isinstance(code, int) and code < 0):
        what = f"was stopped by signal {-code}, not by the night shift," if finished else \
            "and its job supervisor are gone with no \"finished\" record,"
        say(now, f"{run} {what} after {done} of {total} trials; it carries on another night"
                 + (", and nothing more starts tonight" if night else ""))
        carry_on = True
        if night:
            hold(now, state, f"{run} was stopped by someone else")
    else:
        say(now, f"{run}: ended on its own (exit {code}) after {done} of {total} trials, so it isn't carried on; "
                 "its log is in ~/astra-wisp/logs/")
        state["failed"].append(entry)
    if carry_on:
        state["resume"] = run
    elif state.get("resume") == run:
        state.pop("resume")
    for key in ("run", "job", "started_kind", "resume_from", "resume_refused"):
        state.pop(key, None)
    save_state(state)
    return False


def chat_back(now, state):
    """Starts the chat if the night shift stopped it, or if Astra asked for it (chat-now). Returns 0 when the chat is
    on, starting, or not the night shift's to start, else 1."""
    asked = asked_for_chat(now, state)
    stopped = bool(state.get("chat_stopped"))
    if not (asked or stopped):
        return 0
    if stopped and not asked and not in_window(now):
        until = state.get("chat_back_until")
        if not isinstance(until, (int, float)):
            until = int((now + CHAT_BACK_FOR).timestamp())
            state["chat_back_until"] = until
            save_state(state)
        if now.timestamp() >= until and chat_state() not in ("on", "loading", "stuck"):
            for key in ("chat_stopped", "chat_back_until", "chat_settings", "note"):
                state.pop(key, None)
            state["chat_gave_up"] = int(now.timestamp())
            save_state(state)
            say(now, "Wisp's chat isn't back two hours after the night ended, so the night shift stops trying; "
                     "Astra starts it with the chat kit")
            return 1
    current = chat_state()
    if current in ("on", "loading", "stuck"):
        done_with_chat(state)
        if asked:
            say(now, {"on": "Wisp's chat is already on", "loading": "Wisp's chat is already starting",
                      "stuck": "Wisp's chat runs but doesn't answer properly; the chat kit's status says more"}[current])
        return 0
    result = chat(chat_start_args(state), 600)
    if result is not None and result.returncode in (0, 3):
        state["note"] = None
        done_with_chat(state)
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
    idle = chat_idle_for(now)  # first: asking the chat kit anything must not count as using the chat
    procs = processes()
    other = others_on_gpu(procs)
    if other:
        note(now, state, f"{other} is running, so {run} waits")
        return "waiting"
    current = chat_state(procs)
    if current in ("on", "loading", "stuck"):
        if idle is not None and idle < CHAT_IDLE:
            note(now, state, f"Wisp's chat answered {max(0, int(idle.total_seconds() // 60))} minutes ago, so "
                             f"{run} waits until it has been idle for 30")
            return "waiting"
        server = chat_server(procs)
        result = chat(["stop"], 120)
        if result is None or result.returncode != 0:
            note(now, state, "couldn't stop Wisp's chat, so nothing starts")
            return "failed"
        state.update(chat_stopped=True, chat_back_until=int((window_end(now) + CHAT_BACK_FOR).timestamp()))
        if server:
            state["chat_settings"] = chat_settings(server)
        save_state(state)
        say(now, "stopped Wisp's chat for the night's run")
    elif current != "off":
        note(now, state, "couldn't tell whether Wisp's chat is on, so nothing starts")
        return "failed"
    outcome, detail = start_run(["--resume", run] if kind == "resume" else [config, run])
    stamp = f"{now:%Y-%m-%d %H:%M}"
    if outcome == "started":
        state.update(run=run, job=detail, note=None, started_kind=kind,
                     resume_from=trials_done(run_folder(run)) if kind == "resume" else None)
        if kind == "resume":
            state.pop("resume", None)
        save_state(state)  # first: the night's job is on record before anything else can fail
        say(now, f"{'carried on' if kind == 'resume' else 'started'} {run} as job {detail}")
        if kind == "new":
            file_away(now, config, "started")
        return "started"
    if outcome == "busy":
        note(now, state, f"the GPU is busy, so {run} waits")
        return "waiting"
    say(now, f"{run} refused{' (it keeps its place)' if kind == 'resume' else ''}: {detail}")
    count_refusal(now, state)
    state["refused"].append({"run": run, "at": stamp, "why": detail})
    if kind == "resume":
        tries = state.get("resume_refused", 0) + 1
        if tries >= MAX_CARRY_ON_REFUSALS:
            for key in ("resume", "resume_refused"):
                state.pop(key, None)
            state["failed"].append({"run": run, "at": stamp, "trials": trials_done(run_folder(run)),
                                    "n_trials": n_trials(run_folder(run)), "exit": None,
                                    "why": f"carrying it on was refused {tries} times in a row"})
            say(now, f"{run}: carrying it on was refused {tries} times in a row, so it no longer carries on")
        else:
            state["resume_refused"] = tries
    save_state(state)  # first, then the config moves
    if kind == "new":
        file_away(now, config, "refused")
    return "refused"


def stop_for(now, state, why):
    """Stops the night's run, which carries on later. True once it has stopped."""
    if not state.get("stopping"):
        say(now, f"{state['run']}: {why}, so it stops and carries on later")
        state["stopping"] = True
        save_state(state)
    if not stop_job(now, run_folder(state["run"]), state["job"]):
        note(now, state, f"job {state['job']}: couldn't stop it yet; the next tick tries again")
        return False
    settle(now, state)
    return True


def tick(now):
    state = load_state(now)
    running = settle(now, state)
    if "held_until" in state and not held(now, state):
        for key in ("held_until", "held_why"):
            state.pop(key, None)
        save_state(state)
    night, asked = in_window(now), asked_for_chat(now, state)
    if running:
        if night and not asked and not held(now, state):
            return 0
        why = "Astra asked for the chat" if asked else "the night is over" if not night \
            else f"the night shift is holding ({state.get('held_why')})"
        if not stop_for(now, state, why):
            if night and not asked:
                return 1
            chat_back(now, state)  # it can't start while the run holds the GPU, and stops trying at 09:00
            return 1
    if not night or asked:
        return chat_back(now, state)
    if held(now, state):  # leaves the chat as it is
        note(now, state, f"holding until 07:00: {state.get('held_why')}")
        return 0
    work = next_work(state)
    if work and left_tonight(now) >= MIN_LEFT.total_seconds() and refusals_tonight(now, state) < MAX_REFUSALS:
        outcome = start_night_run(now, state, *work)
        if outcome in ("started", "waiting"):
            return 0
        if outcome == "failed":
            return 1
        if refusals_tonight(now, state) >= MAX_REFUSALS:
            say(now, f"{MAX_REFUSALS} refusals tonight: nothing more starts until tomorrow night")
        elif next_work(state):
            return 0  # the next tick tries it; the chat stays off meanwhile
    return chat_back(now, state)


def chat_now(now):
    state = load_state(now)
    until = max(window_end(now).timestamp() if in_window(now) else 0, (now + ASKED_FOR).timestamp())
    state["chat_first_until"] = int(until)  # until the chat is on, every tick starts it before any run
    save_state(state)
    return tick(now)


def pause(now):
    state = load_state(now)
    hold(now, state, "paused by Astra")
    save_state(state)
    say(now, f"paused: no night run starts or carries on until {window_end(now):%Y-%m-%d %H:%M}")
    return tick(now)


def unpause(now):
    state = load_state(now)
    if not held(now, state):
        print("nothing is held")
        return 0
    why = state.pop("held_why", None)
    state.pop("held_until", None)
    state["note"] = None
    save_state(state)
    say(now, f"hold lifted ({why})")
    return 0


def status(now):
    state = load_state(now, readonly=True)
    idle = chat_idle_for(now)  # first, as at night
    procs = processes()
    current = chat_state(procs)
    run = state.get("run")
    night_run = None
    if run:
        folder = run_folder(run)
        rec = record(folder, state.get("job") or "")
        night_run = {"run": run, "job": state.get("job"), "state": rec.get("state") if rec else None,
                     "live": job_live(folder, rec, procs), "trials_done": trials_done(folder),
                     "n_trials": n_trials(folder)}
    resume = state.get("resume")
    attention = []
    if state.get("unreadable"):
        attention.append(f"the night shift's state file is unreadable ({state['unreadable']})")
    aside = state.get("set_aside")
    if isinstance(aside, dict) and isinstance(aside.get("at"), int) and now.timestamp() - aside["at"] < 2 * DAY:
        attention.append(f"the night shift's state file was unreadable and was set aside at {shown(aside['at'])} "
                         f"({aside.get('file')}): a night run it had started may still be going, and a chat it had "
                         "stopped isn't brought back")
    if night_run and night_run["live"] and not in_window(now):
        attention.append(f"the night's run {run} is still going after 07:00")
    if held(now, state):
        attention.append(f"nothing starts until {shown(state['held_until'])}: {state.get('held_why')}")
    if state.get("chat_stopped") and not in_window(now) and current not in ("on", "loading"):
        attention.append("Wisp's chat, stopped for the night, isn't back yet")
    gave_up = state.get("chat_gave_up")
    if isinstance(gave_up, (int, float)) and now.timestamp() - gave_up < DAY and current not in ("on", "loading"):
        attention.append(f"Wisp's chat didn't come back after the night; the night shift stopped trying at "
                         f"{shown(gave_up)}")
    if asked_for_chat(now, state) and current not in ("on", "loading"):
        attention.append("Astra asked for the chat (chat-now), and it isn't on yet")
    if current == "stuck":
        attention.append("Wisp's chat runs but doesn't answer properly")
    elif current == "unknown":
        attention.append("the chat kit didn't say whether Wisp's chat is on")
    for kind in ("refused", "failed"):
        for entry in state[kind]:
            age = ago(entry.get("at"), now) if isinstance(entry, dict) else None
            if age is not None and 0 <= age < DAY:
                why = entry.get("why") or f"exit {entry.get('exit')}, {entry.get('trials')} of " \
                                          f"{entry.get('n_trials')} trials"
                attention.append(f"{entry.get('run')} {kind} at {entry.get('at')}: {why}")
    tally = state.get("refusals") or {}
    if tally.get("count", 0) >= MAX_REFUSALS and now.timestamp() - tally.get("night", 0) < DAY:
        attention.append(f"{tally['count']} refusals on the night that ends {shown(tally['night'])}, so nothing more "
                         "started that night")
    print(json.dumps({
        "now": f"{now:%Y-%m-%d %H:%M}", "night": in_window(now), "window": "22:00 to 07:00 America/Denver",
        "chat": current, "chat_idle_minutes": None if idle is None else int(idle.total_seconds() // 60),
        "chat_stopped_by_night": bool(state.get("chat_stopped")), "chat_asked_for": asked_for_chat(now, state),
        "night_run": night_run,
        "carries_on": None if not resume else {"run": resume, "trials_done": trials_done(run_folder(resume)),
                                               "n_trials": n_trials(run_folder(resume)),
                                               "refused_in_a_row": state.get("resume_refused", 0)},
        "queue": [name for _, name, _ in queued()],
        "held_until": shown(state["held_until"]) if held(now, state) else None,
        "held_why": state.get("held_why") if held(now, state) else None,
        "finished": state["finished"], "failed": state["failed"], "refused": state["refused"],
        "attention": attention}))
    return 0


COMMANDS = {"tick": tick, "chat-now": chat_now, "pause": pause, "unpause": unpause}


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
    if len(args) != 1 or args[0] not in ("status", *COMMANDS):
        print("Usage: python3 -I contest-night-20261212.py tick | status | chat-now | pause | unpause",
              file=sys.stderr)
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
        try:
            return COMMANDS[args[0]](now)
        except Exception:
            say(now, f"{args[0]} failed: " + " | ".join(traceback.format_exc().strip().splitlines()[-3:]))
            return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
