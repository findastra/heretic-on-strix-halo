#!/usr/bin/env python3
"""The Wisp contest's night shift, on the GEEKOM: contest runs at night, Wisp's chat in the day.

Usage, as the wisp account:  python3 -I contest-night-20261212.py tick | status | chat-now | pause | unpause

tick      What cron runs every 15 minutes. In the night window, 22:00 to 07:00 America/Denver, it carries on the
          run it stopped earlier, or else starts the queue's next run, while at least an hour of the night is left.
          Wisp's chat still wins: while the chat has answered anything in the last 30 minutes, nothing starts;
          otherwise the night shift stops the chat first and starts it again once the night's runs are done, with
          the same model and the same pictures setting. At 07:00 it stops the run it started (Heretic carries on
          from its checkpoint the next night, losing at most the trial in progress) and starts the chat again. The
          chat is owed back until it answers: while it loads, or runs without answering, the next tick looks again,
          and if it doesn't answer by 09:00, the night shift stops trying and says so. It stops only a run it
          started, and starts only a chat it stopped or that Astra asked for: a run started by hand, or a chat that
          was off already, it leaves alone. While another Heretic job or another llama-server runs on this
          computer, nothing starts, not even the chat it owes back. Each is known by what it is, whoever started
          it, from whatever folder and with whatever arguments: a Heretic job by its command line, a llama-server
          by its program's name (the model servers Wisp's chat starts in router mode are part of the chat, not
          others, and a llama-server on the chat's port is left to the chat kit, which starts nothing while
          anything listens there). None of the chat's model servers may be left once the chat kit has stopped the
          chat (a chat kit without router mode doesn't stop the ones a router that died left): while any are,
          nothing starts, and the chat stays owed.
status    Prints the night shift's state as one JSON object: the window, the chat, the night's run and its trials,
          a start not settled yet, the run waiting to carry on, the queue, the runs that finished, failed or were
          refused at night ("refused" lists every refusal, a carry-on's attempts too), "outcomes" (each run's
          standing now: finished, failed, refused, running or carries on), any hold, and "attention": one line for
          each thing Astra should hear about.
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
run-proposal-20261210.sh refuses it, and the next one is tried at the next tick; a move that fails stays owed, and
the queue skips that config until the move is made. After two refusals in a night, nothing more starts that night.
A run that carries on keeps its place, and the queue waits behind it: a refused carry-on is tried again, and only
after three refusals in a row is it given up as failed.

Every run starts through run-proposal-20261210.sh, so the job supervisor, its GPU lock and its checks apply as for a
run started by hand. The night shift writes down what it owes before it acts, so a tick cut short (a crash, a
restart) is finished by the next one: a chat it stops is owed back from just before the stop, and a start is noted
before the run script runs, with a mark of its own. The mark goes into the environment of every program that start
runs (WISP_NIGHT_SHIFT=MARK), and the job supervisor passes it on to the whole job; the run script writes it into the
new run folder it makes, before anything runs there (night-shift-mark-20261212.txt), and the job supervisor writes
it into the job's record ("night_shift"). Whatever the run script says, what the start left is looked at first (its
supervisor can stop after starting the job, before saying so), and only by that mark, never by what is missing: the
job record carrying it makes that job the night's, and its config moves to started/; with no such record, the job's
processes, carrying the mark in the run's folder, make it the night's all the same (its supervisor is slow, or
stopped between starting it and writing the record), so 07:00, chat-now and pause stop it as any night's job; while
other programs of that start still run, nothing else starts; work left without a job in the new folder that the
start made (its mark is there) carries on from there, even when the run script called the start a refusal; and a new
folder holding nothing a job began (nothing yet, its config.toml, the mark, an empty jobs/) is taken back, and the
start is tried again. A job record or a folder without the start's mark is never taken for its own and never moves
its config.

The night's job is its leader (the process its record names or, with no record, the one that leads the process group
of the start's oldest process in the run's folder, checked to be that same process by its start time in the same
boot), its job supervisor, and the rest of its process group, the last two found by the mark. It counts as
running while any of them is alive, whatever its record says, and only they ever get a signal, each through a pidfd
opened before the check: TERM to the leader, which its supervisor answers by stopping the rest of the group, then
KILL if it still runs 60 s later. With no supervisor left, the night shift stops what is left of the group itself,
as the supervisor would have: after the leader at a stop, or as soon as it finds the leader gone. A night's run
whose job supervisor is gone (no live supervisor carries the start's mark) is stopped at the next tick, since nothing
watches its memory: it carries on another night, and nothing more starts that night. When the night's run ends
without the night shift stopping it:
- all its trials done, or exit 0: finished;
- stopped by the job supervisor's memory watch: failed, and nothing more starts that night;
- gone because the computer restarted (its job began in an earlier boot): it carries on at the next tick;
- stopped by a signal from someone else, or gone with its supervisor and no "finished" record: it carries on another
  night, and nothing more starts that night, so the night shift doesn't fight whoever stopped it;
- any other exit: failed, and the queue's next run may start (a run that had carried on and finished no trial more
  is noted as such).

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
import secrets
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
BOOT_ID = "/proc/sys/kernel/random/boot_id"  # a new id at every start of the computer
MARK = "WISP_NIGHT_SHIFT"  # each start's own mark, in the environment of every program it runs
MARK_FILE = "night-shift-mark-20261212.txt"  # in a new run's folder: the mark of the start whose run script made it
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
# A Heretic job's command line, as scripts/heretic-job-supervisor-20261210.py looks for one; and the names that make
# one among its first three words, as the chat kit looks for them (Heretic's own command, or a wrapper).
HERETIC = re.compile(rb"^[^ ]*python[0-9.]* [^ ]*(heretic_headless|heretic-moe-experiments-[0-9]+|"
                     rb"heretic-thinking-block-[0-9]+)\.py")
HERETIC_NAMES = re.compile(rb"heretic|heretic_headless\.py|heretic-moe-experiments-[0-9]+\.py|"
                           rb"heretic-thinking-block-[0-9]+\.py")
SUPERVISOR = b"heretic-job-supervisor"
BUSY = 75
# The Optuna journal records Heretic's study uses (optuna.storages.journal), as contest/export-results-20261210.py
# reads them.
CREATE_STUDY, CREATE_TRIAL, SET_TRIAL_STATE_VALUES = 0, 4, 6
COMPLETE = 1
LOOKS = {"off": "it is off", "loading": "it is still loading", "stuck": "it runs but doesn't answer properly",
         "unknown": "the chat kit didn't say how it is"}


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
    if not job:
        return None  # a job taken on without its record
    try:
        with open(os.path.join(folder, "jobs", job + ".json"), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def job_ids(folder):
    """The ids of a run folder's job records."""
    try:
        return sorted(name[:-5] for name in os.listdir(os.path.join(folder, "jobs")) if name.endswith(".json"))
    except OSError:
        return []


def marked_job(folder, mark):
    """The id of the job in a run folder whose record carries this start's mark (the job supervisor writes the mark it
    was given into the record, as "night_shift") and a process group (written once the job runs), or None. A record
    without the mark is another start's, or a job started by hand, however new it is."""
    if not mark:
        return None
    for job in job_ids(folder):
        rec = record(folder, job) or {}
        group = rec.get("process_group")
        if rec.get("night_shift") == mark and isinstance(group, int) and group > 0:
            return job
    return None


def made_by(folder, mark):
    """True when this start made the run's folder: its run script writes the mark it was given there (MARK_FILE)
    right after making the folder, before anything runs in it."""
    try:
        with open(os.path.join(folder, MARK_FILE), encoding="utf-8") as f:
            return bool(mark) and f.read().strip() == mark
    except (OSError, ValueError):
        return False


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
    """True when a program runs from this account's home: one of its arguments is a path under it. Keeps the chat's
    own checks (its model servers) to the home the night shift works for; what else uses the GPU is known by what it
    is, wherever it runs from (gpu_users)."""
    home = os.fsencode(HOME + os.sep)
    return any(a.startswith(home) for a in argv)


def boot_id():
    """This boot's id, or None."""
    try:
        with open(BOOT_ID, encoding="ascii") as f:
            return f.read().strip() or None
    except OSError:
        return None


def rebooted(state):
    """True when the night's job began in an earlier boot of this computer."""
    then, now = state.get("boot"), boot_id()
    return bool(then and now and then != now)


def start_time(pid):
    """(the process's start, in clock ticks after boot: field 22 of /proc/PID/stat, its state letter), or None."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        return int(fields[19]), fields[0]
    except (OSError, ValueError, IndexError):
        return None


def marked(pid, mark):
    """True when the process carries this start's mark in its environment: the start ran it, or a child of it did."""
    if not mark:
        return False
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return f"{MARK}={mark}".encode() in f.read().split(b"\0")
    except OSError:
        return False


def is_leader(pid, state):
    """True when pid is still the night job's leader: the process its record named, with the start time noted when
    the job began (a process number can go to a new process once the old one is gone, but not with the same start),
    or, when that couldn't be noted, this start's mark. Never after a restart."""
    if not pid or pid != state.get("leader") or rebooted(state):
        return False
    found = start_time(pid)
    if found is None or found[1] == b"Z":
        return False
    if isinstance(state.get("leader_start"), int):
        return found[0] == state["leader_start"]
    return marked(pid, state.get("mark"))


def in_group(pid, state):
    """True when pid is one of the rest of the night job's process group: alive, in that group, carrying this start's
    mark."""
    group = state.get("leader")
    if not group or pid == group or rebooted(state):
        return False
    try:
        if os.getpgid(pid) != group:
            return False
    except OSError:
        return False
    found = start_time(pid)
    return found is not None and found[1] != b"Z" and marked(pid, state.get("mark"))


def is_supervisor(argv):
    """True for a job supervisor's command line (python -I heretic-job-supervisor-20261210.py ...)."""
    return any(os.path.basename(a).startswith(SUPERVISOR) for a in argv[1:3])


def job_parts(state, procs):
    """The night's job as it runs now: (its leader or None, the rest of its group, its job supervisor or None)."""
    if not state.get("mark") or rebooted(state):
        return None, [], None  # a restart ended every process of the job, and their numbers may be others' now
    group, mark = state.get("leader"), state["mark"]
    leader, others, supervisor = None, [], None
    for pid, pgid, st, argv in procs:
        if st == b"Z":
            continue
        if group and pid == group:
            leader = pid if is_leader(pid, state) else leader
        elif group and pgid == group:
            if marked(pid, mark):
                others.append(pid)
        elif supervisor is None and is_supervisor(argv) and marked(pid, mark):
            supervisor = pid
    return leader, others, supervisor


def job_live(state, rec, procs):
    if rec and rec.get("state") == "finished":
        return False  # the supervisor writes "finished" only once the job's group is gone
    leader, others, supervisor = job_parts(state, procs)
    return bool(leader or others or supervisor)


def send(pid, sig, check):
    """Signals pid through a pidfd opened before check(pid) runs. A pidfd stays with its one process, so the signal
    reaches the process that passed the check, or nobody. True when sent."""
    try:
        pidfd = os.pidfd_open(pid)
    except OSError:
        return False
    try:
        if not check(pid):
            return False
        signal.pidfd_send_signal(pidfd, sig)
        return True
    except OSError:
        return False
    finally:
        os.close(pidfd)


def leader_start(pid, mark):
    """The start time of a job's leader, read while a pidfd holds that process, and only once it is shown to be this
    start's (its mark); None when it can't be (the job ended already, say)."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        pidfd = os.pidfd_open(pid)
    except OSError:
        return None
    try:
        found = start_time(pid)
        if found is None or found[1] == b"Z" or not marked(pid, mark):
            return None
        signal.pidfd_send_signal(pidfd, 0)  # still alive, so what was read above was this one process
        return found[0]
    except OSError:
        return None
    finally:
        os.close(pidfd)


def job_name(state):
    """The night's job, for the log: "job ID", or how a job taken on without its record is known."""
    return f"job {state['job']}" if state.get("job") else f"the job of process group {state.get('leader')} (no record)"


def stop_job(now, state):
    """Stops the night's job: TERM to its leader, which its supervisor answers by stopping the rest of the group;
    once the leader is gone and no supervisor is left to do that, TERM to each process left of the group, as the
    supervisor would have done. KILL to any of them still running 60 s after its TERM. Waits up to 6 minutes for the
    job to be gone (1 minute when there is nothing to signal, as while its supervisor is already stopping it); True
    once it is."""
    folder, job = run_folder(state["run"]), job_name(state)
    sent = {}  # pid: when its TERM went, or None once its KILL went too
    for i in range(73):
        procs = processes()
        if not job_live(state, record(folder, state.get("job")), procs):
            return True
        if i == 72 or (i >= 12 and not sent):
            break
        leader, others, supervisor = job_parts(state, procs)
        if leader:
            targets = [(leader, "its leader", lambda pid: is_leader(pid, state))]
        elif supervisor:
            targets = []  # the supervisor stops what is left of the group
        else:
            targets = [(pid, f"process {pid} of its group, its supervisor gone", lambda pid: in_group(pid, state))
                       for pid in others]
        for pid, what, check in targets:
            if pid not in sent:
                if send(pid, signal.SIGTERM, check):
                    sent[pid] = time.monotonic()
                    say(now, f"{job}: sent TERM to {what}")
            elif sent[pid] is not None and time.monotonic() - sent[pid] >= 60:
                if send(pid, signal.SIGKILL, check):
                    say(now, f"{job}: still running 60 s after TERM; sent KILL to {what}")
                sent[pid] = None
        time.sleep(5)
    return False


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


def chat_settings(procs):
    """The model and the pictures setting the chat runs with: read from its server's command line, or in router mode
    (its models come from a preset file, or only its model servers are left) from the settings the chat kit writes
    at each start (CHAT_SETTINGS). None when no program of the chat runs."""
    argv = chat_server(procs)
    if argv is None and not chat_model_servers(procs):
        return None
    if argv is None or b"--models-preset" in argv:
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


def heretic(argv):
    """True for a Heretic job's command line, from whatever folder it runs: as the job supervisor looks for one
    (HERETIC), or as the chat kit does (Heretic's own command, or a wrapper, among its first three words)."""
    return bool(HERETIC.search(b" ".join(argv))) \
        or any(HERETIC_NAMES.fullmatch(os.path.basename(a)) for a in argv[:3])


def llama_server(pid, comm, argv):
    """True for a llama-server, known by its program's own name, never by where its files are or how it was started:
    its /proc/PID/comm (the name it was started by), the file it runs (when that can be read), or its argv[0]."""
    names = [comm, os.path.basename(argv[0]) if argv else b""]
    try:
        names.append(os.path.basename(os.readlink(f"/proc/{pid}/exe".encode()).removesuffix(b" (deleted)")))
    except OSError:
        pass  # another account's process, say
    return any(name.startswith(b"llama-server") for name in names)


def gpu_users():
    """The Heretic jobs and llama-servers running on this computer, whoever runs them, from whatever folder and with
    whatever arguments: (pid, "heretic" or "llama-server", argv)."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                st = f.read().rsplit(b")", 1)[1].split()[0]
            with open(f"/proc/{entry}/comm", "rb") as f:
                comm = f.read().rstrip(b"\n")
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmdline = f.read()
        except (OSError, IndexError):
            continue
        if st == b"Z":
            continue
        argv = cmdline.rstrip(b"\0").split(b"\0") if cmdline else []
        if heretic(argv):
            found.append((int(entry), "heretic", argv))
        elif llama_server(int(entry), comm, argv):
            found.append((int(entry), "llama-server", argv))
    return found


def others_on_gpu():
    """Another Heretic job, or a llama-server other than the chat's (its router or server on the chat's port, or one
    of its model servers), on this computer, known by what it is (gpu_users). A llama-server on the chat's port is
    left to the chat kit, which starts nothing while anything listens there. (The job supervisor answers "busy" while
    a Heretic job or llama-server of this account runs; this check saves stopping the chat for nothing, and keeps the
    chat from starting beside another llama-server, which the chat kit doesn't look for.)"""
    for pid, what, argv in gpu_users():
        if what == "heretic":
            return "another Heretic job"
        if not on_port(argv, CHAT_PORT) and not chat_model_server(pid):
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


def stop_trouble(result, left):
    """Why the chat kit's stop (its result, None when it took too long) didn't leave the chat stopped, with the chat's
    model servers left after it, or None when it did. A chat kit without router mode says the chat is stopped while
    model servers that a router which died left run on."""
    if result is None:
        why = "the chat kit's stop took over 2 minutes"
    elif result.returncode != 0:
        why = f"the chat kit's stop failed (exit {result.returncode})"
    elif left:
        return f"the chat kit's stop left {len(left)} of the chat's model servers running"
    else:
        return None
    return why + (f", and {len(left)} of the chat's model servers are left" if left else "")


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


def owed_moves(state):
    """The configs the night shift owes a move: {queued config: "started" or "refused"}."""
    owed = state.get("to_file")
    return owed if isinstance(owed, dict) else {}


def next_work(state):
    """("resume", RUN, None) for the run that carries on, else ("new", RUN, CONFIG) for the queue's first, else None.
    A config owed a move is skipped: its run started, or was refused, already."""
    if state.get("resume"):
        return "resume", state["resume"], None
    owed = owed_moves(state)
    items = [item for item in queued() if os.path.join(QUEUE, item[1]) not in owed]
    return ("new", items[0][2], os.path.join(QUEUE, items[0][1])) if items else None


def file_away(config, folder_name):
    """Moves a queued config into contest-queue/FOLDER_NAME/, beside any earlier one of the same name. None once it
    is there, else why not."""
    target = os.path.join(QUEUE, folder_name)
    try:
        os.makedirs(target, exist_ok=True)
        os.replace(config, os.path.join(target, os.path.basename(config)))
    except OSError as error:
        return error.strerror or str(error)
    return None


def file_owed(now, state):
    """Makes the config moves the night shift owes. A move that fails stays owed (the queue skips its config
    meanwhile, so that run is never tried again) and is tried again at the next tick; a config no longer in the queue
    needs no move."""
    owed = owed_moves(state)
    if not owed:
        state.pop("to_file", None)
        return
    left = {}
    for config, folder_name in owed.items():
        if folder_name not in ("started", "refused") or not os.path.isfile(config):
            continue
        why = file_away(config, folder_name)
        if why:
            left[config] = folder_name
            note(now, state, f"couldn't move {os.path.basename(config)} to {folder_name}/ ({why}); the queue skips "
                             "it, and the next tick tries again")
    if left:
        state["to_file"] = left
    else:
        state.pop("to_file", None)
    save_state(state)


def take_back(now, folder):
    """Removes a new run's folder that holds nothing a job began: nothing yet, its config.toml and the start's mark,
    or those and an empty jobs/ (the run script or the job supervisor stopped before any job started). True when the
    folder is gone."""
    jobs = os.path.join(folder, "jobs")
    try:
        names = set(os.listdir(folder))
        if not names <= {"config.toml", MARK_FILE, "jobs"} \
                or ("jobs" in names and (not os.path.isdir(jobs) or os.listdir(jobs))):
            return False
        if "jobs" in names:
            os.rmdir(jobs)
        for name in ("config.toml", MARK_FILE):
            if name in names:
                os.remove(os.path.join(folder, name))
        os.rmdir(folder)
    except FileNotFoundError:
        return not os.path.exists(folder)
    except OSError:
        return False
    say(now, f"took back {folder}: nothing had started there")
    return True


def finish_start(now, state):
    """Owes a new run's config its move where its start's outcome says (started/ or refused/; nowhere when the start
    began nothing), drops the start's note, then makes the move."""
    intent = state.get("starting") or {}
    outcome, config = intent.get("outcome"), intent.get("config")
    if intent.get("kind") == "new" and outcome in ("started", "refused") and isinstance(config, str):
        owed = dict(owed_moves(state))
        owed[config] = outcome
        state["to_file"] = owed
    state.pop("starting", None)
    save_state(state)  # first: the move is owed before the start's note goes
    file_owed(now, state)


def took_job(now, state, job, group=None):
    """Puts the job that the start noted in state["starting"] began on record as the night's job (with its leader's
    process number and start time, and this boot), then files its config in started/. The job is its record's
    (JOB), or, for a job with no record yet (JOB None: its supervisor is slow, or stopped before writing one), its
    process group's (GROUP, found by the start's mark)."""
    intent = state["starting"]
    run, kind, mark = intent["run"], intent["kind"], intent["mark"]
    if job:
        group = (record(run_folder(run), job) or {}).get("process_group")
    group = group if isinstance(group, int) and group > 0 else None
    state.update(run=run, job=job, mark=mark, boot=intent.get("boot"), leader=group,
                 leader_start=leader_start(group, mark), started_kind=kind, resume_from=intent.get("from"), note=None)
    if kind == "resume":
        state.pop("resume", None)
    intent["outcome"] = "started"
    save_state(state)  # first: the night's job is on record before anything else can fail
    say(now, f"{'carried on' if kind == 'resume' else 'started'} {run} as "
             + (f"job {job}" if job else f"the job of process group {group}, which has no record yet"))
    finish_start(now, state)


def refuse(now, state, detail):
    """Books the refusal of the start noted in state["starting"], then files a new run's config in refused/."""
    intent = state["starting"]
    run, kind = intent["run"], intent["kind"]
    stamp = f"{now:%Y-%m-%d %H:%M}"
    say(now, f"{run} refused{' (it keeps its place)' if kind == 'resume' else ''}: {detail}")
    count_refusal(now, state)
    entry = {"run": run, "at": stamp, "why": detail}
    if kind == "resume":
        entry["carry_on"] = True  # an attempt: the run keeps its place, so this isn't its outcome
    state["refused"].append(entry)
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
    intent["outcome"] = "refused"
    save_state(state)  # first, then the config moves
    finish_start(now, state)


def unrecorded_group(folder, mark, procs):
    """The process group of a job that this start began but no record names (its supervisor is slow, or stopped
    between starting the job and writing the record), found by the start's mark: the group of the oldest live process
    that carries the mark and works in the run's folder, where the job supervisor starts each job (the run script and
    the supervisor work in the home folder), and isn't a job supervisor. None when there is none."""
    if not mark:
        return None
    where = os.fsencode(os.path.realpath(folder))
    found = []
    for pid, pgid, st, argv in procs:
        if st == b"Z" or is_supervisor(argv) or not marked(pid, mark):
            continue
        try:
            if os.readlink(f"/proc/{pid}/cwd".encode()) != where:
                continue
        except OSError:
            continue
        begun = start_time(pid)
        if begun is not None and begun[1] != b"Z":
            found.append((begun[0], pid, pgid))
    return min(found)[2] if found else None


def start_at_work(mark):
    """True while any program of a start runs: a process carrying its mark."""
    return any(st != b"Z" and marked(pid, mark) for pid, pgid, st, argv in processes())


def find_started(state):
    """The job that the start noted in state["starting"] began, known by the start's mark alone, never by what is
    missing (a record that wasn't there before, a process group that is gone): (JOB, None) for the job whose record
    carries the mark; else (None, GROUP) for a job of that start running without a record (unrecorded_group); else
    (None, None)."""
    intent = state["starting"]
    folder, mark = run_folder(intent["run"]), intent["mark"]
    job = marked_job(folder, mark)
    if job:
        return job, None
    return None, unrecorded_group(folder, mark, processes())


def settle_start(now, state, said=None, detail=None):
    """Settles the start noted in state["starting"] by what it left, looked at before its run script is believed.
    said is what the run script answered: "started" (detail: the job it named), "busy", or "refused" (detail: its
    last words); None when no tick lived to hear it, or it took over 15 minutes. A job of the start becomes the
    night's job (find_started); while other programs of the start still run, the note stays and nothing else starts;
    work left without a job in the new folder that the start made (its mark is there) carries on from there, whatever
    the run script said; a new folder holding nothing a job began is taken back; and only then is the run script
    believed: busy, the start is dropped (the next tick tries again); refused, the refusal is booked; and a start that
    began nothing is dropped, so it is tried again. Returns "started", "waiting", "carries on", "refused" or
    "dropped"."""
    intent = state["starting"]
    run = intent["run"]
    folder = run_folder(run)
    job, group = find_started(state)
    if job or group:
        began = f"job {job}" if job else "a job"
        if said is None:
            say(now, f"the start of {run} at {intent['at']} began {began}, which wasn't put on record then")
        elif said != "started":
            say(now, f"run-proposal-20261210.sh said {run} didn't start ({detail or 'the GPU is busy'}), but this "
                     f"start began {began}; it is the night's job")
        took_job(now, state, job, group)
        return "started"
    if start_at_work(intent["mark"]):
        note(now, state, f"the start of {run} at {intent['at']} is still at work, so nothing else starts yet")
        return "waiting"
    if made_by(folder, intent["mark"]) and os.path.isdir(os.path.join(folder, "checkpoints")) \
            and not state.get("resume"):
        # A job of this start ran in the folder the start made, without a job record (its supervisor stopped between
        # starting the job and writing the record), and has ended: the run carries on from its checkpoint, rather
        # than being refused now, or later as a name in use.
        say(now, f"the start of {run} at {intent['at']} left a checkpoint in {folder} but no job record; the run "
                 "carries on from there")
        state["resume"] = run
        intent["outcome"] = "started"
        save_state(state)
        finish_start(now, state)
        return "carries on"
    if intent.get("fresh"):
        take_back(now, folder)
    if said == "busy":
        state.pop("starting")
        note(now, state, f"the GPU is busy, so {run} waits")
        save_state(state)
        return "waiting"
    if said == "started":
        said, detail = "refused", f"run-proposal-20261210.sh said it started job {detail}, but no job record or " \
                                  "process carries this start's mark"
    if said == "refused" or intent.get("timed_out"):
        refuse(now, state, detail if said == "refused" else "run-proposal-20261210.sh took over 15 minutes")
        return "refused"
    say(now, f"the start of {run} at {intent['at']} began nothing; it is tried again")
    state.pop("starting")
    save_state(state)
    return "dropped"


def recover(now, state):
    """Finishes a start that an earlier tick noted (state["starting"]) but didn't live to finish, or that is still at
    work (settle_start): a job it began becomes the night's job, a config it left in the queue moves where it
    belongs, work left without a job in the new folder it made carries on from there, and a start that began nothing
    is dropped (its new folder taken back), so it is tried again. While other programs of that start still run, the
    note stays and nothing new starts."""
    intent = state.get("starting")
    if intent is None:
        return
    if not isinstance(intent, dict) or intent.get("kind") not in ("new", "resume") \
            or not all(isinstance(intent.get(key), str) for key in ("run", "mark", "at")):
        state.pop("starting")
        save_state(state)
        return
    if not intent.get("outcome") and state.get("run") and state.get("mark") == intent["mark"]:
        intent["outcome"] = "started"  # the job is on record; only its config's move is left
    if intent.get("outcome"):
        finish_start(now, state)
        return
    settle_start(now, state)


def settle(now, state):
    """Brings the state up to date with the night's own job. True while that job is running."""
    run = state.get("run")
    if not run:
        return False
    folder = run_folder(run)
    if not state.get("job"):  # taken on without its record: a supervisor that was only slow may have written it since
        late = marked_job(folder, state.get("mark"))
        if late:
            state["job"] = late
            save_state(state)
    job = job_name(state)
    rec, procs = record(folder, state.get("job")), processes()
    if job_live(state, rec, procs):
        leader, others, supervisor = job_parts(state, procs)
        if leader or supervisor:
            return True
        # Its leader is gone, and its supervisor, which would stop what is left of its group before letting the GPU
        # lock go: so the night shift does.
        say(now, f"{job}: its leader and its job supervisor are gone, but {len(others)} process(es) of its group "
                 "are left; the night shift stops them, as the supervisor would have")
        if not stop_job(now, state):
            note(now, state, f"{job}: couldn't stop what is left of it yet; the next tick tries again")
            return True
        rec = record(folder, state.get("job"))
    done, total = trials_done(folder), n_trials(folder)
    finished = bool(rec) and rec.get("state") == "finished"
    code = rec.get("exit") if finished else None
    signaled = not finished or (isinstance(code, int) and code < 0)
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
    elif signaled and rebooted(state):
        say(now, f"{run}: the computer restarted during the run, after {done} of {total} trials; it carries on "
                 "from its checkpoint")
        carry_on = True
    elif signaled:
        what = f"was stopped by signal {-code}, not by the night shift," if finished else \
            "and its job supervisor are gone with no \"finished\" record,"
        say(now, f"{run} {what} after {done} of {total} trials; it carries on another night"
                 + (", and nothing more starts tonight" if night else ""))
        carry_on = True
        if night:
            hold(now, state, f"{run} was stopped by someone else")
    elif no_progress:
        say(now, f"{run}: carried on, then ended on its own (exit {code}) without finishing a single trial more "
                 f"({done} of {total}), so it counts as failed; its log is in ~/astra-wisp/logs/")
        state["failed"].append(dict(entry, why="ended on its own without a trial more after carrying on"))
    else:
        say(now, f"{run}: ended on its own (exit {code}) after {done} of {total} trials, so it isn't carried on; "
                 "its log is in ~/astra-wisp/logs/")
        state["failed"].append(entry)
    if carry_on:
        state["resume"] = run
    elif state.get("resume") == run:
        state.pop("resume")
    for key in ("run", "job", "mark", "boot", "leader", "leader_start", "started_kind", "resume_from",
                "resume_refused"):
        state.pop(key, None)
    save_state(state)
    return False


def chat_back(now, state):
    """Starts the chat if the night shift stopped it, or if Astra asked for it (chat-now), and keeps at it until the
    chat answers ("on"): while it loads, or runs without answering, the next tick looks again, and a chat left as
    only its model servers (its router gone) is stopped and started again. Nothing starts while another Heretic job
    or llama-server runs. Returns 0 when the chat is on, starting, or not the night shift's to start, else 1."""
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
        if now.timestamp() >= until:
            current = chat_state()
            if current == "on":
                done_with_chat(state)
                return 0
            for key in ("chat_stopped", "chat_back_until", "chat_settings", "note"):
                state.pop(key, None)
            state["chat_gave_up"] = int(now.timestamp())
            save_state(state)
            say(now, f"Wisp's chat isn't back two hours after the night ended ({LOOKS[current]}), so the night shift "
                     "stops trying; Astra starts it with the chat kit")
            return 1
    procs = processes()
    current = chat_state(procs)
    if current == "on":
        done_with_chat(state)
        if asked:
            say(now, "Wisp's chat is on")
        return 0
    if current == "loading":
        note(now, state, "Wisp's chat is starting (still loading); the next tick looks again")
        return 0
    if current == "stuck" and chat_server(procs):
        note(now, state, "Wisp's chat runs but doesn't answer properly (the chat kit's status says more); the next "
                         "tick looks again")
        return 1
    if current == "stuck":  # only its model servers are left, with no router: it can't answer until they go
        result = chat(["stop"], 120)
        procs = processes()
        trouble = stop_trouble(result, chat_model_servers(procs))
        if trouble:
            note(now, state, f"Wisp's chat can't start until what is left of it is stopped ({trouble}); the next tick "
                             "tries again")
            return 1
        say(now, "stopped what was left of Wisp's chat (its model servers, with no router), to start it again")
    other = others_on_gpu()
    if other:
        note(now, state, f"{other} is running, so Wisp's chat waits; the next tick tries again")
        return 1
    result = chat(chat_start_args(state), 600)
    if result is not None and result.returncode == 0:
        state["note"] = None
        done_with_chat(state)
        say(now, "Wisp's chat is on")
        return 0
    if result is not None and result.returncode == 3:
        note(now, state, "Wisp's chat is starting (still loading); the next tick looks again")
        return 0
    code = result.returncode if result is not None else "timeout"
    note(now, state, f"Wisp's chat didn't start (exit {code}); the next tick tries again")
    return 1


def start_run(args, mark):
    """("started", job), ("busy", None), ("refused", the run script's last words) or ("timeout", None). Every program
    the run script starts, the job supervisor and the job included, carries mark in its environment (MARK). The run
    script works in the home folder, so of that start's programs only the job works in the run's folder."""
    try:
        result = subprocess.run(["bash", RUN_PROPOSAL, *args], stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=900, env=dict(os.environ, **{MARK: mark}), cwd=HOME)
    except subprocess.TimeoutExpired:
        return "timeout", None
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
    other = others_on_gpu()
    procs = processes()
    if other:
        note(now, state, f"{other} is running, so {run} waits")
        return "waiting"
    current = chat_state(procs)
    if current in ("on", "loading", "stuck"):
        if idle is not None and idle < CHAT_IDLE:
            note(now, state, f"Wisp's chat answered {max(0, int(idle.total_seconds() // 60))} minutes ago, so "
                             f"{run} waits until it has been idle for 30")
            return "waiting"
        state.update(chat_stopped=True, chat_back_until=int((window_end(now) + CHAT_BACK_FOR).timestamp()),
                     chat_settings=chat_settings(procs))
        save_state(state)  # first: once the chat may be off, the night shift owes it back, as it was
        result = chat(["stop"], 120)
        procs = processes()
        trouble = stop_trouble(result, chat_model_servers(procs))
        if trouble:
            if chat_server(procs):  # the chat's server still runs: the stop didn't take, so nothing is owed
                for key in ("chat_stopped", "chat_back_until", "chat_settings"):
                    state.pop(key, None)
            note(now, state, f"couldn't stop Wisp's chat ({trouble}), so nothing starts")
            save_state(state)
            return "failed"
        say(now, "stopped Wisp's chat for the night's run")
    elif current != "off":
        note(now, state, "couldn't tell whether Wisp's chat is on, so nothing starts")
        return "failed"
    folder = run_folder(run)
    mark = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(4)}"
    state["starting"] = {"run": run, "kind": kind, "config": config, "mark": mark, "at": f"{now:%Y-%m-%d %H:%M}",
                         "boot": boot_id(), "from": trials_done(folder) if kind == "resume" else None,
                         "fresh": kind == "new" and not os.path.exists(folder)}
    save_state(state)  # first: a start this tick doesn't live to record is found again by its mark
    outcome, detail = start_run(["--resume", run] if kind == "resume" else [config, run], mark)
    if outcome == "timeout":
        state["starting"]["timed_out"] = True
        save_state(state)
        say(now, f"run-proposal-20261210.sh took over 15 minutes to start {run}; the next tick looks at what it left")
        return "failed"
    # Whatever the run script says, what this start left is looked at first, by its mark: the job supervisor can stop
    # after starting the job and before saying so (the run script then calls it a refusal), and that job can even
    # have ended already, leaving its checkpoint.
    result = settle_start(now, state, outcome, detail)
    return "waiting" if result == "carries on" else result


def stop_for(now, state, why):
    """Stops the night's run, which carries on later. True once it has stopped."""
    if not state.get("stopping"):
        say(now, f"{state['run']}: {why}, so it stops and carries on later")
        state["stopping"] = True
        save_state(state)
    if not stop_job(now, state):
        note(now, state, f"{job_name(state)}: couldn't stop it yet; the next tick tries again")
        return False
    settle(now, state)
    return True


def tick(now):
    state = load_state(now)
    recover(now, state)
    file_owed(now, state)
    running = settle(now, state)
    if "held_until" in state and not held(now, state):
        for key in ("held_until", "held_why"):
            state.pop(key, None)
        save_state(state)
    night, asked = in_window(now), asked_for_chat(now, state)
    if running:
        if night and not asked and not held(now, state):
            leader, others, supervisor = job_parts(state, processes())
            if supervisor or not (leader or others):
                return 0
            # No job supervisor carrying the start's mark is left (it was killed, or it stopped before writing the
            # record), so nothing watches the job's memory: it stops now and carries on another night, and nothing
            # more starts tonight. The hold is written down first, so it stands even while the stop is retried.
            hold(now, state, f"{state['run']}'s job supervisor was gone")
            save_state(state)
            why = "its job supervisor is gone, so nothing watches its memory"
        else:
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
    if state.get("starting"):  # an earlier start is still at work (recover said so)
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


def outcomes(state):
    """Each run's standing now, from the night shift's lists and its own run: "finished", "failed", "refused" (a new
    run's config was refused, so it never started), "running" or "carries on". A carry-on's refusals are only
    attempts (it keeps its place), so they are no outcome; otherwise the newest entry wins."""
    events = []
    for kind in ("finished", "failed", "refused"):
        for entry in state[kind]:
            if isinstance(entry, dict) and isinstance(entry.get("run"), str) \
                    and not (kind == "refused" and entry.get("carry_on")):
                events.append((str(entry.get("at") or ""), kind, entry["run"]))
    standing = {}
    for at, kind, run in sorted(events, key=lambda event: event[0]):
        standing[run] = kind
    if isinstance(state.get("resume"), str):
        standing[state["resume"]] = "carries on"
    if isinstance(state.get("run"), str):
        standing[state["run"]] = "running"
    return standing


def status(now):
    state = load_state(now, readonly=True)
    idle = chat_idle_for(now)  # first, as at night
    procs = processes()
    current = chat_state(procs)
    run = state.get("run")
    night_run = None
    if run:
        folder = run_folder(run)
        job = state.get("job") or marked_job(folder, state.get("mark"))  # None: taken on without its record
        rec = record(folder, job)
        night_run = {"run": run, "job": job, "state": rec.get("state") if rec else None,
                     "live": job_live(state, rec, procs), "trials_done": trials_done(folder),
                     "n_trials": n_trials(folder)}
    starting = state.get("starting") if isinstance(state.get("starting"), dict) else None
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
    if starting and (ago(starting.get("at"), now) or 0) > 20 * 60:
        attention.append(f"the start of {starting.get('run')} at {starting.get('at')} isn't settled yet")
    owed = owed_moves(state)
    for config, folder_name in sorted(owed.items()):
        if os.path.isfile(config):
            attention.append(f"{os.path.basename(config)} couldn't be moved to {folder_name}/ yet (the queue skips it)")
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
                attention.append(f"{entry.get('run')} {kind} at {entry.get('at')}: {why}"
                                 + (" (it keeps its place)" if kind == "refused" and entry.get("carry_on") else ""))
    tally = state.get("refusals") or {}
    if tally.get("count", 0) >= MAX_REFUSALS and now.timestamp() - tally.get("night", 0) < DAY:
        attention.append(f"{tally['count']} refusals on the night that ends {shown(tally['night'])}, so nothing more "
                         "started that night")
    print(json.dumps({
        "now": f"{now:%Y-%m-%d %H:%M}", "night": in_window(now), "window": "22:00 to 07:00 America/Denver",
        "chat": current, "chat_idle_minutes": None if idle is None else int(idle.total_seconds() // 60),
        "chat_stopped_by_night": bool(state.get("chat_stopped")), "chat_asked_for": asked_for_chat(now, state),
        "night_run": night_run,
        "starting": {"run": starting.get("run"), "at": starting.get("at")} if starting else None,
        "carries_on": None if not resume else {"run": resume, "trials_done": trials_done(run_folder(resume)),
                                               "n_trials": n_trials(run_folder(resume)),
                                               "refused_in_a_row": state.get("resume_refused", 0)},
        "queue": [name for _, name, _ in queued() if os.path.join(QUEUE, name) not in owed],
        "held_until": shown(state["held_until"]) if held(now, state) else None,
        "held_why": state.get("held_why") if held(now, state) else None,
        "finished": state["finished"], "failed": state["failed"], "refused": state["refused"],
        "outcomes": outcomes(state), "attention": attention}))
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
