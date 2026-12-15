#!/usr/bin/env python3
"""One supervisor per Heretic job: it takes the GPU lock, starts the job in a process group of its own, watches
memory, stops the whole group when memory runs low, and lets the lock go only after every process of the group is
gone. Standard library only.

Usage, as wisp on the GEEKOM (start-heretic-job-20261210.sh calls it the same way):
  ~/astra-wisp/venv/bin/python -I heretic-job-supervisor-20261210.py FOLDER LOG [--wrapper PATH]
      [--lock PATH] [--min-available-gib 3] [--foreground]

FOLDER holds the job's config.toml; the job is the venv's python running WRAPPER (default
~/heretic-on-strix-halo/scripts/heretic_headless.py) in FOLDER, with its output in LOG.

Before it returns, the supervisor already holds the GPU lock and has started the job. It prints "job <id>" and
exits 0, and keeps watching from the background (--foreground keeps it in front instead, and its exit status is the
job's). Exit 75: the GPU is busy (its lock is held, or another Heretic job or a llama-server is running), nothing
started, nothing changed. Exit 1: refused (no config.toml, no wrapper, or the job failed to start). Exit 2: usage.

Each job has an id, <YYYYMMDD-HHMMSS>-<supervisor pid>. Its record, FOLDER/jobs/<id>.json, says "running" while it
runs, "stopping" while processes of its group outlive KILL (stuck in the kernel; the GPU lock stays held until they
are gone), and "finished" with its exit status once every process of its group is gone, so a caller waits for that
one record, never for a line an older job left in an append-only log. LOG's "start" and "exit N at" lines carry the id.
A job the contest's night shift starts (contest/contest-night-20261212.py) has that start's mark in the environment,
WISP_NIGHT_SHIFT=MARK; its record keeps the mark as "night_shift", so the night shift knows its own jobs by their
records, never by when a record appeared.

The lock: the supervisor takes it with flock(2) (as flock -n -E 75 does) before starting anything, and the job
inherits it, so it stays held while any process of the job lives, even if the supervisor itself were killed.
Signals go only to the job's own process group, and only while its leader is not yet reaped (a reaped leader's
number could be reused); the leader is reaped last.

To stop a job by hand: kill -TERM -- -PROCESS_GROUP (the number in its record). The supervisor then stops what is
left of the group, writes the record and lets the lock go.

By Astra.
"""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
PYTHON = os.path.join(HOME, "astra-wisp", "venv", "bin", "python")
WRAPPER = os.path.join(HOME, "heretic-on-strix-halo", "scripts", "heretic_headless.py")
LOCK = os.path.join(HOME, "astra-wisp", "gpu-20261210.lock")
BUSY = 75
GRACE = 20  # seconds between TERM and KILL
NIGHT_MARK = "WISP_NIGHT_SHIFT"  # the night shift's mark for the start that runs this supervisor, if any
HERETIC = (r"^[^ ]*python[0-9.]* [^ ]*"
           r"(heretic_headless|heretic-moe-experiments-[0-9]+|heretic-thinking-block-[0-9]+|heretic-qwen4-[0-9]+)\.py")


def stamp():
    return time.strftime("%H:%M:%S")


def running(pattern):
    """pgrep's answer for this account: is a process with this command line running?"""
    return subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", pattern], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def mem_available_gib():
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def group_members(pgid, leader):
    """Live processes of the group other than its (unreaped) leader, from /proc."""
    members = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == leader:
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            members.append(int(name))
    return members


def leader_exited(pid):
    """True once the leader has exited; WNOWAIT leaves it unreaped, so its number (the group id) stays reserved."""
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def write_record(path, record):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    os.replace(path + ".part", path)


def commit_of(path):
    try:
        out = subprocess.run(["git", "-C", os.path.dirname(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "?"
    except (OSError, subprocess.TimeoutExpired):
        return "?"


def supervise(job, job_id, record_path, record, log, min_gib):
    """Watches the job until every process of its group is gone; returns its exit status."""
    say = lambda text: print(f"{stamp()} {text} (job {job_id})", file=log, flush=True)
    pgid = job.pid
    stopped = False
    while not leader_exited(pgid):
        try:
            available = mem_available_gib()
        except (OSError, RuntimeError, ValueError):
            available = None
        if available is not None and available < min_gib and not stopped:
            say(f"only {available:.1f} GiB available: stopping the job's process group {pgid}")
            stopped = True
            signal_group(pgid, signal.SIGTERM)
            deadline = time.time() + GRACE
            while time.time() < deadline and not leader_exited(pgid):
                time.sleep(1)
            if not leader_exited(pgid):
                signal_group(pgid, signal.SIGKILL)
                say(f"the job ignored TERM for {GRACE} s: killed its process group")
            continue
        time.sleep(2)
    # The leader has exited but is not reaped, so the group id still names only this group. Anything left of the
    # group (a worker the leader left behind) is stopped before the lock goes.
    left = group_members(pgid, pgid)
    if left:
        say(f"{len(left)} process(es) of the group outlived the job: stopping them")
        signal_group(pgid, signal.SIGTERM)
        deadline = time.time() + GRACE
        while time.time() < deadline and group_members(pgid, pgid):
            time.sleep(1)
        if group_members(pgid, pgid):
            signal_group(pgid, signal.SIGKILL)
            deadline = time.time() + GRACE
            while time.time() < deadline and group_members(pgid, pgid):
                time.sleep(1)
    survivors = group_members(pgid, pgid)
    if survivors:
        # Processes that outlive KILL are stuck in the kernel (uninterruptible I/O, often a driver). Until the last
        # one is gone the leader stays unreaped, so the group id stays theirs and each KILL reaches only them, and
        # the supervisor keeps the GPU lock: the record says "stopping" meanwhile, never "finished".
        say(f"{len(survivors)} process(es) of the group outlived KILL: keeping the GPU lock until they are gone")
        record.update(state="stopping", survivors=len(survivors))
        write_record(record_path, record)
        while group_members(pgid, pgid):
            signal_group(pgid, signal.SIGKILL)
            time.sleep(5)
        say("the last process of the group is gone")
    code = job.wait()  # reaps the leader, last
    record.update(state="finished", ended=time.strftime("%Y-%m-%d %H:%M:%S"), exit=code,
                  stopped_for_memory=stopped, survivors=len(survivors))
    write_record(record_path, record)
    print(f"exit {code} at {stamp()} (job {job_id})", file=log, flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description="Run one Heretic job under the GPU lock and a memory watch.")
    parser.add_argument("folder")
    parser.add_argument("log")
    parser.add_argument("--wrapper", default=WRAPPER)
    parser.add_argument("--lock", default=LOCK)
    parser.add_argument("--python", default=PYTHON)
    parser.add_argument("--min-available-gib", type=float, default=3.0)
    parser.add_argument("--foreground", action="store_true")
    args = parser.parse_args()
    folder = os.path.realpath(args.folder)
    wrapper = os.path.realpath(args.wrapper)
    log_path = os.path.abspath(args.log)
    if not os.path.isfile(os.path.join(folder, "config.toml")):
        print(f"refused: no config.toml in {folder}", file=sys.stderr)
        return 1
    if not os.path.isfile(wrapper):
        print(f"refused: no wrapper at {wrapper}", file=sys.stderr)
        return 1
    # Only a python running a wrapper counts; this supervisor's own command line names the wrapper too.
    if running(HERETIC):
        print("busy: a Heretic process is still running; nothing started", file=sys.stderr)
        return BUSY
    if running("llama-server"):
        print("busy: a llama-server (Wisp's chat or a test) is running; it has the GPU; nothing started", file=sys.stderr)
        return BUSY

    lock = os.open(args.lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("busy: the GPU lock is held (Wisp's chat or another job); nothing started", file=sys.stderr)
        return BUSY

    job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    jobs = os.path.join(folder, "jobs")
    os.makedirs(jobs, exist_ok=True)
    record_path = os.path.join(jobs, f"{job_id}.json")
    log = open(log_path, "a", buffering=1, encoding="utf-8")
    mark = {"night_shift": os.environ[NIGHT_MARK]} if os.environ.get(NIGHT_MARK) else {}

    def start_job():
        print(f"=== {os.path.basename(folder)}, {time.strftime('%Y-%m-%d %H:%M:%S')}", file=log, flush=True)
        print(f"start {stamp()} ({os.path.basename(wrapper)} {commit_of(wrapper)}) (job {job_id})", file=log,
              flush=True)
        env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1")
        try:
            job = subprocess.Popen([args.python, wrapper], cwd=folder, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True, pass_fds=(lock,))
        except OSError as error:
            print(f"exit 127 at {stamp()} (job {job_id}): did not start: {error}", file=log, flush=True)
            write_record(record_path, {"job": job_id, "state": "finished", "exit": 127, "error": str(error), **mark})
            raise
        record = {"job": job_id, "state": "running", "folder": folder, "wrapper": wrapper, "log": log_path,
                  "process_group": job.pid, "started": time.strftime("%Y-%m-%d %H:%M:%S"), **mark}
        write_record(record_path, record)
        return job, record

    if args.foreground:
        try:
            try:
                job, record = start_job()
            except OSError as error:
                print(f"refused: the job did not start: {error}", file=sys.stderr)
                return 1
            print(f"job {job_id}", flush=True)
            return supervise(job, job_id, record_path, record, log, args.min_available_gib)
        finally:
            os.close(lock)
            log.close()

    # The supervisor forks first and starts the job itself, so the job is its child and it can wait for it. The
    # caller's side waits on a pipe until the job has started (or failed to), then prints the id and returns.
    read_end, write_end = os.pipe()
    if os.fork():
        os.close(write_end)
        os.close(lock)  # the supervisor's copy keeps the lock
        answer = os.read(read_end, 4096).decode(errors="replace")
        if answer == "ok":
            print(f"job {job_id}", flush=True)
            return 0
        print(f"refused: the job did not start: {answer[5:] or 'the supervisor stopped'}", file=sys.stderr)
        return 1
    os.close(read_end)
    os.setsid()
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    try:
        job, record = start_job()
    except OSError as error:
        os.write(write_end, f"fail {error}".encode())
        os._exit(1)
    os.write(write_end, b"ok")
    os.close(write_end)
    try:
        supervise(job, job_id, record_path, record, log, args.min_available_gib)
    except BaseException as error:  # never silent: the job runs on, holding the lock, but nobody watches its memory
        print(f"{stamp()} the supervisor stopped ({error!r}); the job runs on without the memory watch (job {job_id})",
              file=log, flush=True)
        record.update(state="unsupervised", error=repr(error))
        write_record(record_path, record)
    finally:
        os.close(lock)
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
