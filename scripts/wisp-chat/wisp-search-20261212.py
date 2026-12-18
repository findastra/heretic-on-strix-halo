#!/usr/bin/env python3
"""Wisp's search service: SearXNG on this computer only (http://127.0.0.1:8888/), for the chat's web_search tool.

Usage: python3 wisp-search-20261212.py install | start | stop | status

install  Fetches SearXNG at one pinned commit (COMMIT) from GitHub, and the Python packages that commit pins from
         PyPI as ready-built wheels (so no package's own build code runs; only SearXNG's own setup does), into
         ~/astra-wisp/searxng: about 190 MB on disk. Then writes its settings: this computer only, the JSON answers the tool
         reads, no debug mode, its own new secret key. Needs the internet; no sudo. Running it again keeps the
         settings and their key.
start    Starts it and waits until it answers (seconds). The chat's start runs this, so it isn't needed by hand.
         While the web tools are switched off (the chat kit's web-off: OFF_SWITCH exists) it doesn't start, and
         when they are switched off while it starts, it stops SearXNG again.
stop     Stops this account's SearXNG, and nothing else. The chat's stop and web-off run this. A start or install
         that is running is waited for first (up to STOP_WAIT_S), so a stop is never lost to one.
status   Says whether it is running and answering.

Exit codes: 0 done (for status: running and answering), 1 failed or not running, 2 wrong arguments,
75 another install, start or stop is running (for stop: still, after STOP_WAIT_S).

SearXNG sends the search words to public search engines (the ones SearXNG turns on by default: Google, Bing,
DuckDuckGo, Wikipedia and others) from this computer's internet address, with no cookies and no account. It
listens on 127.0.0.1 only, so other computers can't reach it; any account on this computer can.

By Astra.
"""
import fcntl
import os
import re
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "astra-wisp", "searxng")
SRC = os.path.join(BASE, "src")
VENV = os.path.join(BASE, "venv")
PYTHON = os.path.join(VENV, "bin", "python")
SETTINGS = os.path.join(BASE, "settings-20261212.yml")
CACHE = os.path.join(BASE, "cache")
CONTROL_LOCK = os.path.join(BASE, "wisp-search-control-20261212.lock")
# The chat kit's web-off switch (wisp-chat-server-20261210.py WEB_OFF): while it exists, search doesn't start.
OFF_SWITCH = os.path.join(HOME, "astra-wisp", "chat", "web-tools-off-20261212")
LOG = os.path.join(HOME, "astra-wisp", "logs", "wisp-search-20261212.log")
REPO = "https://github.com/searxng/searxng.git"
COMMIT = "24d2ed53d4df3d2693700beae5c2db3a610e67e3"  # SearXNG's master on 2026-12-12 (12:28 UTC)
BUILD_TOOLS = ["setuptools==84.2.1", "wheel==0.48.0"]  # what SearXNG's own setup needs, as its installer does
PORT = 8888
URL = f"http://127.0.0.1:{PORT}/"
START_TIMEOUT_S = 90
STOP_WAIT_S = START_TIMEOUT_S + 15  # how long a stop waits for a start or install to finish
LOCK_BUSY = 75
COMMAND = [PYTHON, "-I", "-m", "searx.webapp"]
TOOL_ENV = {"HOME": HOME, "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "GIT_TERMINAL_PROMPT": "0",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1", "PIP_REQUIRE_VIRTUALENV": "1"}

SETTINGS_TEMPLATE = """\
# Wisp's search service (SearXNG), written by wisp-search-20261212.py install. By Astra.
# Everything not set here is SearXNG's default (use_default_settings).
use_default_settings: true
general:
  debug: false
  instance_name: "Wisp search"
  enable_metrics: false
search:
  formats:
    - html
    - json
server:
  bind_address: "127.0.0.1"
  port: {port}
  secret_key: "{secret}"
  limiter: false
  public_instance: false
  image_proxy: false
"""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect is an error here, not something to follow


def healthy():
    """True when SearXNG's health check (GET /healthz) answers 200 OK."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(URL + "healthz", timeout=3) as reply:
            return reply.status == 200 and reply.read(16).strip() == b"OK"
    except Exception:  # noqa: BLE001 - any failure means "not healthy"
        return False


def head():
    """The commit the source folder holds, or ""."""
    try:
        done = subprocess.run(["git", "-C", SRC, "rev-parse", "HEAD"], capture_output=True, text=True,
                              env=TOOL_ENV, stdin=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _cmdline(pid):
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read().split(b"\0")


def searx_pids():
    """This account's processes running SearXNG with exactly COMMAND."""
    uid, want, found = os.getuid(), [os.fsencode(a) for a in COMMAND], []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid == uid and _cmdline(entry)[:len(want)] == want:
                found.append(int(entry))
        except OSError:
            continue
    return found


def listening_inodes():
    """Inodes of the sockets listening on TCP port PORT, at any address, IPv4 or IPv6, whoever owns them."""
    found = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = f.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) > 9 and fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == PORT:  # 0A = LISTEN
                found.add(fields[9])
    return found


def _socket_inodes(pid):
    inodes = set()
    for fd in os.listdir(f"/proc/{pid}/fd"):
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if target.startswith("socket:[") and target.endswith("]"):
            inodes.add(target[8:-1])
    return inodes


def port_held_by(pids):
    """True when something listens on PORT and every socket listening there belongs to one of pids."""
    listening, ours = listening_inodes(), set()
    for pid in pids:
        try:
            ours |= _socket_inodes(pid)
        except OSError:
            pass
    return bool(listening) and listening <= ours


def settings_problem():
    """Why the settings file can't be used, or None. Guard rails: it must be this account's alone, keep SearXNG
    on 127.0.0.1, debug mode off and the default secret key out."""
    try:
        info = os.lstat(SETTINGS)
        with open(SETTINGS, encoding="utf-8") as f:
            text = f.read()
    except OSError as error:
        return f"SearXNG's settings can't be read ({error.strerror}); run: install"
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        return f"{SETTINGS} must be a file of this account that only this account can read"
    checks = {r'^  bind_address: "127\.0\.0\.1"$': "listens on 127.0.0.1 only",
              r"^  debug: false$": "has debug mode off",
              rf"^  port: {PORT}$": f"uses port {PORT}"}
    for pattern, what in checks.items():
        if not re.search(pattern, text, re.M):
            return f"{SETTINGS} no longer says SearXNG {what}"
    if "ultrasecretkey" in text:
        return f"{SETTINGS} holds SearXNG's default secret key"
    return None


def log_tail(lines=8):
    try:
        with open(LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8192))
            return b"\n".join(f.read().splitlines()[-lines:]).decode("utf-8", "replace")
    except OSError as error:
        return f"(no log: {error})"


def _run(args):
    print("+ " + " ".join(args), flush=True)
    subprocess.run(args, check=True, env=TOOL_ENV, stdin=subprocess.DEVNULL)


def install():
    if sys.version_info < (3, 10):
        print("SearXNG needs Python 3.10 or newer")
        return 1
    if not shutil.which("git", path=TOOL_ENV["PATH"]):
        print("git is missing")
        return 1
    os.makedirs(BASE, mode=0o700, exist_ok=True)
    os.makedirs(os.path.dirname(LOG), mode=0o700, exist_ok=True)
    try:
        if not os.path.isdir(os.path.join(SRC, ".git")):
            _run(["git", "init", "-q", SRC])
        if head() != COMMIT:
            _run(["git", "-C", SRC, "fetch", "-q", "--depth", "1", "--no-tags", REPO, COMMIT])
            _run(["git", "-C", SRC, "checkout", "-q", "--force", "--detach", COMMIT])
        if head() != COMMIT:
            print(f"the source isn't at the pinned commit {COMMIT} after fetching it; not installing")
            return 1
        if not os.path.exists(PYTHON):
            _run([sys.executable, "-m", "venv", VENV])
        pip = [PYTHON, "-m", "pip", "install", "-q"]
        _run(pip + ["--only-binary=:all:", "-r", os.path.join(SRC, "requirements.txt")] + BUILD_TOOLS)
        # --use-pep517, as SearXNG's own install steps have it. SearXNG has a setup.py and no pyproject.toml, so
        # without it pip falls back to setuptools' old "setup.py develop", and setuptools 84 runs that as a second pip
        # in a fresh build environment: one with none of SearXNG's packages (the install stopped at "import msgspec",
        # 2026-12-17), and one that may fetch build tools from PyPI. With it, setuptools builds the editable install
        # right here, from the pinned BUILD_TOOLS, with nothing fetched.
        _run(pip + ["--no-deps", "--no-index", "--no-build-isolation", "--use-pep517", "-e", SRC])
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"install failed: {error}")
        return 1
    if os.path.lexists(SETTINGS):
        print(f"kept the settings at {SETTINGS}")
    else:
        fd = os.open(SETTINGS, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(SETTINGS_TEMPLATE.format(port=PORT, secret=secrets.token_hex(32)))
        print(f"wrote the settings at {SETTINGS}")
    problem = settings_problem()
    if problem:
        print(problem)
        return 1
    print(f"installed SearXNG {COMMIT[:12]} in {BASE}; the chat's start starts it")
    return 0


def switched_off():
    return os.path.lexists(OFF_SWITCH)


def _end(proc):
    """Stops a SearXNG this start began (its own child, so the pid can't belong to another process yet)."""
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)


def start():
    if switched_off():
        print("the web tools are switched off (web-off), so search isn't started")
        return 1
    if not os.path.exists(PYTHON) or head() != COMMIT:
        print("SearXNG isn't installed at the pinned commit (run: install)")
        return 1
    problem = settings_problem()
    if problem:
        print(problem)
        return 1
    if searx_pids():
        return status()
    if listening_inodes():
        print(f"another program is listening on port {PORT}, so SearXNG isn't started")
        return 1
    os.makedirs(CACHE, mode=0o700, exist_ok=True)
    env = {"HOME": HOME, "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "SEARXNG_SETTINGS_PATH": SETTINGS,
           "XDG_CACHE_HOME": CACHE, "TMPDIR": CACHE}
    os.makedirs(os.path.dirname(LOG), mode=0o700, exist_ok=True)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "ab") as log:
        log.write(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')}: SearXNG {COMMIT[:12]}\n".encode())
        log.flush()
        proc = subprocess.Popen(COMMAND, cwd=BASE, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(1)
        code = proc.poll()
        if code is not None:
            print(f"SearXNG stopped while starting (exit {code}). The end of {LOG}:\n{log_tail()}")
            return 1
        if switched_off():  # web-off ran meanwhile; its stop waits for this start, but stop here at once
            _end(proc)
            print("the web tools were switched off while search started, so it stopped again")
            return 1
        # Only an answer from SearXNG's own listening socket counts: check before and after asking.
        if port_held_by([proc.pid]) and healthy() and port_held_by([proc.pid]) and proc.poll() is None:
            print(f"search ready: {URL}")
            return 0
    print(f"SearXNG didn't answer within {START_TIMEOUT_S} s; it keeps trying. Check again with: status")
    return 1


def _wait_exit(pidfd, seconds):
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)  # a pidfd turns readable when its process exits
    return bool(poller.poll(seconds * 1000))


def stop():
    pids = searx_pids()
    if not pids:
        print("search not running")
        return 0
    failed = False
    for pid in pids:
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            # The pidfd pins this one process. Check it is still SearXNG, then that the pinned process is still
            # alive: if so, the check above read this same process, so the signal can't hit another.
            if pid not in searx_pids():
                continue
            try:
                signal.pidfd_send_signal(pidfd, 0)
            except ProcessLookupError:
                continue
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            if not _wait_exit(pidfd, 10):
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                if not _wait_exit(pidfd, 5):
                    failed = True
        except ProcessLookupError:
            pass  # it ended by itself in between
        finally:
            os.close(pidfd)
    if failed or searx_pids():
        print("could not stop the search service")
        return 1
    print("search stopped")
    return 0


def status():
    pids = searx_pids()
    if not pids:
        print("search not running")
        return 1
    shown = ", ".join(map(str, pids))
    if not port_held_by(pids):
        if listening_inodes():
            print(f"search running (pid {shown}), but another program is listening on port {PORT}")
        else:
            print(f"search starting (pid {shown}): not listening on port {PORT} yet")
        return 1
    ok = healthy()
    if not port_held_by(pids):
        print(f"search running (pid {shown}), but port {PORT} changed hands while it was checked")
        return 1
    print(f"search ready (pid {shown}): {URL}" if ok else f"search running (pid {shown}) but not answering")
    return 0 if ok else 1


def main():
    args = sys.argv[1:]
    if len(args) != 1 or args[0] not in ("install", "start", "stop", "status"):
        print(__doc__.split("\n\n")[1])
        return 2
    if args[0] == "status":
        return status()
    os.makedirs(BASE, mode=0o700, exist_ok=True)
    control = os.open(CONTROL_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    give_up = time.monotonic() + (STOP_WAIT_S if args[0] == "stop" else 0)
    while True:
        try:
            fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= give_up:
                print("another install, start or stop of the search service is running")
                return LOCK_BUSY
            time.sleep(0.25)
    return {"install": install, "start": start, "stop": stop}[args[0]]()


if __name__ == "__main__":
    sys.exit(main())
