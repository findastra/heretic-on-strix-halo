#!/usr/bin/env python3
"""Wisp's chat: llama.cpp's own chat server and chat page, on this computer only (http://127.0.0.1:9931/).

Usage: python3 wisp-chat-server-20261210.py start [--text-only] [GGUF] | stop | status

start   Starts llama-server for GGUF and waits until the model is loaded. GGUF defaults to the link
        wisp-current.gguf beside the GGUF files, so a newer Wisp only needs that link moved. Pictures
        work when the stock model's vision file (MMPROJ) is beside them too: Heretic leaves the vision
        part alone, so the stock file fits every Wisp copy (each passed the final test's vision check
        with it). Only that exact file is used, checked by its size and SHA-256: when it is missing,
        can't be read or has other bytes (a damaged copy, say), the chat starts for text only and says
        why; --text-only leaves it out on purpose. It doesn't start while a Heretic run is going, while another program holds the
        GPU lock or port 9931, or when free memory or free GPU memory looks short; nothing retries
        later, so start it again then.
stop    Stops this account's llama-server on port 9931, and nothing else.
status  Says whether the chat is ready and, once it is, whether pictures are on.

Exit codes: 0 ready (for stop: stopped or not running), 1 failed or not running, 2 wrong arguments,
3 still loading, 75 another program holds the GPU lock.

The chat and Heretic never hold the GPU's memory at the same time: both start under `flock -n` on the same
lock file (GPU_LOCK; the README's run commands use it too). A run started without the lock is caught by the
process check instead, but only at the chat's start. The chat counts as ready only while every socket
listening on port 9931 belongs to the server this script started. Anyone with an account on this computer
can open the chat page (or, while the chat is off, listen on its port); nothing outside it can.

By Astra.
"""
import fcntl
import glob
import hashlib
import json
import os
import re
import select
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "astra-wisp")
SERVER = os.path.join(BASE, "llama.cpp", "b12600-vulkan", "llama-b12600", "llama-server")
GGUF_DEFAULT = os.path.join(BASE, "models", "gguf", "wisp-current.gguf")
MMPROJ = os.path.join(BASE, "models", "gguf", "mmproj-qwen3.6-35b-a3b-345d467-f16-20261210.gguf")
# The exact file the final test's vision check used with this llama-server build (unchanged since 2026-12-10 10:03,
# hashed 2026-12-11): any other bytes at MMPROJ, a damaged copy included, start the chat for text only.
MMPROJ_BYTES = 899283360
MMPROJ_SHA256 = "2963c3b5dd26c1aeaa856a26dd2f95f0d73a9600c059f43d45e403a078cea8b8"
IMAGE_MIN_TOKENS = 1024  # as in the final test's vision check
GPU_LOCK = os.path.join(BASE, "gpu-20261210.lock")
CONTROL_LOCK = os.path.join(BASE, "chat", "wisp-chat-control-20261210.lock")
LOG = os.path.join(BASE, "logs", "wisp-chat-server-20261210.log")
PORT = 9931
URL = f"http://127.0.0.1:{PORT}/"
# The chat page's starting settings (llama-server --ui-config). A browser with no saved settings for the page (on its
# first visit, or Tor Browser, which forgets them every time it closes) gives its new chats this System Message. A browser
# that saved settings of its own keeps them, and anyone can change the line under Settings > General > System Message.
# Astra, 2026-12-14: asked about itself, Wisp had made up how it works inside and ended on a dramatic sign-off.
SYSTEM_MESSAGE = ("Answer plainly. If you don't know how you work inside, say so instead of guessing. "
                  "Don't end with questions back to me or dramatic sign-offs.")
UI_CONFIG = json.dumps({"systemMessage": SYSTEM_MESSAGE}, separators=(",", ":"))
# Tokens: Qwen3.6's full trained length (2026-12-13: Astra's chat outgrew 65,536). Only the 10 full-attention layers keep
# a cache that grows with it, 2 KV heads of 256 numbers each, keys and values, in f16: 20 KiB a token, 5 GiB in all.
CONTEXT = 262144
HEADROOM_GIB = 16  # the context cache (5 GiB), compute buffers and the rest, on top of the GGUF and vision files' size
LOAD_TIMEOUT_S = 300
LOCK_BUSY = 75


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect is an error here, not something to follow


def health():
    """'ready' (HTTP 200), 'loading' (503), 'down' (nothing answers) or 'error' (anything else)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(URL + "health", timeout=3) as reply:
            return "ready" if reply.status == 200 else "error"
    except urllib.error.HTTPError as error:
        return "loading" if error.code == 503 else "error"
    except OSError:
        return "down"
    except Exception:
        return "error"


def _cmdline(pid):
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read().split(b"\0")


def server_pids():
    """This account's processes running this exact llama-server binary with --port PORT."""
    binary, uid, found = os.path.realpath(SERVER), os.getuid(), []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != uid or os.readlink(f"/proc/{entry}/exe") != binary:
                continue
            args = _cmdline(entry)
        except OSError:
            continue
        if any(a == b"--port" and b == str(PORT).encode() for a, b in zip(args, args[1:])):
            found.append(int(entry))
    return found


def _parent_pid(pid):
    with open(f"/proc/{pid}/stat", "rb") as f:
        return int(f.read().rsplit(b")", 1)[1].split()[1])  # the field after the state, past the (name)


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


def heretic_running():
    """True when any process runs Heretic: the headless wrapper, the MoE experiments' wrapper, or Heretic's own
    command."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            args = _cmdline(entry)
        except OSError:
            continue
        names = {os.path.basename(a) for a in args[:3]}
        if names & {b"heretic_headless.py", b"heretic-moe-experiments-20261210.py", b"heretic"}:
            return True
    return False


def mem_available_gib():
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    raise RuntimeError("MemAvailable is missing from /proc/meminfo")


def gtt_free_gib():
    """Free GTT on the amdgpu card with the most GTT: the system memory the GPU may map (where the model lives)."""
    cards = []
    for total_path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_total"):
        if not re.fullmatch(r"card\d+", total_path.split("/")[4]):
            continue
        with open(total_path) as f:
            total = int(f.read())
        with open(total_path.replace("gtt_total", "gtt_used")) as f:
            used = int(f.read())
        cards.append((total, total - used))
    if not cards:
        raise RuntimeError("no amdgpu GTT counters under /sys/class/drm")
    return max(cards)[1] / 1073741824


def log_tail(lines=8):
    try:
        with open(LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8192))
            return b"\n".join(f.read().splitlines()[-lines:]).decode("utf-8", "replace")
    except OSError as error:
        return f"(no log: {error})"


def server_command(gguf, mmproj):
    """What start() runs: llama-server under the GPU lock, with the chat page's starting settings (UI_CONFIG) and the
    vision file when there is one."""
    command = ["flock", "-n", "-E", str(LOCK_BUSY), GPU_LOCK, SERVER, "-m", gguf,
               "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "999", "-c", str(CONTEXT),
               "-np", "1", "--jinja", "--alias", "wisp", "--ui-config", UI_CONFIG]
    if mmproj:
        command += ["--mmproj", mmproj, "--image-min-tokens", str(IMAGE_MIN_TOKENS)]
    return command


def vision_file():
    """(size in bytes, None) when MMPROJ is the exact file the vision check used (MMPROJ_BYTES, MMPROJ_SHA256),
    else (None, why not).

    The file is opened once, then measured and hashed through that open file (under a second for 0.9 GB), so
    what is checked is one file; O_NONBLOCK keeps a pipe at that path from hanging the start. llama-server opens
    the path again later: if the file changes in between, the server stops while starting and start() says so."""
    try:
        fd = os.open(MMPROJ, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None, f"no vision file at {MMPROJ}"
    except OSError as error:
        return None, f"the vision file can't be opened ({error.strerror})"
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, "the vision file isn't a regular file"
        if info.st_size != MMPROJ_BYTES:
            return None, "the vision file isn't the one the vision check used (its size differs)"
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1 << 24):
            digest.update(chunk)
        if digest.hexdigest() != MMPROJ_SHA256:
            return None, "the vision file isn't the one the vision check used (its SHA-256 differs: damaged?)"
        return info.st_size, None
    except OSError as error:
        return None, f"the vision file can't be read ({error.strerror})"
    finally:
        os.close(fd)


def pictures(pids):
    """'pictures on' or 'text only' for the server holding the chat's port, read from its command line;
    'pictures unknown' when that one server can't be found or read."""
    listening, owners = listening_inodes(), []
    for pid in pids:
        try:
            if _socket_inodes(pid) & listening:
                owners.append(pid)
        except OSError:
            return "pictures unknown"
    if len(owners) != 1:
        return "pictures unknown"
    try:
        return "pictures on" if b"--mmproj" in _cmdline(owners[0]) else "text only"
    except OSError:
        return "pictures unknown"


def start(gguf, text_only=False):
    if not os.access(SERVER, os.X_OK):
        print(f"llama-server is missing: {SERVER}")
        return 1
    if not os.path.isfile(gguf):
        print(f"no GGUF at {gguf}")
        return 1
    if server_pids():
        print("already running")
        return status()
    if heretic_running():
        print("a Heretic run is going, so the chat isn't started; start it again after the run ends")
        return 1
    if listening_inodes():
        print(f"another program is listening on port {PORT}, so the chat isn't started")
        return 1
    if text_only:
        mmproj_size, no_pictures = None, "--text-only"
    else:
        mmproj_size, no_pictures = vision_file()
    mmproj = MMPROJ if mmproj_size is not None else None
    try:
        gguf_size = os.stat(gguf).st_size
    except OSError as error:
        print(f"can't read the GGUF at {gguf} ({error.strerror}); not starting")
        return 1
    need = (gguf_size + (mmproj_size or 0)) / 1073741824 + HEADROOM_GIB
    try:
        memory, gpu = mem_available_gib(), gtt_free_gib()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"can't read free memory ({error}); not starting")
        return 1
    if memory < need or gpu < need:
        print(f"the chat needs about {need:.0f} GiB; free now: {memory:.0f} GiB of memory, {gpu:.0f} GiB for the GPU")
        return 1
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "ab") as log:
        vision = f"vision file {mmproj}" if mmproj else f"text only ({no_pictures})"
        log.write(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')}: {os.path.realpath(gguf)}, {vision}\n".encode())
        log.flush()
        proc = subprocess.Popen(server_command(gguf, mmproj), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True)
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(1)
        code = proc.poll()
        if code == LOCK_BUSY:
            print("another program holds the GPU lock (a Heretic run?), so the chat isn't started; start it again once that ends")
            return LOCK_BUSY
        if code is not None:
            print(f"llama-server stopped while starting (exit {code}). The end of {LOG}:\n{log_tail()}")
            if mmproj:
                print("If the vision file is the cause, start the chat for text only: start --text-only")
            return 1
        # flock runs the server as its child; only that server's own listening socket may answer.
        mine = []
        for pid in server_pids():
            try:
                if _parent_pid(pid) == proc.pid:
                    mine.append(pid)
            except (OSError, ValueError, IndexError):
                pass
        if mine and port_held_by(mine) and health() == "ready" and proc.poll() is None and port_held_by(mine):
            print(f"ready: {URL} (" + ("pictures on" if mmproj else f"text only: {no_pictures}") + ")")
            return 0
    print(f"still loading after {LOAD_TIMEOUT_S} s; it keeps going. Check again with: status")
    return 3


def _wait_exit(pidfd, seconds):
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)  # a pidfd turns readable when its process exits
    return bool(poller.poll(seconds * 1000))


def stop():
    pids = server_pids()
    if not pids:
        print("not running")
        return 0
    failed = False
    for pid in pids:
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            # The pidfd pins this one process. Check it is still the chat server, then that the pinned process
            # is still alive: if so, the check above read this same process, so the signal can't hit another.
            if pid not in server_pids():
                continue
            try:
                signal.pidfd_send_signal(pidfd, 0)
            except ProcessLookupError:
                continue
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            if not _wait_exit(pidfd, 30):
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                if not _wait_exit(pidfd, 10):
                    failed = True
        except ProcessLookupError:
            pass  # it ended by itself in between
        finally:
            os.close(pidfd)
    if failed or server_pids():
        print("could not stop it")
        return 1
    print("stopped")
    return 0


def status():
    pids = server_pids()
    if not pids:
        print("not running")
        return 1
    shown = ", ".join(map(str, pids))
    # Only a health answer from the server's own listening socket counts: check before and after asking.
    if not port_held_by(pids):
        if listening_inodes():
            print(f"running (pid {shown}), but another program is listening on port {PORT}")
            return 1
        print(f"starting (pid {shown}): not listening on port {PORT} yet")
        return 3
    state = health()
    vision = pictures(pids)  # read before the last check below, so that check covers this read too
    if sorted(server_pids()) != sorted(pids) or not port_held_by(pids):
        print(f"running (pid {shown}), but port {PORT} changed hands while it was checked; not ready")
        return 1
    if state == "ready":
        print(f"ready (pid {shown}): {URL} ({vision})")
        return 0
    if state == "loading":
        print(f"loading (pid {shown})")
        return 3
    print(f"running (pid {shown}) but not answering properly at {URL}health ({state})")
    return 1


def main():
    args = sys.argv[1:]
    text_only = bool(args) and args[0] == "start" and "--text-only" in args[1:]
    if text_only:
        args = args[:1] + [a for a in args[1:] if a != "--text-only"]
    if not args or args[0] not in ("start", "stop", "status") or len(args) > (2 if args[0] == "start" else 1):
        print(__doc__.split("\n\n")[1])
        return 2
    if args[0] == "status":
        return status()
    os.makedirs(os.path.dirname(CONTROL_LOCK), exist_ok=True)
    control = os.open(CONTROL_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another start or stop is running")
        return 1
    return start(args[1] if len(args) > 1 else GGUF_DEFAULT, text_only) if args[0] == "start" else stop()


if __name__ == "__main__":
    sys.exit(main())
