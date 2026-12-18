#!/usr/bin/env python3
"""Wisp's chat: llama.cpp's own chat server and chat page, on this computer only (http://127.0.0.1:9931/).

Usage: python3 wisp-chat-server-20261210.py start [--text-only] [GGUF] | stop | status | web-off | web-on |
       serpapi-key

start   Starts llama-server for GGUF and waits until the model is loaded. GGUF defaults to the link
        wisp-current.gguf beside the GGUF files, so a newer Wisp only needs that link moved. Pictures
        work when the stock model's vision file (MMPROJ) is beside them too: Heretic leaves the vision
        part alone, so the stock file fits every Wisp copy (each passed the final test's vision check
        with it). Only that exact file is used, checked by its size and SHA-256: when it is missing,
        can't be read or has other bytes (a damaged copy, say), the chat starts for text only and says
        why; --text-only leaves it out on purpose. It doesn't start while a Heretic run is going, while another program holds the
        GPU lock or port 9931, or when free memory or free GPU memory looks short; nothing retries
        later, so start it again then. Unless the web tools are switched off, it hands llama-server
        Wisp's web tools (WEB_TOOLS: web_search, web_image_search, web_read_page, web_view_image,
        web_reverse_image_search and web_download) and rea tools (REA_TOOLS: rea_inbox and rea_look,
        which look inside downloads without running them), which Llama Chat asks Astra about before
        each call, and, once the model is ready, starts the search service (SEARCH).
        Once ready, it also starts the Look page (LOOK, http://127.0.0.1:9932/: the same chat in
        Astra's look, with her wisp behind it); the chat on port 9931 works without it.
stop    Stops this account's llama-server on port 9931, then the search service and the Look page, and
        nothing else.
status  Says whether the chat is ready and, once it is, whether pictures and the web tools are on, and
        how the search service and the Look page are doing.
web-off Switches Wisp's tools off at once, the web tools and the rea tools: they refuse every call from
        then on, mid-chat included, the search service stops, and the chat's next start leaves them out,
        until web-on. Exit 1 when the switch is on but the search service didn't stop (it says how to
        stop it).
web-on  Switches them back on from the chat's next start (stop and start the chat to have them now).
serpapi-key  Asks for Astra's SerpApi key without showing it (run it over ssh -t, or at the mini PC)
        and saves it for web_reverse_image_search in SERPAPI_KEY_FILE, readable by this account alone,
        in place of any key before it. It never prints the key. Deleting that file turns reverse
        picture search off again.

Exit codes: 0 ready (for stop: stopped or not running), 1 failed or not running, 2 wrong arguments,
3 still loading, 75 another program holds the GPU lock.

The chat and Heretic never hold the GPU's memory at the same time: both start under `flock -n` on the same
lock file (GPU_LOCK; the README's run commands use it too). A run started without the lock is caught by the
process check instead, but only at the chat's start. The chat counts as ready only while every socket
listening on port 9931 belongs to the server this script started. Anyone with an account on this computer
can open the chat page (or, while the chat is off, listen on its port); nothing outside it can, and pages from
other websites can't use it: the server always runs with --cors-origins localhost (llama.cpp's own default
lets any website a browser on this computer has open use it).

By Astra.
"""
import fcntl
import getpass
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
import tempfile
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
KIT = os.path.dirname(os.path.realpath(__file__))
WEB_TOOLS = os.path.join(KIT, "wisp-web-tools-mcp-20261212.py")  # an MCP server, kept running by llama-server
REA_TOOLS = os.path.join(KIT, "wisp-rea-tools-mcp-20261218.py")  # the same, for looking inside downloads
SEARCH = os.path.join(KIT, "wisp-search-20261212.py")  # SearXNG on 127.0.0.1:8888, for web_search
LOOK = os.path.join(KIT, "wisp-look-proxy-20261212.py")  # the Look page on 127.0.0.1:9932
WEB_OFF = os.path.join(BASE, "chat", "web-tools-off-20261212")  # the off switch; the web tools look for it too
WEB_TOOLS_TIMEOUT_MS = 40000  # the tools give up after 36 s at most; llama-server waits a little longer
SERPAPI_KEY_FILE = os.path.join(BASE, "chat", "keys", "wisp-serpapi-api-key-20261218.txt")  # the web tools read it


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


def server_command(gguf, mmproj, web=False):
    """What start() runs: llama-server under the GPU lock, with the chat page's starting settings (UI_CONFIG), the
    vision file when there is one, and the web tools (and the rea tools, when their program is there) when web is
    true; without a vision file the web tools leave out view_image, whose pictures the model couldn't take.
    llama-server starts the tools' programs itself, as this account, and keeps them running between calls."""
    command = ["flock", "-n", "-E", str(LOCK_BUSY), GPU_LOCK, SERVER, "-m", gguf,
               "--host", "127.0.0.1", "--port", str(PORT), "--cors-origins", "localhost",
               "-ngl", "999", "-c", str(CONTEXT), "-np", "1", "--jinja", "--alias", "wisp", "--ui-config", UI_CONFIG]
    if mmproj:
        command += ["--mmproj", mmproj, "--image-min-tokens", str(IMAGE_MIN_TOKENS)]
    if web:
        web_args = ["-I", WEB_TOOLS] + ([] if mmproj else ["--text-only"])  # no picture reader: no view_image
        servers = {"web": {"command": sys.executable, "args": web_args, "timeout_ms": WEB_TOOLS_TIMEOUT_MS}}
        if os.path.isfile(REA_TOOLS):
            servers["rea"] = {"command": sys.executable, "args": ["-I", REA_TOOLS], "timeout_ms": WEB_TOOLS_TIMEOUT_MS}
        command += ["--mcp-servers-json", json.dumps({"mcpServers": servers}, separators=(",", ":"))]
    return command


def web_wanted():
    """(True, None) when the chat should start with the web tools, else (False, why not)."""
    if os.path.lexists(WEB_OFF):
        return False, "switched off (web-on turns them on)"
    if not os.path.isfile(WEB_TOOLS):
        return False, f"their program is missing: {WEB_TOOLS}"
    return True, None


def helper(script, action):
    """Runs a helper's own script (SEARCH or LOOK) with start, stop or status: its exit code and its last line, or
    (None, why) when it can't run. Never fatal for the chat."""
    name = os.path.basename(script)
    if not os.path.isfile(script):
        return None, f"{name} is missing"
    try:
        done = subprocess.run([sys.executable, "-I", script, action], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=150)  # a stop may wait ~105 s for a start
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"{name} {action} didn't finish ({type(error).__name__})"
    lines = (done.stdout + done.stderr).strip().splitlines()
    return done.returncode, (lines[-1] if lines else f"{name} {action}: exit {done.returncode}")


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
    """'pictures on' or 'text only', then 'web tools on' or 'web tools off', for the server holding the chat's port,
    read from its command line (and the off switch); 'pictures unknown' when that one server can't be found or
    read."""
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
        args = _cmdline(owners[0])
    except OSError:
        return "pictures unknown"
    web = "web tools on" if b"--mcp-servers-json" in args and not os.path.lexists(WEB_OFF) else "web tools off"
    return ("pictures on" if b"--mmproj" in args else "text only") + ", " + web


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
    web, no_web = web_wanted()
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
        tools = "web tools on" if web else f"web tools off ({no_web})"
        log.write(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')}: {os.path.realpath(gguf)}, {vision}, {tools}\n"
                  .encode())
        log.flush()
        proc = subprocess.Popen(server_command(gguf, mmproj, web), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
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
            print(f"ready: {URL} (" + ("pictures on" if mmproj else f"text only: {no_pictures}") + ", "
                  + ("web tools on" if web else f"web tools off: {no_web}") + ")")
            if web and web_wanted()[0]:  # looked at again: web-off may have run while the model loaded
                code, said = helper(SEARCH, "start")
                print(said if code == 0 else f"web search is off for now: {said}")
            code, said = helper(LOOK, "start")
            print(said if code == 0 else f"no Look page for now (the chat works without it): {said}")
            return 0
    print(f"still loading after {LOAD_TIMEOUT_S} s; it keeps going. Check again with: status")
    return 3


def _wait_exit(pidfd, seconds):
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)  # a pidfd turns readable when its process exits
    return bool(poller.poll(seconds * 1000))


def stop():
    code = stop_chat()
    for script in (SEARCH, LOOK):  # neither changes the chat's exit code
        if os.path.isfile(script):
            print(helper(script, "stop")[1])
    return code


def stop_chat():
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
        if vision.endswith("web tools on"):
            print(helper(SEARCH, "status")[1])
        print(helper(LOOK, "status")[1])
        return 0
    if state == "loading":
        print(f"loading (pid {shown})")
        return 3
    print(f"running (pid {shown}) but not answering properly at {URL}health ({state})")
    return 1


def web_off():
    """The off switch: the web tools refuse every call from now on (they look for WEB_OFF at each call), and the
    search service stops. Lasts until web_on()."""
    os.makedirs(os.path.dirname(WEB_OFF), exist_ok=True)
    try:
        os.close(os.open(WEB_OFF, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        pass
    print("web and rea tools switched off: they refuse every call from now on, mid-chat included, until web-on")
    if os.path.isfile(SEARCH):
        code, said = helper(SEARCH, "stop")
        print(said)
        if code != 0:
            print(f"the search service may still be running; stop it with: python3 -I {SEARCH} stop")
            return 1
    return 0


def web_on():
    try:
        os.unlink(WEB_OFF)
    except FileNotFoundError:
        print("web and rea tools were already on")
        return 0
    print("web and rea tools switched on: they come back at the chat's next start (stop and start it to have them "
          "now)")
    return 0


def serpapi_key():
    """Saves Astra's SerpApi key for web_reverse_image_search (see serpapi-key at the top). Never prints it."""
    try:
        key = getpass.getpass("SerpApi key (it isn't shown as you paste it, then press Enter): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nno key given; nothing changed")
        return 1
    if not re.fullmatch(r"[A-Za-z0-9]{16,128}", key):
        print("that doesn't look like a SerpApi key (16 to 128 letters and digits); nothing changed")
        return 1
    folder = os.path.dirname(SERPAPI_KEY_FILE)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    fd, temp = tempfile.mkstemp(prefix=".serpapi-key-", dir=folder)  # made readable by this account alone
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(key + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, SERPAPI_KEY_FILE)
    except BaseException:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise
    print(f"saved in {SERPAPI_KEY_FILE} (this account alone can read it): web_reverse_image_search uses it from "
          "its next call")
    return 0


def main():
    args = sys.argv[1:]
    text_only = bool(args) and args[0] == "start" and "--text-only" in args[1:]
    if text_only:
        args = args[:1] + [a for a in args[1:] if a != "--text-only"]
    commands = ("start", "stop", "status", "web-off", "web-on", "serpapi-key")
    if not args or args[0] not in commands or len(args) > (2 if args[0] == "start" else 1):
        print(__doc__.split("\n\n")[1])
        return 2
    if args[0] == "status":
        return status()
    if args[0] == "web-off":
        return web_off()  # never waits for the control lock: switching off works even while a start runs
    if args[0] == "serpapi-key":
        return serpapi_key()
    os.makedirs(os.path.dirname(CONTROL_LOCK), exist_ok=True)
    control = os.open(CONTROL_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another start or stop is running")
        return 1
    if args[0] == "web-on":
        return web_on()
    return start(args[1] if len(args) > 1 else GGUF_DEFAULT, text_only) if args[0] == "start" else stop()


if __name__ == "__main__":
    sys.exit(main())
