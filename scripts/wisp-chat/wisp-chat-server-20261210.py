#!/usr/bin/env python3
"""Wisp's chat: llama.cpp's own chat server and chat page, on this computer only (http://127.0.0.1:9931/).

Usage: python3 wisp-chat-server-20261210.py start [--text-only] [GGUF] | stop | status | web-off | web-on

start   Starts llama-server in router mode with Wisp (GGUF) and its speech model (VOICE_NAME, which Llama
        Chat's microphone button uses for speech to text), and waits until both are loaded. GGUF defaults
        to the link wisp-current.gguf beside the GGUF files, so a newer Wisp only needs that link moved. Pictures
        work when the stock model's vision file (MMPROJ) is beside them too: Heretic leaves the vision
        part alone, so the stock file fits every Wisp copy (each passed the final test's vision check
        with it). Only that exact file is used, checked by its size and SHA-256: when it is missing,
        can't be read or has other bytes (a damaged copy, say), the chat starts for text only and says
        why; --text-only leaves it out on purpose. Speech to text works when the speech model's two files
        (VOICE_FILES) are there, checked the same way; when they are missing or differ, or free memory is
        short for them too, the chat starts without it and says why. It doesn't start while a Heretic run is going, while another program holds the
        GPU lock or port 9931, or when free memory or free GPU memory looks short; nothing retries
        later, so start it again then. Unless the web tools are switched off, it hands llama-server
        Wisp's two web tools (WEB_TOOLS: web_search and web_read_page, which Llama Chat asks Astra
        about before each call) and, once the model is ready, starts the search service (SEARCH).
        Once ready, it also starts the Look page (LOOK, http://127.0.0.1:9932/: the same chat in
        Astra's look, with her wisp behind it); the chat on port 9931 works without it.
stop    Stops this account's llama-server on port 9931 and the model servers it started, then the search
        service and the Look page, and nothing else.
status  Says whether the chat is ready and, once it is, whether pictures, speech to text and the web tools
        are on, and how the search service and the Look page are doing.
web-off Switches the web tools off at once: they refuse every call from then on, mid-chat included,
        the search service stops, and the chat's next start leaves them out, until web-on. Exit 1 when
        the switch is on but the search service didn't stop (it says how to stop it).
web-on  Switches them back on from the chat's next start (stop and start the chat to have them now).

Exit codes: 0 ready (for stop: stopped or not running), 1 failed or not running, 2 wrong arguments,
3 still loading, 75 another program holds the GPU lock.

Router mode: one llama-server (the router) answers on port 9931 and serves the chat page. It starts one llama-server
per model on a free port of 127.0.0.1 (each one's environment says LLAMA_SERVER_ROUTER_PORT=9931) and passes each
request to the model it names. The models come from a preset file this script writes at each start (PRESET). The
router's download address (NO_DOWNLOADS) has nothing behind it, so it can't download a model, and it deletes only
downloaded models (none). The router also offers, and loads on request, every model it finds in its own model folder
(CACHE), so the chat starts only while that folder is empty and is stopped again when the router offers a model the
preset didn't name; `status` says so too. The models' settings (SETTINGS) are written beside the preset for the night
shift, which restarts the chat as it was.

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
# The chat page's starting System Message, one of the page settings server_command() passes with --ui-config. A browser
# with no saved settings for the page (on its first visit, or Tor Browser, which forgets them every time it closes) gives
# its new chats this System Message. A browser that saved settings of its own keeps them, and anyone can change the line
# under Settings > General > System Message.
# Astra, 2026-12-14: asked about itself, Wisp had made up how it works inside and ended on a dramatic sign-off.
SYSTEM_MESSAGE = ("Answer plainly. If you don't know how you work inside, say so instead of guessing. "
                  "Don't end with questions back to me or dramatic sign-offs.")
# Tokens: Qwen3.6's full trained length (2026-12-13: Astra's chat outgrew 65,536). Only the 10 full-attention layers keep
# a cache that grows with it, 2 KV heads of 256 numbers each, keys and values, in f16: 20 KiB a token, 5 GiB in all.
CONTEXT = 262144
HEADROOM_GIB = 16  # the context cache (5 GiB), compute buffers and the rest, on top of the GGUF and vision files' size
LOAD_TIMEOUT_S = 300
LOCK_BUSY = 75
KIT = os.path.dirname(os.path.realpath(__file__))
WEB_TOOLS = os.path.join(KIT, "wisp-web-tools-mcp-20261212.py")  # an MCP server; llama-server runs it per call
SEARCH = os.path.join(KIT, "wisp-search-20261212.py")  # SearXNG on 127.0.0.1:8888, for web_search
LOOK = os.path.join(KIT, "wisp-look-proxy-20261212.py")  # the Look page on 127.0.0.1:9932
WEB_OFF = os.path.join(BASE, "chat", "web-tools-off-20261212")  # the off switch; the web tools look for it too
WEB_TOOLS_TIMEOUT_MS = 40000  # the web tools give up after 25 s; llama-server waits a little longer
# Speech to text: ggml-org's Qwen3-ASR-1.7B at Q8_0 and its audio file (Apache-2.0), downloaded on 2026-12-12 from
# huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF at commit 3b2c295 and checked against its SHA-256 values there.
VOICE_NAME = "wisp-voice-asr"  # "asr" puts it under Speech to text in Llama Chat; it sorts after "wisp", which the
                               # page then picks to chat with when nothing else says which model
VOICE_GGUF = os.path.join(BASE, "models", "gguf", "qwen3-asr-1.7b-3b2c295-q8_0-20261212.gguf")
VOICE_MMPROJ = os.path.join(BASE, "models", "gguf", "mmproj-qwen3-asr-1.7b-3b2c295-q8_0-20261212.gguf")
VOICE_FILES = ((VOICE_GGUF, 2165035232, "cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d"),
               (VOICE_MMPROJ, 355709376, "24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883"))
VOICE_CONTEXT = 16384  # tokens: about 15 minutes of speech (13 audio tokens a second, and its words)
VOICE_HEADROOM_GIB = 4  # its context cache (about 1.8 GiB) and compute buffers, on top of its two files
PRESET = os.path.join(BASE, "chat", "wisp-chat-models-20261212.ini")
SETTINGS = os.path.join(BASE, "chat", "wisp-chat-settings-20261212.json")
CACHE = os.path.join(BASE, "chat", "llama-cache-20261212")  # LLAMA_CACHE: must be empty (cache_problem)
NO_DOWNLOADS = "http://127.0.0.1:9/"  # MODEL_ENDPOINT: nothing listens on port 9, so every download fails at once
PLAIN_PATH = re.compile(r"/[A-Za-z0-9._/+-]+")  # what a model's path may hold in the preset file
LOADED = ("loaded", "sleeping")  # a router's states for a model that answers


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


def models_state():
    """{model name: (state, its llama-server's arguments)} from the router's model list, or None when it can't be
    read. The states are llama.cpp's (loaded, loading, unloaded, sleeping...), or "failed" when it failed to load."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(URL + "models", timeout=5) as reply:
            data = json.loads(reply.read(1 << 20))
        found = {}
        for model in data["data"]:
            state = model.get("status") or {}
            args = state.get("args") or []
            found[str(model["id"])] = ("failed" if state.get("failed") else str(state.get("value")),
                                       [str(a) for a in args] if isinstance(args, list) else [])
        return found
    except Exception:  # noqa: BLE001 - anything unreadable is "can't be read"
        return None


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


def model_server_pids():
    """This account's llama-servers that a router on PORT started, one per model, including any a router left behind:
    their environment says LLAMA_SERVER_ROUTER_PORT=PORT."""
    binary, uid, found = os.path.realpath(SERVER), os.getuid(), []
    marker = f"LLAMA_SERVER_ROUTER_PORT={PORT}".encode()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != uid or os.readlink(f"/proc/{entry}/exe") != binary:
                continue
            with open(f"/proc/{entry}/environ", "rb") as f:
                environment = f.read().split(b"\0")
        except OSError:
            continue
        if marker in environment:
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


def server_command(web=False, voice=False):
    """What start() runs: llama-server in router mode under the GPU lock, with the models of PRESET; Llama Chat's
    defaults for this chat (the starting System Message, SYSTEM_MESSAGE; no model manager or model discovery; and the
    speech model for the microphone when voice is true); and the web tools when web is true. llama-server starts the
    web tools' program itself, as this account, for each use. Each model's llama-server takes this command line too,
    minus the router's own options."""
    ui = {"systemMessage": SYSTEM_MESSAGE, "showModelsManager": False, "enableDiscoverModels": False}
    if voice:
        ui["voiceTranscriptionModel"] = VOICE_NAME
    command = ["flock", "-n", "-E", str(LOCK_BUSY), GPU_LOCK, SERVER, "--models-preset", PRESET,
               "--models-max", "2", "--host", "127.0.0.1", "--port", str(PORT), "--cors-origins", "localhost",
               "--ui-config", json.dumps(ui, separators=(",", ":"))]
    if web:
        servers = {"mcpServers": {"web": {"command": sys.executable, "args": ["-I", WEB_TOOLS],
                                          "timeout_ms": WEB_TOOLS_TIMEOUT_MS}}}
        command += ["--mcp-servers-json", json.dumps(servers, separators=(",", ":"))]
    return command


def preset_text(gguf, mmproj, voice):
    """The preset file: Wisp, with its vision file when mmproj is set, and the speech model when voice is true. Both
    load as the router starts. Every path must match PLAIN_PATH (ValueError otherwise)."""
    for path in (gguf, mmproj) + ((VOICE_GGUF, VOICE_MMPROJ) if voice else ()):
        if path is not None and not PLAIN_PATH.fullmatch(path):
            raise ValueError(f"a path the preset file can't hold: {path}")
    lines = ["version = 1", "", "[*]", "n-gpu-layers = 999", "parallel = 1", "jinja = true", "",
             "[wisp]", f"model = {gguf}", f"ctx-size = {CONTEXT}"]
    if mmproj:
        lines += [f"mmproj = {mmproj}", f"image-min-tokens = {IMAGE_MIN_TOKENS}"]
    lines.append("load-on-startup = true")
    if voice:
        lines += ["", f"[{VOICE_NAME}]", f"model = {VOICE_GGUF}", f"mmproj = {VOICE_MMPROJ}",
                  f"ctx-size = {VOICE_CONTEXT}", "load-on-startup = true"]
    return "\n".join(lines) + "\n"


def server_env():
    """The router's environment, which each model's llama-server inherits: this account's, minus llama.cpp's own
    settings variables (only this script's command line and preset set up the chat) and Hugging Face tokens, with
    the empty model folder and the download address that has nothing behind it."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_") and key not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(LLAMA_CACHE=CACHE, MODEL_ENDPOINT=NO_DOWNLOADS, HF_ENDPOINT=NO_DOWNLOADS)
    return env


def write_private(path, text):
    """Writes text to path for this account only (mode 0600), in one step: a reader sees the old file or the new."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = f"{path}.{os.getpid()}.tmp"
    try:
        os.unlink(temp)
    except FileNotFoundError:
        pass
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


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


def exact_file(path, size, sha256, what, which):
    """(size in bytes, None) when path is a regular file of exactly that size and SHA-256, else (None, why not). what
    names the file ("vision file"), which the one expected ("the one the vision check used").

    The file is opened once, then measured and hashed through that open file (under a second a GB), so what is
    checked is one file; O_NONBLOCK keeps a pipe at that path from hanging the start. llama-server opens the path
    again later: if the file changes in between, its model fails to load and start() says so."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None, f"no {what} at {path}"
    except OSError as error:
        return None, f"the {what} can't be opened ({error.strerror})"
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, f"the {what} isn't a regular file"
        if info.st_size != size:
            return None, f"the {what} isn't {which} (its size differs)"
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1 << 24):
            digest.update(chunk)
        if digest.hexdigest() != sha256:
            return None, f"the {what} isn't {which} (its SHA-256 differs: damaged?)"
        return info.st_size, None
    except OSError as error:
        return None, f"the {what} can't be read ({error.strerror})"
    finally:
        os.close(fd)


def vision_file():
    """(size in bytes, None) when MMPROJ is the exact file the vision check used (MMPROJ_BYTES, MMPROJ_SHA256), else
    (None, why not)."""
    return exact_file(MMPROJ, MMPROJ_BYTES, MMPROJ_SHA256, "vision file", "the one the vision check used")


def voice_files():
    """(their size in bytes, None) when both of the speech model's files are the exact ones downloaded (VOICE_FILES),
    else (None, why not)."""
    total = 0
    for path, size, sha256 in VOICE_FILES:
        got, why = exact_file(path, size, sha256, "speech model file", "the one downloaded on 2026-12-12")
        if got is None:
            return None, why
        total += got
    return total, None


def router_args(pids):
    """The command line of the one server among pids holding the chat's port, or None when there isn't exactly one
    or it can't be read."""
    listening, owners = listening_inodes(), []
    for pid in pids:
        try:
            if _socket_inodes(pid) & listening:
                owners.append(pid)
        except OSError:
            return None
    if len(owners) != 1:
        return None
    try:
        return _cmdline(owners[0])
    except OSError:
        return None


def describe(models, args):
    """'pictures on' or 'text only', then speech to text's state and the web tools', from the router's model list,
    its command line and the off switch."""
    wisp = models.get("wisp", ("missing", []))
    voice = models.get(VOICE_NAME)
    if voice is None:
        speech = "speech to text off"
    elif voice[0] in LOADED:
        speech = "speech to text on"
    elif voice[0] == "unloaded":
        speech = "speech to text on (its model loads when it's used)"
    elif voice[0] == "failed":
        speech = f"speech to text off (its model didn't load; {LOG} says why)"
    else:
        speech = f"speech to text {voice[0]}"
    web = b"--mcp-servers-json" in args and not os.path.lexists(WEB_OFF)
    return ", ".join(["pictures on" if "--mmproj" in wisp[1] else "text only", speech,
                      "web tools on" if web else "web tools off"])


def _ready(models, mmproj, no_pictures, voice, no_voice, web, no_web):
    """Says the chat is ready and how, then starts the search service (with the web tools) and the Look page."""
    state = models.get(VOICE_NAME, ("missing", []))[0]
    if not voice:
        speech = f"speech to text off: {no_voice}"
    elif state in LOADED:
        speech = "speech to text on"
    elif state == "failed":
        speech = f"speech to text off: its model didn't load (the end of {LOG} says why)"
    else:
        speech = "speech to text still loading"
    print(f"ready: {URL} (" + ("pictures on" if mmproj else f"text only: {no_pictures}") + f", {speech}, "
          + ("web tools on" if web else f"web tools off: {no_web}") + ")")
    if web and web_wanted()[0]:  # looked at again: web-off may have run while the models loaded
        code, said = helper(SEARCH, "start")
        print(said if code == 0 else f"web search is off for now: {said}")
    code, said = helper(LOOK, "start")
    print(said if code == 0 else f"no Look page for now (the chat works without it): {said}")
    return 0


def cache_problem():
    """What keeps the chat from starting because of its model folder (CACHE, the router's LLAMA_CACHE), or None when
    that is an empty folder of its own (made if missing). The router offers every model it finds there next to the
    preset's, and loads any of them on request (llama.cpp b12600, server-models.cpp load_models), so the chat starts
    only while the folder holds nothing at all. Nothing fills it while the chat runs: downloads are closed
    (NO_DOWNLOADS) and the Look page refuses them."""
    if os.path.islink(CACHE):
        return f"the chat's model folder {CACHE} is a link to another folder, so the chat isn't started"
    try:
        os.makedirs(CACHE, mode=0o700, exist_ok=True)
        with os.scandir(CACHE) as entries:
            count = sum(1 for _ in entries)
    except OSError as error:
        return f"the chat's model folder {CACHE} can't be read ({error.strerror or error}), so the chat isn't started"
    if count:
        return (f"the chat's model folder {CACHE} isn't empty ({count} item{'' if count == 1 else 's'}), so the chat "
                "isn't started: it would offer every model in it. Move what is there somewhere else, then start")
    return None


def _not_ours(models, voice):
    """The model names in a router's model list the preset didn't give it, shown safely ("" when there are none)."""
    extra = sorted(set(models) - ({"wisp", VOICE_NAME} if voice else {"wisp"}))
    shown = ", ".join(ascii(name)[:80] for name in extra[:3])
    return shown + (f" and {len(extra) - 3} more" if len(extra) > 3 else "")


def _look(proc):
    """The router's model list, read now, when the router proc started is running, alone holds the chat's port and
    is healthy, and still holds the port once the list is read; else None."""
    if proc.poll() is not None:
        return None
    mine = []  # flock runs the router as its child; only that router's own listening socket may answer
    for pid in server_pids():
        try:
            if _parent_pid(pid) == proc.pid:
                mine.append(pid)
        except (OSError, ValueError, IndexError):
            pass
    if not (mine and port_held_by(mine) and health() == "ready"):
        return None
    found = models_state()
    if found is None or proc.poll() is not None or not port_held_by(mine):
        return None
    return found


def start(gguf, text_only=False):
    if not os.access(SERVER, os.X_OK):
        print(f"llama-server is missing: {SERVER}")
        return 1
    if not os.path.isfile(gguf):
        print(f"no GGUF at {gguf}")
        return 1
    gguf = os.path.abspath(gguf)
    if not PLAIN_PATH.fullmatch(gguf):
        print(f"the GGUF's path holds characters the preset file can't take: {gguf}")
        return 1
    if server_pids():
        print("already running")
        return status()
    if model_server_pids():
        print("a model server an earlier chat started is still running (stop ends it), so the chat isn't started")
        return 1
    if heretic_running():
        print("a Heretic run is going, so the chat isn't started; start it again after the run ends")
        return 1
    if listening_inodes():
        print(f"another program is listening on port {PORT}, so the chat isn't started")
        return 1
    problem = cache_problem()
    if problem:
        print(problem)
        return 1
    if text_only:
        mmproj_size, no_pictures = None, "--text-only"
    else:
        mmproj_size, no_pictures = vision_file()
    mmproj = MMPROJ if mmproj_size is not None else None
    voice_size, no_voice = voice_files()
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
    if voice_size is not None:
        more = voice_size / 1073741824 + VOICE_HEADROOM_GIB
        if memory < need + more or gpu < need + more:
            voice_size, no_voice = None, f"free memory is short for it too (it needs about {more:.0f} GiB more)"
    voice = voice_size is not None
    try:
        write_private(PRESET, preset_text(gguf, mmproj, voice))
        write_private(SETTINGS, json.dumps({"gguf": gguf, "text_only": mmproj is None, "voice": voice,
                                            "written": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    except (OSError, ValueError) as error:
        print(f"can't write the chat's model list ({error}); not starting")
        return 1
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "ab") as log:
        vision = f"vision file {mmproj}" if mmproj else f"text only ({no_pictures})"
        speech = "speech to text on" if voice else f"speech to text off ({no_voice})"
        tools = "web tools on" if web else f"web tools off ({no_web})"
        log.write(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')}: {os.path.realpath(gguf)}, {vision}, {speech}, "
                  f"{tools}\n".encode())
        log.flush()
        proc = subprocess.Popen(server_command(web, voice), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True, env=server_env())
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while True:
        time.sleep(1)
        last = time.monotonic() >= deadline  # the last look: Wisp loaded is enough then (speech takes longer)
        code = proc.poll()
        if code == LOCK_BUSY:
            print("another program holds the GPU lock (a Heretic run?), so the chat isn't started; start it again once that ends")
            return LOCK_BUSY
        if code is not None:
            print(f"llama-server stopped while starting (exit {code}). The end of {LOG}:\n{log_tail()}")
            return 1
        models = _look(proc)  # every look is a fresh one: an earlier answer may be out of date
        if models is not None:
            extra = _not_ours(models, voice)
            if extra:
                print(f"the chat offers models it wasn't given ({extra}), so it is stopped again. Move what is in "
                      f"{CACHE} somewhere else, then start")
                stop_chat()
                return 1
            wisp = models.get("wisp", ("missing", []))[0]
            if wisp == "failed":
                print(f"Wisp's model didn't load. The end of {LOG}:\n{log_tail()}")
                if mmproj:
                    print("If the vision file is the cause, start the chat for text only: start --text-only")
                stop_chat()
                return 1
            speech = models.get(VOICE_NAME, ("missing", []))[0] if voice else "off"
            if wisp in LOADED and (last or speech not in ("loading", "unloaded")):
                return _ready(models, mmproj, no_pictures, voice, no_voice, web, no_web)
        if last:
            print(f"still loading after {LOAD_TIMEOUT_S} s; it keeps going. Check again with: status")
            return 3


def _wait_exit(pidfd, seconds):
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)  # a pidfd turns readable when its process exits
    return bool(poller.poll(seconds * 1000))


def _end(pid, still_it, grace):
    """SIGTERM to pid while still_it(pid) says it is the process meant, SIGKILL after grace seconds; True once it is
    gone (or already was), False when even SIGKILL didn't end it within 10 s."""
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        return True
    try:
        # The pidfd pins this one process. Check it is still the one meant, then that the pinned process is still
        # alive: if so, the check read this same process, so the signal can't hit another.
        if not still_it(pid):
            return True
        signal.pidfd_send_signal(pidfd, 0)
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        if _wait_exit(pidfd, grace):
            return True
        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
        return _wait_exit(pidfd, 10)
    except ProcessLookupError:
        return True  # it ended by itself in between
    finally:
        os.close(pidfd)


def stop():
    code = stop_chat()
    for script in (SEARCH, LOOK):  # neither changes the chat's exit code
        if os.path.isfile(script):
            print(helper(script, "stop")[1])
    return code


def stop_chat():
    routers, models = server_pids(), model_server_pids()
    if not routers and not models:
        print("not running")
        return 0
    failed = False
    for pid in routers:
        failed |= not _end(pid, lambda p: p in server_pids(), 30)
    for pid in model_server_pids():  # the router ends its model servers as it stops; any it left go now
        failed |= not _end(pid, lambda p: p in model_server_pids(), 10)
    if failed or server_pids() or model_server_pids():
        print("could not stop it")
        return 1
    print("stopped")
    return 0


def status():
    pids = server_pids()
    if not pids:
        left = model_server_pids()
        print("not running" + (f" (model servers an earlier chat started still run, pid {', '.join(map(str, left))}:"
                               " stop ends them)" if left else ""))
        return 1
    shown = ", ".join(map(str, pids))
    # Only answers from the router's own listening socket count: check before and after asking.
    if not port_held_by(pids):
        if listening_inodes():
            print(f"running (pid {shown}), but another program is listening on port {PORT}")
            return 1
        print(f"starting (pid {shown}): not listening on port {PORT} yet")
        return 3
    state = health()
    models = models_state() if state == "ready" else None
    args = router_args(pids)  # read before the last check below, so that check covers these reads too
    if sorted(server_pids()) != sorted(pids) or not port_held_by(pids):
        print(f"running (pid {shown}), but port {PORT} changed hands while it was checked; not ready")
        return 1
    if state == "loading":
        print(f"loading (pid {shown})")
        return 3
    if state != "ready":
        print(f"running (pid {shown}) but not answering properly at {URL}health ({state})")
        return 1
    if models is None or args is None:
        print(f"running (pid {shown}) but its model list can't be read at {URL}models")
        return 1
    extra = _not_ours(models, voice=True)
    if extra:
        print(f"running (pid {shown}), but it offers models the chat didn't give it ({extra}): stop it, move what is"
              f" in {CACHE} somewhere else, then start")
        return 1
    wisp = models.get("wisp", ("missing", []))[0]
    if wisp == "loading":
        print(f"loading (pid {shown})")
        return 3
    if wisp == "failed":
        print(f"running (pid {shown}), but Wisp's model failed to load (the end of {LOG} says why); stop, then start")
        return 1
    if wisp not in LOADED + ("unloaded",):
        print(f"running (pid {shown}), but Wisp isn't ready in its model list ({wisp})")
        return 1
    notes = (["Wisp loads again at its next message"] if wisp == "unloaded" else []) + [describe(models, args)]
    print(f"ready (pid {shown}): {URL} ({'; '.join(notes)})")
    if b"--mcp-servers-json" in args and not os.path.lexists(WEB_OFF):
        print(helper(SEARCH, "status")[1])
    print(helper(LOOK, "status")[1])
    return 0


def web_off():
    """The off switch: the web tools refuse every call from now on (they look for WEB_OFF at each call), and the
    search service stops. Lasts until web_on()."""
    os.makedirs(os.path.dirname(WEB_OFF), exist_ok=True)
    try:
        os.close(os.open(WEB_OFF, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        pass
    print("web tools switched off: they refuse every call from now on, mid-chat included, until web-on")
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
        print("web tools were already on")
        return 0
    print("web tools switched on: they come back at the chat's next start (stop and start it to have them now)")
    return 0


def main():
    args = sys.argv[1:]
    text_only = bool(args) and args[0] == "start" and "--text-only" in args[1:]
    if text_only:
        args = args[:1] + [a for a in args[1:] if a != "--text-only"]
    commands = ("start", "stop", "status", "web-off", "web-on")
    if not args or args[0] not in commands or len(args) > (2 if args[0] == "start" else 1):
        print(__doc__.split("\n\n")[1])
        return 2
    if args[0] == "status":
        return status()
    if args[0] == "web-off":
        return web_off()  # never waits for the control lock: switching off works even while a start runs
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
