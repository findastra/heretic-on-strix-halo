#!/usr/bin/env python3
"""Opens Wisp's chat on Astra's Windows PC, in her own browser, or says why it can't. Her "wisp-chat" desktop
shortcut runs this with pythonw, so no console window opens.

Wisp's chat runs on the mini PC (127.0.0.1:9931 there). This brings it here in three steps, and each step runs only
when its part isn't already running:
1. An SSH tunnel from 127.0.0.1:19931 on this PC to the chat on the mini PC, signed in with the mini PC key.
2. The Look page (wisp-look-proxy-20261212.py, beside this file) at 127.0.0.1:9932, in front of the tunnel.
3. The page, opened in the default browser. Chats are kept by that browser, so they survive restarts.

Both programs listen on 127.0.0.1 only, and they keep running after this exits and after Claude closes. They stop
when the PC restarts, or with `stop`. They never start with Windows (Startup Star owns startup): after a restart,
the shortcut starts them again.

Usage (the shortcut runs pythonw; run it with python to see the output):
  open [--no-browser]   (the default) start what isn't running, then open the page
  status                say what answers
  stop                  stop the tunnel and the Look page that this started, by the process ids it kept
  install --mini-pc USER@HOST --key PATH
                        copy this file and the Look page's files into the install folder, write the settings,
                        and make the desktop shortcut. Run it from the repo. Later installs keep the settings.

The install folder is %USERPROFILE%/Documents/Astra's PetOS Data/heretic-on-strix-halo/wisp-chat-windows. It holds
the copied files, settings.json (the mini PC's sign-in, kept only on this PC and never in the repo), the shortcut's
icon (made from Astra Wisp's art in the hub), processes.json and logs/. WISP_CHAT_WINDOWS_HOME moves it (tests).

Exit codes: 0 done (for status: everything answers), 1 failed or not ready, 2 wrong arguments.
By Astra.
"""
import argparse
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time

TUNNEL_PORT = 19931  # this PC's end of the tunnel
CHAT_PORT = 9931  # Wisp's chat on the mini PC (on its own 127.0.0.1)
LOOK_PORT = 9932
LOOK_URL = f"http://127.0.0.1:{LOOK_PORT}/"
HERE = pathlib.Path(__file__).resolve().parent
PROXY = HERE / "wisp-look-proxy-20261212.py"
LOOK_FILES = ("wisp-look-proxy-20261212.py", "wisp-look-20261212.css", "wisp-look-20261212.js",
              "wisp-look-background-20261213.png")
SHORTCUT_NAME = "wisp-chat-20261214.lnk"
ICON_NAME = "wisp-chat-20261214.ico"
HUB_ART = ("Documents", "Astra's PetOS", "astras-pet-os", "art", "latest", "desktop-art", "astra-wisp", "idle.png")

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000

MESSAGES = {
    "loading": "Wisp is waking up (loading into memory). Try again in a minute.",
    "down": "Wisp's chat isn't running on the mini PC right now. It is started by hand, and never while the mini PC "
            "is making a new version of Wisp. Ask Claude to start it.",
    "error": "Wisp's chat answered with an error. Ask Claude to look at it.",
    "not-installed": "The Wisp shortcut isn't set up yet (no settings.json). Ask Claude to install it.",
    "no-key": "The mini PC key isn't on this PC, so the tunnel can't start:\n{key}",
    "no-ssh": "No SSH program was found (Windows' own OpenSSH, or Git's).",
    "unreachable": "This PC can't reach the mini PC. Check that it is on and that this PC is on the home network.\n\n"
                   "Details: {log}",
    "look-failed": "The Look page didn't start.\n\nDetails: {log}",
}


def home():
    """The install folder: settings, process ids and logs live here."""
    override = os.environ.get("WISP_CHAT_WINDOWS_HOME")
    if override:
        return pathlib.Path(override)
    return pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))).joinpath(
        "Documents", "Astra's PetOS Data", "heretic-on-strix-halo", "wisp-chat-windows")


def load_settings():
    """{"mini_pc": "user@host", "key": "path"} from settings.json, or None when it isn't installed."""
    try:
        data = json.loads((home() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("mini_pc") or not data.get("key"):
        return None
    key = str(data["key"]).replace("%USERPROFILE%", os.environ.get("USERPROFILE", "%USERPROFILE%"))
    return {"mini_pc": str(data["mini_pc"]), "key": os.path.expandvars(key)}


def ssh_program():
    """Windows' own OpenSSH first, then Git's; None when neither is there."""
    candidates = [pathlib.Path(os.environ.get("SystemRoot", "C:/Windows"), "System32", "OpenSSH", "ssh.exe"),
                  pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files"), "Git", "usr", "bin", "ssh.exe")]
    found = shutil.which("ssh")
    if found:
        candidates.append(pathlib.Path(found))
    return next((str(c) for c in candidates if c.is_file()), None)


def tunnel_command(ssh, settings):
    """The tunnel: both ends on 127.0.0.1, the given key only, and no questions (a changed host key is refused)."""
    return [ssh, "-N", "-T", "-i", settings["key"],
            "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
            "-L", f"127.0.0.1:{TUNNEL_PORT}:127.0.0.1:{CHAT_PORT}", settings["mini_pc"]]


def look_command(python):
    return [python, "-I", str(PROXY), "serve", "--port", str(LOOK_PORT), "--upstream", f"127.0.0.1:{TUNNEL_PORT}"]


def console_python():
    """python.exe beside the running interpreter: the Look page logs to stderr, which pythonw doesn't have."""
    exe = pathlib.Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def port_open(port, timeout=0.5):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def get(port, path, timeout=4):
    """(status, body) from 127.0.0.1:port, or None when nothing answers."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        reply = conn.getresponse()
        return reply.status, reply.read(2048)
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def chat_state():
    """'ready' (200), 'loading' (503), 'down' (nothing answers through the tunnel) or 'error' (anything else)."""
    reply = get(TUNNEL_PORT, "/health")
    if reply is None:
        return "down"
    return {200: "ready", 503: "loading"}.get(reply[0], "error")


def look_ready():
    reply = get(LOOK_PORT, "/wisp-look/health", timeout=3)
    return reply is not None and reply[0] == 200


def log_file(name):
    folder = home() / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}-{datetime.date.today():%Y%m%d}.log"


def tail(path, lines=6):
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return str(path)
    return "\n".join(text[-lines:] + [str(path)])


def start(command, log):
    """Starts a program with no window, its output appended to log, and returns its process id. It is cut loose
    from whoever started this (a job, a console), so it keeps running after this exits."""
    with open(log, "ab") as out:
        out.write(f"\n{datetime.datetime.now():%Y-%m-%d %H:%M:%S} starting {pathlib.Path(command[0]).name}\n".encode())
        out.flush()
        base = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        for flags in (base | CREATE_BREAKAWAY_FROM_JOB, base):
            try:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                           creationflags=flags, close_fds=True)
                return process
            except OSError:
                if flags == base:
                    raise
    raise OSError("could not start " + command[0])


def remember(part, process):
    path = home() / "processes.json"
    try:
        known = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    program = program_of(process.pid) or pathlib.Path(process.args[0]).name.lower()  # the Store's python runs as
    known[part] = {"pid": process.pid, "program": program,  # python3.13.exe, not the alias's name
                   "started": datetime.datetime.now().isoformat(timespec="seconds")}
    path.write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")


def wait_for(check, process, seconds):
    """True once check() holds; False if the process ends first or time runs out."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        if process is not None and process.poll() is not None:
            return check()
        time.sleep(0.25)
    return check()


def say(message, _args=None):
    """A message box under pythonw (the shortcut, which has no console), the console otherwise."""
    print(message)  # does nothing under pythonw
    if sys.stdout is None and os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Wisp", 0x40 | 0x10000)  # information icon, to the front


def lock():
    """One run at a time: a second double click waits for the first."""
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    handle = open(folder / "launcher.lock", "a+b")
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # retries for about 10 seconds, then raises
    return handle


def open_chat(args):
    settings = load_settings()
    if settings is None:
        say(MESSAGES["not-installed"], args)
        return 1
    if not port_open(TUNNEL_PORT):
        if not pathlib.Path(settings["key"]).is_file():
            say(MESSAGES["no-key"].format(key=settings["key"]), args)
            return 1
        ssh = ssh_program()
        if ssh is None:
            say(MESSAGES["no-ssh"], args)
            return 1
        log = log_file("tunnel")
        process = start(tunnel_command(ssh, settings), log)
        if not wait_for(lambda: port_open(TUNNEL_PORT), process, 15):
            say(MESSAGES["unreachable"].format(log=tail(log)), args)
            return 1
        remember("tunnel", process)
    state = chat_state()
    if state != "ready":
        say(MESSAGES[state], args)
        return 1
    if not look_ready():
        log = log_file("look-page")
        process = start(look_command(console_python()), log)
        if not wait_for(look_ready, process, 10):
            say(MESSAGES["look-failed"].format(log=tail(log)), args)
            return 1
        remember("look", process)
    if not args.no_browser:
        os.startfile(LOOK_URL)  # the default browser
    print(f"Wisp is ready: {LOOK_URL}")
    return 0


def status(_args):
    tunnel, look = port_open(TUNNEL_PORT), look_ready()
    chat = chat_state() if tunnel else "no tunnel"
    print(f"tunnel 127.0.0.1:{TUNNEL_PORT}: {'open' if tunnel else 'closed'}")
    print(f"Wisp's chat through it: {chat}")
    print(f"Look page {LOOK_URL}: {'answering' if look else 'not answering'}")
    return 0 if tunnel and chat == "ready" and look else 1


def program_of(pid):
    """The lowercased program name of a running process, or None."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                             text=True, timeout=10, creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    return first.split('","')[0].strip('"').lower() if first.startswith('"') else None


def stop(_args):
    path = home() / "processes.json"
    try:
        known = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("nothing recorded: this didn't start anything that is still listed")
        return 0
    for part in ("look", "tunnel"):
        entry = known.pop(part, None)
        if not entry:
            continue
        running = program_of(entry["pid"])
        if running == entry["program"]:
            subprocess.run(["taskkill", "/PID", str(entry["pid"]), "/T", "/F"], capture_output=True,
                           creationflags=CREATE_NO_WINDOW)
            print(f"stopped the {part} ({entry['program']}, pid {entry['pid']})")
        else:
            print(f"the {part} (pid {entry['pid']}) wasn't running any more")
    path.write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")
    return 0


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(folder, *args):
    try:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=10,
                              creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def make_icon(target):
    """Astra Wisp's idle art from the hub (the one art source) as an .ico; False when the art or Pillow is missing."""
    art = pathlib.Path(os.environ.get("USERPROFILE", str(pathlib.Path.home()))).joinpath(*HUB_ART)
    try:
        from PIL import Image
        with Image.open(art) as picture:
            picture.convert("RGBA").save(target, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                        (128, 128), (256, 256)])
        return True
    except Exception:
        return False


def desktop_folder():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                         capture_output=True, text=True, timeout=30, creationflags=CREATE_NO_WINDOW).stdout.strip()
    return pathlib.Path(out) if out else None


def make_shortcut(path, target, arguments, folder, icon):
    """A .lnk through WScript.Shell; the values go in by environment variables, so no quoting can break."""
    script = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:WISP_LNK); "
              "$s.TargetPath = $env:WISP_TARGET; $s.Arguments = $env:WISP_ARGS; $s.WorkingDirectory = $env:WISP_DIR; "
              "if ($env:WISP_ICON) { $s.IconLocation = $env:WISP_ICON + ',0' }; "
              "$s.Description = 'Open Wisp''s chat in your browser'; $s.Save()")
    env = dict(os.environ, WISP_LNK=str(path), WISP_TARGET=str(target), WISP_ARGS=arguments, WISP_DIR=str(folder),
               WISP_ICON=str(icon) if icon else "")
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, text=True,
                          timeout=60, creationflags=CREATE_NO_WINDOW)
    return done.returncode == 0 and path.is_file()


def pythonw():
    """The Store's pythonw alias (it follows Python updates), else pythonw beside this interpreter."""
    alias = pathlib.Path(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps", "pythonw.exe")
    if os.environ.get("LOCALAPPDATA") and alias.exists():
        return alias
    return pathlib.Path(sys.executable).with_name("pythonw.exe")


def install(args):
    target = home()
    if target.exists() and HERE == target.resolve():
        print("run install from the repo's scripts/wisp-chat folder, not from the install folder")
        return 2
    missing = [name for name in LOOK_FILES if not (HERE / name).is_file()]
    if missing:
        print("the Look page's files aren't beside this file: " + ", ".join(missing))
        return 1
    settings_path = target / "settings.json"
    if load_settings() is None:
        if not args.mini_pc or not args.key:
            print("the first install needs --mini-pc USER@HOST and --key PATH")
            return 2
        target.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps({"mini_pc": args.mini_pc, "key": args.key}, indent=2) + "\n",
                                 encoding="utf-8")
    target.mkdir(parents=True, exist_ok=True)
    me = pathlib.Path(__file__).resolve()
    copied = {}
    for source in [me] + [HERE / name for name in LOOK_FILES]:
        shutil.copyfile(source, target / source.name)
        copied[source.name] = sha256(target / source.name)
    record = {"installed": datetime.datetime.now().isoformat(timespec="seconds"),
              "repo": git(HERE, "config", "--get", "remote.origin.url"),
              "branch": git(HERE, "rev-parse", "--abbrev-ref", "HEAD"), "commit": git(HERE, "rev-parse", "HEAD"),
              "files": copied}
    (target / "install-record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"copied {len(copied)} files into {target}")
    icon = target / ICON_NAME
    icon = icon if make_icon(icon) else None
    print("icon made from Astra Wisp's art" if icon else "no icon (the hub's art or Pillow is missing)")
    desktop = desktop_folder()
    if desktop is None:
        print("couldn't find the Desktop folder, so no shortcut")
        return 1
    shortcut = desktop / SHORTCUT_NAME
    launcher = target / me.name
    if not make_shortcut(shortcut, pythonw(), f'"{launcher}"', target, icon):
        print(f"couldn't make the shortcut {shortcut}")
        return 1
    print(f"shortcut: {shortcut}")
    print("Programs that are already running keep the old copy until `stop`, then `open`.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wisp-chat-open-windows", description="Open Wisp's chat on this PC.")
    parser.add_argument("command", nargs="?", default="open", choices=("open", "status", "stop", "install"))
    parser.add_argument("--no-browser", action="store_true", help="open: start everything, but don't open the page")
    parser.add_argument("--mini-pc", help="install: the mini PC's sign-in, USER@HOST")
    parser.add_argument("--key", help="install: the mini PC key's path (%%USERPROFILE%% works)")
    args = parser.parse_args(argv)
    if args.command == "install":
        return install(args)
    if args.command == "status":
        return status(args)
    with lock():
        return stop(args) if args.command == "stop" else open_chat(args)


if __name__ == "__main__":
    sys.exit(main())
