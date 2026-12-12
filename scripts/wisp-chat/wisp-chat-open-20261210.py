#!/usr/bin/env python3
"""Opens Wisp's chat page in the browser, or says why it can't. The "Wisp chat" icon runs this.

install-wisp-chat-20261210.sh copies it into the desktop account's ~/.local/bin. The page is whatever answers
on 127.0.0.1:9931 on this computer: normally Wisp's chat server, which the model account runs. When the Look page
(127.0.0.1:9932: the same chat with a Look button for colors and a background picture) answers too, and the same
account runs both, it opens that one instead.

By Astra.
"""
import os
import shutil
import subprocess
import urllib.error
import urllib.request

URL = "http://127.0.0.1:9931/"
LOOK_URL = "http://127.0.0.1:9932/"
MESSAGES = {
    "loading": "Wisp is waking up (loading into memory). Try again in a minute.",
    "down": "Wisp's chat isn't running right now. It is started by hand, and never while this computer is "
            "making a new version of Wisp. Ask Claude to start it.",
    "error": "Wisp's chat answered with an error. Ask Claude to look at it.",
}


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


def listener_uid(port):
    """The account (uid) owning the socket listening on 127.0.0.1:port, or else 0.0.0.0:port, or None."""
    with open("/proc/net/tcp", encoding="ascii") as f:
        rows = [row.split() for row in f.read().splitlines()[1:]]
    for wanted in (f"0100007F:{port:04X}", f"00000000:{port:04X}"):
        for cols in rows:
            if len(cols) > 7 and cols[1] == wanted and cols[3] == "0A":  # 0A: listening
                return int(cols[7])
    return None


def look_page_ready():
    """True when the Look page answers and the account running it also runs the chat server."""
    try:
        chat_uid, look_uid = listener_uid(9931), listener_uid(9932)
    except (OSError, ValueError):
        return False
    if chat_uid is None or look_uid != chat_uid:
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(LOOK_URL + "wisp-look/health", timeout=3) as reply:
            return reply.status == 200
    except Exception:
        return False


def main():
    state = health()
    if state == "ready":
        os.execvp("xdg-open", ["xdg-open", LOOK_URL if look_page_ready() else URL])
    message = MESSAGES[state]
    if shutil.which("zenity"):
        subprocess.run(["zenity", "--info", "--no-markup", "--title=Wisp chat", f"--text={message}"], check=False)
    elif shutil.which("notify-send"):
        subprocess.run(["notify-send", "Wisp chat", message], check=False)
    else:
        print(message)


if __name__ == "__main__":
    main()
