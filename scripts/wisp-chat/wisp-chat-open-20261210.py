#!/usr/bin/env python3
"""Opens Wisp's chat page in the browser, or says why it can't. The "Wisp chat" icon runs this.

install-wisp-chat-20261210.sh copies it into the desktop account's ~/.local/bin. The page is whatever answers
on 127.0.0.1:9931 on this computer: normally Wisp's chat server, which the model account runs.

By Astra.
"""
import os
import shutil
import subprocess
import urllib.error
import urllib.request

URL = "http://127.0.0.1:9931/"
MESSAGES = {
    "loading": "Wisp is waking up (loading into memory). Try again in a minute.",
    "down": "Wisp's chat isn't running right now. It runs whenever this computer isn't busy making a new "
            "version of Wisp. Ask Claude if you expected it to be on.",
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


def main():
    state = health()
    if state == "ready":
        os.execvp("xdg-open", ["xdg-open", URL])
    message = MESSAGES[state]
    if shutil.which("zenity"):
        subprocess.run(["zenity", "--info", "--no-markup", "--title=Wisp chat", f"--text={message}"], check=False)
    elif shutil.which("notify-send"):
        subprocess.run(["notify-send", "Wisp chat", message], check=False)
    else:
        print(message)


if __name__ == "__main__":
    main()
