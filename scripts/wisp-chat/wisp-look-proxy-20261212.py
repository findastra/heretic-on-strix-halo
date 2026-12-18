#!/usr/bin/env python3
"""Wisp's Look: Llama Chat in Astra's look (the wisp behind it, a small DARK switch), at http://127.0.0.1:9932/.

Usage: python3 wisp-look-proxy-20261212.py start | stop | status | serve [--port N] [--upstream HOST:PORT]

A small proxy in front of Wisp's chat server (127.0.0.1:9931). It passes every request through unchanged, except:
- the chat page itself (GET /), into which it adds two lines that load the Look add-on;
- /wisp-look/..., where it serves the add-on's three files (wisp-look-20261212.css and .js and the wisp picture,
  wisp-look-background-20261213.png, all beside this file) and /wisp-look/health.
The chat on port 9931 keeps working without it. The look is fixed (Astra's gray with the neon blue accent, the wisp
on black); a visitor's one choice is the DARK switch (top right: all black, no wisp), which their browser keeps
(localStorage). Nothing is uploaded, to the mini PC or anywhere else.

start    Starts the proxy in the background and waits until it answers. The chat's start runs this.
stop     Stops this account's proxy, and nothing else. The chat's stop runs this.
status   Says whether it is running and answering.
serve    Runs it in the foreground (start uses this). --upstream defaults to 127.0.0.1:9931; a test on another
         computer can point it at a tunnel instead.

It keeps llama-server's own browser checks: requests must name this computer (127.0.0.1, localhost or [::1]) as
their host, and a page from any other site can't use the chat (an Origin that isn't this page's is refused, as is
anything but opening the page from another site's link). On the mini PC it sends requests only to a chat server of
this account. It listens on 127.0.0.1 only. Upgrades to a WebSocket aren't passed through yet (Llama Chat uses one
only for live voice, which comes with speech to text).

Exit codes: 0 done (for status: running and answering), 1 failed or not running, 2 wrong arguments.
By Astra.
"""
import gzip
import http.client
import http.server
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
PORT = 9932
UPSTREAM = ("127.0.0.1", 9931)
ADDON = {"/wisp-look/wisp-look-20261212.css": ("wisp-look-20261212.css", "text/css; charset=utf-8"),
         "/wisp-look/wisp-look-20261212.js": ("wisp-look-20261212.js", "text/javascript; charset=utf-8"),
         "/wisp-look/wisp-look-background-20261213.png": ("wisp-look-background-20261213.png", "image/png")}
INJECT = (b'<link rel="stylesheet" href="./wisp-look/wisp-look-20261212.css">'
          b'<script src="./wisp-look/wisp-look-20261212.js" defer></script>')
LOG = os.path.join(os.path.expanduser("~"), "astra-wisp", "logs", "wisp-look-proxy-20261212.log")
HOP = {"connection", "keep-alive", "proxy-connection", "proxy-authenticate", "proxy-authorization", "te",
       "trailer", "trailers", "transfer-encoding", "upgrade", "host", "origin", "content-length"}
# The chat page's pictures, sounds and fonts come only from the chat itself, and from the data: and blob: addresses it
# makes for attachments (a Content Security Policy). A reply of Wisp's can name a picture on any site, and the browser
# would fetch it with no question asked, so the picture's address could carry the chat out; a web page Wisp reads can
# ask it to write exactly that. Scripts, styles and the page's own requests are left as they are.
CSP = "img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:"
MAX_PAGE = 5_000_000         # the chat page is about 14 kB; anything this big isn't it
READ_TIMEOUT_S = 900         # a reply may take minutes to start while the model reads a long chat
START_TIMEOUT_S = 20
LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")


def listener_uid(port):
    """The account (uid) owning the socket listening on 127.0.0.1:port, or else 0.0.0.0:port (Linux), or None."""
    with open("/proc/net/tcp", encoding="ascii") as f:
        rows = [row.split() for row in f.read().splitlines()[1:]]
    for wanted in (f"0100007F:{port:04X}", f"00000000:{port:04X}"):
        for cols in rows:
            if len(cols) > 7 and cols[1] == wanted and cols[3] == "0A":  # 0A: listening
                return int(cols[7])
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # one request per connection: every reply ends when its connection closes
    timeout = READ_TIMEOUT_S  # a browser connection that goes quiet this long is closed
    server_version = "wisp-look"
    sys_version = ""

    def end_headers(self):
        """Every response carries the policy (CSP): the chat's pages, the add-on's files, the refusals, and the error
        pages Python writes by itself (send_error: a request line or headers too long, a method it doesn't know). A
        policy the chat server sends is passed on as well, and a browser obeys both."""
        self.send_header("Content-Security-Policy", CSP)
        super().end_headers()

    def log_message(self, fmt, *args):  # errors only (log_error); never the requests themselves
        pass

    def log_error(self, fmt, *args):
        sys.stderr.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {fmt % args}\n")

    def _plain(self, status, text):
        body = (text + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def refusal(self):
        """Why this request may not reach the chat, or None. The same checks llama-server makes with
        --cors-origins localhost (which the chat kit always gives it)."""
        host = self.headers.get("Host", "")
        name, _, port = host.rpartition(":") if not host.endswith("]") else (host, "", "")
        if name not in LOOPBACK_NAMES or port != str(self.server.server_address[1]):
            return "this page answers only to 127.0.0.1, localhost or [::1] with its own port"
        origin = self.headers.get("Origin")
        if origin is not None:
            return None if origin == f"http://{host}" else "requests from other sites aren't allowed"
        site = self.headers.get("Sec-Fetch-Site", "")
        if site in ("cross-site", "same-site") and not (
                self.command == "GET" and self.headers.get("Sec-Fetch-Mode") == "navigate" and self.path == "/"):
            return "requests from other sites aren't allowed"
        return None

    def _any(self):
        if not self.path.startswith("/"):
            return self._plain(400, "Bad request: only paths on this page are passed on.")
        why = self.refusal()
        if why:
            return self._plain(403, f"Forbidden: {why}.")
        if self.path in ADDON and self.command in ("GET", "HEAD"):
            return self.addon_file()
        if self.path == "/wisp-look/health" and self.command in ("GET", "HEAD"):
            return self._plain(200, "OK")
        if self.path.startswith("/wisp-look/"):
            return self._plain(404, "Not found.")
        if self.headers.get("Upgrade"):
            return self._plain(501, "Not passed through: WebSocket upgrades (use the chat on port 9931 for now).")
        if os.path.exists("/proc/net/tcp") and listener_uid(UPSTREAM[1]) != os.getuid():
            return self._plain(502, "Wisp's chat isn't running (no chat server of this account on its port).")
        return self.forward()

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _any

    def addon_file(self):
        name, ctype = ADDON[self.path]
        try:
            with open(os.path.join(HERE, name), "rb") as f:
                body = f.read()
        except OSError:
            return self._plain(404, "The Look add-on's file is missing.")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def forward(self):
        upstream_host = f"{UPSTREAM[0]}:{UPSTREAM[1]}"
        length = self.headers.get("Content-Length")
        if self.headers.get("Transfer-Encoding"):
            return self._plain(411, "Send a Content-Length (chunked requests aren't passed through).")
        try:
            length = int(length) if length is not None else 0
            if length < 0:
                raise ValueError
        except ValueError:
            return self._plain(400, "Bad Content-Length.")
        page = self.command == "GET" and self.path in ("/", "/index.html")
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=READ_TIMEOUT_S)
        try:
            conn.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", upstream_host)
            if self.headers.get("Origin") is not None:
                conn.putheader("Origin", f"http://{upstream_host}")
            for key, value in self.headers.items():
                low = key.lower()
                if low in HOP or low.startswith("sec-websocket") or (
                        page and low in ("accept-encoding", "if-none-match", "if-modified-since")):
                    continue
                if low == "referer":
                    value = re.sub(r"^http://[^/]+", f"http://{upstream_host}", value)
                conn.putheader(key, value)
            if page:
                conn.putheader("Accept-Encoding", "gzip")  # llama-server keeps its chat page gzipped
            if length or self.command in ("POST", "PUT", "PATCH"):
                conn.putheader("Content-Length", str(length))
            conn.endheaders()
            left = length
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    raise ConnectionError("the browser stopped sending")
                conn.send(chunk)
                left -= len(chunk)
            reply = conn.getresponse()
        except OSError as error:
            conn.close()
            return self._plain(502, f"Wisp's chat didn't answer ({type(error).__name__}).")
        try:
            if page and reply.status == 200:
                return self.page(reply)
            self.send_response_only(reply.status, reply.reason)
            chunked = (reply.getheader("Transfer-Encoding") or "").lower() == "chunked"
            for key, value in reply.getheaders():
                low = key.lower()
                if low in HOP - {"content-length"} or low.startswith("access-control-") or low == "server":
                    continue
                if low == "content-length" and chunked:
                    continue
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command == "HEAD":
                return
            while True:  # as it comes, so a streamed reply streams on
                chunk = reply.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            pass  # the browser went away, or the chat did: closing upstream stops the reply there too
        finally:
            conn.close()

    def page(self, reply):
        """The chat page with the Look add-on's two lines added before </head>."""
        body = reply.read(MAX_PAGE + 1)
        if len(body) > MAX_PAGE:
            return self._plain(502, "The chat page is unexpectedly large.")
        if (reply.getheader("Content-Encoding") or "").lower() == "gzip":
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError):
                return self._plain(502, "The chat page came back damaged.")
        elif reply.getheader("Content-Encoding"):
            return self._plain(502, "The chat page came back in an unexpected encoding.")
        at = body.lower().rfind(b"</head>")
        if at >= 0 and INJECT not in body:
            body = body[:at] + INJECT + body[at:]
        else:
            self.log_error("the chat page has no </head>; served without the Look add-on")
        self.send_response_only(200, "OK")
        for key, value in reply.getheaders():
            low = key.lower()
            if low in HOP or low.startswith("access-control-") or low in ("server", "etag", "content-encoding"):
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def _stop_serving(signum, frame):
    raise KeyboardInterrupt  # ends serve_forever() below, in the main thread


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # On Linux, SO_REUSEADDR lets a new start take the port while the connections a stopped proxy served are still
    # closing (TIME_WAIT, about a minute). Without it, a restart right after the page was used failed with "Address
    # already in use" (2026-12-18). It never lets a second program listen on the port: Linux refuses that all the same,
    # and SO_REUSEPORT, which would allow it, stays off. On Windows SO_REUSEADDR would let another program take a port
    # in use, so it stays off there.
    allow_reuse_address = sys.platform.startswith("linux")
    allow_reuse_port = False


def serve(port, upstream):
    global UPSTREAM
    UPSTREAM = upstream
    server = Server(("127.0.0.1", port), Handler)
    sys.stderr.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} serving http://127.0.0.1:{port}/ "
                     f"in front of {upstream[0]}:{upstream[1]}\n")
    sys.stderr.flush()
    signal.signal(signal.SIGTERM, _stop_serving)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


# start, stop and status: Linux only (the mini PC), like the chat kit.

def _serve_command():
    return [sys.executable, "-I", os.path.realpath(__file__), "serve"]


def proxy_pids():
    uid, want, found = os.getuid(), [os.fsencode(a) for a in _serve_command()[1:]], []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != uid:
                continue
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                args = f.read().split(b"\0")
        except OSError:
            continue
        if args[1:1 + len(want)] == want:
            found.append(int(entry))
    return found


def healthy():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{PORT}/wisp-look/health", timeout=3) as reply:
            return reply.status == 200
    except Exception:  # noqa: BLE001 - any failure means "not healthy"
        return False


def start():
    if proxy_pids():
        return status()
    if listener_uid(PORT) is not None:
        print(f"another program is listening on port {PORT}, so the Look page isn't started")
        return 1
    os.makedirs(os.path.dirname(LOG), mode=0o700, exist_ok=True)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "ab") as log:
        proc = subprocess.Popen(_serve_command(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True, cwd="/")
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(0.5)
        if proc.poll() is not None:
            print(f"the Look page stopped while starting (exit {proc.returncode}); see {LOG}")
            return 1
        if listener_uid(PORT) == os.getuid() and healthy():
            print(f"Look page ready: http://127.0.0.1:{PORT}/")
            return 0
    print(f"the Look page didn't answer within {START_TIMEOUT_S} s")
    return 1


def stop():
    pids = proxy_pids()
    for pid in pids:
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if pid in proxy_pids():  # still the proxy, and the pidfd pins this same process
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
                poller = select.poll()
                poller.register(pidfd, select.POLLIN)
                if not poller.poll(5000):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                    poller.poll(5000)
        except ProcessLookupError:
            pass
        finally:
            os.close(pidfd)
    if proxy_pids():
        print("could not stop the Look page")
        return 1
    print("Look page stopped" if pids else "Look page not running")
    return 0


def status():
    pids = proxy_pids()
    if not pids:
        print("Look page not running")
        return 1
    if listener_uid(PORT) == os.getuid() and healthy():
        print(f"Look page ready (pid {', '.join(map(str, pids))}): http://127.0.0.1:{PORT}/")
        return 0
    print(f"Look page running (pid {', '.join(map(str, pids))}) but not answering on port {PORT}")
    return 1


def main():
    args = sys.argv[1:]
    if args[:1] == ["serve"]:
        port, upstream, rest = PORT, UPSTREAM, args[1:]
        try:
            while rest:
                flag, value = rest[0], rest[1]
                if flag == "--port":
                    port = int(value)
                elif flag == "--upstream":
                    host, _, num = value.rpartition(":")
                    if host not in ("127.0.0.1", "localhost"):
                        raise ValueError("the chat server must be on this computer")
                    upstream = (host, int(num))
                else:
                    raise ValueError(flag)
                rest = rest[2:]
        except (IndexError, ValueError) as error:
            print(f"wrong arguments ({error})\n{__doc__.split(chr(10) + chr(10))[1]}")
            return 2
        return serve(port, upstream)
    if len(args) != 1 or args[0] not in ("start", "stop", "status"):
        print(__doc__.split("\n\n")[1])
        return 2
    return {"start": start, "stop": stop, "status": status}[args[0]]()


if __name__ == "__main__":
    sys.exit(main())
