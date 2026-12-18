#!/usr/bin/env python3
"""Wisp's Look: Llama Chat in Astra's look (the wisp behind it, a small DARK switch), at http://127.0.0.1:9932/.

Usage: python3 wisp-look-proxy-20261212.py start | stop | status | serve [--port N] [--upstream HOST:PORT]

A small proxy in front of Wisp's chat server (127.0.0.1:9931). It passes every request through unchanged, except:
- the chat page itself (GET /), into which it adds two lines that load the Look add-on;
- /wisp-look/..., where it serves the add-on's three files (wisp-look-20261212.css and .js and the wisp picture,
  wisp-look-background-20261213.png, all beside this file) and /wisp-look/health;
- requests to download or delete a model (POST or DELETE /models), which it refuses: the chat has only its own
  models (the chat kit closes downloads in the server too).
Live voice (Llama Chat's microphone, a WebSocket at /v1/realtime) is passed through as it is, both ways, after the
same checks as every other request. Neither way waits on the other: bytes one side can't take yet wait in the proxy
(at most 1 MB a side, and meanwhile it reads no more from the sender), and a side that ends its sending (a half-close)
still gets the other side's last replies. The chat server's answer to the voice connection must come within 30
seconds, with headers of at most 64 KiB. Other WebSocket addresses aren't passed through.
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
this account. It listens on 127.0.0.1 only.

Exit codes: 0 done (for status: running and answering), 1 failed or not running, 2 wrong arguments.
By Astra.
"""
import gzip
import http.client
import http.server
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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
VOICE_PATH = "/v1/realtime"  # Llama Chat's live voice: a WebSocket
WS_HEADERS = ("Sec-WebSocket-Key", "Sec-WebSocket-Version", "Sec-WebSocket-Protocol", "Sec-WebSocket-Extensions",
              "User-Agent")  # what the voice WebSocket's request passes on, besides Host and Origin
HEAD_MAX = 65536  # the chat server's reply to it starts with a few hundred bytes of headers
HANDSHAKE_S = 30  # the chat server's whole answer to a voice connection: its headers and a refusal's text
VOICE_BUFFER = 1 << 20  # bytes waiting in the proxy for one side; at this, it stops reading from the other


def _left(deadline):
    """Seconds until deadline; TimeoutError once it has passed."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the voice connection's answer took too long")
    return left


def _reply_head(up, deadline):
    """The chat server's answer to the voice connection: its headers and whatever came in the same reads. Refuses
    headers over HEAD_MAX, counted to the end of the blank line that ends them, and an answer slower than deadline,
    however slowly it trickles in (each read waits only for what is left)."""
    head = b""
    while True:
        up.settimeout(_left(deadline))
        chunk = up.recv(65536)
        if not chunk:
            raise ConnectionError("it closed the connection")
        searched = max(0, len(head) - 3)
        head += chunk
        end = head.find(b"\r\n\r\n", searched)
        if end >= 0:
            if end + 4 > HEAD_MAX:
                raise ConnectionError("its reply's headers are too long")
            return head
        if len(head) >= HEAD_MAX:  # the blank line can't end within HEAD_MAX any more
            raise ConnectionError("its reply's headers are too long")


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

    def _json(self, status, message):
        """An error in llama-server's own shape, so the chat page shows its message."""
        body = json.dumps({"error": {"code": status, "message": message, "type": "permission_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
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
        target = urllib.parse.unquote(self.path.split("?", 1)[0])  # as llama-server reads the path
        upgrade = self.headers.get("Upgrade")
        if upgrade is not None and not (self.command == "GET" and target == VOICE_PATH
                                        and upgrade.strip().lower() == "websocket"):
            return self._plain(501, "Not passed through: WebSockets other than live voice.")
        if target == "/models" and self.command in ("POST", "DELETE"):
            return self._json(403, "Downloading or deleting models isn't allowed here: Wisp's chat has only its own.")
        if os.path.exists("/proc/net/tcp") and listener_uid(UPSTREAM[1]) != os.getuid():
            return self._plain(502, "Wisp's chat isn't running (no chat server of this account on its port).")
        return self.relay() if upgrade is not None else self.forward()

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

    def _early_bytes(self):
        """What the browser sent after its request that self.rfile already holds. RFC 6455 has it wait for the reply
        first, so this is normally b"". Reads nothing more from the socket."""
        self.connection.setblocking(False)
        try:
            early = self.rfile.peek() or b""
        except OSError:
            early = b""
        finally:
            self.connection.settimeout(self.timeout)
        if early:
            self.rfile.read(len(early))
        return early

    def relay(self):
        """Live voice: the WebSocket goes to the chat server with this page's Host and Origin swapped for the chat
        server's (as forward() does). Its reply and every byte after it come back unchanged, and the browser's bytes go
        on unchanged (_both_ways). A reply other than 101 (a refusal) comes back as it is, and the connection closes.
        The answer, a refusal's text included, must come within HANDSHAKE_S."""
        upstream_host = f"{UPSTREAM[0]}:{UPSTREAM[1]}"
        lines = [f"GET {self.path} HTTP/1.1", f"Host: {upstream_host}", "Upgrade: websocket", "Connection: Upgrade"]
        if self.headers.get("Origin") is not None:
            lines.append(f"Origin: http://{upstream_host}")
        for key in WS_HEADERS:
            for value in self.headers.get_all(key) or []:
                lines.append(f"{key}: {value}")
        request = "\r\n".join(lines) + "\r\n\r\n"
        if any(ch in line for line in lines for ch in "\r\n\0") or not request.isascii():
            return self._plain(400, "Bad request: a header the voice connection can't pass on.")
        early = self._early_bytes()
        deadline = time.monotonic() + HANDSHAKE_S
        try:
            up = socket.create_connection(UPSTREAM, timeout=HANDSHAKE_S)
        except OSError as error:
            return self._plain(502, f"Wisp's chat didn't answer ({type(error).__name__}).")
        try:
            try:
                up.settimeout(_left(deadline))
                up.sendall(request.encode("ascii"))
                head = _reply_head(up, deadline)
                status = head.split(b"\r\n", 1)[0].split(b" ", 2)
                if len(status) < 2 or not status[0].startswith(b"HTTP/1.") or not status[1].isdigit():
                    raise ConnectionError("its reply isn't HTTP")
            except OSError as error:
                return self._plain(502, f"Wisp's chat didn't take the voice connection ({type(error).__name__}).")
            self.wfile.write(head)  # the reply's headers and anything after them: a refusal's text, or first frames
            self.wfile.flush()
            if status[1] != b"101":
                end = head.index(b"\r\n\r\n") + 4
                length = re.search(rb"\r\ncontent-length: *(\d+)\r\n", head[:end].lower())
                left = min(int(length.group(1)), 1 << 20) - (len(head) - end) if length else 0
                while left > 0:
                    up.settimeout(min(5, _left(deadline)))
                    chunk = up.recv(min(left, 65536))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
                return
            self._both_ways(up, early)
        except OSError:
            pass  # either side went away: closing both ends the voice connection
        finally:
            up.close()

    def _both_ways(self, up, early):
        """The voice connection after its 101: bytes each way as they come, and one way never waits on the other.
        Bytes a side can't take yet wait here (at most VOICE_BUFFER), and meanwhile no more is read from their sender.
        When a side ends its sending (a half-close), its last bytes go on, then its end does, and the other way keeps
        going. Over when both ways have ended, when either side breaks off (an OSError), or when nothing passes for
        READ_TIMEOUT_S."""
        browser = self.connection
        other = {browser: up, up: browser}
        waiting = {browser: bytearray(), up: bytearray(early)}  # bytes for that side
        ended = {browser: False, up: False}  # that side has sent its last byte
        passed_on = {browser: False, up: False}  # the other side's end was passed on to it
        browser.setblocking(False)
        up.setblocking(False)
        try:
            quiet_since = time.monotonic()
            while not all(passed_on.values()):
                readers = [s for s in (browser, up) if not ended[s] and len(waiting[other[s]]) < VOICE_BUFFER]
                writers = [s for s in (browser, up) if waiting[s]]
                left = READ_TIMEOUT_S - (time.monotonic() - quiet_since)
                if left <= 0 or not (readers or writers):
                    return  # quiet too long
                readable, writable, _ = select.select(readers, writers, [], left)
                for side in writable:
                    try:
                        sent = side.send(waiting[side])
                    except (BlockingIOError, InterruptedError):
                        continue
                    del waiting[side][:sent]
                    quiet_since = time.monotonic()
                for side in readable:
                    try:  # never more than the room left, so at most VOICE_BUFFER bytes wait for a side
                        data = side.recv(min(65536, VOICE_BUFFER - len(waiting[other[side]])))
                    except (BlockingIOError, InterruptedError):
                        continue
                    quiet_since = time.monotonic()
                    if data:
                        waiting[other[side]] += data
                    else:
                        ended[side] = True
                for side in (browser, up):
                    if ended[other[side]] and not waiting[side] and not passed_on[side]:
                        side.shutdown(socket.SHUT_WR)
                        passed_on[side] = True
        finally:
            browser.settimeout(self.timeout)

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
    allow_reuse_address = False  # never share the port with another program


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
