#!/usr/bin/env python3
"""Tests for wisp-look-proxy-20261212.py: the real proxy in front of a fake chat server, both on 127.0.0.1.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-look-proxy-20261212.py
Needs only Python (Linux or Windows).
"""
import base64
import gzip
import hashlib
import http.client
import http.server
import importlib.util
import json
import os
import pathlib
import re
import socket
import struct
import threading
import time
import types
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "wisp-look-proxy-20261212.py"
_spec = importlib.util.spec_from_file_location("wisp_look_proxy", SCRIPT)
look = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(look)

PAGE = b"<!doctype html><html><head><title>llama-ui</title><script>boot()</script></head><body>hi</body></html>"
FLOOD = bytes(range(256)) * 131072  # 32 MB: more than the sockets on both legs can hold, either way


class FakeChat(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def _record(self, body=b""):
        FakeChat.seen.append({"method": self.command, "path": self.path, "headers": dict(self.headers),
                              "body": body})

    def do_GET(self):
        self._record()
        if self.path == "/":
            if "gzip" not in self.headers.get("Accept-Encoding", ""):
                return self._send(415, b"gzip only", "text/plain")
            return self._send(200, gzip.compress(PAGE), "text/html; charset=utf-8",
                              [("Content-Encoding", "gzip"), ("ETag", '"abc"'),
                               ("Cross-Origin-Embedder-Policy", "require-corp"),
                               ("Access-Control-Allow-Origin", "")])
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(3):
                data = f"data: {i}\n\n".encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                time.sleep(0.3)
            self.wfile.write(b"0\r\n\r\n")
            return
        if self.path == "/other-page":
            return self._send(200, b"<html><body>another page</body></html>", " Text/HTML; charset=utf-8")
        if self.path == "/v1/models":
            return self._send(200, b'{"models":[]}', "application/json")
        return self._send(404, b"nope", "text/plain")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self._record(body)
        self._send(200, json.dumps({"got": len(body)}).encode(), "application/json")

    def _send(self, status, body, ctype, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


class FakeVoice:
    """llama-server's live voice (/v1/realtime) as far as the proxy sees it: a raw socket server that reads the
    upgrade request, answers 101 with a first frame in the same packet, then, by mode:
    echo       echoes every byte;
    flood      sends FLOOD before it reads anything, then reads to the end (received: how much);
    after-end  reads to the end (received), then sends a last frame and closes;
    big-head   sends exactly 65,536 bytes of headers, pauses, then ends them (too long, however they're read);
    slow-head  sends its headers a byte every 0.1 s.
    With refuse, it answers 403 instead and keeps the connection open, as a keep-alive server does."""

    def __init__(self, refuse=False, mode="echo"):
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.refuse, self.mode, self.requests, self.received = refuse, mode, [], None
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()

    def handle(self, conn):
        with conn:
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                head += chunk
            self.requests.append(head.decode("latin-1"))
            if self.refuse:
                body = b'{"error":{"code":403,"message":"Cross-origin request not allowed"}}'
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nKeep-Alive: timeout=5\r\n"
                             b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
                time.sleep(3)
                return
            if self.mode in ("big-head", "slow-head"):
                start = b"HTTP/1.1 101 Switching Protocols\r\nX-Pad: "
                try:
                    if self.mode == "big-head":
                        conn.sendall(start + b"a" * (65536 - len(start)))
                        time.sleep(0.3)
                        conn.sendall(b"\r\n\r\n\x81\x05hello")
                        time.sleep(1)
                    else:
                        conn.sendall(start)
                        for _ in range(100):
                            time.sleep(0.1)
                            conn.sendall(b"a")
                except OSError:
                    pass
                return
            key = re.search(r"(?im)^sec-websocket-key: *(\S+)", head.decode()).group(1)
            accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
            conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n" + b"\x81\x05hello")
            if self.mode == "flood":
                conn.sendall(FLOOD)
            if self.mode in ("flood", "after-end"):
                received = 0
                while True:
                    data = conn.recv(1 << 16)
                    if not data:
                        break
                    received += len(data)
                self.received = received
                if self.mode == "after-end":
                    conn.sendall(b"\x81\x03bye")
                return
            while True:
                data = conn.recv(65536)
                if not data:
                    return
                conn.sendall(data)

    def close(self):
        self.sock.close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chat = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
        threading.Thread(target=cls.chat.serve_forever, daemon=True).start()
        cls.saved = (look.UPSTREAM, look.listener_uid)
        look.UPSTREAM = ("127.0.0.1", cls.chat.server_address[1])
        look.listener_uid = lambda port: __import__("os").getuid()  # the fake chat counts as this account's
        cls.proxy = look.Server(("127.0.0.1", 0), look.Handler)
        cls.port = cls.proxy.server_address[1]
        threading.Thread(target=cls.proxy.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for server in (cls.proxy, cls.chat):
            server.shutdown()
            server.server_close()
        look.UPSTREAM, look.listener_uid = cls.saved

    def setUp(self):
        FakeChat.seen.clear()

    def request(self, method, path, headers=None, body=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host or f"127.0.0.1:{self.port}")
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        reply = conn.getresponse()
        data = reply.read()
        conn.close()
        return reply, data

    def test_page_gets_the_addon(self):
        reply, body = self.request("GET", "/", {"Accept-Encoding": "br", "If-None-Match": '"abc"'})
        self.assertEqual(reply.status, 200)
        self.assertIn(look.INJECT + b"</head>", body)
        self.assertEqual(body.count(look.INJECT), 1)
        self.assertIsNone(reply.getheader("Content-Encoding"))
        self.assertIsNone(reply.getheader("ETag"))
        self.assertIsNone(reply.getheader("Access-Control-Allow-Origin"))
        self.assertEqual(reply.getheader("Cross-Origin-Embedder-Policy"), "require-corp")
        self.assertEqual(int(reply.getheader("Content-Length")), len(body))
        self.assertEqual(reply.getheader("Content-Security-Policy"),
                         "img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:")
        sent = FakeChat.seen[-1]["headers"]
        self.assertEqual(sent["Accept-Encoding"], "gzip")
        self.assertNotIn("If-None-Match", sent)
        self.assertEqual(sent["Host"], f"127.0.0.1:{look.UPSTREAM[1]}")

    def raw(self, data):
        """Sends bytes as they are and returns the status line and headers the proxy wrote back."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(data)
            got = b""
            while b"\r\n\r\n" not in got:
                piece = s.recv(65536)
                if not piece:
                    break
                got += piece
        head = got.split(b"\r\n\r\n", 1)[0].decode("latin-1").split("\r\n")
        return head[0], {line.split(":", 1)[0].strip().lower(): line.split(":", 1)[1].strip()
                         for line in head[1:] if ":" in line}

    def test_every_response_limits_pictures_to_the_chat(self):
        for method, path in (("GET", "/other-page"), ("GET", "/v1/models"), ("GET", "/stream"),
                             ("GET", "/wisp-look/health"), ("HEAD", "/other-page"), ("GET", "/missing")):
            reply, _ = self.request(method, path)
            self.assertEqual(reply.getheader("Content-Security-Policy"), look.CSP, (method, path))
        host = f"127.0.0.1:{self.port}".encode()
        for data, status in ((b"BREW / HTTP/1.1\r\nHost: " + host + b"\r\n\r\n", " 501 "),
                             (b"GET /" + b"x" * 70000 + b" HTTP/1.1\r\nHost: " + host + b"\r\n\r\n", " 414 "),
                             (b"GET / HTTP/1.1\r\nHost: " + host + b"\r\nX-Long: " + b"y" * 70000 + b"\r\n\r\n",
                              " 431 ")):
            line, headers = self.raw(data)
            self.assertIn(status, line + " ")
            self.assertEqual(headers.get("content-security-policy"), look.CSP, line)

    def test_addon_files_and_health(self):
        for path, ctype in (("/wisp-look/wisp-look-20261212.css", "text/css"),
                            ("/wisp-look/wisp-look-20261212.js", "text/javascript"),
                            ("/wisp-look/wisp-look-background-20261213.png", "image/png")):
            reply, body = self.request("GET", path)
            self.assertEqual(reply.status, 200, path)
            self.assertTrue(reply.getheader("Content-Type").startswith(ctype))
            self.assertEqual(reply.getheader("Cross-Origin-Resource-Policy"), "same-origin")
            self.assertGreater(len(body), 500)
        self.assertEqual(self.request("GET", "/wisp-look/health")[0].status, 200)
        self.assertEqual(self.request("GET", "/wisp-look/../wisp-look-proxy-20261212.py")[0].status, 404)
        self.assertEqual(self.request("GET", "/wisp-look/other.js")[0].status, 404)
        self.assertEqual(FakeChat.seen, [])  # none of these reached the chat

    def test_one_fixed_look_with_a_dark_switch(self):
        """Astra's look is fixed (2026-12-13): no Look button, colors or picture chooser; one DARK switch; the wisp."""
        js = self.request("GET", "/wisp-look/wisp-look-20261212.js")[1].decode()
        css = self.request("GET", "/wisp-look/wisp-look-20261212.css")[1].decode()
        png = self.request("GET", "/wisp-look/wisp-look-background-20261213.png")[1]
        self.assertIn('role="switch"', js)
        self.assertIn(">DARK<", js)
        self.assertIn("e.key === null", js)  # another tab clearing the storage is followed too (Codex round 8)
        for gone in ("indexedDB", 'type="file"', "Choose a picture", "wl-panel", "radiogroup", ">Look"):
            self.assertNotIn(gone, js)
        self.assertIn('url("./wisp-look-background-20261213.png")', css)
        self.assertIn('#wisp-look-backdrop[data-dark="on"]', css)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", png[16:24]), (160, 160))  # the square with the wisp in its middle
        self.assertEqual(FakeChat.seen, [])

    def test_api_passes_through_with_its_own_origin(self):
        origin = f"http://127.0.0.1:{self.port}"
        reply, body = self.request("POST", "/v1/chat/completions",
                                   {"Origin": origin, "Content-Type": "application/json",
                                    "Referer": origin + "/"}, b'{"x": 1}')
        self.assertEqual((reply.status, json.loads(body)), (200, {"got": 8}))
        sent = FakeChat.seen[-1]
        self.assertEqual(sent["body"], b'{"x": 1}')
        upstream = f"127.0.0.1:{look.UPSTREAM[1]}"
        self.assertEqual(sent["headers"]["Origin"], f"http://{upstream}")
        self.assertEqual(sent["headers"]["Referer"], f"http://{upstream}/")
        self.assertEqual(sent["headers"]["Host"], upstream)

    def test_streams_as_it_comes(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/stream")
        reply = conn.getresponse()
        started = time.monotonic()
        first = reply.read1(100)
        self.assertEqual(first, b"data: 0\n\n")
        self.assertLess(time.monotonic() - started, 0.25)  # the first event, before the stream ends
        rest = reply.read()
        conn.close()
        self.assertEqual(rest, b"data: 1\n\ndata: 2\n\n")
        self.assertIsNone(reply.getheader("Transfer-Encoding"))

    def test_refusals(self):
        cases = [
            ("GET", "/", {}, "evil.example:%d"),
            ("GET", "/", {}, "127.0.0.1:1"),
            ("GET", "/", {}, "localhost"),
            ("POST", "/v1/chat/completions", {"Origin": "http://evil.example"}, None),
            ("POST", "/v1/chat/completions", {"Origin": "http://localhost:%d"}, None),  # not this page's origin
            ("POST", "/v1/chat/completions", {"Sec-Fetch-Site": "cross-site"}, None),
            ("GET", "/v1/models", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors"}, None),
            ("GET", "/v1/models", {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "navigate"}, None),
        ]
        for method, path, headers, host in cases:
            headers = {k: (v % self.port if "%d" in v else v) for k, v in headers.items()}
            reply, _ = self.request(method, path, headers, b"{}" if method == "POST" else None,
                                    host=(host % self.port if host and "%d" in host else host))
            self.assertEqual(reply.status, 403, (method, path, headers, host))
        self.assertEqual(FakeChat.seen, [])
        # Opening the page from another site's link is still allowed, as in llama-server.
        ok, _ = self.request("GET", "/", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})
        self.assertEqual(ok.status, 200)
        # Same names for this computer work.
        self.assertEqual(self.request("GET", "/v1/models", host=f"localhost:{self.port}")[0].status, 200)

    def test_bad_requests(self):
        self.assertEqual(self.request("GET", "http://evil.example/")[0].status, 400)
        self.assertEqual(self.request("GET", "/", {"Upgrade": "websocket", "Connection": "Upgrade"})[0].status, 501)
        reply, _ = self.request("POST", "/v1/chat/completions", {"Transfer-Encoding": "chunked"})
        self.assertEqual(reply.status, 411)
        self.assertEqual(self.request("POST", "/x", {"Content-Length": "-5"})[0].status, 400)

    def test_chat_off(self):
        saved = look.UPSTREAM
        look.UPSTREAM = ("127.0.0.1", free_port())
        try:
            reply, body = self.request("GET", "/v1/models")
        finally:
            look.UPSTREAM = saved
        self.assertEqual(reply.status, 502)
        self.assertIn(b"didn't answer", body)

    def test_upstream_of_another_account_is_refused(self):
        saved = look.listener_uid
        look.listener_uid = lambda port: -1
        try:
            if look.os.path.exists("/proc/net/tcp"):
                self.assertEqual(self.request("GET", "/v1/models")[0].status, 502)
        finally:
            look.listener_uid = saved

    def voice(self, extra=b"", origin="self", path="/v1/realtime?intent=transcription&model=wisp-voice-asr"):
        """Opens live voice through the proxy: the socket, the key it sent, and the reply's head and what followed."""
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [f"GET {path} HTTP/1.1", f"Host: 127.0.0.1:{self.port}", "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13", "Cookie: secret=1"]
        if origin:
            lines.append("Origin: " + (f"http://127.0.0.1:{self.port}" if origin == "self" else origin))
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode() + extra)
        reply = b""
        while b"\r\n\r\n" not in reply:
            chunk = sock.recv(65536)
            if not chunk:
                break
            reply += chunk
        head, _, rest = reply.partition(b"\r\n\r\n")
        return sock, key, head, rest

    def with_voice(self, fake):
        saved = look.UPSTREAM
        look.UPSTREAM = ("127.0.0.1", fake.port)
        self.addCleanup(setattr, look, "UPSTREAM", saved)
        self.addCleanup(fake.close)

    def test_voice_passes_through_both_ways(self):
        fake = FakeVoice()
        self.with_voice(fake)
        sock, key, head, rest = self.voice()
        with sock:
            self.assertTrue(head.startswith(b"HTTP/1.1 101 "), head)
            accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
            self.assertIn(b"Sec-WebSocket-Accept: " + accept, head)
            while len(rest) < 7:
                rest += sock.recv(65536)
            self.assertEqual(rest, b"\x81\x05hello")  # the first frame, sent in the same packet as the 101
            for frame in (b"\x82\x83\x01\x02\x03\x04abc", os.urandom(200_000)):
                sock.sendall(frame)
                echoed = b""
                while len(echoed) < len(frame):
                    echoed += sock.recv(65536)
                self.assertEqual(echoed, frame)
        sent = fake.requests[0]
        upstream = f"127.0.0.1:{fake.port}"
        self.assertTrue(sent.startswith("GET /v1/realtime?intent=transcription&model=wisp-voice-asr HTTP/1.1\r\n"))
        self.assertIn(f"\r\nHost: {upstream}\r\n", sent)
        self.assertIn(f"\r\nOrigin: http://{upstream}\r\n", sent)
        self.assertIn(f"\r\nSec-WebSocket-Key: {key}\r\n", sent)
        self.assertNotIn("Cookie", sent)
        self.assertNotIn(str(self.port), sent)

    def test_voice_bytes_sent_too_early_still_arrive(self):
        fake = FakeVoice()
        self.with_voice(fake)
        sock, _, head, rest = self.voice(extra=b"EARLY")
        with sock:
            self.assertTrue(head.startswith(b"HTTP/1.1 101 "), head)
            while len(rest) < 12:
                rest += sock.recv(65536)
        self.assertEqual(rest, b"\x81\x05helloEARLY")

    def test_voice_one_way_never_waits_on_the_other(self):
        """The chat server sends 32 MB before it reads anything while the browser sends 32 MB: both ways must keep
        moving (a relay that blocks writing one way stalls both)."""
        fake = FakeVoice(mode="flood")
        self.with_voice(fake)
        sock, _, head, rest = self.voice()
        with sock:
            self.assertTrue(head.startswith(b"HTTP/1.1 101 "), head)
            sock.settimeout(20)

            def send_all():
                try:
                    sock.sendall(FLOOD)
                    sock.shutdown(socket.SHUT_WR)  # done sending; the replies still come
                except OSError:
                    pass
            sender = threading.Thread(target=send_all, daemon=True)
            sender.start()
            got = bytearray(rest)
            while True:
                chunk = sock.recv(1 << 16)
                if not chunk:
                    break
                got += chunk
            sender.join(5)
        self.assertEqual(len(got), 7 + len(FLOOD))
        self.assertTrue(bytes(got) == b"\x81\x05hello" + FLOOD)
        self.assertEqual(fake.received, len(FLOOD))

    def test_voice_half_close_still_gets_the_last_replies(self):
        fake = FakeVoice(mode="after-end")
        self.with_voice(fake)
        sock, _, head, rest = self.voice()
        with sock:
            self.assertTrue(head.startswith(b"HTTP/1.1 101 "), head)
            sock.sendall(b"\x82\x83\x01\x02\x03\x04abc")  # the browser's last frame...
            sock.shutdown(socket.SHUT_WR)  # ...and the end of its sending; it still listens
            got = rest
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                got += chunk
        self.assertEqual(got, b"\x81\x05hello\x81\x03bye")
        self.assertEqual(fake.received, 9)  # the whole last frame reached the chat server

    def test_voice_answer_with_headers_too_long_is_refused(self):
        fake = FakeVoice(mode="big-head")
        self.with_voice(fake)
        sock, _, head, _ = self.voice()
        sock.close()
        self.assertTrue(head.startswith(b"HTTP/1.0 502 "), head[:80])

    def test_voice_answer_trickling_in_is_cut_off(self):
        fake = FakeVoice(mode="slow-head")
        self.with_voice(fake)
        saved, look.HANDSHAKE_S = getattr(look, "HANDSHAKE_S", None), 1
        self.addCleanup(setattr, look, "HANDSHAKE_S", saved)
        started = time.monotonic()
        sock, _, head, _ = self.voice()
        sock.close()
        self.assertTrue(head.startswith(b"HTTP/1.0 502 "), head[:80])
        self.assertLess(time.monotonic() - started, 3)  # the fake trickles for 10 s

    def test_voice_refusals(self):
        fake = FakeVoice()
        self.with_voice(fake)
        for origin in ("http://evil.example", f"http://localhost:{self.port}"):
            sock, _, head, _ = self.voice(origin=origin)
            sock.close()
            self.assertTrue(head.startswith(b"HTTP/1.0 403 "), (origin, head))
        sock, _, head, _ = self.voice(path="/v1/other")
        sock.close()
        self.assertTrue(head.startswith(b"HTTP/1.0 501 "), head)
        self.assertEqual(fake.requests, [])

    def test_voice_refused_by_the_chat_comes_back_without_waiting(self):
        fake = FakeVoice(refuse=True)
        self.with_voice(fake)
        started = time.monotonic()
        sock, _, head, rest = self.voice()
        with sock:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                rest += chunk
        self.assertTrue(head.startswith(b"HTTP/1.1 403 "), head)
        self.assertEqual(json.loads(rest)["error"]["code"], 403)
        self.assertLess(time.monotonic() - started, 2.5)  # the chat server kept its end open for 3 s

    def test_model_downloads_and_deletes_are_refused(self):
        for method, path in (("POST", "/models"), ("DELETE", "/models"), ("POST", "/%6Dodels"),
                             ("POST", "/models?x=1"), ("DELETE", "/mod%65ls")):
            reply, body = self.request(method, path, {"Content-Type": "application/json"},
                                       b'{"model": "someone/else"}' if method == "POST" else None)
            self.assertEqual(reply.status, 403, (method, path))
            self.assertIn("isn't allowed", json.loads(body)["error"]["message"])
        self.assertEqual(FakeChat.seen, [])
        reply, _ = self.request("POST", "/models/load", {"Content-Type": "application/json"}, b'{"model": "wisp"}')
        self.assertEqual(reply.status, 200)  # loading one of the chat's own models is the page's to do
        self.assertEqual(FakeChat.seen[-1]["path"], "/models/load")

    def test_serve_refuses_other_computers(self):
        import subprocess
        import sys
        done = subprocess.run([sys.executable, "-I", str(SCRIPT), "serve", "--upstream", "10.0.0.5:9931"],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 2)
        self.assertIn("must be on this computer", done.stdout)


class Counted:
    """A socket that reports every byte it receives or sends, for the relay's own test."""

    def __init__(self, sock, on_recv=None, on_send=None):
        self.sock, self.on_recv, self.on_send = sock, on_recv, on_send

    def fileno(self):
        return self.sock.fileno()

    def setblocking(self, flag):
        self.sock.setblocking(flag)

    def settimeout(self, value):
        self.sock.settimeout(value)

    def shutdown(self, how):
        self.sock.shutdown(how)

    def recv(self, size):
        data = self.sock.recv(size)
        if self.on_recv:
            self.on_recv(len(data))
        return data

    def send(self, data):
        sent = self.sock.send(data)
        if self.on_send:
            self.on_send(sent)
        return sent


class RelayQueueTests(unittest.TestCase):
    """The voice relay itself, with sockets that count what passes."""

    def test_no_more_than_voice_buffer_waits_for_a_side(self):
        """Never more than VOICE_BUFFER bytes wait for the browser, not even by one read (Codex round 2), and every
        byte still arrives."""
        limit = 100_000
        proxy_browser, browser = socket.socketpair()  # the browser's leg: the proxy's end, the browser's end
        proxy_up, chat_server = socket.socketpair()  # the chat server's leg
        for sock in (proxy_browser, browser, proxy_up, chat_server):
            self.addCleanup(sock.close)
            sock.settimeout(15)
        count = {"from_up": 0, "to_browser": 0, "peak": 0, "flooded": 0}

        def got(size):
            count["from_up"] += size
            count["peak"] = max(count["peak"], count["from_up"] - count["to_browser"])

        def gave(size):
            count["to_browser"] += size
        saved = look.VOICE_BUFFER
        look.VOICE_BUFFER = limit
        self.addCleanup(setattr, look, "VOICE_BUFFER", saved)
        handler = types.SimpleNamespace(connection=Counted(proxy_browser, on_send=gave), timeout=5)
        relay = threading.Thread(target=look.Handler._both_ways, daemon=True,
                                 args=(handler, Counted(proxy_up, on_recv=got), b""))
        relay.start()
        stop = threading.Event()

        def flood():
            piece = bytes(range(256)) * 256
            try:
                while not stop.is_set():
                    chat_server.sendall(piece)
                    count["flooded"] += len(piece)
                chat_server.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        flooding = threading.Thread(target=flood, daemon=True)
        flooding.start()
        deadline = time.monotonic() + 10
        while count["peak"] < limit * 0.9 and time.monotonic() < deadline:  # the browser reads nothing yet
            time.sleep(0.01)
        stop.set()
        received = 0
        while True:  # now the browser reads it all, to the chat server's end
            data = browser.recv(65536)
            if not data:
                break
            received += len(data)
        browser.shutdown(socket.SHUT_WR)
        self.assertEqual(chat_server.recv(10), b"")  # the browser's end reached the chat server
        relay.join(10)
        flooding.join(10)
        self.assertFalse(relay.is_alive())
        self.assertGreaterEqual(count["peak"], limit * 0.9, "the browser's queue never filled")
        self.assertLessEqual(count["peak"], limit)
        self.assertEqual(received, count["flooded"])


if __name__ == "__main__":
    if not hasattr(look.os, "getuid"):
        look.os.getuid = lambda: 1000  # Windows: no accounts by number; the proxy skips that check there anyway
    unittest.main(verbosity=1)
