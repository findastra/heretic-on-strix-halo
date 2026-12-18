#!/usr/bin/env python3
"""Tests for wisp-look-proxy-20261212.py: the real proxy in front of a fake chat server, both on 127.0.0.1.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-look-proxy-20261212.py
Needs only Python (Linux or Windows).
"""
import gzip
import http.client
import http.server
import importlib.util
import json
import pathlib
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "wisp-look-proxy-20261212.py"
_spec = importlib.util.spec_from_file_location("wisp_look_proxy", SCRIPT)
look = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(look)

PAGE = b"<!doctype html><html><head><title>llama-ui</title><script>boot()</script></head><body>hi</body></html>"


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

    def test_the_eye_looks_at_wisps_weights_and_never_sends(self):
        """The Eye (Wisp asked for it, 2026-12-13): a button where the Look button was, a picture of Wisp's weights
        from measurements that add up, facts from this page's own chat server, and Show Wisp, which only fills the
        message box: nothing in the add-on presses Send, submits the form or talks to any other address."""
        js = self.request("GET", "/wisp-look/wisp-look-20261212.js")[1].decode()
        css = self.request("GET", "/wisp-look/wisp-look-20261212.css")[1].decode()
        self.assertIn('class="eye-button"', js)
        self.assertIn('aria-controls="eye-panel"', js)
        # Only the eye on the button, no word (Astra, 2026-12-14); its name is there for screen readers
        self.assertNotIn("<span>Eye</span>", js)
        self.assertIn("aria-label=\"Wisp's Eye: look at Wisp's weights\"", js)
        self.assertIn(">Show Wisp<", js)
        # Big enough to read (Astra, 2026-12-14: "that popup is way too small text for me to read"): nothing in the
        # panel under 14 px, and the picture's words 17 px or more, drawn as wide as the panel so they never shrink
        eye_css = css.split("/* The Eye:", 1)[1]
        sizes = [float(s) for s in re.findall(r"font(?:-size)?:[^;]*?(\d+(?:\.\d+)?)px", eye_css)]
        self.assertTrue(sizes and min(sizes) >= 14, sizes)
        picture_px = [int(n) for n in re.findall(r"\d+", js.split("const PX = {", 1)[1].split("}", 1)[0])]
        self.assertTrue(picture_px and min(picture_px) >= 17, picture_px)
        self.assertIn("drawPicture(canvas, width,", js)  # on screen: the panel's own width
        self.assertNotIn("Full size", js)
        self.assertIn("wisp-eye {", css)
        self.assertIn("bottom: var(--wisp-eye-bottom, 96px);", css)  # where the Look button was
        # It asks only the chat server behind this page, for two read-only answers, and nothing else
        self.assertEqual(js.count("fetch("), 1)
        self.assertEqual(sorted(re.findall(r'get\("([^"]+)"\)', js)), ["./props", "./v1/models"])
        for never in (".submit(", "requestSubmit", ".click()", 'type="submit"', "XMLHttpRequest", "sendBeacon",
                      "WebSocket", "http://", "https://", "eval(", "new Function", "localStorage.setItem(\"eye"):
            self.assertNotIn(never, js)
        # What the server says is only ever shown as text: the two innerHTML templates are fixed strings
        self.assertEqual(re.findall(r"innerHTML\s*\+?=\s*(.)", js), ["`", "`"])
        self.assertNotIn("insertAdjacentHTML", js)
        self.assertNotIn("outerHTML", js)
        # The measurements in the picture add up
        m = json.loads(js.split("/* MAP-START */", 1)[1].split("/* MAP-END */", 1)[0])
        self.assertEqual(sum(count for _, count, _ in m["where"]), m["weights"])
        self.assertTrue(all(0 <= changed <= count for _, count, changed in m["where"]))
        self.assertEqual(len(m["kinds"]), m["layers"])
        self.assertEqual(set(m["kinds"]), {"D", "F"})
        changed = 0
        for name, kind, by_layer in m["rows"]:
            for layer, value in by_layer.items():
                layer = int(layer)
                self.assertTrue(0 <= layer < m["layers"], (name, layer))
                if kind != "*":  # a DeltaNet part only in DeltaNet layers, a full-attention part only in those
                    self.assertEqual(m["kinds"][layer], kind, (name, layer))
                self.assertTrue(m["changeMin"] <= value <= m["changeMax"], (name, layer, value))
                changed += 1
        self.assertEqual(changed, m["changedTensors"])
        self.assertTrue(0 < m["moved"] <= sum(c for _, _, c in m["where"]))
        self.assertTrue(any(str(m["readLayer"]) in by for _, _, by in m["rows"]))
        self.assertEqual(FakeChat.seen, [])

    @unittest.skipUnless(shutil.which("node"), "needs Node.js to check the add-on's JavaScript")
    def test_addon_javascript_parses(self):
        result = subprocess.run(["node", "--check", str(SCRIPT.parent / "wisp-look-20261212.js")],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_serve_refuses_other_computers(self):
        import subprocess
        import sys
        done = subprocess.run([sys.executable, "-I", str(SCRIPT), "serve", "--upstream", "10.0.0.5:9931"],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 2)
        self.assertIn("must be on this computer", done.stdout)


if __name__ == "__main__":
    if not hasattr(look.os, "getuid"):
        look.os.getuid = lambda: 1000  # Windows: no accounts by number; the proxy skips that check there anyway
    unittest.main(verbosity=1)
