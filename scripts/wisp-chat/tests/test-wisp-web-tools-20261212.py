#!/usr/bin/env python3
"""Tests for wisp-web-tools-mcp-20261212.py, with a fake search service and a fake web server on 127.0.0.1.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-web-tools-20261212.py
Needs only Python (Linux or Windows). With WISP_LIVE_WEB=1 it also reads one real public page (https://example.com/).
"""
import gzip
import http.server
import importlib.util
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "wisp-web-tools-mcp-20261212.py"
_spec = importlib.util.spec_from_file_location("wisp_web_tools", SCRIPT)
web = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(web)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Test &amp; page</title>
<style>body { color: red }</style><script>var secret = "SCRIPT TEXT";</script></head>
<body><h1>Big heading</h1><p>First   paragraph with <b>bold</b> words.</p>
<ul><li>one</li><li>two</li></ul><noscript>NOSCRIPT TEXT</noscript><svg><text>SVG TEXT</text></svg>
<a href="/other">Other page</a> <a href="https://example.org/x">Outside</a> <a href="javascript:alert(1)">JS</a>
<p>Caf&eacute; &#8212; done</p></body></html>"""


def serve(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class FakeWeb(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, ctype, body, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_address[1]
        routes = {
            "/page": lambda: self._send(200, "text/html; charset=utf-8", PAGE.encode()),
            "/host": lambda: self._send(200, "text/plain", f"Host={self.headers.get('Host')} "
                                                           f"Cookie={self.headers.get('Cookie')}".encode()),
            "/big": lambda: self._send(200, "text/plain", b"x" * 3_000_000),
            "/png": lambda: self._send(200, "image/png", b"\x89PNG...."),
            "/gzip": lambda: self._send(200, "text/html", gzip.compress(PAGE.encode()),
                                        [("Content-Encoding", "gzip")]),
            "/latin1": lambda: self._send(200, "text/plain; charset=iso-8859-1", "Café olé".encode("latin-1")),
            "/redir-ok": lambda: self._send(302, "text/plain", b"", [("Location", "/page")]),
            "/redir-private": lambda: self._send(301, "text/plain", b"",
                                                 [("Location", f"http://private.test:{port}/page")]),
            "/redir-loop": lambda: self._send(302, "text/plain", b"", [("Location", "/redir-loop")]),
            "/redir-ftp": lambda: self._send(302, "text/plain", b"", [("Location", "ftp://public.test/file")]),
        }
        routes.get(self.path, lambda: self._send(404, "text/plain", b"nope"))()


class FakeSearx(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        FakeSearx.last_path = self.path
        body = json.dumps({
            "query": "q",
            "answers": [{"answer": "Forty-two"}],
            "results": [{"title": f"Result {i}", "url": f"https://example.com/{i}",
                         "content": f"Snippet   {i}"} for i in range(1, 13)],
            "unresponsive_engines": [],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class AddressTests(unittest.TestCase):
    def test_public(self):
        for a in ("8.8.8.8", "1.1.1.1", "93.184.215.14", "2606:4700:4700::1111", "::ffff:8.8.8.8"):
            self.assertTrue(web.address_is_public(a), a)

    def test_not_public(self):
        for a in ("127.0.0.1", "127.255.0.1", "10.1.2.3", "172.16.0.1", "172.31.255.255", "10.20.30.40",
                  "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.251", "239.255.255.250", "240.0.0.1",
                  "255.255.255.255", "198.18.0.1", "192.0.2.1", "198.51.100.1", "203.0.113.9", "192.0.0.8",
                  "::", "::1", "fe80::1", "fe80::1%eth0", "fc00::1", "fd12:3456::1", "fec0::1", "ff02::1", "ff0e::1",
                  "::ffff:127.0.0.1", "::ffff:10.0.0.1", "64:ff9b::7f00:1", "64:ff9b:1::1", "2002:7f00:1::1",
                  "2001::1", "2001:db8::1", "3fff::1", "100::1", "::127.0.0.1", "not an address", ""):
            self.assertFalse(web.address_is_public(a), a)


class TargetTests(unittest.TestCase):
    def setUp(self):
        self._resolve = web.RESOLVE
        table = {"public.test": ["93.184.215.14"], "private.test": ["10.0.0.1"],
                 "mixed.test": ["93.184.215.14", "172.16.5.4"], "v6.test": ["2606:4700:4700::1111"],
                 "loop.test": ["127.0.0.1"], "xn--caf-dma.test": ["93.184.215.14"]}

        def fake(host, port, type=0):
            if host in table:
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in table[host]]
            raise socket.gaierror("unknown")
        web.RESOLVE = fake

    def tearDown(self):
        web.RESOLVE = self._resolve

    def refused(self, url):
        with self.assertRaises(web.Refused, msg=url):
            web.check_target(url)

    def test_accepts(self):
        self.assertEqual(web.check_target("https://public.test/a?b=1#frag"),
                         ("https", "public.test", 443, "/a?b=1", ["93.184.215.14"]))
        self.assertEqual(web.check_target("http://public.test")[3], "/")
        self.assertEqual(web.check_target("HTTP://PUBLIC.TEST:80/x")[:3], ("http", "public.test", 80))
        self.assertEqual(web.check_target("https://café.test/été")[1:4],
                         ("xn--caf-dma.test", 443, "/%C3%A9t%C3%A9"))
        self.assertEqual(web.check_target("https://v6.test/")[4], ["2606:4700:4700::1111"])

    def test_refuses(self):
        for url in ("", "ftp://public.test/", "file:///etc/passwd", "javascript:alert(1)", "public.test/page",
                    "http://user:pw@public.test/", "http://user@public.test/", "http://public.test:8080/",
                    "https://public.test:80/", "http://public.test:99999/", "http://private.test/",
                    "http://mixed.test/", "http://loop.test/", "http://127.0.0.1/", "http://[::1]/",
                    "http://172.20.0.1/", "http://169.254.169.254/latest/meta-data/", "http://public.test/a b",
                    "http://public.test/\x00", "http://" + "a" * 3000 + ".test/", "http:///nohost"):
            self.refused(url)

    def test_unknown_name_fails(self):
        with self.assertRaises(web.Failed):
            web.check_target("https://nowhere.test/")


class FetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = serve(FakeWeb)
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self._saved = (web.RESOLVE, web.PORTS, web.address_is_public)
        table = {"public.test": "127.0.0.1", "private.test": "10.0.0.1"}

        def fake(host, port, type=0):
            if host in table:
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], port))]
            raise socket.gaierror("unknown")
        real = web.address_is_public
        web.RESOLVE = fake
        web.PORTS = {"http": self.port, "https": 443}  # the fake web server's port stands in for 80
        web.address_is_public = lambda a: a == "127.0.0.1" or real(a)  # the fake server counts as public here

    def tearDown(self):
        web.RESOLVE, web.PORTS, web.address_is_public = self._saved

    def url(self, path):
        return f"http://public.test:{self.port}{path}"

    def read(self, path):
        entry = {}
        return web.read_page(self.url(path), entry), entry

    def test_page_text(self):
        text, entry = self.read("/page")
        self.assertTrue(text.startswith(web.UNTRUSTED))
        self.assertIn("Title: Test & page", text)
        self.assertIn("# Big heading", text)
        self.assertIn("First paragraph with bold words.", text)
        self.assertIn("- one\n- two", text)
        self.assertIn("Café — done", text)
        for hidden in ("SCRIPT TEXT", "color: red", "NOSCRIPT TEXT", "SVG TEXT"):
            self.assertNotIn(hidden, text)
        self.assertIn(f"- Other page: http://public.test:{self.port}/other", text)
        self.assertIn("- Outside: https://example.org/x", text)
        self.assertNotIn("javascript:", text)
        self.assertEqual(entry["status"], 200)

    def test_host_header_and_no_cookies(self):
        text, _ = self.read("/host")
        self.assertIn(f"Host=public.test:{self.port}", text)  # connected to the checked address, under the name
        self.assertIn("Cookie=None", text)

    def test_redirects(self):
        self.assertIn("Big heading", self.read("/redir-ok")[0])
        for path in ("/redir-private", "/redir-loop", "/redir-ftp"):
            with self.assertRaises(web.Refused, msg=path):
                self.read(path)

    def test_size_cap(self):
        text, entry = self.read("/big")
        self.assertIn("only its start was read", text)
        self.assertLessEqual(len(text), web.MAX_CHARS)
        self.assertEqual(entry["bytes"], web.MAX_BYTES)

    def test_types_and_errors(self):
        with self.assertRaises(web.Refused):
            self.read("/png")
        with self.assertRaises(web.Failed):
            self.read("/missing")
        self.assertIn("Big heading", self.read("/gzip")[0])
        self.assertIn("Café olé", self.read("/latin1")[0])

    def test_closed_port_fails(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            closed = s.getsockname()[1]
        web.PORTS = {"http": closed, "https": 443}
        with self.assertRaises(web.Failed):
            web.read_page(f"http://public.test:{closed}/page", {})


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.saved = web.SEARXNG_PORT

    def tearDown(self):
        web.SEARXNG_PORT = self.saved

    def test_results(self):
        server = serve(FakeSearx)
        web.SEARXNG_PORT = server.server_address[1]
        try:
            entry = {}
            text = web.search("  cats   and dogs ", 3, entry)
        finally:
            server.shutdown()
            server.server_close()
        self.assertIn("q=cats+and+dogs", FakeSearx.last_path)
        self.assertIn("format=json", FakeSearx.last_path)
        self.assertTrue(text.startswith(web.UNTRUSTED))
        self.assertIn("Answer: Forty-two", text)
        self.assertIn("3. Result 3\n   https://example.com/3\n   Snippet 3", text)
        self.assertNotIn("Result 4", text)
        self.assertEqual(entry["results"], 12)

    def test_count_bounds(self):
        server = serve(FakeSearx)
        web.SEARXNG_PORT = server.server_address[1]
        try:
            self.assertIn("10. Result 10", web.search("x", 99, {}))
            self.assertNotIn("11. Result", web.search("x", 99, {}))
            self.assertIn("5. Result 5", web.search("x", "not a number", {}))
        finally:
            server.shutdown()
            server.server_close()

    def test_refusals_and_down(self):
        with self.assertRaises(web.Refused):
            web.search("   ", 5, {})
        with self.assertRaises(web.Refused):
            web.search("x" * 500, 5, {})
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            web.SEARXNG_PORT = s.getsockname()[1]
        with self.assertRaises(web.Failed) as caught:
            web.search("cats", 5, {})
        self.assertRegex(str(caught.exception), "isn't (answering|running)")


class ParserTests(unittest.TestCase):
    def test_unclosed_and_nested(self):
        parser = web._TextParser("https://x.test/")
        parser.feed("<p>a<script>b<p>c</script>d</p><template><p>t</p></template><p>e<br>f</p>")
        parser.close()
        self.assertEqual(web.tidy("".join(parser.parts)), "ad\n\ne\nf")

    def test_link_limit(self):
        parser = web._TextParser("https://x.test/")
        parser.feed("".join(f'<a href="/p{i}">p{i}</a>' for i in range(100)) + '<a href="/p1">again</a>')
        parser.close()
        self.assertEqual(len(parser.links), web.MAX_LINKS)

    def test_tidy(self):
        self.assertEqual(web.tidy(" a \t b \n\n\n\n c \r\n"), "a b\n\nc")


class ProtocolTests(unittest.TestCase):
    """The real script over stdin and stdout, as llama-server runs it."""

    def run_server(self, lines, home):
        env = dict(os.environ, HOME=home, USERPROFILE=home)
        proc = subprocess.run([sys.executable, "-I", str(SCRIPT)], input="\n".join(lines) + "\n", env=env,
                              capture_output=True, text=True, timeout=60, encoding="utf-8")
        return [json.loads(line) for line in proc.stdout.splitlines()], proc

    def test_conversation(self):
        with tempfile.TemporaryDirectory() as home:
            replies, proc = self.run_server([
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "llama.cpp", "version": "1.0"}}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                            "params": {"name": "read_page", "arguments": {"url": "file:///etc/passwd"}}}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                            "params": {"name": "read_page", "arguments": {"url": "http://10.0.0.1/admin"}}}),
                json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "rm_rf"}}),
                json.dumps({"jsonrpc": "2.0", "id": 6, "method": "resources/list"}),
                "{not json",
                json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 3}}),
            ], home)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            by_id = {r.get("id"): r for r in replies}
            self.assertEqual(len(replies), 8)  # the two notifications get no reply
            self.assertEqual(by_id[1]["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "wisp-web-tools")
            self.assertEqual([t["name"] for t in by_id[2]["result"]["tools"]], ["search", "read_page"])
            for i in (3, 4, 5):
                self.assertTrue(by_id[i]["result"]["isError"], i)
                self.assertTrue(by_id[i]["result"]["content"][0]["text"].startswith("Not done:"), i)
            self.assertIn("only http:// and https://", by_id[3]["result"]["content"][0]["text"])
            self.assertIn("isn't on the public internet", by_id[4]["result"]["content"][0]["text"])
            self.assertEqual(by_id[6]["error"]["code"], -32601)
            self.assertEqual(by_id[None]["error"]["code"], -32700)
            self.assertEqual(by_id[7]["result"], {})
            log = pathlib.Path(home, "astra-wisp", "logs", "wisp-web-tools-20261212.log").read_text("utf-8")
            entries = [json.loads(line) for line in log.splitlines()]
            self.assertEqual([e["event"] for e in entries], ["call", "done"] * 3)
            self.assertEqual(entries[2]["url"], "http://10.0.0.1/admin")
            self.assertTrue(entries[3]["outcome"].startswith("refused:"))

    def test_unknown_protocol_version_gets_ours(self):
        with tempfile.TemporaryDirectory() as home:
            replies, _ = self.run_server([json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                                      "params": {"protocolVersion": "1999-01-01"}})], home)
        self.assertEqual(replies[0]["result"]["protocolVersion"], web.PROTOCOLS[0])

    def test_no_log_no_call(self):
        saved = web.LOG
        with tempfile.TemporaryDirectory() as home:
            web.LOG = home  # a folder, so the log line can't be written
            try:
                result = web.call_tool({"name": "read_page", "arguments": {"url": "https://example.com/"}})
            finally:
                web.LOG = saved
        self.assertTrue(result["isError"])
        self.assertIn("log can't be written", result["content"][0]["text"])


@unittest.skipUnless(os.environ.get("WISP_LIVE_WEB") == "1", "set WISP_LIVE_WEB=1 to read a real page")
class LiveTests(unittest.TestCase):
    def test_example_com(self):
        entry = {}
        text = web.read_page("https://example.com/", entry)
        self.assertIn("Example Domain", text)
        self.assertEqual(entry["status"], 200)

    def test_names_that_point_home_are_refused(self):
        for url in ("http://localhost/", "http://127.0.0.1.nip.io/", "http://2130706433/", "http://0x7f.1/"):
            with self.assertRaises((web.Refused, web.Failed), msg=url):
                web.read_page(url, {})


if __name__ == "__main__":
    unittest.main(verbosity=1)
