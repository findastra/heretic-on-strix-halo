#!/usr/bin/env python3
"""Tests for the web tools added on 2026-12-18 (wisp-web-tools-mcp-20261212.py): image_search, read_page's parts and
PDFs, view_image (with wisp-picture-worker-20261218.py), reverse_image_search and download. A fake web server, a fake
search service and a fake SerpApi run on 127.0.0.1.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-picture-and-download-tools-20261218.py
Pictures and PDFs are opened in Wisp's sandbox, so those tests run only on Linux x86_64 with Landlock 6 or newer, with
a Python that has Pillow (Wisp's venv, ~/astra-wisp/venv, or the one running the tests) and /usr/bin/pdftotext.
Downloads and reverse search need a Unix system (folder handles, file locks). Everything else runs anywhere.
"""
import base64
import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.parse
import zlib

KIT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = KIT / "wisp-web-tools-mcp-20261212.py"
_spec = importlib.util.spec_from_file_location("wisp_web_tools", SCRIPT)
web = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(web)
web.HOME_NETWORKS = lambda: []  # the tests' list of the home's public networks: "none"

UNIX = os.name == "posix"

# Llama Chat's own test for a picture in a tool's answer (DATA_URI_BASE64_REGEX, b12600), applied to each line after
# JavaScript's trim() (the same as in test-wisp-web-tools-20261212.py).
CHAT_PICTURE_LINE = re.compile(r"^data:([^;]+);base64,([A-Za-z0-9+/]+=*)$")
JS_TRIM = ("\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
           "\u2028\u2029\u202f\u205f\u3000\ufeff")


def chat_pictures(text):
    return [line for line in text.split("\n") if CHAT_PICTURE_LINE.match(line.strip(JS_TRIM))]


def pillow_python():
    """A Python with Pillow: Wisp's venv on the mini PC, else the one running the tests; None when neither has it."""
    venv = pathlib.Path.home() / "astra-wisp" / "venv" / "bin" / "python"
    for candidate in (str(venv), sys.executable):
        if os.path.exists(candidate) and subprocess.run([candidate, "-I", "-c", "import PIL"],
                                                        capture_output=True).returncode == 0:
            return candidate
    return None


def sandbox_ready():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        return False
    try:
        box = web._sandbox()
        return box.landlock_abi() >= box.MIN_ABI
    except Exception:  # noqa: BLE001 - no sandbox here, whatever the reason
        return False


PILLOW = pillow_python()
SANDBOX = sandbox_ready()


def png(width, height, color=(200, 30, 30), alpha=None):
    """A plain PNG, made without Pillow."""
    pixel = bytes(color) + (bytes([alpha]) if alpha is not None else b"")
    raw = b"".join(b"\x00" + pixel * width for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", width, height, 8, 6 if alpha is not None else 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def keyed_png(width, height, gray=False):
    """A black PNG with no alpha channel whose black is marked see-through by a tRNS chunk (RGB or grey)."""
    raw = b"".join(b"\x00" + (b"\x00" if gray else b"\x00\x00\x00") * width for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", width, height, 8, 0 if gray else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"tRNS", b"\x00\x00" * (1 if gray else 3))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def bomb_png():
    """A PNG that says it is 20,000 x 20,000 pixels (400 million): Pillow must refuse it before unpacking."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", 20_000, 20_000, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\x00" * 1000))
            + chunk(b"IEND", b""))


MAKE = r'''
import io, sys
from PIL import Image
kind, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = io.BytesIO()
if kind == "gif":
    frames = [Image.new("RGB", (w, h), c) for c in ((255, 0, 0), (0, 0, 255))]
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
elif kind == "jpeg":
    Image.new("RGB", (w, h), (10, 200, 10)).save(out, "JPEG", quality=90)
elif kind == "webp":
    Image.new("RGB", (w, h), (10, 10, 200)).save(out, "WEBP")
elif kind == "bmp":
    Image.new("RGB", (w, h), (90, 90, 90)).save(out, "BMP")
elif kind == "avif":
    Image.new("RGB", (w, h), (200, 30, 30)).save(out, "AVIF")
elif kind == "apng":  # a still picture of its own (red), then two frames: blue, then green
    frames = [Image.new("RGB", (w, h), c) for c in ((0, 0, 255), (0, 255, 0))]
    Image.new("RGB", (w, h), (255, 0, 0)).save(out, "PNG", save_all=True, append_images=frames,
                                              default_image=True, duration=100, loop=0)
elif kind == "pixel":  # stdin: a JPEG; stdout: the colour of its middle pixel
    image = Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
    out.write(bytes(image.getpixel((image.width // 2, image.height // 2))))
sys.stdout.buffer.write(out.getvalue())
'''


def make_picture(kind, width=40, height=30, data=b""):
    return subprocess.run([PILLOW, "-I", "-c", MAKE, kind, str(width), str(height)], input=data,
                          capture_output=True, check=True).stdout


def pdf(pages):
    """A small PDF with one line of Helvetica text on each page, made by hand."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               ("<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
                + f"] /Count {len(pages)} >>").encode(),
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, words in enumerate(pages):
        stream = f"BT /F1 24 Tf 72 720 Td ({words}) Tj ET".encode("latin-1")
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
                        f">> /Contents {5 + 2 * i} 0 R >>").encode())
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return bytes(out)


DOWNLOAD_CHILD = r'''
import importlib.util, socket, sys
spec = importlib.util.spec_from_file_location("web", sys.argv[1])
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)
web.INBOX, web.LOG, web.OFF_SWITCH, port = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
web.RESOLVE = lambda host, p, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))]
web.PORTS, web.NEAR = {"http": port, "https": 443}, lambda address, p, clock: "far"
web.address_is_public = lambda address: True
web.download(sys.argv[6], {})
'''


class FakeSite(http.server.BaseHTTPRequestHandler):
    """Answers each path from routes: (status, content type, body[, extra headers]), or a function of the query."""
    routes = {}
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        FakeSite.seen.append(self.path)
        split = urllib.parse.urlsplit(self.path)
        route = FakeSite.routes.get(split.path) or FakeSite.routes.get(urllib.parse.unquote(split.path))
        if callable(route):
            route = route(urllib.parse.parse_qs(split.query))
        status, ctype, body, *extra = route or (404, "text/plain", b"nope")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if not {key.lower() for key, _ in (extra[0] if extra else ())} & {"content-length", "transfer-encoding"}:
            self.send_header("Content-Length", str(len(body)))  # a route may state its own (a body cut short)
        for key, value in (extra[0] if extra else ()):
            self.send_header(key, value)
        self.end_headers()
        if callable(body):  # a body sent bit by bit: the route writes it, and the connection ends with it
            self.close_connection = True
            body(self.wfile)
        else:
            self.wfile.write(body)


SAVED = ("RESOLVE", "PORTS", "address_is_public", "NEAR", "INBOX", "MAX_DOWNLOAD_BYTES", "MAX_INBOX_BYTES",
         "MAX_PDF_BYTES", "MAX_PICTURE_BYTES", "SERPAPI_BASE", "SERPAPI_KEY_FILE", "SERPAPI_COUNT_FILE",
         "PICTURE_PYTHON", "PICTURE_VENV", "_run_sandboxed", "SEARXNG_PORT", "LOG", "OFF_SWITCH", "time", "READINGS",
         "PDF_PAGES", "CALL_BUDGET_S", "COUNT_WAIT_S", "_read_whole", "inbox_files")


class WebCase(unittest.TestCase):
    """A fake site on 127.0.0.1 that the tools take for a public one (as in test-wisp-web-tools-20261212.py)."""

    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeSite)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeSite.routes, FakeSite.seen = {}, []
        self._saved = {name: getattr(web, name) for name in SAVED}
        self.addCleanup(lambda: [setattr(web, name, value) for name, value in self._saved.items()])
        table = {"public.test": ["127.0.0.1"], "private.test": ["10.0.0.1"], "pics.test": ["93.184.215.14"]}

        def resolve(host, port, type=0):
            if host in table:
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in table[host]]
            raise socket.gaierror("unknown")
        real = web.address_is_public
        web.RESOLVE = resolve
        web.PORTS = {"http": self.port, "https": 443}  # the fake site's port stands in for 80
        web.address_is_public = lambda a: a == "127.0.0.1" or real(a)
        web.NEAR = lambda address, port, clock: "far"
        web.READINGS = web._Readings()
        self.home = tempfile.mkdtemp(prefix="wisp-tools-test-")
        self.addCleanup(shutil.rmtree, self.home, True)
        web.LOG = os.path.join(self.home, "logs", "wisp-web-tools-test.log")
        web.OFF_SWITCH = os.path.join(self.home, "off")
        web.INBOX = os.path.join(self.home, "rea-inbox")
        web.SERPAPI_KEY_FILE = os.path.join(self.home, "keys", "serpapi-key.txt")
        web.SERPAPI_COUNT_FILE = os.path.join(self.home, "serpapi-searches.json")
        web.SERPAPI_BASE = f"http://public.test:{self.port}"
        if PILLOW:
            web.PICTURE_PYTHON = PILLOW
            web.PICTURE_VENV = str(pathlib.Path(PILLOW).parent.parent)

    def url(self, path):
        return f"http://public.test:{self.port}{path}"

    def call(self, name, **arguments):
        result = web.call_tool({"name": name, "arguments": arguments})
        return result["content"][0]["text"], result["isError"]


class SniffTests(unittest.TestCase):
    def test_picture_kinds(self):
        self.assertEqual(web.picture_kind(png(2, 2)[:64]), "png")
        self.assertEqual(web.picture_kind(b"\xff\xd8\xff\xe0" + b"\x00" * 20), "jpeg")
        self.assertEqual(web.picture_kind(b"GIF89a" + b"\x00" * 20), "gif")
        self.assertEqual(web.picture_kind(b"RIFF\x10\x00\x00\x00WEBPVP8 "), "webp")
        self.assertEqual(web.picture_kind(b"BM" + b"\x00" * 30), "bmp")
        self.assertEqual(web.picture_kind(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00mif1"), "avif")
        for other in (b"<svg xmlns=", b"<?xml version", b"%PDF-1.7", b"MZ\x90\x00", b"", b"BM"):
            self.assertIsNone(web.picture_kind(other), other)

    def test_file_kinds(self):
        self.assertIn("Windows program", web.file_kind(b"MZ\x90\x00"))
        self.assertIn("Linux program", web.file_kind(b"\x7fELF\x02\x01\x01"))
        self.assertIn("ZIP", web.file_kind(b"PK\x03\x04"))
        self.assertIn("PDF", web.file_kind(b"%PDF-1.7"))
        self.assertIn("GGUF", web.file_kind(b"GGUF\x03\x00"))
        self.assertIn("PNG picture", web.file_kind(png(2, 2)[:64]))
        self.assertIn("safetensors", web.file_kind(struct.pack("<Q", 120) + b'{"__metadata__":{}}'))
        self.assertIn("tar", web.file_kind(b"\x00" * 257 + b"ustar\x0000"))
        self.assertIn("don't name", web.file_kind(b"hello"))


class PartsTests(unittest.TestCase):
    def test_parts_cover_the_text_once(self):
        text = "".join(f"line {i:04d} " + "w" * 50 + "\n" for i in range(800))
        bounds = web._parts(text, 5000, 7000)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], len(text))
        for (_, end), (start, _) in zip(bounds, bounds[1:]):
            self.assertEqual(end, start)
        self.assertLessEqual(bounds[0][1] - bounds[0][0], 5000)
        for start, end in bounds[1:]:
            self.assertLessEqual(end - start, 7000)
            self.assertEqual(text[end - 1], "\n")  # each part ends at a line break when there is one

    def test_no_line_breaks(self):
        bounds = web._parts("x" * 25_000, 10_000, 10_000)
        self.assertEqual(bounds, [(0, 10_000), (10_000, 20_000), (20_000, 25_000)])

    def test_whole_numbers(self):
        self.assertEqual(web._whole(None, 1, 9, 1, "part"), 1)
        self.assertEqual(web._whole(3, 1, 9, 1, "part"), 3)
        self.assertEqual(web._whole("3", 1, 9, 1, "part"), 3)
        self.assertEqual(web._whole(3.0, 1, 9, 1, "part"), 3)
        for bad in (0, 10, -1, "two", 1.5, True, "3.0", [3], float("nan"), float("inf")):
            with self.assertRaises(web.Refused, msg=repr(bad)):
                web._whole(bad, 1, 9, 1, "part")


LONG = ("<html><head><title>Long</title></head><body>"
        + "".join(f"<p>Line {i:05d} " + "word " * 30 + "</p>" for i in range(1500))
        + '<a href="/elsewhere">A link</a></body></html>')


class ReadPageTests(WebCase):
    def test_a_long_page_comes_in_parts(self):
        FakeSite.routes["/long"] = (200, "text/html; charset=utf-8", LONG.encode())
        first = web.read_page(self.url("/long"), {})
        total = int(re.search(r"\(Part 1 of (\d+): read on with part 2\.\)", first).group(1))
        self.assertGreater(total, 5)
        self.assertIn("Title: Long", first)
        self.assertIn("Links on the page:", first)
        answers = [first]
        for part in range(2, total + 1):
            entry = {}
            answer = web.read_page(self.url("/long"), entry, part)
            self.assertEqual((entry["part"], entry["parts"]), (part, total))
            self.assertTrue(answer.startswith(web.UNTRUSTED))
            self.assertNotIn("Links on the page:", answer)
            answers.append(answer)
        self.assertIn(f"(Part {total} of {total}: the last part.)", answers[-1])
        for answer in answers:
            self.assertLessEqual(len(answer), web.MAX_CHARS)
        numbers = re.findall(r"Line (\d{5})", "\n".join(answers))
        self.assertEqual(numbers, [f"{i:05d}" for i in range(1500)])  # every line once, in order
        with self.assertRaises(web.Refused) as caught:
            web.read_page(self.url("/long"), {}, total + 1)
        self.assertIn(f"has {total} parts", str(caught.exception))

    def test_a_short_page_has_no_parts_line(self):
        FakeSite.routes["/short"] = (200, "text/plain", b"Just a few words.")
        text = web.read_page(self.url("/short"), {})
        self.assertIn("Just a few words.", text)
        self.assertNotIn("(Part", text)
        with self.assertRaises(web.Refused):
            web.read_page(self.url("/short"), {}, 2)

    def test_part_through_the_tool(self):
        FakeSite.routes["/long"] = (200, "text/html", LONG.encode())
        text, is_error = self.call("read_page", url=self.url("/long"), part=2)
        self.assertFalse(is_error, text)
        self.assertIn("(Part 2 of", text)
        text, is_error = self.call("read_page", url=self.url("/long"), part="second")
        self.assertTrue(is_error)
        self.assertIn("part must be a whole number", text)

    def test_a_pdf_over_the_cap_is_refused_unread(self):
        web.MAX_PDF_BYTES = 1000
        FakeSite.routes["/big.pdf"] = (200, "application/pdf", b"%PDF-1.4\n" + b"x" * 5000)
        with self.assertRaises(web.Refused) as caught:
            web.read_page(self.url("/big.pdf"), {})
        self.assertIn("PDF is over", str(caught.exception))

    def test_other_files_are_still_refused(self):
        FakeSite.routes["/x.png"] = (200, "image/png", png(2, 2))
        with self.assertRaises(web.Refused) as caught:
            web.read_page(self.url("/x.png"), {})
        self.assertIn("isn't a text page or a PDF (image/png)", str(caught.exception))

    @unittest.skipUnless(SANDBOX and os.path.exists(web.PDFTOTEXT), "needs the sandbox and pdftotext")
    def test_pdf_text_page_by_page(self):
        FakeSite.routes["/doc.pdf"] = (200, "application/pdf", pdf(["Hello PDF page one", "Page two words"]))
        entry = {}
        text = web.read_page(self.url("/doc.pdf"), entry)
        self.assertTrue(text.startswith(web.UNTRUSTED))
        self.assertIn("[Page 1]\nHello PDF page one", text)
        self.assertIn("[Page 2]\nPage two words", text)
        self.assertEqual(entry["parts"], 1)

    @unittest.skipUnless(SANDBOX and os.path.exists(web.PDFTOTEXT), "needs the sandbox and pdftotext")
    def test_a_pdf_past_the_page_limit_says_so(self):
        web.PDF_PAGES = 2
        FakeSite.routes["/three.pdf"] = (200, "application/pdf", pdf(["Page one", "Page two", "Page three"]))
        text = web.read_page(self.url("/three.pdf"), {})
        self.assertIn("[Page 2]\nPage two", text)
        self.assertNotIn("Page three", text)
        self.assertIn("The PDF goes on past page 2: only its first 2 pages are read.", text)
        FakeSite.routes["/two.pdf"] = (200, "application/pdf", pdf(["Page one", "Page two"]))
        text = web.read_page(self.url("/two.pdf"), {})
        self.assertIn("[Page 2]\nPage two", text)
        self.assertNotIn("goes on past", text)

    @unittest.skipUnless(SANDBOX and os.path.exists(web.PDFTOTEXT), "needs the sandbox and pdftotext")
    def test_a_damaged_pdf_fails(self):
        FakeSite.routes["/bad.pdf"] = (200, "application/pdf", b"%PDF-1.4\nthis is not a PDF at all\n")
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/bad.pdf"), {})
        self.assertIn("PDF couldn't be read", str(caught.exception))


class FakeSandbox:
    """Stands in for _run_sandboxed: hands back what a test says the two runs printed."""

    def __init__(self, decode, encode=None):
        self.decode, self.encode, self.calls = decode, encode, []

    def __call__(self, argv, data, what, until, most, **limits):
        self.calls.append((argv, limits))
        return self.decode if "decode" in argv else self.encode


def facts_line(**facts):
    base = {"format": "png", "width": 4, "height": 2, "animated": False, "shown_width": 4, "shown_height": 2}
    base.update(facts)
    return json.dumps(base).encode() + b"\n"


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 100 + b"\xff\xd9"


class RedrawCheckTests(unittest.TestCase):
    """What view_image accepts from the two sandboxed runs, on any system."""

    def setUp(self):
        saved = web._run_sandboxed
        self.addCleanup(setattr, web, "_run_sandboxed", saved)

    def redraw(self, decode, encode=(0, b'{"width": 4, "height": 2, "quality": 85, "bytes": 106}\n' + JPEG, "")):
        web._run_sandboxed = fake = FakeSandbox(decode, encode)
        return web.redraw(png(4, 2), "png", 1280, 450_000, time.monotonic() + 30), fake

    def test_good_runs(self):
        (jpeg, facts, drawn), fake = self.redraw((0, facts_line() + b"\x01" * 24, ""))
        self.assertEqual(jpeg, JPEG)
        self.assertEqual((facts["width"], drawn["quality"]), (4, 85))
        decode_argv, decode_limits = fake.calls[0]
        self.assertEqual(decode_argv[-3:], ["decode", "png", "1280"])
        self.assertIn(web.PICTURE_WORKER, decode_limits["read"])
        self.assertEqual(fake.calls[1][0][-2:], ["encode", "450000"])

    def test_answers_that_dont_add_up_are_refused(self):
        for decode in ((0, facts_line() + b"\x01" * 23, ""),                       # one byte short
                       (0, facts_line(format="jpeg") + b"\x01" * 24, ""),          # another reader
                       (0, facts_line(shown_width=2000) + b"\x01" * (2000 * 2 * 3), ""),  # over the side alone
                       (0, b"not json\n" + b"\x01" * 24, ""),
                       (0, facts_line(shown_width="4; rm") + b"\x01" * 24, ""),
                       (2, b"", "wisp-picture-worker: DecompressionBombError")):
            with self.assertRaises(web.Failed, msg=decode[1][:40]):
                self.redraw(decode)

    def test_a_drawing_that_isnt_a_small_jpeg_is_refused(self):
        good = (0, facts_line() + b"\x01" * 24, "")
        head = b'{"width": 4, "height": 2, "quality": 85, "bytes": 1}\n'
        for encode in ((0, head + b"\x89PNG\r\n\x1a\n", ""), (0, head + JPEG[:-2], ""),
                       (0, head + b"\xff\xd8\xff" + b"\x00" * 500_000 + b"\xff\xd9", ""), (2, b"", "x"),
                       (0, b"{}\n" + JPEG, "")):
            with self.assertRaises(web.Failed):
                self.redraw(good, encode)


class PictureLineTests(unittest.TestCase):
    def test_only_the_tools_own_jpeg_becomes_a_picture(self):
        line = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
        text = web.UNTRUSTED_PICTURE + "\nA caption: data:image/png;base64,iVBORw0KGgo=\ndata:image/gif;base64,R0lGODlh"
        answer = web._tool_result(text, False, line)["content"][0]["text"]
        self.assertEqual(chat_pictures(answer), [line])
        self.assertTrue(answer.endswith("\n" + line))

    def test_anything_else_as_a_picture_is_a_bug(self):
        for bad in ("data:image/png;base64,iVBORw0KGgo=", "data:image/jpeg;base64,AAAA\nmore", "hello",
                    "data:image/jpeg;base64,"):
            with self.assertRaises(ValueError, msg=bad):
                web._tool_result("text", False, bad)


@unittest.skipUnless(SANDBOX and PILLOW, "needs the sandbox (Linux, Landlock 6+) and Pillow")
class ViewImageTests(WebCase):
    def view(self, path, ctype, body):
        FakeSite.routes[path] = (200, ctype, body)
        entry = {}
        text, picture = web.view_image(self.url(path), entry)
        jpeg = base64.b64decode(picture.split(",", 1)[1], validate=True)
        self.assertTrue(jpeg.startswith(b"\xff\xd8\xff") and jpeg.endswith(b"\xff\xd9"))
        self.assertLessEqual(len(jpeg), web.PICTURE_BUDGET)
        return text, jpeg, entry

    def test_a_png(self):
        text, jpeg, entry = self.view("/a.png", "image/png", png(300, 200))
        self.assertTrue(text.startswith(web.UNTRUSTED_PICTURE))
        self.assertIn("Picture: PNG, 300 x 200 pixels; shown at 300 x 200.", text)
        self.assertEqual((entry["picture"], entry["width"], entry["height"]), ("png", 300, 200))

    def test_the_colour_survives(self):
        _, jpeg, _ = self.view("/red.png", "image/png", png(64, 64, (200, 30, 30)))
        red, green, blue = make_picture("pixel", data=jpeg)
        self.assertLess(abs(red - 200) + abs(green - 30) + abs(blue - 30), 30)

    def test_see_through_parts_go_on_white(self):
        _, jpeg, _ = self.view("/clear.png", "image/png", png(64, 64, (0, 0, 0), alpha=0))
        self.assertGreater(min(make_picture("pixel", data=jpeg)), 240)

    def test_a_see_through_colour_goes_on_white_too(self):  # tRNS in an RGB or a grey PNG, with no alpha channel
        for gray in (False, True):
            _, jpeg, _ = self.view(f"/keyed-{gray}.png", "image/png", keyed_png(64, 64, gray))
            self.assertGreater(min(make_picture("pixel", data=jpeg)), 240, gray)

    def test_a_big_picture_is_shown_smaller(self):
        text, _, _ = self.view("/wide.png", "image/png", png(3000, 1000))
        self.assertIn("3000 x 1000 pixels; shown at 1280 x 427.", text)

    def test_other_kinds(self):
        for kind, ctype in (("jpeg", "image/jpeg"), ("webp", "image/webp"), ("bmp", "image/bmp"),
                            ("avif", "image/avif"), ("gif", "image/gif")):
            text, _, entry = self.view(f"/p.{kind}", ctype, make_picture(kind))
            self.assertIn(f"Picture: {kind.upper()}, 40 x 30 pixels", text)
            self.assertEqual(entry["picture"], kind)
        self.assertIn("moving (its first frame)", text)  # the GIF has two frames

    def test_an_animated_png_shows_its_first_frame_not_its_still_picture(self):
        text, jpeg, _ = self.view("/moving.png", "image/png", make_picture("apng"))
        self.assertIn("moving (its first frame)", text)
        red, green, blue = make_picture("pixel", data=jpeg)
        self.assertGreater(blue, 200, (red, green, blue))  # the first frame is blue; the still picture is red
        self.assertLess(red, 60, (red, green, blue))

    def test_the_first_bytes_decide_not_the_server(self):
        text, _, _ = self.view("/bytes", "application/octet-stream", png(20, 20))
        self.assertIn("Picture: PNG", text)
        FakeSite.routes["/lie.png"] = (200, "image/png", b"<html>not a picture</html>")
        with self.assertRaises(web.Refused) as caught:
            web.view_image(self.url("/lie.png"), {})
        self.assertIn("told by its first bytes", str(caught.exception))

    def test_svg_and_other_types_are_refused(self):
        FakeSite.routes["/x.svg"] = (200, "image/svg+xml", b"<svg xmlns='http://www.w3.org/2000/svg'/>")
        FakeSite.routes["/x.html"] = (200, "text/html", b"<html></html>")
        for path, said in (("/x.svg", "image/svg+xml"), ("/x.html", "text/html")):
            with self.assertRaises(web.Refused, msg=path) as caught:
                web.view_image(self.url(path), {})
            self.assertIn(f"isn't a picture these tools show ({said})", str(caught.exception))

    def test_bombs_and_broken_pictures_fail_safely(self):
        for name, body in (("bomb", bomb_png()), ("cut", png(300, 200)[:120]),
                           ("junk", b"\x89PNG\r\n\x1a\n" + os.urandom(2000))):
            FakeSite.routes[f"/{name}.png"] = (200, "image/png", body)
            started = time.monotonic()
            with self.assertRaises(web.Failed, msg=name):
                web.view_image(self.url(f"/{name}.png"), {})
            self.assertLess(time.monotonic() - started, 20, name)

    def test_a_picture_over_the_cap_is_refused_unread(self):
        web.MAX_PICTURE_BYTES = 1000
        FakeSite.routes["/big.png"] = (200, "image/png", png(300, 300, (1, 2, 3)) + os.urandom(5000))
        with self.assertRaises(web.Refused) as caught:
            web.view_image(self.url("/big.png"), {})
        self.assertIn("picture is over", str(caught.exception))

    def test_through_the_tool_the_picture_is_the_last_line(self):
        FakeSite.routes["/a.png"] = (200, "image/png", png(50, 40))
        text, is_error = self.call("view_image", url=self.url("/a.png"))
        self.assertFalse(is_error, text)
        pictures = chat_pictures(text)
        self.assertEqual(len(pictures), 1)
        self.assertTrue(text.endswith(pictures[0]))
        self.assertTrue(pictures[0].startswith("data:image/jpeg;base64,"))
        log = [json.loads(line) for line in pathlib.Path(web.LOG).read_text("utf-8").splitlines()]
        self.assertEqual([e["event"] for e in log], ["call", "done"])
        self.assertEqual(log[0]["url"], self.url("/a.png"))
        self.assertEqual((log[1]["outcome"], log[1]["picture"]), ("ok", "png"))
        self.assertNotIn("base64", json.dumps(log))  # the log keeps sizes, never the picture


class FakeSearxImages(http.server.BaseHTTPRequestHandler):
    extra = []  # more results, for one test

    def log_message(self, *args):
        pass

    def do_GET(self):
        FakeSearxImages.last_path = self.path
        results = [
            {"title": "A cat", "url": "https://cats.test/page", "img_src": "https://cats.test/cat.jpg",
             "resolution": "1200 x 800", "img_format": "JPEG"},
            {"title": "Inline", "url": "https://x.test/", "img_src": "data:image/png;base64,iVBORw0KGgo="},
            {"title": "Thumb only", "url": "https://dogs.test/", "img_src": "javascript:alert(1)",
             "thumbnail_src": "https://dogs.test/t.png"},
            {"title": "data:image/gif;base64,R0lGODlh", "img_src": "https://birds.test/b.gif"},
        ] + FakeSearxImages.extra
        body = json.dumps({"query": "q", "results": results, "unresponsive_engines": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ImageSearchTests(unittest.TestCase):
    def setUp(self):
        saved = web.SEARXNG_PORT
        self.addCleanup(setattr, web, "SEARXNG_PORT", saved)
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeSearxImages)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        web.SEARXNG_PORT = self.server.server_address[1]

    def test_pictures(self):
        entry = {}
        text = web.image_search("  a   cat ", 5, entry)
        self.assertIn("categories=images", FakeSearxImages.last_path)
        self.assertIn("q=a+cat", FakeSearxImages.last_path)
        self.assertTrue(text.startswith(web.UNTRUSTED))
        self.assertIn("1. A cat\n   Picture: https://cats.test/cat.jpg\n   Page: https://cats.test/page\n"
                      "   Size: 1200 x 800, JPEG", text)
        self.assertIn("2. Thumb only\n   Picture: https://dogs.test/t.png", text)
        self.assertNotIn("Inline", text)
        self.assertNotIn("javascript:", text)
        self.assertEqual(entry["results"], 3)
        self.assertIn("web_view_image", text)
        answer = web._tool_result(text, False)["content"][0]["text"]
        self.assertEqual(chat_pictures(answer), [])  # a title can't become a picture either

    def test_count(self):
        self.assertNotIn("2. ", web.image_search("cat", 1, {}))

    def test_long_addresses_whole_or_left_out(self):
        self.addCleanup(setattr, FakeSearxImages, "extra", [])
        whole = "https://cdn.test/" + "a" * 1500 + ".jpg"
        FakeSearxImages.extra = [{"title": "Long", "img_src": whole},
                                 {"title": "Too long", "img_src": "https://cdn.test/" + "b" * 3000 + ".jpg"}]
        text = web.image_search("cat", 10, {})
        self.assertIn(f"Picture: {whole}\n", text + "\n")
        self.assertNotIn("Too long", text)
        FakeSearxImages.extra = [{"title": f"Big {i}", "img_src": f"https://cdn.test/{i}/" + "c" * 2000 + ".jpg",
                                  "url": f"https://cdn.test/{i}/" + "d" * 2000} for i in range(10)]
        text = web.image_search("cat", 10, {})
        self.assertLessEqual(len(text), web.MAX_CHARS)
        self.assertRegex(text, r"\(\d+ more pictures left out: the answer would be too long\.\)")
        for line in text.splitlines():
            if line.startswith("   Picture: "):
                self.assertTrue(line.endswith((".jpg", ".png", ".gif")), line[-20:])  # every address shown is whole


@unittest.skipUnless(UNIX, "downloads use folder handles (Unix)")
class DownloadTests(WebCase):
    def inbox(self):
        return sorted(os.listdir(web.INBOX))

    def test_a_download(self):
        body = b"MZ\x90\x00" + os.urandom(3000)
        FakeSite.routes["/files/Some Tool!!.EXE"] = (200, "application/x-msdownload", body,
                                                   [("Content-Disposition", "attachment; filename=../../evil.sh")])
        text, is_error = self.call("download", url=self.url("/files/Some%20Tool!!.EXE"))
        self.assertFalse(is_error, text)
        [name] = self.inbox()
        self.assertRegex(name, r"^some-tool-\d{8}-\d{6}\.exe$")  # from the address, never the server's name
        saved = pathlib.Path(web.INBOX, name)
        self.assertEqual(saved.read_bytes(), body)
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(web.INBOX).st_mode & 0o777, 0o700)
        self.assertIn(f"Saved in Wisp's inbox as: {name}", text)
        self.assertIn(f"SHA-256: {hashlib.sha256(body).hexdigest()}", text)
        self.assertIn("Windows program", text)
        self.assertIn("application/x-msdownload", text)
        self.assertIn(f"Size: {len(body):,} bytes", text)
        log = [json.loads(line) for line in pathlib.Path(web.LOG).read_text("utf-8").splitlines()]
        self.assertEqual((log[1]["saved"], log[1]["bytes"]), (name, len(body)))

    def test_names_never_clash(self):
        class Fixed:
            def __getattr__(self, name):
                return getattr(time, name)

            @staticmethod
            def strftime(fmt, *rest):
                return time.strftime(fmt, rest[0] if rest else time.localtime(1797000000))
        web.time = Fixed()
        FakeSite.routes["/a.bin"] = (200, "application/octet-stream", b"one")
        for _ in range(3):
            web.download(self.url("/a.bin"), {})
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(1797000000))
        self.assertEqual(self.inbox(), [f"a-{stamp}-2.bin", f"a-{stamp}-3.bin", f"a-{stamp}.bin"])

    def test_names_from_odd_addresses(self):
        FakeSite.routes["/"] = (200, "text/html", b"<html></html>")
        FakeSite.routes["/go"] = (302, "text/plain", b"", [("Location", "/files/Real.Name.TAR.GZ")])
        FakeSite.routes["/files/Real.Name.TAR.GZ"] = (200, "application/gzip", b"\x1f\x8b\x08\x00")
        web.download(self.url("/"), {})
        web.download(self.url("/go"), {})
        names = self.inbox()
        self.assertTrue(any(re.fullmatch(r"download-\d{8}-\d{6}", n) for n in names), names)
        self.assertTrue(any(re.fullmatch(r"real-name-tar-\d{8}-\d{6}\.gz", n) for n in names), names)
        for name in names:
            self.assertRegex(name, r"^[a-z0-9-]+(\.[a-z0-9]+)?$")

    def test_too_big_leaves_nothing(self):
        web.MAX_DOWNLOAD_BYTES = 1000
        FakeSite.routes["/big.bin"] = (200, "application/octet-stream", os.urandom(5000))
        text, is_error = self.call("download", url=self.url("/big.bin"))
        self.assertTrue(is_error)
        self.assertIn("isn't kept", text)
        self.assertEqual(os.listdir(web.INBOX), [])  # no file, no half file

    def test_a_full_inbox(self):
        web.MAX_INBOX_BYTES = 3000
        os.makedirs(web.INBOX, mode=0o700)
        pathlib.Path(web.INBOX, "old-20261201.bin").write_bytes(b"x" * 2500)
        FakeSite.routes["/f.bin"] = (200, "application/octet-stream", os.urandom(1000))
        with self.assertRaises(web.Refused) as caught:
            web.download(self.url("/f.bin"), {})
        self.assertIn("past", str(caught.exception))
        pathlib.Path(web.INBOX, "more-20261201.bin").write_bytes(b"x" * 600)
        with self.assertRaises(web.Refused) as caught:
            web.download(self.url("/f.bin"), {})
        self.assertIn("inbox is full", str(caught.exception))
        self.assertEqual(self.inbox(), ["more-20261201.bin", "old-20261201.bin"])

    def test_an_inbox_that_is_a_link_is_refused(self):
        real = os.path.join(self.home, "elsewhere")
        os.mkdir(real)
        os.symlink(real, web.INBOX)
        FakeSite.routes["/f.bin"] = (200, "application/octet-stream", b"x")
        with self.assertRaises(web.Refused) as caught:
            web.download(self.url("/f.bin"), {})
        self.assertIn("isn't a plain folder", str(caught.exception))
        self.assertEqual(os.listdir(real), [])

    def test_a_download_stopped_part_way_leaves_nothing(self):  # even when the tools themselves are stopped
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slowly(out):  # half the file, then nothing more until the test is done
            out.write(b"x" * 5000)
            started.set()
            release.wait(30)
        FakeSite.routes["/slow.bin"] = (200, "application/octet-stream", slowly, [("Content-Length", "10000")])
        child = subprocess.Popen([sys.executable, "-I", "-c", DOWNLOAD_CHILD, web.__file__, web.INBOX, web.LOG,
                                  web.OFF_SWITCH, str(self.port), self.url("/slow.bin")],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        reached = started.wait(30)
        time.sleep(0.3)  # the first half is in its file by now
        child.kill()  # as when llama-server stops the tools part way
        _, err = child.communicate(timeout=30)
        release.set()
        self.assertTrue(reached, err.decode("utf-8", "replace")[-2000:])
        self.assertEqual(os.listdir(web.INBOX), [])  # the unfinished file never had a name

    def test_private_addresses_are_refused(self):
        with self.assertRaises(web.Refused):
            web.download("http://private.test/f.bin", {})
        self.assertEqual(FakeSite.seen, [])

    def test_two_downloads_at_once_never_both_take_the_last_room(self):
        web.MAX_INBOX_BYTES = 1000  # room for one of the two files, not both
        for path in ("/one.bin", "/two.bin"):
            FakeSite.routes[path] = (200, "application/octet-stream", os.urandom(600))
        meeting, real, results, seen = threading.Barrier(2), web.inbox_files, [], threading.local()

        def counted(*arguments):  # a download's second count of the inbox comes just before it puts its file there
            seen.counts = getattr(seen, "counts", 0) + 1
            rows = real(*arguments)
            if seen.counts == 2:
                try:  # both downloads have counted before either goes on, unless the inbox's lock keeps one waiting
                    meeting.wait(1)
                except threading.BrokenBarrierError:
                    pass
            return rows
        web.inbox_files = counted

        def fetch(path):
            results.append(self.call("download", url=self.url(path)))
        threads = [threading.Thread(target=fetch, args=(path,)) for path in ("/one.bin", "/two.bin")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(sorted(is_error for _, is_error in results), [False, True], results)
        self.assertIn("would fill Wisp's inbox past", [text for text, is_error in results if is_error][0])
        self.assertEqual(len(self.inbox()), 1)

    def test_a_download_waits_for_the_inbox_only_so_long(self):
        import fcntl
        web.CALL_BUDGET_S = 1
        os.makedirs(web.INBOX, mode=0o700)
        FakeSite.routes["/f.bin"] = (200, "application/octet-stream", b"x" * 10)
        holder = os.open(web.INBOX, os.O_RDONLY | os.O_DIRECTORY)  # another download, stuck while it holds the lock
        self.addCleanup(os.close, holder)
        fcntl.flock(holder, fcntl.LOCK_EX)
        started = time.monotonic()
        text, is_error = self.call("download", url=self.url("/f.bin"))
        self.assertTrue(is_error)
        self.assertIn("another download was being put in Wisp's inbox for too long", text)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.inbox(), [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "counts open files in /proc")
    def test_the_inbox_handle_is_closed_when_its_mode_cant_be_set(self):
        os.makedirs(web.INBOX)
        os.chmod(web.INBOX, 0o755)
        before = len(os.listdir("/proc/self/fd"))
        with unittest.mock.patch.object(web.os, "fchmod", side_effect=PermissionError(1, "Operation not permitted")):
            with self.assertRaises(PermissionError):
                web._open_inbox()
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)

    def test_inbox_listing(self):
        os.makedirs(web.INBOX, mode=0o700)
        pathlib.Path(web.INBOX, "b.bin").write_bytes(b"12")
        pathlib.Path(web.INBOX, ".x.part").write_bytes(b"123")
        os.mkdir(os.path.join(web.INBOX, "folder"))
        os.symlink("/etc/passwd", os.path.join(web.INBOX, "link"))
        self.assertEqual([(name, size) for name, size, _ in web.inbox_files()], [("b.bin", 2)])


KEY = "FakeSerpApiKeyOnlyForTheseTests0123456789"


def lens(query):
    url = query.get("url", [""])[0]
    if url.endswith("/bad-key.png"):
        return 401, "application/json", b'{"error": "Invalid API key. Your API key should be here: ..."}'
    if url.endswith("/none.png"):
        return 200, "application/json", b'{"error": "Google Lens hasn\'t returned any results for this query."}'
    if url.endswith("/spent.png"):
        return 200, "application/json", b'{"error": "Your account has run out of searches."}'
    body = {
        "search_metadata": {"status": "Success"},
        "exact_matches": [{"title": "The same cat", "link": "https://news.test/cat", "source": "News",
                           "thumbnail": "https://serpapi.test/t1.jpg"}],
        "visual_matches": [{"title": f"Cat {i}", "link": f"https://pics.test/{i}", "source": "Pics",
                            "image": f"https://pics.test/{i}.jpg", "thumbnail": "https://serpapi.test/t.jpg"}
                           for i in range(1, 15)] + [{"title": "Bad", "link": "javascript:alert(1)"}],
        "related_content": [{"query": "orange cat"}, {"query": "tabby"}],
    }
    return 200, "application/json", json.dumps(body).encode()


@unittest.skipUnless(UNIX, "the key file's checks and the search count's lock are Unix")
class ReverseSearchTests(WebCase):
    def setUp(self):
        super().setUp()
        FakeSite.routes["/search.json"] = lens

    def key(self, text=KEY, mode=0o600):
        os.makedirs(os.path.dirname(web.SERPAPI_KEY_FILE), exist_ok=True)
        fd = os.open(web.SERPAPI_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
        os.chmod(web.SERPAPI_KEY_FILE, mode)

    def count(self):
        try:
            return json.loads(pathlib.Path(web.SERPAPI_COUNT_FILE).read_text())
        except FileNotFoundError:
            return None

    def test_not_set_up_yet(self):
        text, is_error = self.call("reverse_image_search", url="https://pics.test/cat.png")
        self.assertTrue(is_error)
        self.assertIn("isn't set up yet", text)
        self.assertEqual(FakeSite.seen, [])

    def test_a_key_file_others_can_read_or_a_link_is_refused(self):
        self.key(mode=0o644)
        with self.assertRaises(web.Refused) as caught:
            web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertIn("mode 600", str(caught.exception))
        os.chmod(web.SERPAPI_KEY_FILE, 0o600)
        os.rename(web.SERPAPI_KEY_FILE, web.SERPAPI_KEY_FILE + ".real")
        os.symlink(web.SERPAPI_KEY_FILE + ".real", web.SERPAPI_KEY_FILE)
        with self.assertRaises(web.Refused) as caught:
            web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertIn("not a link", str(caught.exception))
        os.unlink(web.SERPAPI_KEY_FILE)
        self.key("not a key!")
        with self.assertRaises(web.Refused) as caught:
            web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertIn("doesn't hold a key", str(caught.exception))
        self.assertEqual(FakeSite.seen, [])

    def test_matches(self):
        self.key()
        text, is_error = self.call("reverse_image_search", url="https://pics.test/cat.png", count=3)
        self.assertFalse(is_error, text)
        [path] = FakeSite.seen
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
        self.assertEqual(query["engine"], ["google_lens"])
        self.assertEqual(query["url"], ["https://pics.test/cat.png"])
        self.assertEqual(query["type"], ["all"])
        self.assertEqual(query["api_key"], [KEY])
        self.assertTrue(text.startswith(web.UNTRUSTED))
        self.assertIn("Searches used this month: 1 of 240.", text)
        self.assertIn("Exact matches:\n1. The same cat (News)\n   Page: https://news.test/cat\n"
                      "   Small picture: https://serpapi.test/t1.jpg", text)
        self.assertIn("Pictures that look like it:\n1. Cat 1 (Pics)\n   Page: https://pics.test/1\n"
                      "   Picture: https://pics.test/1.jpg\n2. Cat 2", text)
        self.assertNotIn("3. Cat 3", text)  # count=3 is three matches in all: one exact, two that look like it
        self.assertIn("Related searches: orange cat; tabby", text)
        self.assertNotIn(KEY, text)
        self.assertNotIn(KEY, pathlib.Path(web.LOG).read_text("utf-8"))
        self.assertEqual(self.count(), {time.strftime("%Y-%m"): 1})

    def test_the_monthly_cap(self):
        self.key()
        os.makedirs(os.path.dirname(web.SERPAPI_COUNT_FILE), exist_ok=True)
        pathlib.Path(web.SERPAPI_COUNT_FILE).write_text(json.dumps({time.strftime("%Y-%m"): 240}))
        with self.assertRaises(web.Refused) as caught:
            web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertIn("used up", str(caught.exception))
        self.assertEqual(FakeSite.seen, [])
        pathlib.Path(web.SERPAPI_COUNT_FILE).write_text(json.dumps({"2026-01": 240}))  # last month's don't count
        web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertEqual(self.count(), {time.strftime("%Y-%m"): 1})
        self.assertFalse(os.path.exists(web.SERPAPI_COUNT_FILE + ".new"))

    def test_a_damaged_count_stops_searches(self):
        self.key()
        os.makedirs(os.path.dirname(web.SERPAPI_COUNT_FILE), exist_ok=True)
        month = time.strftime("%Y-%m")
        for damaged in ("", "{", "[1]", "{}", "null", json.dumps({month: -1}), json.dumps({month: "2"}),
                        json.dumps({month: True}), json.dumps({month: 2.0}), json.dumps({"2026-13": 1}),
                        json.dumps({"total": 1}), json.dumps({"2999-01": 1})):
            pathlib.Path(web.SERPAPI_COUNT_FILE).write_text(damaged)
            with self.assertRaises(web.Refused, msg=damaged) as caught:
                web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
            self.assertIn("count of reverse picture searches can't be read", str(caught.exception))
            self.assertEqual(pathlib.Path(web.SERPAPI_COUNT_FILE).read_text(), damaged)  # never reset
        self.assertEqual(FakeSite.seen, [])

    def test_a_count_that_cant_be_written_stops_the_search(self):
        self.key()
        os.makedirs(os.path.dirname(web.SERPAPI_COUNT_FILE), exist_ok=True)
        before = json.dumps({time.strftime("%Y-%m"): 7})
        for step in ("fsync", "replace"):  # the disk full as the new count is saved, or as it is put in place
            pathlib.Path(web.SERPAPI_COUNT_FILE).write_text(before)
            with unittest.mock.patch.object(web.os, step, side_effect=OSError(28, "No space left on device")):
                with self.assertRaises(web.Failed, msg=step) as caught:
                    web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
            self.assertIn("couldn't be written (No space left on device), so none is made", str(caught.exception))
            self.assertEqual(pathlib.Path(web.SERPAPI_COUNT_FILE).read_text(), before)  # as it was
        self.assertEqual(FakeSite.seen, [])  # and nothing was sent to SerpApi

    def test_a_search_waits_for_the_count_only_so_long(self):
        import fcntl
        self.key()
        web.COUNT_WAIT_S = 0.3
        os.makedirs(os.path.dirname(web.SERPAPI_COUNT_FILE), exist_ok=True)
        holder = os.open(web.SERPAPI_COUNT_FILE + ".lock", os.O_RDWR | os.O_CREAT, 0o600)  # a search, stuck counting
        self.addCleanup(os.close, holder)
        fcntl.flock(holder, fcntl.LOCK_EX)
        with self.assertRaises(web.Failed) as caught:
            web.reverse_image_search({"url": "https://pics.test/cat.png"}, {})
        self.assertIn("being counted for too long", str(caught.exception))
        self.assertFalse(os.path.exists(web.SERPAPI_COUNT_FILE))
        self.assertEqual(FakeSite.seen, [])

    def test_pictures_at_home_are_never_sent(self):
        self.key()
        for url in ("http://private.test/x.png", "file:///etc/passwd", "http://10.0.0.1/x.png"):
            with self.assertRaises(web.Refused, msg=url):
                web.reverse_image_search({"url": url}, {})
        self.assertEqual(FakeSite.seen, [])
        self.assertIsNone(self.count())

    def test_serpapi_errors(self):
        self.key()
        with self.assertRaises(web.Failed) as caught:
            web.reverse_image_search({"url": "https://pics.test/bad-key.png"}, {})
        self.assertIn("refused the key", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIn("No matches.", web.reverse_image_search({"url": "https://pics.test/none.png"}, {}))
        with self.assertRaises(web.Failed) as caught:
            web.reverse_image_search({"url": "https://pics.test/spent.png"}, {})
        self.assertIn("used up", str(caught.exception))

    def test_bad_arguments(self):
        self.key()
        for args in ({}, {"url": ""}, {"url": "https://pics.test/a.png", "type": "products"}):
            with self.assertRaises(web.Refused, msg=args):
                web.reverse_image_search(args, {})
        self.assertEqual(FakeSite.seen, [])


class ToolListTests(WebCase):
    def test_six_tools_each_logged_by_its_address_or_words(self):
        names = ["search", "image_search", "read_page", "view_image", "reverse_image_search", "download"]
        self.assertEqual([tool["name"] for tool in web.TOOLS], names)
        for tool in web.TOOLS:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(set(tool["inputSchema"]["required"]) <= set(tool["inputSchema"]["properties"]))
        for name in names:  # each tool stands in by a stub: this test is about what call_tool logs first
            self.addCleanup(setattr, web, name, getattr(web, name))
        seen = []

        def logged_first(result):  # a stub that finds its own call in the log already
            def stub(*arguments):
                last = json.loads(pathlib.Path(web.LOG).read_text("utf-8").splitlines()[-1])
                self.assertEqual(last["event"], "call")
                seen.append((last["tool"], last.get("query") or last.get("url")))
                return result
            return stub
        web.search = web.image_search = logged_first("found")
        web.read_page = logged_first("read")
        web.view_image = logged_first(("seen", None))
        web.reverse_image_search = logged_first("matched")
        web.download = logged_first("saved")
        calls = [("search", {"query": "  orange   cat "}), ("image_search", {"query": "tabby"}),
                 ("read_page", {"url": "https://a.test/page"}), ("view_image", {"url": "https://a.test/p.png"}),
                 ("reverse_image_search", {"url": "https://a.test/q.png"}), ("download", {"url": "https://a.test/f.zip"})]
        for name, arguments in calls:
            text, is_error = self.call(name, **arguments)
            self.assertFalse(is_error, text)
        log = [json.loads(line) for line in pathlib.Path(web.LOG).read_text("utf-8").splitlines()]
        expected = [("search", "orange cat"), ("image_search", "tabby"), ("read_page", "https://a.test/page"),
                    ("view_image", "https://a.test/p.png"), ("reverse_image_search", "https://a.test/q.png"),
                    ("download", "https://a.test/f.zip")]
        self.assertEqual(seen, expected)  # each tool's call was in the log before the tool ran
        self.assertEqual([(e["tool"], e.get("query") or e.get("url")) for e in log if e["event"] == "call"], expected)
        self.assertEqual([e["outcome"] for e in log if e["event"] == "done"], ["ok"] * 6)


class TextOnlyTests(WebCase):
    def test_a_chat_without_its_picture_reader_has_no_view_image(self):
        self.addCleanup(setattr, web, "PICTURES", web.PICTURES)
        web.PICTURES = False  # as with --text-only
        listed = web.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        self.assertEqual([tool["name"] for tool in listed],
                         ["search", "image_search", "read_page", "reverse_image_search", "download"])
        text, is_error = self.call("view_image", url="https://a.test/p.png")
        self.assertTrue(is_error)
        self.assertIn("started without its picture reader", text)
        log = [json.loads(line) for line in pathlib.Path(web.LOG).read_text("utf-8").splitlines()]
        self.assertEqual([(e["event"], e["tool"]) for e in log], [("call", "view_image"), ("done", "view_image")])
        self.assertEqual(FakeSite.seen, [])


class EndedEarlyTests(WebCase):
    """A body that stops before its end is never passed on as if it were whole."""

    def test_a_page_shorter_than_it_said(self):
        FakeSite.routes["/short.html"] = (200, "text/html", b"<p>only the start</p>", [("Content-Length", "5000")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/short.html"), {})
        self.assertIn("stopped sending before the end", str(caught.exception))

    def test_compressed_data_cut_short(self):
        import gzip
        whole = gzip.compress(b"<p>" + b"words " * 2000 + b"</p>")
        FakeSite.routes["/cut.html"] = (200, "text/html", whole[:len(whole) // 2], [("Content-Encoding", "gzip")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/cut.html"), {})
        self.assertIn("stopped sending before the end", str(caught.exception))
        FakeSite.routes["/whole.html"] = (200, "text/html", whole, [("Content-Encoding", "gzip")])
        self.assertIn("words words", web.read_page(self.url("/whole.html"), {}))

    def test_an_empty_compressed_body(self):  # a compressed body ends with a whole member, and nothing isn't one
        FakeSite.routes["/empty.html"] = (200, "text/html", b"", [("Content-Encoding", "gzip")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/empty.html"), {})
        self.assertIn("stopped sending before the end", str(caught.exception))
        if UNIX:
            text, is_error = self.call("download", url=self.url("/empty.html"))
            self.assertTrue(is_error)
            self.assertIn("stopped sending before the end", text)
            self.assertEqual(os.listdir(web.INBOX), [])

    def test_a_chunked_body_cut_short(self):
        FakeSite.routes["/chunks.html"] = (200, "text/html", b"a\r\n<p>0123456", [("Transfer-Encoding", "chunked")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/chunks.html"), {})
        self.assertIn("stopped sending before the end", str(caught.exception))

    @unittest.skipUnless(UNIX, "downloads use folder handles (Unix)")
    def test_a_download_cut_short_is_not_kept(self):
        FakeSite.routes["/cut.bin"] = (200, "application/octet-stream", b"x" * 100, [("Content-Length", "5000")])
        text, is_error = self.call("download", url=self.url("/cut.bin"))
        self.assertTrue(is_error)
        self.assertIn("stopped sending before the end", text)
        self.assertEqual(os.listdir(web.INBOX), [])

    def test_several_gzip_members_are_all_read(self):
        import gzip
        first, second = gzip.compress(b"<p>first part</p>"), gzip.compress(b"<p>second part</p>")
        FakeSite.routes["/two.html"] = (200, "text/html", first + second, [("Content-Encoding", "gzip")])
        self.assertIn("second part", web.read_page(self.url("/two.html"), {}))
        FakeSite.routes["/padded.html"] = (200, "text/html", first + b"\x00" * 8 + second + b"\x00" * 4,
                                           [("Content-Encoding", "gzip")])
        self.assertIn("second part", web.read_page(self.url("/padded.html"), {}))
        FakeSite.routes["/cut.html"] = (200, "text/html", first + second[:len(second) // 2],
                                        [("Content-Encoding", "gzip")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/cut.html"), {})
        self.assertIn("stopped sending before the end", str(caught.exception))
        FakeSite.routes["/junk.html"] = (200, "text/html", first + b"junk after it", [("Content-Encoding", "gzip")])
        with self.assertRaises(web.Failed) as caught:
            web.read_page(self.url("/junk.html"), {})
        self.assertIn("compressed data is damaged", str(caught.exception))

    @unittest.skipUnless(UNIX, "downloads use folder handles (Unix)")
    def test_a_download_of_several_gzip_members_is_whole(self):
        import gzip
        body = os.urandom(3000)
        FakeSite.routes["/two.bin"] = (200, "application/octet-stream",
                                       gzip.compress(body[:1000]) + gzip.compress(body[1000:]),
                                       [("Content-Encoding", "gzip")])
        text, is_error = self.call("download", url=self.url("/two.bin"))
        self.assertFalse(is_error, text)
        self.assertIn(f"SHA-256: {hashlib.sha256(body).hexdigest()}", text)


class ReadingTests(WebCase):
    """Parts of a long page come from one reading, even when the page changes between two calls."""

    def setUp(self):
        super().setUp()
        self.version = 0

        def page(query):
            self.version += 1
            words = "\n".join(f"Version {self.version} line {i} " + "x" * 60 for i in range(800))
            return 200, "text/plain", words.encode()
        FakeSite.routes["/long.txt"] = page

    def part(self, number):
        return web.read_page(self.url("/long.txt"), {}, number)

    def test_part_two_follows_part_one(self):
        first = self.part(1)
        self.assertIn("Version 1 line 0 ", first)
        second = self.part(2)
        self.assertIn("Version 1 line", second)  # the kept reading: the server's version 2 is never asked for
        self.assertEqual(self.version, 1)
        self.assertNotIn("new reading", second)
        last_line = first.rstrip().splitlines()[-1]
        number = int(re.search(r"line (\d+)", last_line).group(1))
        self.assertIn(f"Version 1 line {number + 1} ", second.split("\n\n", 1)[1][:200])

    def test_a_changed_page_is_refused_after_the_kept_reading_goes(self):
        self.part(1)
        web.READINGS.texts.clear()  # as after half an hour: the fingerprint stays, the text goes
        for _ in range(2):  # asked again, part 2 is still refused: nothing of a refused reading is kept
            with self.assertRaises(web.Refused) as caught:
                self.part(2)
            self.assertIn("changed since its earlier parts were read", str(caught.exception))
        self.assertIn("Version 4 line 0 ", self.part(1))  # only part 1 starts a new reading
        self.assertIn("Version 4 line", self.part(2))
        self.assertEqual(self.version, 4)

    def test_with_nothing_kept_a_later_part_says_how_it_was_read(self):
        self.part(1)
        web.READINGS = web._Readings()  # as after a restart
        self.assertIn("(This part comes from a new reading", self.part(2))

    def test_the_parts_side_by_side_give_the_reading_back(self):
        text = "".join(f"  indented {i}\n    more {i}  \n\n" for i in range(3000))
        web._read_whole = lambda url, entry: (url, "", [], text, False)
        bodies, number = [], 1
        while True:
            answer = self.part(number)
            bodies.append(answer.split("\n\n", 1)[1])
            if "the last part" in answer or "(Part" not in answer:
                break
            number += 1
        self.assertGreater(number, 1)
        self.assertEqual("".join(bodies), text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
