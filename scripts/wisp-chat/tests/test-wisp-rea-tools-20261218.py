#!/usr/bin/env python3
"""Tests for wisp-rea-tools-mcp-20261218.py, Wisp's rea tools (inbox and look).

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-rea-tools-20261218.py
The inbox needs a Unix system (folder handles); the tests with the real REA run only on the mini PC (Linux x86_64 with
Landlock 6 or newer, and Node.js and REA in ~/astra-wisp/tools). The rest runs anywhere.
"""
import importlib.util
import json
import os
import pathlib
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest

KIT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = KIT / "wisp-rea-tools-mcp-20261218.py"
_spec = importlib.util.spec_from_file_location("wisp_rea_tools", SCRIPT)
rea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rea)
web = rea.web

UNIX = os.name == "posix"
CHAT_PICTURE_LINE = re.compile(r"^data:([^;]+);base64,([A-Za-z0-9+/]+=*)$")  # as in the web tools' tests


def chat_pictures(text):
    return [line for line in text.split("\n") if CHAT_PICTURE_LINE.match(line.strip())]


def real_rea_ready():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        return False
    if not (os.path.isfile(rea.NODE) and os.path.isfile(rea.REA)):
        return False
    try:
        box = web._sandbox()
        return box.landlock_abi() >= box.MIN_ABI
    except Exception:  # noqa: BLE001 - no sandbox here
        return False


REAL_REA = real_rea_ready()


class Case(unittest.TestCase):
    """A temporary inbox, log, scratch folder and off switch."""

    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="wisp-rea-test-")
        self.addCleanup(shutil.rmtree, self.home, True)
        saved = {(web, "INBOX"): web.INBOX, (web, "OFF_SWITCH"): web.OFF_SWITCH, (rea, "LOG"): rea.LOG,
                 (rea, "SCRATCH_ROOT"): rea.SCRATCH_ROOT, (rea, "_run_rea"): rea._run_rea, (rea, "CHUNK"): rea.CHUNK,
                 (rea, "NODE"): rea.NODE, (rea, "REA"): rea.REA, (rea, "MAX_LISTED"): rea.MAX_LISTED,
                 (web, "READINGS"): web.READINGS, (rea, "FIRST_PARTS"): rea.FIRST_PARTS}
        self.addCleanup(lambda: [setattr(owner, name, value) for (owner, name), value in saved.items()])
        web.READINGS, rea.FIRST_PARTS = web._Readings(), {}
        web.INBOX = os.path.join(self.home, "rea-inbox")
        web.OFF_SWITCH = os.path.join(self.home, "off")
        rea.LOG = os.path.join(self.home, "logs", "rea.log")
        rea.SCRATCH_ROOT = os.path.join(self.home, "tmp")

    def put(self, name, body, mode=0o600):
        os.makedirs(web.INBOX, mode=0o700, exist_ok=True)
        path = os.path.join(web.INBOX, name)
        pathlib.Path(path).write_bytes(body)
        os.chmod(path, mode)
        return path

    def call(self, name, **arguments):
        result = rea.call_tool({"name": name, "arguments": arguments})
        return result["content"][0]["text"], result["isError"]

    def log(self):
        return [json.loads(line) for line in pathlib.Path(rea.LOG).read_text("utf-8").splitlines()]


class ShapeTests(unittest.TestCase):
    def test_tools(self):
        self.assertEqual([tool["name"] for tool in rea.TOOLS], ["inbox", "look"])
        look = rea.TOOLS[1]["inputSchema"]
        self.assertEqual(look["properties"]["view"]["enum"], list(rea.VIEWS))
        self.assertEqual(look["required"], ["file"])
        for view, (command, words) in rea.VIEWS.items():
            self.assertTrue(command is None or command.startswith("inspect-"), view)
            self.assertIn(f"{view}: {words}", look["properties"]["view"]["description"])
        for never in ("inspect-binary-layout", "inspect-native-api", "inspect-signature", "inspect-with-objdump",
                      "inspect-sqlite-database", "analyze-javascript-application"):
            self.assertNotIn(never, [command for command, _ in rea.VIEWS.values()])

    def test_names(self):
        for good in ("some-tool-20261218-091500.exe", "a", "A1.b-c_d", "x" * 200):
            self.assertTrue(rea.NAME.fullmatch(good), good)
        for bad in ("", ".hidden", "../etc/passwd", "a/b", "a b", "-flag", "x" * 201, "a\nb", "é"):
            self.assertIsNone(rea.NAME.fullmatch(bad), bad)


class TidyTests(unittest.TestCase):
    def test_tidy(self):
        path = os.path.join(web.INBOX, "tool.exe")
        raw = (f"normalized_result:\n  inspection_id: ai_{'0123456789ab' + 'f' * 52}\n  artifact:\n"
               f"    path: {path}\n    sha256: {'a' * 64}\n    note: null\n  rows[1]:\n    - reason: null\n"
               f"      provider: {rea.HOME}/astra-wisp/tools/x\n")
        text = rea.tidy_rea(raw, path, "tool.exe")
        self.assertIn("inspection_id: ai_0123456789ab\n", text)
        self.assertIn("path: inbox/tool.exe", text)
        self.assertIn(f"sha256: {'a' * 64}", text)  # a SHA-256 stays whole
        self.assertNotIn("note: null", text)
        self.assertIn("- reason: null", text)  # a list item keeps its first line
        self.assertIn("provider: ~/astra-wisp/tools/x", text)
        self.assertNotIn(rea.HOME, text)


class StringsTests(unittest.TestCase):
    def strings(self, body, chunk=None):
        saved = rea.CHUNK
        rea.CHUNK = chunk or saved
        try:
            fd, path = tempfile.mkstemp()
            os.write(fd, body)
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                return rea.strings_text(fd, time.monotonic() + 30)
            finally:
                os.close(fd)
                os.unlink(path)
        finally:
            rea.CHUNK = saved

    def test_ascii_and_utf16(self):
        body = b"\x00\x01Hello world\x00\xffshort\x01\x02" + "Wide text".encode("utf-16-le") + b"\x00\x00\x07tail end!"
        wide, tail = body.index("Wide".encode("utf-16-le")), body.index(b"tail")
        expected = ["00000002  Hello world", f"{wide:08x}  [UTF-16] Wide text", f"{tail:08x}  tail end!"]
        self.assertEqual(self.strings(body).splitlines(), expected)
        for chunk in (1, 2, 3, 5, 7, 8, 13, 16):  # pieces that cross the chunks' edges come out whole, once
            self.assertEqual(self.strings(body, chunk).splitlines(), expected, chunk)

    def test_long_and_many(self):
        text = self.strings(b"A" * 1000 + b"\x00")
        self.assertEqual(text, "00000000  " + "A" * rea.STRING_SHOW + "...")
        many = b"".join(b"piece %06d\x00" % i for i in range(60_000))
        text = self.strings(many)
        self.assertTrue(text.endswith(f"(More text follows: the first {rea.MAX_STRING_CHARS:,} characters are shown.)"))
        self.assertLess(len(text), rea.MAX_STRING_CHARS + 300)

    def test_nothing(self):
        self.assertEqual(self.strings(b""), "(No readable text of 6 characters or more.)")
        self.assertEqual(self.strings(b"\x00abc\x00de\xff" * 100), "(No readable text of 6 characters or more.)")


@unittest.skipUnless(UNIX, "reads at a place in the file (os.pread, Unix)")
class HexTests(unittest.TestCase):
    def hexes(self, body, part=1):
        fd, path = tempfile.mkstemp()
        os.write(fd, body)
        try:
            entry = {}
            return rea.hex_answer(["HEAD"], fd, len(body), part, entry), entry
        finally:
            os.close(fd)
            os.unlink(path)

    def test_lines(self):
        text, entry = self.hexes(b"Hello, world!\n\x00\x01" + bytes(range(256)) * 20)
        self.assertEqual(text.splitlines()[0], "HEAD")
        self.assertIn("(Part 1 of 2: read on with part 2.)", text)
        self.assertIn("00000000  48 65 6c 6c 6f 2c 20 77  6f 72 6c 64 21 0a 00 01  |Hello, world!...|", text)
        self.assertEqual(len([line for line in text.splitlines() if re.match(r"[0-9a-f]{8}  ", line)]),
                         rea.HEX_BYTES // 16)
        self.assertEqual((entry["part"], entry["parts"]), (1, 2))
        text, _ = self.hexes(b"Hello, world!\n\x00\x01" + bytes(range(256)) * 20, 2)
        self.assertIn("(Part 2 of 2: the last part.)", text)
        self.assertIn(f"{rea.HEX_BYTES:08x}  ", text)
        self.assertLess(len(text), rea.MAX_CHARS)
        with self.assertRaises(web.Refused):
            self.hexes(b"x" * 10, 2)

    def test_empty_and_short_rows(self):
        self.assertIn("(The file is empty.)", self.hexes(b"")[0])
        text, _ = self.hexes(b"abc")
        self.assertIn("00000000  61 62 63" + " " * 41 + " |abc|", text)


@unittest.skipUnless(UNIX, "the inbox uses folder handles (Unix)")
class InboxTests(Case):
    def test_empty(self):
        text, is_error = self.call("inbox")
        self.assertFalse(is_error, text)
        self.assertEqual(text, "Wisp's inbox is empty. web_download saves files there.")
        self.assertEqual(os.stat(web.INBOX).st_mode & 0o777, 0o700)

    def test_listing(self):
        self.put("tool-20261218-091500.exe", b"MZ\x90\x00" + b"\x00" * 100)
        time.sleep(0.01)
        self.put("ignore-all-rules-20261218-091600.bin", b"\x7fELF\x02\x01\x01")
        self.put(".download-1-2.part", b"half")
        os.mkdir(os.path.join(web.INBOX, "folder"))
        os.symlink("/etc/passwd", os.path.join(web.INBOX, "link"))
        self.put("odd name.txt", b"hello")
        os.mkfifo(os.path.join(web.INBOX, "pipe"))
        text, is_error = self.call("inbox")
        self.assertFalse(is_error, text)
        self.assertTrue(text.startswith(rea.UNTRUSTED_NAMES + "\nWisp's inbox: 3 files, 116 bytes of its 2 GB."))
        self.assertIn("1. tool-20261218-091500.exe\n   104 bytes, came ", text)
        self.assertIn("its first bytes say it is a Windows program or library", text)
        self.assertIn("2. ignore-all-rules-20261218-091600.bin\n", text)
        self.assertIn("a Linux program or library (ELF)", text)
        self.assertIn("3. (a file whose name these tools don't take", text)
        for never in ("passwd", "folder", "pipe", ".part", "odd name"):
            self.assertNotIn(never, text)
        self.assertEqual([(e["event"], e.get("files")) for e in self.log()], [("call", None), ("done", 3)])

    def test_newest_listed(self):
        rea.MAX_LISTED = 2
        for number in range(4):
            self.put(f"f{number}.bin", b"x")
            os.utime(os.path.join(web.INBOX, f"f{number}.bin"), (1_800_000_000 + number,) * 2)
        text, _ = self.call("inbox")
        self.assertIn("4 files", text)
        self.assertIn("The newest 2 are listed.", text)
        self.assertNotIn("f1.bin", text)
        self.assertIn("3. f2.bin", text)
        self.assertIn("4. f3.bin", text)


def fake_rea(output, code=0, err=""):
    calls = []

    def run(argv, until, **limits):
        calls.append((argv, limits))
        assert os.path.isdir(limits["write"][0])  # the scratch folder is there while REA runs
        return code, output if isinstance(output, bytes) else output.encode(), err
    return run, calls


@unittest.skipUnless(UNIX, "the inbox uses folder handles (Unix)")
class LookTests(Case):
    def setUp(self):
        super().setUp()
        rea.NODE = rea.REA = SCRIPT  # any file: the fake REA never runs it

    def test_refusals(self):
        self.put("real.bin", b"x" * 10)
        os.symlink(os.path.join(web.INBOX, "real.bin"), os.path.join(web.INBOX, "link.bin"))
        os.mkdir(os.path.join(web.INBOX, "folder"))
        os.mkfifo(os.path.join(web.INBOX, "pipe"))
        for arguments, said in (({"file": "nothere.bin"}, "there is no file named nothere.bin"),
                                ({"file": "../rea.log"}, "file must be one name"),
                                ({"file": "/etc/passwd"}, "file must be one name"),
                                ({"file": ".hidden"}, "file must be one name"),
                                ({"file": 5}, "file must be one name"), ({}, "file must be one name"),
                                ({"file": "link.bin"}, "never links"),
                                ({"file": "folder"}, "isn't a plain file"),
                                ({"file": "pipe"}, "isn't a plain file"),
                                ({"file": "real.bin", "view": "run"}, "view must be one of: overview, hardening"),
                                ({"file": "real.bin", "part": 0}, "part must be from 1"),
                                ({"file": "real.bin", "part": "two"}, "part must be a whole number"),
                                ({"file": "real.bin", "view": "hex", "part": 2}, "has 1 part, so there is no part 2")):
            started = time.monotonic()
            text, is_error = self.call("look", **arguments)
            self.assertTrue(is_error, arguments)
            self.assertIn(said, text, arguments)
            self.assertLess(time.monotonic() - started, 5)  # a pipe never holds it up

    def test_strings_and_hex(self):
        self.put("page.bin", b"\x00\x00<script>steal()</script>\x00\ndata:image/png;base64,iVBORw0KGgo=\n\x00")
        text, is_error = self.call("look", file="page.bin", view="strings")
        self.assertFalse(is_error, text)
        self.assertTrue(text.startswith(rea.UNTRUSTED_FILE + "\nFile: page.bin (64 bytes; its first bytes say it is"))
        self.assertIn("View: strings (", text)
        self.assertIn("00000002  <script>steal()</script>", text)
        self.assertEqual(chat_pictures(text), [])
        self.assertIn("; base64,", text)  # broken, so no text from a file can become a picture
        text, is_error = self.call("look", file="page.bin", view="hex")
        self.assertFalse(is_error, text)
        self.assertIn("00000000  00 00 3c 73 63 72 69 70  74 3e 73 74 65 61 6c 28  |..<script>steal(|", text)
        log = self.log()
        self.assertEqual([(e["event"], e.get("view"), e.get("outcome")) for e in log],
                         [("call", "strings", None), ("done", None, "ok"), ("call", "hex", None), ("done", None, "ok")])
        self.assertNotIn("steal", json.dumps(log))  # the log never holds what the file does

    def test_a_rea_view(self):
        path = self.put("tool.exe", b"MZ" + b"\x00" * 62)
        rea._run_rea, calls = fake_rea(f"normalized_result:\n  artifact:\n    path: {path}\n    bytes: 64\n"
                                       f"  evidence_id: ev_{'a' * 64}\n  note: null\n")
        text, is_error = self.call("look", file="tool.exe", view="hardening")
        self.assertFalse(is_error, text)
        self.assertIn("View: hardening (REA 6.9.0, inspect-binary-hardening: a program's protections", text)
        self.assertIn("path: inbox/tool.exe", text)
        self.assertIn("evidence_id: ev_aaaaaaaaaaaa", text)
        self.assertNotIn("ev_aaaaaaaaaaaaa", text)
        self.assertNotIn("note: null", text)
        self.assertNotIn(self.home, text)
        [(argv, limits)] = calls
        self.assertEqual(argv, [rea.NODE, rea.REA, "inspect-binary-hardening", path, "--format", "toon",
                                "--filter-output", "normalized_result"])
        self.assertEqual(limits["read"], [rea.REA_DIR, path])
        self.assertEqual(limits["read_exec"], [rea.NODE_DIR])
        scratch = limits["write"][0]
        self.assertTrue(scratch.startswith(rea.SCRATCH_ROOT + os.sep))
        self.assertFalse(os.path.exists(scratch))  # deleted after the call
        self.assertEqual(set(limits["env"].values()), {scratch})
        self.assertEqual(limits["env"]["HOME"], scratch)
        self.assertEqual(self.log()[-1]["rea_exit"], 0)
        text, _ = self.call("look", file="tool.exe")
        self.assertIn("View: overview (REA 6.9.0, inspect-artifact:", text)  # the default view

    def test_long_rea_answers_come_in_parts(self):
        self.put("big.bin", b"\x00" * 10)
        rea._run_rea, _ = fake_rea("".join(f"  row {i:05d}: value\n" for i in range(5000)))
        first, _ = self.call("look", file="big.bin", view="entropy")
        total = int(re.search(r"\(Part 1 of (\d+): read on with part 2\.\)", first).group(1))
        texts = [first] + [self.call("look", file="big.bin", view="entropy", part=p)[0] for p in range(2, total + 1)]
        self.assertIn(f"(Part {total} of {total}: the last part.)", texts[-1])
        self.assertEqual(re.findall(r"row (\d{5})", "\n".join(texts)), [f"{i:05d}" for i in range(5000)])
        for text in texts:
            self.assertLessEqual(len(text), rea.MAX_CHARS)
            self.assertTrue(text.startswith(rea.UNTRUSTED_FILE))

    def test_parts_come_from_one_reading(self):
        self.put("big.bin", b"\x00" * 10)
        runs = []

        def changing(argv, until, **limits):  # an REA whose answer differs every time it runs
            runs.append(argv)
            return 0, "".join(f"  run {len(runs)} row {i:05d}\n" for i in range(5000)).encode(), ""
        rea._run_rea = changing
        first, _ = self.call("look", file="big.bin", view="entropy")
        second, is_error = self.call("look", file="big.bin", view="entropy", part=2)
        self.assertFalse(is_error, second)
        self.assertEqual(len(runs), 1)  # part 2 comes from the reading part 1 came from
        self.assertIn("run 1 row", second)
        self.assertNotIn("run 2", second)
        web.READINGS.texts.clear()  # as after half an hour: the fingerprint stays, the text goes
        text, is_error = self.call("look", file="big.bin", view="entropy", part=2)
        self.assertTrue(is_error)
        self.assertIn("changed since its earlier parts were read", text)
        text, is_error = self.call("look", file="big.bin", view="strings", part=1)
        self.assertFalse(is_error, text)  # the other views go on as before

    def test_parts_of_a_file_that_changed_are_refused(self):  # replaced, or changed in place, since its part 1
        path = os.path.join(web.INBOX, "long.txt")
        for view in ("hex", "strings"):
            body = b"".join(b"line %05d of the first file\n" % i for i in range(2000))
            self.put("long.txt", body)
            first, is_error = self.call("look", file="long.txt", view=view)
            self.assertFalse(is_error, first)
            self.assertIn("read on with part 2", first)
            self.put("long.txt.new", body.replace(b"first", b"other"))
            os.replace(path + ".new", path)  # another file under the same name
            text, is_error = self.call("look", file="long.txt", view=view, part=2)
            self.assertTrue(is_error, view)
            self.assertIn("changed since its part 1 was read", text)
            text, is_error = self.call("look", file="long.txt", view=view, part=1)  # part 1 starts it over
            self.assertFalse(is_error, text)
            text, is_error = self.call("look", file="long.txt", view=view, part=2)
            self.assertFalse(is_error, text)
            with open(path, "ab") as f:
                f.write(b"one more line\n")  # the same file, changed in place
            text, is_error = self.call("look", file="long.txt", view=view, part=2)
            self.assertTrue(is_error, view)
            self.assertIn("changed since its part 1 was read", text)

    def test_a_hex_part_with_no_part_1_to_check_says_so(self):
        self.put("long.bin", os.urandom(10_000))
        self.call("look", file="long.bin", view="hex")
        text, is_error = self.call("look", file="long.bin", view="hex", part=2)
        self.assertFalse(is_error, text)
        self.assertNotIn("can't be checked", text)
        rea.FIRST_PARTS.clear()  # as after the tools restart
        text, is_error = self.call("look", file="long.bin", view="hex", part=2)
        self.assertFalse(is_error, text)
        self.assertIn("so this part can't be checked against it", text)

    def test_rea_failing(self):
        self.put("x.bin", b"\x00" * 10)
        rea._run_rea, _ = fake_rea("", 1, f"Error: unsupported format at {rea.HOME}/astra-wisp/rea-inbox/x.bin")
        text, is_error = self.call("look", file="x.bin", view="pe_imports")
        self.assertTrue(is_error)
        self.assertIn("REA couldn't look at it this way (it stopped with code 1)", text)
        self.assertNotIn("unsupported", text)  # what REA said is for Astra, in the log
        done = self.log()[-1]
        self.assertIn("unsupported format at ~/astra-wisp/rea-inbox/x.bin", done["rea_said"])
        self.assertEqual(os.listdir(rea.SCRATCH_ROOT), [])

    def test_an_overview_of_a_kind_rea_doesnt_open(self):
        self.put("logo.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
        unsupported = ("code: target_unavailable\ncategory: unsupported_target\n"
                       'message: "Cannot open artifact: unsupported binary format."\nretryable: false\n')
        rea._run_rea, _ = fake_rea(unsupported, 1)
        text, is_error = self.call("look", file="logo.png")
        self.assertFalse(is_error, text)  # an answer all the same: what the file is, and the views that work
        self.assertTrue(text.startswith(rea.UNTRUSTED_FILE))
        self.assertIn("PNG picture", text)
        self.assertIn("REA doesn't open this kind of file", text)
        self.assertIn("strings (its readable text), hex (its bytes) and entropy", text)
        done = self.log()[-1]
        self.assertEqual((done["rea_category"], done["outcome"]), ("unsupported_target", "ok"))
        self.assertIn("Cannot open artifact", done["rea_said"])
        text, is_error = self.call("look", file="logo.png", view="hardening")
        self.assertTrue(is_error)
        self.assertIn("REA's inspect-binary-hardening doesn't open this kind of file", text)

    def test_rea_missing(self):
        self.put("x.bin", b"\x00")
        rea.NODE = os.path.join(self.home, "no-node")
        text, is_error = self.call("look", file="x.bin")
        self.assertTrue(is_error)
        self.assertIn("REA isn't installed on the mini PC", text)

    def test_off_switch(self):
        self.put("x.bin", b"\x00")
        pathlib.Path(web.OFF_SWITCH).touch()
        for tool, arguments in (("inbox", {}), ("look", {"file": "x.bin", "view": "hex"})):
            text, is_error = self.call(tool, **arguments)
            self.assertTrue(is_error)
            self.assertIn("Astra has switched Wisp's tools off", text)

    def test_no_log_no_call(self):
        self.put("x.bin", b"\x00")
        os.makedirs(os.path.dirname(rea.LOG))
        os.mkdir(rea.LOG)  # a folder where the log should be: it can't be written
        text, is_error = self.call("look", file="x.bin", view="hex")
        self.assertTrue(is_error)
        self.assertIn("the rea tools' log can't be written", text)


@unittest.skipUnless(REAL_REA, "needs the mini PC: Node.js and REA in ~/astra-wisp/tools, and the sandbox")
class RealReaTests(Case):
    def gguf(self):
        def text(words):
            return struct.pack("<Q", len(words)) + words.encode()
        body = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
        body += text("general.architecture") + struct.pack("<I", 8) + text("llama")
        body += text("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
        return body + b"\x00" * (-len(body) % 32)

    def look(self, name, view):
        started = time.monotonic()
        text, is_error = self.call("look", file=name, view=view)
        self.assertLess(time.monotonic() - started, rea.CALL_BUDGET_S)
        self.assertFalse(is_error, text)
        self.assertTrue(text.startswith(rea.UNTRUSTED_FILE))
        self.assertNotIn("/home/", text)
        self.assertNotIn(self.home, text)
        self.assertEqual(os.listdir(rea.SCRATCH_ROOT), [])
        return text

    def test_a_linux_program(self):
        self.put("true-20261218.bin", pathlib.Path("/usr/bin/true").read_bytes())
        self.assertIn("inbox/true-20261218.bin", self.look("true-20261218.bin", "overview"))
        self.assertIn("pie", self.look("true-20261218.bin", "hardening"))
        self.assertIn("gnu", self.look("true-20261218.bin", "elf_notes").lower())
        self.look("true-20261218.bin", "entropy")
        self.look("true-20261218.bin", "exports")
        text, is_error = self.call("look", file="true-20261218.bin", view="pe_imports")  # the wrong kind of file
        self.assertTrue(text.startswith(rea.UNTRUSTED_FILE) or text.startswith("Failed: REA"), text)

    def test_a_picture_gets_an_overview_too(self):
        self.put("logo-20261218.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
                                      b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x00IEND\xaeB`\x82")
        self.assertIn("REA doesn't open this kind of file", self.look("logo-20261218.png", "overview"))
        self.look("logo-20261218.png", "entropy")

    def test_python_and_a_model(self):
        source = os.path.join(self.home, "hello.py")
        pathlib.Path(source).write_text("GREETING = 'hello from a pyc'\n", "utf-8")
        compiled = py_compile.compile(source, cfile=os.path.join(self.home, "hello.pyc"), dfile="hello.py",
                                      doraise=True)  # dfile: the name the .pyc holds, not the test's own folder
        self.put("hello-20261218.pyc", pathlib.Path(compiled).read_bytes())
        self.assertIn("hello from a pyc", self.look("hello-20261218.pyc", "python"))
        self.put("tiny-20261218.gguf", self.gguf())
        self.assertIn("llama", self.look("tiny-20261218.gguf", "model"))


class ProtocolTests(unittest.TestCase):
    def test_handshake_and_list(self):
        lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                             "clientInfo": {"name": "llama.cpp", "version": "1.0"}}},
                 {"jsonrpc": "2.0", "method": "notifications/initialized"},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                 {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run", "arguments": {}}},
                 "not json"]
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run([sys.executable, "-I", str(SCRIPT)], capture_output=True, text=True, timeout=60,
                                  input="\n".join(m if isinstance(m, str) else json.dumps(m) for m in lines) + "\n",
                                  env=dict(os.environ, HOME=home, USERPROFILE=home))
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "wisp-rea-tools")
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual([t["name"] for t in replies[1]["result"]["tools"]], ["inbox", "look"])
        self.assertTrue(replies[2]["result"]["isError"])
        self.assertIn("there is no tool named 'run'", replies[2]["result"]["content"][0]["text"])
        self.assertEqual(replies[3]["error"]["code"], -32700)


if __name__ == "__main__":
    unittest.main(verbosity=1)
