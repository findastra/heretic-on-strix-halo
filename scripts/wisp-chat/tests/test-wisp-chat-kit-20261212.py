#!/usr/bin/env python3
"""Tests for the chat kit's web-tools changes (wisp-chat-server-20261210.py) and the search service's script
(wisp-search-20261212.py): the commands they would run, the off switch and the settings guard rails.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-chat-kit-20261212.py
Needs only Python. On Windows it stands in a blank fcntl module, since these parts don't use it.
"""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

KIT = pathlib.Path(__file__).resolve().parent.parent
if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:
        sys.modules["fcntl"] = types.ModuleType("fcntl")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KIT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chat = load("wisp_chat_server", "wisp-chat-server-20261210.py")
search = load("wisp_search", "wisp-search-20261212.py")


class ServerCommandTests(unittest.TestCase):
    def test_without_web(self):
        command = chat.server_command("/m.gguf", None, web=False)
        self.assertNotIn("--mcp-servers-json", command)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        # without MCP servers llama-server would let any website use it; the kit always says localhost
        self.assertEqual(command[command.index("--cors-origins") + 1], "localhost")

    def test_with_web(self):
        command = chat.server_command("/m.gguf", "/v.gguf", web=True)
        config = json.loads(command[command.index("--mcp-servers-json") + 1])
        self.assertEqual(list(config["mcpServers"]), ["web", "rea"])
        web, rea = config["mcpServers"]["web"], config["mcpServers"]["rea"]
        self.assertEqual(rea["command"], sys.executable)
        self.assertEqual(rea["args"], ["-I", chat.REA_TOOLS])
        self.assertEqual(rea["timeout_ms"], web["timeout_ms"])
        self.assertEqual(web["command"], sys.executable)
        self.assertEqual(web["args"], ["-I", chat.WEB_TOOLS])
        self.assertTrue(os.path.isabs(chat.WEB_TOOLS) and os.path.isfile(chat.WEB_TOOLS))
        self.assertGreater(web["timeout_ms"], 25_000)  # longer than the tools' own 25 s deadline
        self.assertIn("--mmproj", command)
        for never in ("--tools", "--agent", "0.0.0.0", "--allow-unauthenticated-tools"):
            self.assertNotIn(never, command)

    def test_configured_command_speaks_mcp(self):
        """The exact command llama-server would run answers an MCP handshake and lists the six tools, or five
        (no view_image) in a chat without its vision file."""
        six = ["search", "image_search", "read_page", "view_image", "reverse_image_search", "download"]
        for mmproj, names in (("/v.gguf", six), (None, [name for name in six if name != "view_image"])):
            command = chat.server_command("/m.gguf", mmproj, web=True)
            web = json.loads(command[command.index("--mcp-servers-json") + 1])["mcpServers"]["web"]
            lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
                      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                                 "clientInfo": {"name": "llama.cpp", "version": "1.0"}}},
                     {"jsonrpc": "2.0", "method": "notifications/initialized"},
                     {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
            with tempfile.TemporaryDirectory() as home:
                done = subprocess.run([web["command"], *web["args"]], capture_output=True, text=True, timeout=60,
                                      input="\n".join(json.dumps(m) for m in lines) + "\n",
                                      env=dict(os.environ, HOME=home, USERPROFILE=home))
            replies = [json.loads(line) for line in done.stdout.splitlines()]
            self.assertEqual(replies[0]["result"]["protocolVersion"], "2024-11-05")  # llama.cpp b12600's version
            self.assertEqual([t["name"] for t in replies[1]["result"]["tools"]], names, mmproj)

    def test_without_a_vision_file_the_web_tools_leave_out_pictures(self):
        command = chat.server_command("/m.gguf", None, web=True)
        web = json.loads(command[command.index("--mcp-servers-json") + 1])["mcpServers"]["web"]
        self.assertEqual(web["args"], ["-I", chat.WEB_TOOLS, "--text-only"])
        self.assertNotIn("--mmproj", command)

    def test_configured_rea_command_speaks_mcp(self):
        command = chat.server_command("/m.gguf", None, web=True)
        rea = json.loads(command[command.index("--mcp-servers-json") + 1])["mcpServers"]["rea"]
        lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run([rea["command"], *rea["args"]], capture_output=True, text=True, timeout=60,
                                  input="\n".join(json.dumps(m) for m in lines) + "\n",
                                  env=dict(os.environ, HOME=home, USERPROFILE=home))
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "wisp-rea-tools")
        self.assertEqual([t["name"] for t in replies[1]["result"]["tools"]], ["inbox", "look"])

    def test_without_the_rea_program(self):
        saved = chat.REA_TOOLS
        chat.REA_TOOLS = str(KIT / "no-such-program.py")
        try:
            command = chat.server_command("/m.gguf", None, web=True)
        finally:
            chat.REA_TOOLS = saved
        self.assertEqual(list(json.loads(command[command.index("--mcp-servers-json") + 1])["mcpServers"]), ["web"])


@unittest.skipUnless(os.name == "posix", "the key file's mode is a Unix one")
class SerpApiKeyTests(unittest.TestCase):
    KEY = "FakeSerpApiKeyOnlyForTheseTests0123456789"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = (chat.SERPAPI_KEY_FILE, chat.getpass.getpass)
        self.addCleanup(lambda: (setattr(chat, "SERPAPI_KEY_FILE", saved[0]),
                                 setattr(chat.getpass, "getpass", saved[1])))
        self.real_key_file = saved[0]
        chat.SERPAPI_KEY_FILE = os.path.join(self.tmp.name, "chat", "keys", "serpapi.txt")

    def run_with(self, typed):
        def ask(prompt):
            if isinstance(typed, BaseException):
                raise typed
            return typed
        chat.getpass.getpass = ask
        out = []
        saved_print = chat.__dict__.get("print")
        chat.print = lambda *words, **kw: out.append(" ".join(map(str, words)))
        try:
            return chat.serpapi_key(), "\n".join(out)
        finally:
            if saved_print is None:
                del chat.print
            else:
                chat.print = saved_print

    def test_the_same_file_the_tools_read(self):
        tools = load("wisp_web_tools_for_key", "wisp-web-tools-mcp-20261212.py")
        self.assertEqual(tools.SERPAPI_KEY_FILE, self.real_key_file)

    def test_saved_for_this_account_alone_and_never_shown(self):
        code, said = self.run_with("  " + self.KEY + " ")
        self.assertEqual(code, 0)
        self.assertNotIn(self.KEY, said)
        self.assertEqual(pathlib.Path(chat.SERPAPI_KEY_FILE).read_text(), self.KEY + "\n")
        self.assertEqual(os.stat(chat.SERPAPI_KEY_FILE).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(chat.SERPAPI_KEY_FILE)).st_mode & 0o777, 0o700)
        code, _ = self.run_with("Another" + self.KEY)  # a new key takes the old one's place
        self.assertEqual(pathlib.Path(chat.SERPAPI_KEY_FILE).read_text(), "Another" + self.KEY + "\n")
        self.assertEqual(os.listdir(os.path.dirname(chat.SERPAPI_KEY_FILE)), ["serpapi.txt"])  # no temp left

    def test_not_a_key(self):
        for typed in ("", "short", "has spaces in it really", "sk-" + "x" * 30, EOFError(), KeyboardInterrupt()):
            code, said = self.run_with(typed)
            self.assertEqual(code, 1, typed)
            self.assertIn("nothing changed", said)
            self.assertFalse(os.path.exists(chat.SERPAPI_KEY_FILE))


class OffSwitchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (chat.WEB_OFF, chat.helper)
        chat.WEB_OFF = os.path.join(self.tmp.name, "chat", "web-tools-off-20261212")
        self.calls = []
        chat.helper = lambda script, action: (self.calls.append((os.path.basename(script), action)) or (0, "ok"))

    def tearDown(self):
        chat.WEB_OFF, chat.helper = self.saved
        self.tmp.cleanup()

    def test_off_and_on(self):
        self.assertEqual(chat.web_wanted(), (True, None))
        self.assertEqual(chat.web_off(), 0)
        self.assertTrue(os.path.exists(chat.WEB_OFF))
        self.assertEqual(self.calls, [("wisp-search-20261212.py", "stop")])
        wanted, why = chat.web_wanted()
        self.assertFalse(wanted)
        self.assertIn("switched off", why)
        self.assertEqual(chat.web_off(), 0)  # twice is fine
        self.assertEqual(chat.web_on(), 0)
        self.assertFalse(os.path.exists(chat.WEB_OFF))
        self.assertEqual(chat.web_on(), 0)

    def test_web_off_says_when_search_did_not_stop(self):
        chat.helper = lambda script, action: (75, "another install, start or stop of the search service is running")
        self.assertEqual(chat.web_off(), 1)
        self.assertTrue(os.path.exists(chat.WEB_OFF))  # the tools refuse every call all the same

    def test_tools_obey_the_same_switch(self):
        tools = load("wisp_web_tools", "wisp-web-tools-mcp-20261212.py")
        home = os.path.expanduser("~")
        self.assertEqual(os.path.relpath(tools.OFF_SWITCH, home), os.path.relpath(self.saved[0], home))
        self.assertEqual(os.path.relpath(search.OFF_SWITCH, home), os.path.relpath(self.saved[0], home))
        saved_switch, saved_log = tools.OFF_SWITCH, tools.LOG
        tools.OFF_SWITCH = chat.WEB_OFF
        tools.LOG = os.path.join(self.tmp.name, "logs", "web.log")
        try:
            chat.web_off()
            result = tools.call_tool({"name": "read_page", "arguments": {"url": "https://example.com/"}})
        finally:
            tools.OFF_SWITCH, tools.LOG = saved_switch, saved_log
        self.assertTrue(result["isError"])
        self.assertIn("switched the web tools off", result["content"][0]["text"])

    def test_web_off_needs_no_control_lock(self):
        source = (KIT / "wisp-chat-server-20261210.py").read_text(encoding="utf-8")
        main = source[source.index("def main():"):]
        self.assertLess(main.index("return web_off()"), main.index("fcntl.flock"))


class SearchScriptTests(unittest.TestCase):
    def test_start_obeys_the_off_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved, search.OFF_SWITCH = search.OFF_SWITCH, os.path.join(tmp, "web-tools-off")
            try:
                pathlib.Path(search.OFF_SWITCH).touch()
                self.assertEqual(search.start(), 1)
            finally:
                search.OFF_SWITCH = saved

    def test_switched_off_while_starting_stops_it_again(self):
        made = []

        class FakeProc:
            pid = 4242

            def __init__(self, *args, **kwargs):
                self.ended = False
                made.append(self)

            def poll(self):
                return -15 if self.ended else None

            def terminate(self):
                self.ended = True

            kill = terminate

            def wait(self, timeout=None):
                return -15
        names = ("OFF_SWITCH", "PYTHON", "head", "settings_problem", "searx_pids", "listening_inodes",
                 "port_held_by", "CACHE", "LOG", "BASE")
        saved = {name: getattr(search, name) for name in names}
        popen = search.subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            switch = os.path.join(tmp, "web-tools-off")
            search.OFF_SWITCH, search.PYTHON = switch, sys.executable
            search.head, search.settings_problem = (lambda: search.COMMIT), (lambda: None)
            search.searx_pids = search.listening_inodes = lambda: []
            search.port_held_by = lambda pids: pathlib.Path(switch).touch() or False  # web-off lands mid-start
            search.CACHE, search.LOG, search.BASE = os.path.join(tmp, "cache"), os.path.join(tmp, "s.log"), tmp
            search.subprocess.Popen = FakeProc
            try:
                self.assertEqual(search.start(), 1)
            finally:
                search.subprocess.Popen = popen
                for name, value in saved.items():
                    setattr(search, name, value)
        self.assertTrue(made and made[0].ended)

    @unittest.skipUnless(hasattr(sys.modules["fcntl"], "flock"), "needs Linux's flock")
    def test_stop_waits_for_a_start_that_is_running(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            saved = (search.BASE, search.CONTROL_LOCK, search.searx_pids, sys.argv)
            search.BASE, search.CONTROL_LOCK = tmp, os.path.join(tmp, "control.lock")
            search.searx_pids = lambda: []
            holder = os.open(search.CONTROL_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(holder, fcntl.LOCK_EX)  # a start holds the lock...
            threading.Timer(1.0, os.close, [holder]).start()  # ...for one more second
            sys.argv = ["wisp-search-20261212.py", "stop"]
            try:
                started = time.monotonic()
                self.assertEqual(search.main(), 0)
                self.assertGreaterEqual(time.monotonic() - started, 0.9)
            finally:
                search.BASE, search.CONTROL_LOCK, search.searx_pids, sys.argv = saved

    def test_settings_template_passes_its_own_guard_rails(self):
        text = search.SETTINGS_TEMPLATE.format(port=search.PORT, secret="ab" * 32)
        self.assertIn('  bind_address: "127.0.0.1"', text.splitlines())
        self.assertIn("  debug: false", text.splitlines())
        self.assertIn(f"  port: {search.PORT}", text.splitlines())
        self.assertIn("    - json", text.splitlines())
        self.assertNotIn("ultrasecretkey", text)
        self.assertNotIn("0.0.0.0", text)

    def test_install_commands(self):
        ran = []
        saved = (search._run, search.head, search.BASE, search.SRC, search.VENV, search.PYTHON, search.SETTINGS,
                 search.LOG, search.settings_problem)
        which = search.shutil.which
        search.shutil.which = lambda name, path=None: "/usr/bin/" + name  # git, as on the mini PC
        self.addCleanup(setattr, search.shutil, "which", which)
        with tempfile.TemporaryDirectory() as tmp:
            search.BASE = tmp
            search.SRC = os.path.join(tmp, "src")
            search.VENV = os.path.join(tmp, "venv")
            search.PYTHON = os.path.join(search.VENV, "bin", "python")
            search.SETTINGS = os.path.join(tmp, "settings.yml")
            search.LOG = os.path.join(tmp, "logs", "search.log")
            heads = iter(["", search.COMMIT])
            search.head = lambda: next(heads)
            search._run = ran.append
            search.settings_problem = lambda: None
            try:
                code = search.install()
                secret = re.search(r'secret_key: "([0-9a-f]+)"', pathlib.Path(search.SETTINGS).read_text()).group(1)
            finally:
                (search._run, search.head, search.BASE, search.SRC, search.VENV, search.PYTHON, search.SETTINGS,
                 search.LOG, search.settings_problem) = saved
        self.assertEqual(code, 0)
        self.assertEqual(len(secret), 64)
        joined = [" ".join(c) for c in ran]
        self.assertTrue(any(f"fetch -q --depth 1 --no-tags {search.REPO} {search.COMMIT}" in c for c in joined))
        self.assertTrue(any(f"checkout -q --force --detach {search.COMMIT}" in c for c in joined))
        wheels = next(c for c in ran if "-r" in c)
        self.assertIn("--only-binary=:all:", wheels)
        self.assertTrue(all("==" in t for t in search.BUILD_TOOLS))
        own = next(c for c in ran if "-e" in c)
        for flag in ("--no-deps", "--no-index", "--no-build-isolation", "--use-pep517"):
            self.assertIn(flag, own)
        self.assertEqual(len(search.COMMIT), 40)

    def test_runs_isolated_and_local(self):
        self.assertEqual(search.COMMAND[1:], ["-I", "-m", "searx.webapp"])
        self.assertEqual(search.URL, "http://127.0.0.1:8888/")


if __name__ == "__main__":
    unittest.main(verbosity=1)
