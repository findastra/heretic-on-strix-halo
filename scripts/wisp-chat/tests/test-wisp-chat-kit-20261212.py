#!/usr/bin/env python3
"""Tests for the chat kit (wisp-chat-server-20261210.py) and the search service's script (wisp-search-20261212.py):
the commands they would run, router mode's preset file and environment, how they read the router's model list, the
off switch and the settings guard rails.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-chat-kit-20261212.py
Needs only Python. On Windows it stands in a blank fcntl module, since these parts don't use it.
"""
import configparser
import contextlib
import hashlib
import http.server
import importlib.util
import io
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
import urllib.parse
from unittest import mock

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


def flag(command, name):
    return command[command.index(name) + 1]


class ServerCommandTests(unittest.TestCase):
    def test_without_web_or_voice(self):
        command = chat.server_command(web=False, voice=False)
        self.assertNotIn("--mcp-servers-json", command)
        self.assertEqual(flag(command, "--host"), "127.0.0.1")
        # without MCP servers llama-server would let any website use it; the kit always says localhost
        self.assertEqual(flag(command, "--cors-origins"), "localhost")
        # router mode: the models come from the preset file, never from the command line
        self.assertEqual(flag(command, "--models-preset"), chat.PRESET)
        self.assertEqual(flag(command, "--models-max"), "2")
        for model_flag in ("-m", "--model", "--mmproj", "-hf", "--hf-repo", "--models-dir"):
            self.assertNotIn(model_flag, command)
        self.assertEqual(json.loads(flag(command, "--ui-config")),
                         {"systemMessage": chat.SYSTEM_MESSAGE, "showModelsManager": False,
                          "enableDiscoverModels": False})
        self.assertEqual(command[:5], ["flock", "-n", "-E", str(chat.LOCK_BUSY), chat.GPU_LOCK])

    def test_voice_is_the_pages_transcription_model(self):
        ui = json.loads(flag(chat.server_command(voice=True), "--ui-config"))
        self.assertEqual(ui["voiceTranscriptionModel"], chat.VOICE_NAME)
        self.assertFalse(ui["showModelsManager"] or ui["enableDiscoverModels"])

    def test_with_web(self):
        command = chat.server_command(web=True, voice=True)
        config = json.loads(command[command.index("--mcp-servers-json") + 1])
        self.assertEqual(list(config["mcpServers"]), ["web"])
        web = config["mcpServers"]["web"]
        self.assertEqual(web["command"], sys.executable)
        self.assertEqual(web["args"], ["-I", chat.WEB_TOOLS])
        self.assertTrue(os.path.isabs(chat.WEB_TOOLS) and os.path.isfile(chat.WEB_TOOLS))
        self.assertGreater(web["timeout_ms"], 25_000)  # longer than the tools' own 25 s deadline
        for never in ("--tools", "--agent", "-ag", "0.0.0.0", "--allow-unauthenticated-tools", "--ui-mcp-proxy",
                      "--connect", "--api-key", "--offline"):
            self.assertNotIn(never, command)

    def test_configured_command_speaks_mcp(self):
        """The exact command llama-server would run answers an MCP handshake and lists the two tools."""
        command = chat.server_command(web=True)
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
        self.assertEqual([t["name"] for t in replies[1]["result"]["tools"]], ["search", "read_page"])


def read_preset(text):
    """The preset file as configparser reads it, its opening lines (before any [section]) under "top"."""
    ini = configparser.ConfigParser(interpolation=None)
    ini.read_string("[top]\n" + text)
    return ini


MINI_PC_MODELS = "/home/wisp/astra-wisp/models/gguf/"


class RouterTests(unittest.TestCase):
    def setUp(self):
        for name in ("VOICE_GGUF", "VOICE_MMPROJ"):  # the mini PC's paths, on any computer
            patcher = mock.patch.object(chat, name, MINI_PC_MODELS + os.path.basename(getattr(chat, name)))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_preset_file(self):
        ini = read_preset(chat.preset_text("/w/wisp.gguf", "/w/vision.gguf", voice=True))
        self.assertEqual(ini.sections(), ["top", "*", "wisp", chat.VOICE_NAME])
        self.assertEqual(dict(ini["top"]), {"version": "1"})
        self.assertEqual(dict(ini["*"]), {"n-gpu-layers": "999", "parallel": "1", "jinja": "true"})
        self.assertEqual(dict(ini["wisp"]), {"model": "/w/wisp.gguf", "ctx-size": str(chat.CONTEXT),
                                             "mmproj": "/w/vision.gguf", "image-min-tokens": "1024",
                                             "load-on-startup": "true"})
        self.assertEqual(dict(ini[chat.VOICE_NAME]), {"model": chat.VOICE_GGUF, "mmproj": chat.VOICE_MMPROJ,
                                                      "ctx-size": str(chat.VOICE_CONTEXT),
                                                      "load-on-startup": "true"})
        self.assertTrue(chat.preset_text("/w/wisp.gguf", None, False).startswith("version = 1\n"))

    def test_preset_without_pictures_or_voice(self):
        ini = read_preset(chat.preset_text("/w/wisp.gguf", None, voice=False))
        self.assertEqual(ini.sections(), ["top", "*", "wisp"])
        self.assertNotIn("mmproj", ini["wisp"])
        self.assertNotIn("image-min-tokens", ini["wisp"])

    def test_preset_refuses_paths_that_could_add_lines(self):
        for bad in ("/w/a b.gguf", "/w/a.gguf\n[evil]\nmodel = /x", "relative.gguf", "/w/a;b.gguf", "/w/a=b.gguf",
                    "/w/ä.gguf", "/w/a.gguf\r"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                chat.preset_text(bad, None, False)
        for good in (chat.GGUF_DEFAULT, chat.MMPROJ, chat.VOICE_GGUF, chat.VOICE_MMPROJ):
            if good.startswith("/"):  # the mini PC's paths (on Windows, HOME isn't a /path)
                self.assertTrue(chat.PLAIN_PATH.fullmatch(good), good)
        for good in ("/home/wisp/astra-wisp/models/gguf/wisp-current.gguf",
                     "/home/wisp/astra-wisp/models/gguf/qwen3-asr-1.7b-3b2c295-q8_0-20261212.gguf"):
            self.assertTrue(chat.PLAIN_PATH.fullmatch(good), good)

    def test_voice_name_sorts_after_wisp_and_reads_as_speech(self):
        # Llama Chat files a model under Speech to text when its name has one of these words (b12600's UI bundle).
        speech_only = re.compile(r"(^|[^a-z0-9])(asr|whisper|parakeet|canary|moonshine|sensevoice|stt)([^a-z0-9]|$)",
                                 re.I)
        self.assertTrue(speech_only.search(chat.VOICE_NAME))
        self.assertFalse(speech_only.search("wisp"))
        self.assertEqual(sorted(["wisp", chat.VOICE_NAME])[0], "wisp")  # the page picks the first loaded model

    def test_environment_closes_downloads_and_drops_llama_settings(self):
        planted = {"LLAMA_ARG_MODEL": "/other.gguf", "LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_API_KEY": "x",
                   "LLAMA_ARG_MODELS_DIR": "/models", "LLAMA_SERVER_ROUTER_PORT": "1", "LLAMA_CACHE": "/cache",
                   "HF_TOKEN": "x", "HUGGING_FACE_HUB_TOKEN": "x", "HF_ENDPOINT": "https://example.com",
                   "MODEL_ENDPOINT": "https://example.com", "WISP_KEEP": "kept"}
        with mock.patch.dict(os.environ, planted):
            env = chat.server_env()
        for key in planted:
            if key.startswith("LLAMA_") and key != "LLAMA_CACHE" or key.startswith("HUGGING") or key == "HF_TOKEN":
                self.assertNotIn(key, env)
        self.assertEqual(env["LLAMA_CACHE"], chat.CACHE)
        self.assertEqual(env["MODEL_ENDPOINT"], chat.NO_DOWNLOADS)
        self.assertEqual(env["HF_ENDPOINT"], chat.NO_DOWNLOADS)
        self.assertEqual(env["WISP_KEEP"], "kept")
        address = urllib.parse.urlsplit(chat.NO_DOWNLOADS)
        self.assertEqual((address.scheme, address.hostname, address.port), ("http", "127.0.0.1", 9))

    def test_exact_file(self):
        with tempfile.TemporaryDirectory() as tmp, posix_flags():
            path = os.path.join(tmp, "f.gguf")
            data = b"GGUF" + b"abc" * 1000
            pathlib.Path(path).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(chat.exact_file(path, len(data), digest, "file", "it"), (len(data), None))
            self.assertIn("size differs", chat.exact_file(path, len(data) + 1, digest, "file", "it")[1])
            self.assertIn("SHA-256 differs", chat.exact_file(path, len(data), "0" * 64, "file", "it")[1])
            self.assertIn("no file at", chat.exact_file(path + ".x", len(data), digest, "file", "it")[1])
            size, why = chat.exact_file(tmp, 0, digest, "file", "it")  # a folder
            self.assertIsNone(size)
            if os.name == "posix":
                self.assertIn("isn't a regular file", why)

    def test_voice_files_are_the_downloaded_ones(self):
        sizes = {os.path.basename(path): (size, sha) for path, size, sha in chat.VOICE_FILES}
        self.assertEqual(sizes["qwen3-asr-1.7b-3b2c295-q8_0-20261212.gguf"],
                         (2165035232, "cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d"))
        self.assertEqual(sizes["mmproj-qwen3-asr-1.7b-3b2c295-q8_0-20261212.gguf"],
                         (355709376, "24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883"))


@contextlib.contextmanager
def posix_flags():
    """On Windows, the Linux-only open() flags the kit uses, as harmless stand-ins."""
    with contextlib.ExitStack() as stack:
        for name, value in (("O_NONBLOCK", 0), ("O_CLOEXEC", getattr(os, "O_BINARY", 0)), ("O_NOFOLLOW", 0)):
            if not hasattr(os, name):
                stack.enter_context(mock.patch.object(os, name, value, create=True))
        yield


class FakeRouter(http.server.BaseHTTPRequestHandler):
    """llama-server's router as far as GET /models goes."""
    models = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": FakeRouter.models, "object": "list"}).encode()
        self.send_response(200 if self.path == "/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def model(name, value, args=(), failed=False):
    status = {"value": value, "args": list(args), "preset": ""}
    if failed:
        status.update(failed=True, exit_code=1)
    return {"id": name, "aliases": [], "object": "model", "owned_by": "llamacpp", "status": status}


class ModelStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.router = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeRouter)
        threading.Thread(target=cls.router.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.router.shutdown()
        cls.router.server_close()

    def setUp(self):
        patches = {"URL": f"http://127.0.0.1:{self.router.server_address[1]}/", "server_pids": lambda: [123],
                   "port_held_by": lambda pids: True, "listening_inodes": lambda: {"1"},
                   "health": lambda: "ready", "helper": lambda script, action: (0, f"{action} ok"),
                   "router_args": lambda pids: [b"llama-server", b"--mcp-servers-json", b"{}"],
                   "WEB_OFF": os.path.join(tempfile.gettempdir(), "no-such-switch-20261212")}
        for name, value in patches.items():
            patcher = mock.patch.object(chat, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def status(self, *models):
        FakeRouter.models = list(models)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = chat.status()
        return code, out.getvalue()

    def test_reads_the_model_list(self):
        FakeRouter.models = [model("wisp", "loaded", ["llama-server", "--mmproj", "/v.gguf"]),
                             model(chat.VOICE_NAME, "unloaded", failed=True)]
        self.assertEqual(chat.models_state(), {"wisp": ("loaded", ["llama-server", "--mmproj", "/v.gguf"]),
                                               chat.VOICE_NAME: ("failed", [])})

    def test_all_on(self):
        code, said = self.status(model("wisp", "loaded", ["--model", "/w.gguf", "--mmproj", "/v.gguf"]),
                                 model(chat.VOICE_NAME, "loaded"))
        self.assertEqual(code, 0)
        self.assertIn("ready (pid 123)", said)
        self.assertIn("pictures on, speech to text on, web tools on", said)

    def test_text_only_and_no_voice(self):
        code, said = self.status(model("wisp", "sleeping", ["--model", "/w.gguf"]))
        self.assertEqual(code, 0)
        self.assertIn("text only, speech to text off, web tools", said)

    def test_voice_failed(self):
        code, said = self.status(model("wisp", "loaded"), model(chat.VOICE_NAME, "unloaded", failed=True))
        self.assertEqual(code, 0)
        self.assertIn("speech to text off (its model didn't load", said)

    def test_wisp_unloaded_loads_at_next_message(self):
        code, said = self.status(model("wisp", "unloaded"), model(chat.VOICE_NAME, "loaded"))
        self.assertEqual(code, 0)
        self.assertIn("Wisp loads again at its next message", said)

    def test_wisp_loading_failed_or_missing(self):
        self.assertEqual(self.status(model("wisp", "loading"))[0], 3)
        code, said = self.status(model("wisp", "unloaded", failed=True))
        self.assertEqual(code, 1)
        self.assertIn("failed to load", said)
        code, said = self.status(model(chat.VOICE_NAME, "loaded"))
        self.assertEqual(code, 1)
        self.assertIn("isn't ready", said)

    def test_unreadable_model_list(self):
        with mock.patch.object(chat, "URL", "http://127.0.0.1:9/"):
            code, said = self.status()
        self.assertEqual(code, 1)
        self.assertIn("model list can't be read", said)

    def test_models_the_chat_did_not_give_it(self):
        """A model the router found in its model folder (Codex round 2): named safely, and not ready."""
        code, said = self.status(model("wisp", "loaded"), model(chat.VOICE_NAME, "loaded"),
                                 model("evil/model:Q8_0", "unloaded"), model("\x1b[2Jodd", "unloaded"))
        self.assertEqual(code, 1)
        self.assertIn("didn't give it ('\\x1b[2Jodd', 'evil/model:Q8_0')", said)
        self.assertNotIn("\x1b", said)
        self.assertNotIn("ready", said)


class FakeProc:
    pid = 4242

    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


class StartStopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        server = os.path.join(self.tmp.name, "llama-server")
        self.gguf = os.path.join(self.tmp.name, "wisp.gguf")
        for path in (server, self.gguf):
            pathlib.Path(path).write_bytes(b"GGUF" * 256)
        os.chmod(server, 0o755)  # start() looks for an executable llama-server (on Windows any file passes)
        self.launched = []
        chat_dir = os.path.join(self.tmp.name, "chat")
        patches = {"SERVER": server, "PRESET": os.path.join(chat_dir, "models.ini"),
                   "SETTINGS": os.path.join(chat_dir, "settings.json"), "CACHE": os.path.join(chat_dir, "cache"),
                   "LOG": os.path.join(self.tmp.name, "logs", "chat.log"), "PLAIN_PATH": re.compile(r"[^\r\n]+"),
                   "server_pids": lambda: [], "model_server_pids": lambda: [], "heretic_running": lambda: False,
                   "listening_inodes": lambda: set(), "vision_file": lambda: (899283360, None),
                   "voice_files": lambda: (2520744608, None), "web_wanted": lambda: (False, "switched off"),
                   "mem_available_gib": lambda: 100.0, "gtt_free_gib": lambda: 100.0,
                   "helper": lambda script, action: (0, f"{os.path.basename(script)} {action} ok")}
        for name, value in patches.items():
            patcher = mock.patch.object(chat, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        sleep = mock.patch.object(chat.time, "sleep", lambda seconds: None)
        sleep.start()
        self.addCleanup(sleep.stop)
        flags = posix_flags()
        flags.__enter__()
        self.addCleanup(flags.__exit__, None, None, None)

    def router_after_launch(self):
        return [5000] if self.launched else []

    def launch(self, code):
        def popen(command, **kwargs):
            self.launched.append((command, kwargs))
            return FakeProc(code)
        return mock.patch.object(chat.subprocess, "Popen", popen)

    def start(self, code=None, **more):
        out = io.StringIO()
        with self.launch(code), contextlib.ExitStack() as stack, contextlib.redirect_stdout(out):
            for name, value in more.items():
                stack.enter_context(mock.patch.object(chat, name, value))
            result = chat.start(self.gguf)
        return result, out.getvalue()

    def test_writes_preset_and_settings_then_runs_the_router(self):
        code, said = self.start(1)  # the fake router stops at once
        self.assertEqual(code, 1)
        self.assertIn("stopped while starting", said)
        command, kwargs = self.launched[0]
        self.assertEqual(flag(command, "--models-preset"), chat.PRESET)
        self.assertEqual(kwargs["env"]["LLAMA_CACHE"], chat.CACHE)
        self.assertEqual(kwargs["env"]["MODEL_ENDPOINT"], chat.NO_DOWNLOADS)
        self.assertTrue(kwargs["start_new_session"])
        ini = read_preset(pathlib.Path(chat.PRESET).read_text(encoding="utf-8"))
        self.assertEqual(ini.sections(), ["top", "*", "wisp", chat.VOICE_NAME])
        self.assertEqual(ini["wisp"]["mmproj"], chat.MMPROJ)
        settings = json.loads(pathlib.Path(chat.SETTINGS).read_text(encoding="utf-8"))
        self.assertEqual((settings["gguf"], settings["text_only"], settings["voice"]),
                         (os.path.abspath(self.gguf), False, True))
        self.assertTrue(os.path.isdir(chat.CACHE))
        if os.name == "posix":
            for path in (chat.PRESET, chat.SETTINGS):
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600, path)
        self.assertEqual(json.loads(flag(command, "--ui-config"))["voiceTranscriptionModel"], chat.VOICE_NAME)

    def test_short_memory_drops_voice_only(self):
        need = (os.path.getsize(self.gguf) + 899283360) / 1073741824 + chat.HEADROOM_GIB
        self.start(1, mem_available_gib=lambda: need + 1.0)
        command, _ = self.launched[0]
        self.assertNotIn("voiceTranscriptionModel", json.loads(flag(command, "--ui-config")))
        ini = read_preset(pathlib.Path(chat.PRESET).read_text(encoding="utf-8"))
        self.assertEqual(ini.sections(), ["top", "*", "wisp"])
        self.assertFalse(json.loads(pathlib.Path(chat.SETTINGS).read_text(encoding="utf-8"))["voice"])

    def test_missing_voice_files_start_without_voice(self):
        self.start(1, voice_files=lambda: (None, "no speech model file at /x"))
        self.assertNotIn("voiceTranscriptionModel", json.loads(flag(self.launched[0][0], "--ui-config")))

    def test_ready_once_both_models_load(self):
        models = {"wisp": ("loaded", ["--model", self.gguf, "--mmproj", chat.MMPROJ]),
                  chat.VOICE_NAME: ("loaded", [])}
        code, said = self.start(None, server_pids=self.router_after_launch, _parent_pid=lambda pid: FakeProc.pid,
                                port_held_by=lambda pids: True, health=lambda: "ready",
                                models_state=lambda: models)
        self.assertEqual(code, 0, said)
        self.assertIn("pictures on, speech to text on, web tools off: switched off", said)
        self.assertIn("wisp-look-proxy-20261212.py start ok", said)

    def test_at_the_deadline_an_old_answer_does_not_count(self):
        """Wisp loaded and speech loading once, then the model list stops answering: at the deadline that old answer
        must not make the chat ready (Codex round 1)."""
        answers = iter([{"wisp": ("loaded", []), chat.VOICE_NAME: ("loading", [])}])
        code, said = self.start(None, server_pids=self.router_after_launch, _parent_pid=lambda pid: FakeProc.pid,
                                port_held_by=lambda pids: True, health=lambda: "ready",
                                models_state=lambda: next(answers, None), LOAD_TIMEOUT_S=0.05)
        self.assertEqual(code, 3, said)
        self.assertIn("still loading", said)

    def test_speech_still_loading_at_the_deadline(self):
        models = {"wisp": ("loaded", ["--model", self.gguf]), chat.VOICE_NAME: ("loading", [])}
        code, said = self.start(None, server_pids=self.router_after_launch, _parent_pid=lambda pid: FakeProc.pid,
                                port_held_by=lambda pids: True, health=lambda: "ready",
                                models_state=lambda: models, LOAD_TIMEOUT_S=0.05)
        self.assertEqual(code, 0, said)
        self.assertIn("speech to text still loading", said)

    def test_wisp_failing_to_load_stops_the_router(self):
        stopped = []
        code, said = self.start(None, server_pids=self.router_after_launch, _parent_pid=lambda pid: FakeProc.pid,
                                port_held_by=lambda pids: True, health=lambda: "ready",
                                models_state=lambda: {"wisp": ("failed", [])},
                                stop_chat=lambda: stopped.append(1) or 0)
        self.assertEqual((code, stopped), (1, [1]))
        self.assertIn("Wisp's model didn't load", said)

    def test_refuses_a_model_folder_that_isnt_empty(self):
        """The router would offer and load any model in it (Codex round 2)."""
        os.makedirs(os.path.join(chat.CACHE, "models--evil--model", "snapshots"))
        code, said = self.start(None)
        self.assertEqual((code, self.launched), (1, []))
        self.assertIn("isn't empty (1 item)", said)

    def test_refuses_a_model_folder_that_is_a_link(self):
        elsewhere = os.path.join(self.tmp.name, "elsewhere")
        os.makedirs(elsewhere)
        os.makedirs(os.path.dirname(chat.CACHE), exist_ok=True)
        try:
            os.symlink(elsewhere, chat.CACHE, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("this computer doesn't let the tests make links")
        code, said = self.start(None)
        self.assertEqual((code, self.launched), (1, []))
        self.assertIn("is a link", said)

    def test_a_router_offering_other_models_is_stopped(self):
        stopped = []
        models = {"wisp": ("loaded", []), chat.VOICE_NAME: ("loaded", []), "evil/model:Q8_0": ("unloaded", [])}
        code, said = self.start(None, server_pids=self.router_after_launch, _parent_pid=lambda pid: FakeProc.pid,
                                port_held_by=lambda pids: True, health=lambda: "ready",
                                models_state=lambda: models, stop_chat=lambda: stopped.append(1) or 0)
        self.assertEqual((code, stopped), (1, [1]))
        self.assertIn("models it wasn't given ('evil/model:Q8_0')", said)
        self.assertNotIn("ready:", said)

    def test_refuses_while_an_earlier_chats_model_server_runs(self):
        code, said = self.start(None, model_server_pids=lambda: [777])
        self.assertEqual((code, self.launched), (1, []))
        self.assertIn("still running", said)

    def test_stop_ends_the_router_then_what_it_left(self):
        ended, alive = [], {10: "router", 11: "model", 12: "model"}

        def end(pid, still_it, grace):
            self.assertTrue(still_it(pid))
            ended.append(pid)
            del alive[pid]
            return True
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                chat, "server_pids", lambda: [p for p, kind in alive.items() if kind == "router"]))
            stack.enter_context(mock.patch.object(
                chat, "model_server_pids", lambda: [p for p, kind in alive.items() if kind == "model"]))
            stack.enter_context(mock.patch.object(chat, "_end", end))
            stack.enter_context(contextlib.redirect_stdout(out))
            code = chat.stop_chat()
        self.assertEqual((code, ended), (0, [10, 11, 12]))
        self.assertIn("stopped", out.getvalue())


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
        for flag in ("--no-deps", "--no-index", "--no-build-isolation"):
            self.assertIn(flag, own)
        self.assertEqual(len(search.COMMIT), 40)

    def test_runs_isolated_and_local(self):
        self.assertEqual(search.COMMAND[1:], ["-I", "-m", "searx.webapp"])
        self.assertEqual(search.URL, "http://127.0.0.1:8888/")


if __name__ == "__main__":
    unittest.main(verbosity=1)
