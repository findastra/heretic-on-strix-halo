#!/usr/bin/env python3
"""Tests for the Windows launcher (wisp-chat-open-windows-20261214.pyw): the tunnel and Look page commands it would
run, how it reads Wisp's health, its settings, and that the mini PC's sign-in stays out of the repo.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-chat-open-windows-20261214.py
Needs only Python, on Windows or Linux. Nothing here starts a tunnel, a page or a browser.
"""
import http.server
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import re
import socket
import tempfile
import threading
import unittest
from unittest import mock

KIT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = KIT / "wisp-chat-open-windows-20261214.pyw"


def load():
    loader = importlib.machinery.SourceFileLoader("wisp_chat_open_windows", str(SOURCE))  # .pyw isn't a source
    spec = importlib.util.spec_from_loader("wisp_chat_open_windows", loader)            # suffix on Linux
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


launcher = load()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StandIn:
    """A tiny HTTP server on 127.0.0.1 that answers every GET with a chosen status."""

    def __init__(self):
        self.status = 200
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(outer.status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"OK")

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class CommandTests(unittest.TestCase):
    def test_tunnel_has_both_ends_on_loopback_and_asks_nothing(self):
        command = launcher.tunnel_command("ssh", {"mini_pc": "someone@mini-pc.example", "key": "the-key"})
        self.assertEqual(command[command.index("-L") + 1], "127.0.0.1:19931:127.0.0.1:9931")
        for option in ("BatchMode=yes", "IdentitiesOnly=yes", "StrictHostKeyChecking=yes", "ExitOnForwardFailure=yes"):
            self.assertIn(option, command)
        self.assertEqual(command[command.index("-i") + 1], "the-key")
        self.assertEqual(command[-1], "someone@mini-pc.example")
        self.assertIn("-N", command)
        self.assertNotIn("-g", command)  # never lets other computers use the tunnel
        self.assertFalse(any("0.0.0.0" in part for part in command))

    def test_look_page_serves_its_own_port_in_front_of_the_tunnel(self):
        command = launcher.look_command("python")
        self.assertEqual(command[1], "-I")
        self.assertTrue(command[2].endswith("wisp-look-proxy-20261212.py"))
        self.assertEqual(command[3:], ["serve", "--port", "9932", "--upstream", "127.0.0.1:19931"])

    def test_the_look_page_files_it_installs_are_in_the_kit(self):
        for name in launcher.LOOK_FILES:
            self.assertTrue((KIT / name).is_file(), name)


class HealthTests(unittest.TestCase):
    def test_chat_states(self):
        stand_in = StandIn()
        try:
            with mock.patch.object(launcher, "TUNNEL_PORT", stand_in.port):
                for status, state in ((200, "ready"), (503, "loading"), (500, "error")):
                    stand_in.status = status
                    self.assertEqual(launcher.chat_state(), state)
        finally:
            stand_in.close()
        with mock.patch.object(launcher, "TUNNEL_PORT", free_port()):
            self.assertEqual(launcher.chat_state(), "down")

    def test_look_page_health(self):
        stand_in = StandIn()
        try:
            with mock.patch.object(launcher, "LOOK_PORT", stand_in.port):
                self.assertTrue(launcher.look_ready())
                stand_in.status = 404
                self.assertFalse(launcher.look_ready())
        finally:
            stand_in.close()


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"WISP_CHAT_WINDOWS_HOME": self.folder.name})
        self.env.start()
        self.said = []
        self.say = mock.patch.object(launcher, "say", lambda message, *_: self.said.append(message))
        self.say.start()
        self.no_start = mock.patch.object(launcher, "start", side_effect=AssertionError("started a program"))
        self.no_start.start()

    def tearDown(self):
        self.no_start.stop()
        self.say.stop()
        self.env.stop()
        self.folder.cleanup()

    def args(self):
        return launcher.argparse.Namespace(no_browser=True)

    def write_settings(self, key):
        path = pathlib.Path(self.folder.name, "settings.json")
        path.write_text(json.dumps({"mini_pc": "someone@mini-pc.example", "key": key}), encoding="utf-8")

    def test_not_installed_says_so_and_starts_nothing(self):
        self.assertIsNone(launcher.load_settings())
        self.assertEqual(launcher.open_chat(self.args()), 1)
        self.assertEqual(self.said, [launcher.MESSAGES["not-installed"]])

    def test_settings_expand_the_user_folder(self):
        with mock.patch.dict(os.environ, {"USERPROFILE": "/home/astra"}):
            self.write_settings("%USERPROFILE%/.ssh/a-key")
            self.assertEqual(launcher.load_settings()["key"], "/home/astra/.ssh/a-key")

    def test_a_missing_key_stops_before_any_tunnel(self):
        self.write_settings(str(pathlib.Path(self.folder.name, "no-such-key")))
        with mock.patch.object(launcher, "TUNNEL_PORT", free_port()):
            self.assertEqual(launcher.open_chat(self.args()), 1)
        self.assertEqual(len(self.said), 1)
        self.assertIn("no-such-key", self.said[0])

    def test_stop_with_nothing_recorded_does_nothing(self):
        self.assertEqual(launcher.stop(self.args()), 0)


class PrivacyTests(unittest.TestCase):
    def test_no_address_or_sign_in_in_the_repo_copy(self):
        text = SOURCE.read_text(encoding="utf-8")
        addresses = set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)) - {"127.0.0.1", "0.0.0.0"}
        self.assertEqual(addresses, set())
        self.assertNotRegex(text, r"[\w.-]+@[\w-]+\.[\w.-]+")  # no user@host, only the USER@HOST placeholder


if __name__ == "__main__":
    unittest.main()
