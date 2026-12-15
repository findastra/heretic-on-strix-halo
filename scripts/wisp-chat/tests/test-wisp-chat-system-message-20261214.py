#!/usr/bin/env python3
"""Tests for the chat page's starting System Message (SYSTEM_MESSAGE and UI_CONFIG in wisp-chat-server-20261210.py).

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-chat-system-message-20261214.py
Needs only Python. On Windows it stands in a blank fcntl module, since these parts don't use it.

By Astra.
"""
import importlib.util
import json
import pathlib
import sys
import types
import unittest

KIT = pathlib.Path(__file__).resolve().parent.parent
if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:
        sys.modules["fcntl"] = types.ModuleType("fcntl")

spec = importlib.util.spec_from_file_location("wisp_chat_server", KIT / "wisp-chat-server-20261210.py")
chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat)


class SystemMessageTests(unittest.TestCase):
    def test_ui_config_holds_only_the_system_message(self):
        # llama-server hands this JSON to the chat page as its ui_settings; systemMessage is the page's own key
        self.assertEqual(json.loads(chat.UI_CONFIG), {"systemMessage": chat.SYSTEM_MESSAGE})

    def test_system_message_is_one_plain_line(self):
        self.assertTrue(chat.SYSTEM_MESSAGE.startswith("Answer plainly."))
        self.assertEqual(chat.SYSTEM_MESSAGE, chat.SYSTEM_MESSAGE.strip())
        self.assertNotIn("\n", chat.SYSTEM_MESSAGE)
        self.assertTrue(chat.SYSTEM_MESSAGE.isascii())

    def test_server_command_passes_it_once(self):
        for mmproj in (None, "/v.gguf"):
            command = chat.server_command("/m.gguf", mmproj)
            self.assertEqual(command.count("--ui-config"), 1)
            self.assertEqual(command[command.index("--ui-config") + 1], chat.UI_CONFIG)

    def test_the_rest_of_the_command_is_unchanged(self):
        command = chat.server_command("/m.gguf", "/v.gguf")
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--port") + 1], str(chat.PORT))
        self.assertEqual(command[command.index("-c") + 1], str(chat.CONTEXT))
        self.assertEqual(command[command.index("--mmproj") + 1], "/v.gguf")
        self.assertNotIn("--mmproj", chat.server_command("/m.gguf", None))
        for never in ("--tools", "0.0.0.0", "--ui-config-file"):
            self.assertNotIn(never, command)


if __name__ == "__main__":
    unittest.main()
