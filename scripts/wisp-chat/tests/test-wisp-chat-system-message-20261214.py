#!/usr/bin/env python3
"""Tests for the chat page's starting System Message (SYSTEM_MESSAGE in wisp-chat-server-20261210.py), which router
mode passes in the page settings of server_command()'s --ui-config.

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


def page_settings(**options):
    command = chat.server_command(**options)
    assert command.count("--ui-config") == 1, command
    return json.loads(command[command.index("--ui-config") + 1])


class SystemMessageTests(unittest.TestCase):
    def test_every_command_carries_it(self):
        # llama-server hands this JSON to the chat page as its ui_settings; systemMessage is the page's own key
        for web in (False, True):
            for voice in (False, True):
                self.assertEqual(page_settings(web=web, voice=voice)["systemMessage"], chat.SYSTEM_MESSAGE)

    def test_the_other_page_settings_are_kept(self):
        with_voice, without = page_settings(voice=True), page_settings(voice=False)
        self.assertEqual(with_voice["voiceTranscriptionModel"], chat.VOICE_NAME)
        self.assertNotIn("voiceTranscriptionModel", without)
        for settings in (with_voice, without):
            self.assertFalse(settings["showModelsManager"] or settings["enableDiscoverModels"])

    def test_system_message_is_one_plain_line(self):
        self.assertTrue(chat.SYSTEM_MESSAGE.startswith("Answer plainly."))
        self.assertEqual(chat.SYSTEM_MESSAGE, chat.SYSTEM_MESSAGE.strip())
        self.assertNotIn("\n", chat.SYSTEM_MESSAGE)
        self.assertTrue(chat.SYSTEM_MESSAGE.isascii())

    def test_no_page_settings_file_or_open_address(self):
        command = chat.server_command(web=True, voice=True)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        for never in ("--tools", "0.0.0.0", "--ui-config-file"):
            self.assertNotIn(never, command)


if __name__ == "__main__":
    unittest.main()
