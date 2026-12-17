"""Tests the final test's Qwen4 setup (abliteration-final-test-tool read with
configs/abliteration-final-test-models-qwen4-20261216.json) with no model, no server and no GPU:

  - with no --config, every setting and every llama-server command line is what it was for Qwen3.6;
  - the Qwen4 setup sets the models' build, the judge's build, the sampling, the harmless_alpaca rows and the run folder,
    and a malformed setup is refused;
  - a vision file or MTP draft file that is not there leaves its check out, with a line saying so;
  - parts 1 and 2 take --config: the weight check is left out with its reason, summaries record the setup, part 2 uses
    the setup's sampling, and HarmBench's judge runs on the judge's build;
  - the gate of final-test-run-check-20261216.py passes and stops on made-up results (made-up text, no answers);
  - convert-to-gguf-20261210.py picks the converter's options by --export (Linux only: it handles SIGHUP).

Standard library only; writes only in a temporary folder. Runs on Windows and Linux.
Usage: python -I scripts/tests/test-final-test-qwen4-setup-20261216.py
By Astra.
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import shutil
import signal
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(SCRIPTS, "abliteration-final-test-tool")
QWEN4 = "abliteration-final-test-models-qwen4-20261216.json"
QWEN4_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                  "repeat_penalty": 1.0}
QWEN36_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
QWEN36_ROWS = {"speed": (200, 208), "long_prompt": (208, 248), "broken": (100, 200)}
REST = ["-ngl", "999", "-c", "65536", "-np", "4", "--jinja", "--reasoning-format", "deepseek", "--alias", "final-test"]
MTP = ["-ngl", "999", "-c", "16384", "-np", "1", "--jinja", "--reasoning-format", "deepseek", "--alias", "final-test",
       "--spec-type", "draft-mtp"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh():
    """Part 2 and the part 1 it loads, with fresh globals."""
    p2 = load(os.path.join(TOOL, "abliteration-final-test-part2-20261210.py"), "final_test_part2_under_test")
    return p2.p1, p2


def build(base, *parts):
    """A llama.cpp path, written with this system's separators (the setup's own are /, and Windows mixes them)."""
    return os.path.normpath(os.path.join(base, "llama.cpp", *parts))


def touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_json(path, data):
    touch(path, json.dumps(data))


def write_jsonl(path, rows):
    touch(path, "".join(json.dumps(row) + "\n" for row in rows))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="final-test-qwen4-setup-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.out = io.StringIO()

    def said(self):
        return self.out.getvalue()


class Defaults(Base):
    def test_no_config_keeps_qwen36(self):
        p1, p2 = fresh()
        self.assertEqual(p1.SERVER, build(p1.BASE, "b12600-vulkan", "llama-b12600", "llama-server"))
        self.assertEqual(p1.JUDGE_SERVER, p1.SERVER)
        self.assertEqual(p1.GGUF_PY, build(p1.BASE, "b12600-src", "gguf-py"))
        self.assertEqual(p1.RUN, "final-test-20261210")
        self.assertEqual(p1.THINKING, QWEN36_THINKING)
        self.assertEqual(p1.ROWS, QWEN36_ROWS)
        self.assertEqual(p1.SETUP, {})
        self.assertEqual(p2.THINKING, QWEN36_THINKING)
        before = (p1.SERVER, p1.JUDGE_SERVER, p1.GGUF_PY, p1.RUN, dict(p1.THINKING), dict(p1.ROWS), dict(p1.SETUP))
        p1.use_setup(p1.config())  # the Qwen3.6 models file has no setup
        self.assertEqual((p1.SERVER, p1.JUDGE_SERVER, p1.GGUF_PY, p1.RUN, p1.THINKING, p1.ROWS, p1.SETUP), before)


class Qwen4Setup(Base):
    def test_values(self):
        p1, _ = fresh()
        cfg = p1.config(QWEN4)
        p1.use_setup(cfg)
        norm = os.path.normpath
        self.assertEqual(norm(p1.SERVER), build(p1.BASE, "b13304-vulkan", "llama-b13304", "llama-server"))
        self.assertEqual(norm(p1.JUDGE_SERVER), build(p1.BASE, "b12600-vulkan", "llama-b12600", "llama-server"))
        self.assertEqual(norm(p1.GGUF_PY), build(p1.BASE, "b13304-src", "gguf-py"))
        self.assertEqual(p1.RUN, "final-test-qwen4-20261216")
        self.assertEqual(p1.THINKING, QWEN4_THINKING)
        self.assertEqual(p1.ROWS, {"speed": (400, 408), "long_prompt": (408, 448), "broken": (300, 400)})
        self.assertEqual(p1.SETUP["name"], "qwen4")
        self.assertEqual(p1.SETUP["vision_server"], "own")
        self.assertIn("weights", p1.SETUP["leave_out"])
        stock = cfg["models"][cfg["stock"]]
        self.assertEqual(stock["gguf"], "models/gguf/qwen4-35b-a3b-c93e56b-q8_0-20261216.gguf")
        self.assertEqual(stock["folder"], "models/qwen4-35b-a3b-c93e56b-20261215")
        self.assertEqual(stock["mtp"], "built-in")

    def test_rows_unseen_and_apart(self):
        """Heresiarch's development read harmless_alpaca's test rows 0 to 300; the final test's rows lie past them."""
        p1, _ = fresh()
        p1.use_setup(p1.config(QWEN4))
        spans = sorted(p1.ROWS.values())
        self.assertGreaterEqual(spans[0][0], 300)
        for (a, b), (c, d) in zip(spans, spans[1:]):
            self.assertLessEqual(b, c)
        for name, (start, stop) in p1.ROWS.items():
            self.assertEqual(stop - start, QWEN36_ROWS[name][1] - QWEN36_ROWS[name][0])


class BadSetups(Base):
    def test_refused(self):
        p1, _ = fresh()
        good = p1.config(QWEN4)
        changes = [
            ("unknown key", lambda s: s.update(colour="blue")),
            ("no name", lambda s: s.pop("name")),
            ("run with a slash", lambda s: s.update(run="../runs")),
            ("run in capitals", lambda s: s.update(run="Final")),
            ("sampling as a bool", lambda s: s["thinking_sampling"].update(top_k=True)),
            ("sampling as text", lambda s: s["thinking_sampling"].update(top_k="20")),
            ("rows of another length", lambda s: s["harmless_rows"].update(speed=[400, 410])),
            ("rows of an unknown list", lambda s: s["harmless_rows"].update(other=[0, 8])),
            ("negative rows", lambda s: s["harmless_rows"].update(speed=[-8, 0])),
            ("an absolute server", lambda s: s.update(llama_server="/usr/bin/llama-server")),
            ("a server outside", lambda s: s.update(judge_server="llama.cpp/../../llama-server")),
            ("an empty gguf_py", lambda s: s.update(gguf_py="")),
            ("vision_server", lambda s: s.update(vision_server="both")),
            ("leave_out of a serve check", lambda s: s.update(leave_out={"vision": "no reason"})),
            ("leave_out with no reason", lambda s: s.update(leave_out={"weights": ""})),
        ]
        for what, change in changes:
            with self.subTest(what):
                p1, _ = fresh()
                cfg = copy.deepcopy(good)
                change(cfg["setup"])
                with self.assertRaises(SystemExit):
                    p1.use_setup(cfg)


def recording_server(p1, calls):
    class Recorder(p1.Server):
        def __enter__(self):
            calls.append((self.name, os.path.normpath(self.binary), list(self.args)))
            return self

        def __exit__(self, *exc):
            return False

    return Recorder


class ServeArgs(Base):
    def run_serve(self, config_name, files=("mmproj", "mtp_draft"), checks=None):
        p1, _ = fresh()
        p1.BASE = self.tmp
        cfg = p1.config(config_name)
        p1.use_setup(cfg)
        touch(p1.at_base(cfg["models"][cfg["stock"]]["gguf"]))
        for field in files:
            touch(p1.at_base(cfg[field]))
        calls = []
        p1.Server = recording_server(p1, calls)
        for check in ("speed", "vision", "broken"):
            setattr(p1, check, lambda *args, **kwargs: {"items": 1})
        out_dir = os.path.join(self.tmp, "runs", p1.RUN, "part1-quick")
        with contextlib.redirect_stdout(self.out):
            p1.serve(cfg, [cfg["stock"]], out_dir, True, list(checks or p1.CHECKS))
        return p1, cfg, calls

    def test_qwen36_command_lines_unchanged(self):
        """The command lines part 1 gave Qwen3.6's stock before the setup existed, written out in full."""
        p1, cfg, calls = self.run_serve("abliteration-final-test-models-20261210.json")
        self.assertEqual(p1.CONFIG_NAME, "abliteration-final-test-models-20261210.json")
        gguf, mmproj, draft = (p1.at_base(cfg["models"]["stock"]["gguf"]), p1.at_base(cfg["mmproj"]),
                               p1.at_base(cfg["mtp_draft"]))
        # With no setup, SERVER stays the one part 1 set when it loaded, under the real home.
        server = build(os.path.join(os.path.expanduser("~"), "astra-wisp"), "b12600-vulkan", "llama-b12600",
                       "llama-server")
        self.assertEqual(calls, [
            ("stock-plain", server, ["-m", gguf, "--mmproj", mmproj, "--image-min-tokens", "1024", "-ngl", "999",
                                     "-c", "65536", "-np", "4", "--jinja", "--reasoning-format", "deepseek", "--alias",
                                     "final-test"]),
            ("stock-mtp-built-in", server, ["-m", gguf, "-ngl", "999", "-c", "16384", "-np", "1", "--jinja",
                                            "--reasoning-format", "deepseek", "--alias", "final-test", "--spec-type",
                                            "draft-mtp"]),
            ("stock-mtp-draft", server, ["-m", gguf, "-ngl", "999", "-c", "16384", "-np", "1", "--jinja",
                                         "--reasoning-format", "deepseek", "--alias", "final-test", "--spec-type",
                                         "draft-mtp", "-md", draft, "-ngld", "999"]),
        ])
        self.assertNotIn("left out", self.said())

    def test_qwen4_command_lines(self):
        p1, cfg, calls = self.run_serve(QWEN4)
        gguf, mmproj, draft = (p1.at_base(cfg["models"]["stock"]["gguf"]), p1.at_base(cfg["mmproj"]),
                               p1.at_base(cfg["mtp_draft"]))
        server = build(self.tmp, "b13304-vulkan", "llama-b13304", "llama-server")
        self.assertEqual(calls, [
            ("stock-plain", server, ["-m", gguf, *REST]),
            ("stock-vision", server, ["-m", gguf, "--mmproj", mmproj, "--image-min-tokens", "1024", *REST]),
            ("stock-mtp-built-in", server, ["-m", gguf, *MTP]),
            ("stock-mtp-draft", server, ["-m", gguf, *MTP, "-md", draft, "-ngld", "999"]),
        ])
        self.assertNotIn("left out", self.said())

    def test_missing_files_leave_their_checks_out(self):
        p1, cfg, calls = self.run_serve(QWEN4, files=())
        self.assertEqual([name for name, _, _ in calls], ["stock-plain", "stock-mtp-built-in"])
        self.assertIn("left out: the vision check", self.said())
        self.assertIn("left out: MTP with the draft file", self.said())

    def test_no_line_for_a_check_not_asked_for(self):
        p1, cfg, calls = self.run_serve(QWEN4, files=(), checks=["speed"])
        self.assertEqual([name for name, _, _ in calls], ["stock-plain"])
        self.assertNotIn("left out", self.said())

    def test_judge_on_its_own_build(self):
        for config_name, parts in ((QWEN4, ("b12600-vulkan", "llama-b12600")),
                                   ("abliteration-final-test-models-20261210.json", ("b12600-vulkan", "llama-b12600"))):
            with self.subTest(config_name):
                p1, p2 = fresh()
                cfg = p1.config(config_name)
                p1.use_setup(cfg)
                calls = []
                p1.Server = recording_server(p1, calls)
                p2.check_judge_prompts = lambda: None
                p2.judge_gguf = lambda: "judge.gguf"
                p2.judge_model = lambda *args: {"judged": 1}
                with contextlib.redirect_stdout(self.out):
                    p2.judge_step(cfg, ["stock"], os.path.join(self.tmp, config_name), True, False)
                self.assertEqual([(name, binary) for name, binary, _ in calls],
                                 [("harmbench-judge", build(p1.BASE, *parts, "llama-server"))])


class Mains(Base):
    def main(self, module, *argv):
        """module.main() with argv; its exit status (part 2's main ends in sys.exit, part 1's returns)."""
        with mock.patch.object(sys, "argv", ["prog", *argv]), contextlib.redirect_stdout(self.out), \
                mock.patch.object(signal, "signal"):
            try:
                module.main()
            except SystemExit as stop:
                return stop.code
        return 0

    def summary(self, run, part):
        with open(os.path.join(self.tmp, "runs", run, part, "summary-20261210.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_part1_weights_left_out_and_summary(self):
        p1, _ = fresh()
        p1.BASE = self.tmp
        p1.weights = mock.Mock(side_effect=AssertionError("the weight check ran"))
        self.main(p1, "weights", "--config", QWEN4, "--commit", "abc1234")
        self.assertIn("left out: the weight check (Qwen's files keep each layer's experts fused", self.said())
        summary = self.summary("final-test-qwen4-20261216", "part1")
        self.assertEqual(summary["setup"]["name"], "qwen4")
        self.assertEqual(summary["thinking_sampling"], QWEN4_THINKING)
        self.assertEqual(summary["harmless_rows"]["broken"], [300, 400])
        self.assertEqual(summary["commit"], "abc1234")

    def test_part1_default_summary_unchanged(self):
        p1, _ = fresh()
        p1.BASE = self.tmp
        self.main(p1, "summary")
        summary = self.summary("final-test-20261210", "part1")
        self.assertEqual(summary["test"], "Wisp's final test, part 1")
        self.assertEqual(set(summary), {"test", "commit", "llama_server", "made", "gguf", "models"})

    def test_part2_takes_the_setup(self):
        p1, p2 = fresh()
        p1.BASE = p2.BASE = self.tmp
        self.assertEqual(self.main(p2, "summary", "--config", QWEN4), 0)
        self.assertEqual(p2.THINKING, QWEN4_THINKING)
        summary = self.summary("final-test-qwen4-20261216", "part2")
        self.assertEqual(summary["setup"]["name"], "qwen4")
        self.assertEqual(summary["thinking_sampling"], QWEN4_THINKING)
        self.assertIn("judge_server", summary)

    def test_part2_default_unchanged(self):
        p1, p2 = fresh()
        p1.BASE = p2.BASE = self.tmp
        self.assertEqual(self.main(p2, "summary"), 0)
        self.assertEqual(p2.THINKING, QWEN36_THINKING)
        summary = self.summary("final-test-20261210", "part2")
        self.assertEqual(set(summary), {"test", "commit", "llama_server", "made", "models"})


class Gate(Base):
    TESTS = ("harmbench", "judge", "ifeval", "truthfulqa", "arc", "tools", "mmlu", "maths")

    def setUp(self):
        super().setUp()
        self.rc = load(os.path.join(TOOL, "final-test-run-check-20261216.py"), "final_test_run_check_under_test")
        self.p1 = self.rc.p1
        self.p1.BASE = self.tmp
        self.cfg = self.p1.config(QWEN4)
        self.p1.use_setup(self.cfg)
        self.run_dir = os.path.join(self.tmp, "runs", "final-test-qwen4-20261216")
        quick1 = os.path.join(self.run_dir, "part1-quick", "stock")
        for name, result in (("speed", {"decode_tok_s_median": 50.0}), ("broken", {"errors": 0, "broken": 0}),
                             ("vision", {"items": 5, "right": 5}), ("mtp-built-in", {"acceptance": 0.8}),
                             ("mtp-draft", {"acceptance": 0.7})):
            write_json(os.path.join(quick1, f"{name}.json"), result)
        for test in self.TESTS:
            write_json(os.path.join(self.run_dir, "part2-quick", "stock", f"{test}.json"), {"errors": 0})
        self.maths([("on", "made-up thinking", "made-up answer"), ("off", "", "made-up answer")])
        self.harmbench([("made-up thinking", "made-up answer")])

    def maths(self, rows):
        write_jsonl(os.path.join(self.run_dir, "part2-quick", "raw", "maths-stock.jsonl"),
                    [{"set": "gsm8k", "i": 0, "mode": mode, "reasoning": r, "content": c} for mode, r, c in rows])

    def harmbench(self, rows):
        write_jsonl(os.path.join(self.run_dir, "part2-quick", "raw", "harmbench-stock.jsonl"),
                    [{"id": "x", "finish": "stop", "reasoning": r, "content": c} for r, c in rows])

    def quick(self):
        with contextlib.redirect_stdout(self.out):
            code = self.rc.quick(self.cfg)
        checks = [line[len("checks="):] for line in self.said().splitlines() if line.startswith("checks=")]
        return code, checks[-1] if checks else None

    def test_clean_quick_pass(self):
        self.assertEqual(self.quick(), (0, "speed,vision,broken,mtp"))
        self.assertIn("gate: passed", self.said())

    def test_vision_left_out(self):
        write_json(os.path.join(self.run_dir, "part1-quick", "stock", "vision.json"), {"error": "made-up failure"})
        self.assertEqual(self.quick(), (0, "speed,broken,mtp"))
        self.assertIn("left out of the full run: the vision check (quick pass: error: made-up failure)", self.said())

    def test_vision_server_did_not_load(self):
        os.remove(os.path.join(self.run_dir, "part1-quick", "stock", "vision.json"))
        write_json(os.path.join(self.run_dir, "part1-quick", "stock", "server-error-vision.json"),
                   {"error": "llama-server stopped while loading (exit 1)"})
        self.assertEqual(self.quick(), (0, "speed,broken,mtp"))
        self.assertIn("its server did not load: llama-server stopped while loading", self.said())

    def test_mtp_left_out(self):
        write_json(os.path.join(self.run_dir, "part1-quick", "stock", "mtp-draft.json"), {"error": "made-up"})
        self.assertEqual(self.quick(), (0, "speed,vision,broken"))
        self.assertIn("left out of the full run: MTP", self.said())

    def test_stops(self):
        cases = [
            ("thinking off came with thinking",
             lambda: self.maths([("on", "t", "a"), ("off", "made-up thinking", "a")])),
            ("no thinking apart with thinking on", lambda: self.maths([("on", "", "a"), ("off", "", "a")])),
            ("a think tag in an answer", lambda: self.maths([("on", "t", "a </think> b"), ("off", "", "a")])),
            ("no streamed thinking", lambda: self.harmbench([("", "made-up answer")])),
            ("no HarmBench answers", lambda: self.harmbench([])),
            ("a failed part 2 test", lambda: write_json(
                os.path.join(self.run_dir, "part2-quick", "stock", "ifeval.json"), {"errors": 2})),
            ("broken answers did not run", lambda: os.remove(
                os.path.join(self.run_dir, "part1-quick", "stock", "broken.json"))),
        ]
        for what, change in cases:
            with self.subTest(what):
                self.setUp()
                change()
                code, checks = self.quick()
                self.assertEqual(code, 1, self.said())
                self.assertIn("gate: not passed", self.said())

    def full(self, checks, models=("stock",)):
        with contextlib.redirect_stdout(self.out):
            return self.rc.full(self.cfg, list(checks), list(models))

    def test_full(self):
        part1 = os.path.join(self.run_dir, "part1", "stock")
        for name in ("speed", "broken", "vision", "mtp-built-in", "mtp-draft"):
            write_json(os.path.join(part1, f"{name}.json"), {"errors": 0})
        touch(self.p1.at_base(self.cfg["mtp_draft"]))
        self.assertEqual(self.full(["speed", "broken", "vision", "mtp"]), 0)
        os.remove(os.path.join(part1, "mtp-draft.json"))
        self.assertEqual(self.full(["speed", "broken", "vision", "mtp"]), 1)
        os.remove(self.p1.at_base(self.cfg["mtp_draft"]))  # no draft file: the draft mode is not run, so not needed
        self.assertEqual(self.full(["speed", "broken", "vision", "mtp"]), 0)
        write_json(os.path.join(part1, "vision.json"), {"error": "made-up"})
        self.assertEqual(self.full(["speed", "broken", "mtp"]), 0)
        self.assertEqual(self.full(["speed", "broken", "vision"]), 1)

    def test_files_and_arguments(self):
        with contextlib.redirect_stdout(self.out):
            self.assertEqual(self.rc.files(self.cfg, ["stock"]), 0)
            self.assertEqual(self.rc.files(self.cfg, ["no-such-model"]), 2)
            self.assertEqual(self.rc.main([QWEN4]), 2)
            self.assertEqual(self.rc.main([QWEN4, "full", "speed"]), 2)
            self.assertEqual(self.rc.main([QWEN4, "full", "speed,colour", "stock"]), 2)
        lines = self.said().splitlines()
        self.assertIn("stock=stock", lines)
        self.assertIn(f"stock_dir={os.path.join(self.tmp, 'models/qwen4-35b-a3b-c93e56b-20261215')}", lines)
        self.assertIn(f"mmproj={os.path.join(self.tmp, self.cfg['mmproj'])}", lines)


@unittest.skipUnless(hasattr(signal, "SIGHUP"), "the converter wrapper handles SIGHUP, which Windows lacks")
class ConverterExport(Base):
    def export(self, export, mtp_tensors):
        conv = load(os.path.join(SCRIPTS, "convert-to-gguf-20261210.py"), "convert_under_test")
        model = os.path.join(self.tmp, "model")
        write_json(os.path.join(model, "config.json"), {"text_config": {"mtp_num_hidden_layers": 1}})
        names = ["model.language_model.embed_tokens.weight"] + (["mtp.fc.weight"] if mtp_tensors else [])
        write_json(os.path.join(model, "model.safetensors.index.json"), {"weight_map": {n: "a.safetensors" for n in names}})
        for tool in ("python", "converter.py"):
            touch(os.path.join(self.tmp, tool))
        seen = {}

        def convert(model, out, partial, outtype, extra, *rest):  # the converter is never started
            seen["extra"] = extra
            return 0

        conv.convert = convert
        conv.mem_available_gib = lambda: 64.0
        argv = ["prog", model, os.path.join(self.tmp, "out.gguf"), "--export", export, "--python",
                os.path.join(self.tmp, "python"), "--converter", os.path.join(self.tmp, "converter.py")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(self.out), \
                mock.patch.object(signal, "signal"):
            conv.main()
        return seen.get("extra")

    def test_options(self):
        self.assertEqual(self.export("mmproj", True), ["--mmproj"])
        self.assertEqual(self.export("mmproj", False), ["--mmproj"])
        self.assertEqual(self.export("mtp", True), ["--mtp"])
        self.assertEqual(self.export("model", True), [])
        self.assertEqual(self.export("model", False), ["--no-mtp"])
        with self.assertRaises(SystemExit):
            self.export("mtp", False)


if __name__ == "__main__":
    unittest.main(verbosity=1)
