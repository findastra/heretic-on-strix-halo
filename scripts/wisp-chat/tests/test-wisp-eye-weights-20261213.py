#!/usr/bin/env python3
"""Tests for wisp-eye-weights-20261213.py, on small made-up GGUF files in a temporary folder.

Run:  python3 -I scripts/wisp-chat/tests/test-wisp-eye-weights-20261213.py
Needs only Python (Linux or Windows).
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import pathlib
import random
import re
import struct
import tempfile
import unittest
import zlib
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = HERE / "wisp-eye-weights-20261213.py"
ADDON = HERE / "wisp-look-20261212.js"
_spec = importlib.util.spec_from_file_location("wisp_eye_weights", SCRIPT)
eye = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eye)

F32, F16, Q4_0, Q8_0, BF16 = 0, 1, 2, 8, 30


def make_matrix(rows, cols, seed):
    """A matrix as rows of 32-weight blocks (scale, q): weight = scale * q, exact in all four types."""
    rng = random.Random(seed)
    return [[(2.0 ** -rng.randint(3, 6), [rng.randint(-127, 127) for _ in range(32)]) for _ in range(cols // 32)]
            for _ in range(rows)]


def changed(blocks, row, blk, seed):
    """A copy of the matrix with one block's q values replaced."""
    out = copy.deepcopy(blocks)
    rng = random.Random(seed)
    d, _ = out[row][blk]
    out[row][blk] = (d, [rng.randint(-127, 127) for _ in range(32)])
    return out


def weights(blocks):
    return [d * x for row in blocks for d, q in row for x in q]


def rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values))


def encode(blocks, kind):
    out = bytearray()
    for row in blocks:
        for d, q in row:
            if kind == Q8_0:
                out += struct.pack("<e32b", d, *q)
                continue
            w = [d * x for x in q]
            if kind == F32:
                out += struct.pack("<32f", *w)
            elif kind == F16:
                out += struct.pack("<32e", *w)
            else:  # BF16: the top half of each float32, exact for these values
                out += b"".join(struct.pack("<f", x)[2:] for x in w)
    return bytes(out)


def gguf_string(s):
    b = s if isinstance(s, bytes) else s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, alignment=64):
    """tensors: (name, dims, ggml type, data). Metadata like a real model's: text (one not UTF-8), the alignment,
    an array of strings and an array of floats."""
    kv = [gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("qwen35moe"),
          gguf_string("general.alignment") + struct.pack("<II", 4, alignment),
          gguf_string("general.name") + struct.pack("<I", 8) + gguf_string(b"\xff\xfe not text"),
          gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3)
          + b"".join(map(gguf_string, ["a", "é", "<|x|>"])),
          gguf_string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 0.5, -1.0, 2.0)]
    infos, blobs, offset = b"", b"", 0
    for name, dims, kind, data in tensors:
        pad = -offset % alignment
        blobs += b"\0" * pad
        offset += pad
        infos += gguf_string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
        blobs += data
        offset += len(data)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + infos
    pathlib.Path(path).write_bytes(head + b"\0" * (-len(head) % alignment) + blobs)


def read_png(path):
    """Width, height and rows of RGB pixels, after checking the signature, every CRC and the header."""
    data = pathlib.Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    p, idat, kinds = 8, b"", []
    while p < len(data):
        n, kind = struct.unpack(">I4s", data[p:p + 8])
        body = data[p + 8:p + 8 + n]
        (crc,) = struct.unpack(">I", data[p + 8 + n:p + 12 + n])
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == crc, f"bad CRC in {kind}"
        kinds.append(kind)
        if kind == b"IHDR":
            width, height, depth, ctype, comp, filt, inter = struct.unpack(">IIBBBBB", body)
            assert (depth, ctype, comp, filt, inter) == (8, 2, 0, 0, 0)
        elif kind == b"IDAT":
            idat += body
        p += 12 + n
    assert kinds[0] == b"IHDR" and kinds[-1] == b"IEND"
    raw = zlib.decompress(idat)
    stride = 1 + 3 * width
    assert len(raw) == stride * height
    assert all(raw[y * stride] == 0 for y in range(height))
    return width, height, [raw[y * stride + 1:(y + 1) * stride] for y in range(height)]


def lit_cells(path, n_rows, n_cols):
    """The cells whose middle pixel is not black."""
    width, height, rows = read_png(path)
    lit = set()
    for r in range(n_rows):
        for c in range(n_cols):
            x, y = int((c + 0.5) * width / n_cols), int((r + 0.5) * height / n_rows)
            if rows[y][3 * x:3 * x + 3] != b"\0\0\0":
                lit.add((r, c))
    return lit


def all_black(path):
    return all(set(line) <= {0} for line in read_png(path)[2])


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = eye.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


class EyeWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = pathlib.Path(cls.tmp.name)
        cls.q8, cls.bf16 = make_matrix(16, 64, 1), make_matrix(16, 64, 2)
        cls.f16, cls.f32 = make_matrix(16, 64, 3), make_matrix(16, 64, 4)
        cls.experts = [make_matrix(8, 32, 10 + e) for e in range(4)]
        cls.q8_base = changed(cls.q8, 3, 1, 21)  # cell (0, 1)
        cls.f16_base = changed(cls.f16, 12, 0, 22)  # cell (1, 0)
        cls.experts_base = [changed(m, 5, 0, 23) if e == 2 else m for e, m in enumerate(cls.experts)]
        cls.bf16_mixed = changed(cls.bf16, 9, 1, 24)  # cell (1, 1)

        def file(name, q8, f16, experts, q8_type=Q8_0, bf16=None, bf16_type=BF16, q8_dims=(64, 16)):
            write_gguf(cls.dir / name, [
                ("blk.0.attn_norm.weight", [64], F32, struct.pack("<64f", *[1.0] * 64)),
                ("blk.0.q8.weight", list(q8_dims), q8_type, encode(q8, q8_type)),
                ("blk.0.bf16.weight", [64, 16], bf16_type, encode(bf16 or cls.bf16, bf16_type)),
                ("blk.0.f16.weight", [64, 16], F16, encode(f16, F16)),
                ("blk.0.ffn_down_exps.weight", [32, 8, 4], Q8_0, b"".join(encode(m, Q8_0) for m in experts)),
                ("blk.0.q4.weight", [64, 16], Q4_0, bytes(16 * 2 * 18)),
                ("blk.0.tiny.weight", [32, 4], F32, bytes(32 * 4 * 4)),
                ("blk.0.f32.weight", [64, 16], F32, encode(cls.f32, F32)),  # last, so a cut file loses it
            ])

        file("model.gguf", cls.q8, cls.f16, cls.experts)
        file("base.gguf", cls.q8_base, cls.f16_base, cls.experts_base)
        file("mixed.gguf", cls.q8_base, cls.f16, cls.experts, q8_type=BF16, bf16=cls.bf16_mixed, bf16_type=Q8_0)
        file("shapes.gguf", make_matrix(32, 32, 5), cls.f16, cls.experts, q8_dims=(32, 32))
        model = (cls.dir / "model.gguf").read_bytes()
        (cls.dir / "cut.gguf").write_bytes(model[:-100])
        (cls.dir / "header.gguf").write_bytes(model[:30])
        (cls.dir / "empty.gguf").write_bytes(b"")
        (cls.dir / "text.gguf").write_bytes(b"just some text, not a model\n" * 4)
        cls.runs = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def out(self):
        EyeWeightsTest.runs += 1
        return self.dir / f"out-{EyeWeightsTest.runs}"

    def index(self, out):
        files = list(out.glob("wisp-eye-index-*.json"))
        self.assertEqual(len(files), 1)
        return {e["tensor"]: e for e in json.loads(files[0].read_text(encoding="utf-8"))["tensors"]}

    def test_reads_the_table(self):
        g = eye.GGUF(str(self.dir / "model.gguf"))
        try:
            self.assertEqual(g.tensors["blk.0.q8.weight"][:2], ([64, 16], Q8_0))
            self.assertEqual(g.tensors["blk.0.ffn_down_exps.weight"][:2], ([32, 8, 4], Q8_0))
            self.assertEqual(g.tensors["blk.0.attn_norm.weight"][:2], ([64], F32))
            self.assertEqual(len(g.tensors), 8)
            self.assertEqual(g.data % 64, 0)  # the file's own alignment, not the default 32
            for name, words in (("blk.0.attn_norm.weight", "dimension"), ("blk.0.q4.weight", "type"),
                                ("blk.0.tiny.weight", "too small"), ("blk.0.nope.weight", "no tensor")):
                with self.assertRaisesRegex(eye.Bad, words):
                    g.tensor(name)
        finally:
            g.close()

    def test_weights_rms_and_mean_are_exact_in_every_type(self):
        out = self.out()
        names = {"blk.0.q8.weight": self.q8, "blk.0.bf16.weight": self.bf16, "blk.0.f16.weight": self.f16,
                 "blk.0.f32.weight": self.f32}
        code, said, err = run(self.dir / "model.gguf", out, *[a for n in names for a in ("--tensor", n)])
        self.assertEqual(code, 0, err)
        index = self.index(out)
        for name, blocks in names.items():
            w = weights(blocks)
            self.assertAlmostEqual(index[name]["weights_rms"], rms(w), delta=1e-12 * rms(w))
            self.assertAlmostEqual(index[name]["weights_mean"], sum(w) / len(w), delta=1e-12)
            self.assertNotIn("change_rms", index[name])
            self.assertEqual(sorted(index[name]["pictures"]), ["weights"])
            self.assertEqual(lit_cells(out / index[name]["pictures"]["weights"], 2, 2), {(0, 0), (0, 1), (1, 0), (1, 1)})
        self.assertEqual(index["blk.0.bf16.weight"]["type"], "BF16")
        self.assertIn("Done: 4 pictures", said)

    def test_change_against_a_base_lights_only_the_changed_cells(self):
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--base", self.dir / "base.gguf", "--tensor",
                           "blk.0.q8.weight", "--tensor", "blk.0.bf16.weight", "--tensor", "blk.0.f16.weight")
        self.assertEqual(code, 0, err)
        index = self.index(out)
        for name, model, base, cell in (("blk.0.q8.weight", self.q8, self.q8_base, (0, 1)),
                                        ("blk.0.f16.weight", self.f16, self.f16_base, (1, 0))):
            e = index[name]
            diff = [a - b for a, b in zip(weights(model), weights(base))]
            self.assertAlmostEqual(e["change_rms"], rms(diff), delta=1e-12 * rms(diff))
            self.assertAlmostEqual(e["change_share"], e["change_rms"] / e["weights_rms"], delta=1e-15)
            self.assertEqual(lit_cells(out / e["pictures"]["change"], 2, 2), {cell})
            # the one changed cell is the brightest, so it is drawn white
            self.assertAlmostEqual(e["full_brightness"]["change"], math.sqrt(sum(x * x for x in diff) / 256))
        untouched = index["blk.0.bf16.weight"]
        self.assertEqual(untouched["change_rms"], 0.0)
        self.assertTrue(all_black(out / untouched["pictures"]["change"]))

    def test_mixed_types_both_ways(self):
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--base", self.dir / "mixed.gguf", "--tensor",
                           "blk.0.q8.weight", "--tensor", "blk.0.bf16.weight")
        self.assertEqual(code, 0, err)
        index = self.index(out)
        for name, model, base, types, cell in (
                ("blk.0.q8.weight", self.q8, self.q8_base, ("Q8_0", "BF16"), (0, 1)),
                ("blk.0.bf16.weight", self.bf16, self.bf16_mixed, ("BF16", "Q8_0"), (1, 1))):
            e = index[name]
            self.assertEqual((e["type"], e["base_type"]), types)
            diff = [a - b for a, b in zip(weights(model), weights(base))]
            self.assertAlmostEqual(e["change_rms"], rms(diff), delta=1e-12 * rms(diff))
            self.assertEqual(lit_cells(out / e["pictures"]["change"], 2, 2), {cell})

    def test_experts_get_a_mosaic(self):
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--base", self.dir / "base.gguf", "--tensor",
                           "blk.0.ffn_down_exps.weight")
        self.assertEqual(code, 0, err)
        e = self.index(out)["blk.0.ffn_down_exps.weight"]
        self.assertEqual(e["expert_drawn"], 0)
        self.assertEqual(sorted(e["pictures"]), ["change", "experts-change", "experts-weights", "weights"])
        per_expert = [rms(weights(m)) for m in self.experts]
        self.assertAlmostEqual(e["full_brightness"]["experts-weights"], max(per_expert), delta=1e-12)
        everything = [w for m in self.experts for w in weights(m)]
        self.assertAlmostEqual(e["weights_rms"], rms(everything), delta=1e-12)
        diff = [a - b for a, b in zip(weights(self.experts[2]), weights(self.experts_base[2]))]
        self.assertAlmostEqual(e["change_rms"], math.sqrt(sum(x * x for x in diff) / len(everything)), delta=1e-12)
        self.assertEqual(lit_cells(out / e["pictures"]["experts-weights"], 2, 2), {(0, 0), (0, 1), (1, 0), (1, 1)})
        self.assertEqual(lit_cells(out / e["pictures"]["experts-change"], 2, 2), {(1, 0)})  # expert 2 only
        self.assertTrue(all_black(out / e["pictures"]["change"]))  # expert 0 was left alone

    def test_pictures_are_pngs_in_the_matrix_shape(self):
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--tensor", "blk.0.q8.weight", "--tensor",
                           "blk.0.ffn_down_exps.weight")
        self.assertEqual(code, 0, err)
        index = self.index(out)
        w, h, _ = read_png(out / index["blk.0.q8.weight"]["pictures"]["weights"])
        self.assertEqual((w, h), (256, 64))  # 64 columns by 16 rows: four times wider than tall
        w, h, _ = read_png(out / index["blk.0.ffn_down_exps.weight"]["pictures"]["weights"])
        self.assertEqual((w, h), (256, 64))  # one expert: 32 columns by 8 rows
        w, h, _ = read_png(out / index["blk.0.ffn_down_exps.weight"]["pictures"]["experts-weights"])
        self.assertEqual((w, h), (256, 256))
        # the real tensors' shapes: ssm_out 4096 x 2048, one expert of ffn_down_exps 512 x 2048, attn_qkv 2048 x 8192
        self.assertEqual(eye.pixel_size(256, 128, 8, 32), (4, 1))  # 512 x 256 pixels
        self.assertEqual(eye.pixel_size(256, 16, 8, 32), (4, 1))  # 64 x 256
        self.assertEqual(eye.pixel_size(256, 64, 32, 32), (1, 1))  # 64 x 256
        self.assertEqual(eye.pixel_size(16, 16, 1, 1), (16, 16))  # the mosaic of 256 experts, 256 x 256
        self.assertEqual(eye.pixel_size(100, 1, 1, 1000), (24, 3))  # a ratio past 8 is capped; 300 pixels tall

    def test_every_cell_holds_at_least_256_weights(self):
        self.assertGreaterEqual(eye.MIN_ROWS * eye.MIN_COLS, 256)
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--tensor", "blk.0.q8.weight", "--tensor",
                           "blk.0.f32.weight", "--tensor", "blk.0.ffn_down_exps.weight")
        self.assertEqual(code, 0, err)
        for e in self.index(out).values():
            self.assertGreaterEqual(e["min_weights_per_cell"], 256)
            self.assertGreaterEqual(e["cell_rows"][0], 8)
            self.assertGreaterEqual(e["cell_columns"][0], 32)
        # the real sizes: 2048 rows make 256 cells of 8; 4096 columns make 128 cells of 32
        self.assertEqual(eye.edges(2048, min(eye.MAX_CELLS, 2048 // eye.MIN_ROWS))[:3], [0, 8, 16])

    def test_refusals_write_nothing(self):
        before = sorted(os.listdir(self.dir))
        model = self.dir / "model.gguf"
        cases = [
            ("a missing tensor", [model, "--tensor", "blk.9.nope.weight"]),
            ("a type it doesn't read", [model, "--tensor", "blk.0.q4.weight"]),
            ("a 1-D tensor", [model, "--tensor", "blk.0.attn_norm.weight"]),
            ("a tensor too small", [model, "--tensor", "blk.0.tiny.weight"]),
            ("a base of another shape", [model, "--base", self.dir / "shapes.gguf", "--tensor", "blk.0.q8.weight"]),
            ("a base that isn't a GGUF", [model, "--base", self.dir / "text.gguf", "--tensor", "blk.0.q8.weight"]),
            ("not a GGUF", [self.dir / "text.gguf", "--tensor", "blk.0.q8.weight"]),
            ("an empty file", [self.dir / "empty.gguf", "--tensor", "blk.0.q8.weight"]),
            ("a header cut off", [self.dir / "header.gguf", "--tensor", "blk.0.q8.weight"]),
            ("a tensor cut off", [self.dir / "cut.gguf", "--tensor", "blk.0.f32.weight"]),
            ("a missing file", [self.dir / "nothing-here.gguf", "--tensor", "blk.0.q8.weight"]),
            ("a name twice", [model, "--tensor", "blk.0.q8.weight", "--tensor", "blk.0.q8.weight"]),
            ("a name with a path", [model, "--tensor", "../blk.0.q8.weight"]),
            ("a name with a slash", [model, "--tensor", "blk/0"]),
        ]
        for what, args in cases:
            with self.subTest(what):
                out = self.out()
                code, said, err = run(args[0], out, *args[1:])
                self.assertEqual(code, 2, what)
                self.assertTrue(err.strip(), what)
                self.assertFalse(out.exists(), what)
        self.assertEqual(sorted(os.listdir(self.dir)), before)
        existing = self.out()
        existing.mkdir()
        code, _, _ = run(model, existing, "--tensor", "blk.0.q8.weight")
        self.assertEqual(code, 2)
        self.assertEqual(os.listdir(existing), [])
        code, _, _ = run(model, self.dir / "no-such-folder" / "out", "--tensor", "blk.0.q8.weight")
        self.assertEqual(code, 2)
        self.assertFalse((self.dir / "no-such-folder").exists())

    def test_inputs_are_only_read_and_nothing_lands_outside_the_new_folder(self):
        hashes = {name: digest(self.dir / name) for name in ("model.gguf", "base.gguf")}
        before = set(os.listdir(self.dir))
        out = self.out()
        code, _, err = run(self.dir / "model.gguf", out, "--base", self.dir / "base.gguf", "--tensor",
                           "blk.0.q8.weight", "--tensor", "blk.0.ffn_down_exps.weight")
        self.assertEqual(code, 0, err)
        self.assertEqual({name: digest(self.dir / name) for name in hashes}, hashes)
        self.assertEqual(set(os.listdir(self.dir)) - before, {out.name})
        day = re.search(r"wisp-eye-index-(\d{8})\.json", " ".join(os.listdir(out))).group(1)
        self.assertEqual(sorted(os.listdir(out)), sorted([
            f"blk-0-q8-weights-{day}.png", f"blk-0-q8-change-{day}.png", f"blk-0-ffn-down-exps-weights-{day}.png",
            f"blk-0-ffn-down-exps-change-{day}.png", f"blk-0-ffn-down-exps-experts-weights-{day}.png",
            f"blk-0-ffn-down-exps-experts-change-{day}.png", f"wisp-eye-index-{day}.json"]))
        index = json.loads((out / f"wisp-eye-index-{day}.json").read_text(encoding="utf-8"))
        self.assertEqual((index["model"], index["base"]), ("model.gguf", "base.gguf"))  # names, never paths
        self.assertNotIn(self.dir.name, json.dumps(index))

    def test_a_failure_midway_removes_everything(self):
        real_draw = eye.draw
        calls = []

        def draw_then_fail(*args, **kwargs):
            if calls:
                raise RuntimeError("the disk is full")
            calls.append(1)
            return real_draw(*args, **kwargs)

        def stopped(*args, **kwargs):
            raise KeyboardInterrupt

        def half_written(path, *args):
            with open(path, "xb") as f:
                f.write(b"\x89PNG")
            raise OSError("the disk is full")

        for what, name, fake in (("a failure after one tensor", "draw", draw_then_fail),
                                 ("Ctrl-C", "draw", stopped), ("a half-written picture", "write_png", half_written)):
            with self.subTest(what):
                out = self.out()
                with mock.patch.object(eye, name, fake):
                    code, _, err = run(self.dir / "model.gguf", out, "--tensor", "blk.0.q8.weight", "--tensor",
                                       "blk.0.f16.weight")
                self.assertEqual(code, 1, what)
                self.assertTrue(err.strip(), what)
                self.assertFalse(out.exists(), what)

    def test_default_tensors_match_the_eyes_map(self):
        addon = ADDON.read_text(encoding="utf-8")
        found = json.loads(re.search(r"/\* MAP-START \*/(.*?)/\* MAP-END \*/", addon, re.S).group(1))
        rows = {kind_label: layers for kind_label, layers in
                ((f"{kind}:{label}", layers) for label, kind, layers in found["rows"])}
        parts = {"ssm_out": "D:DeltaNet attention, out", "attn_output": "F:Full attention, out",
                 "ffn_down_exps": "*:256 experts, down", "ffn_down_shexp": "*:Shared expert, down"}
        edited = [n for n in eye.DEFAULT_TENSORS if n.split(".")[2] in parts]
        self.assertEqual(len(edited), 4)
        for name in edited:
            layer, part = name.split(".")[1:3]
            self.assertIn(layer, rows[parts[part]], name)  # a changed layer of that part, by the Eye's own map
            if part in ("ssm_out", "attn_output"):
                self.assertEqual(found["kinds"][int(layer)], parts[part][0], name)
        unchanged = [n for n in eye.DEFAULT_TENSORS if n not in edited]
        self.assertEqual(unchanged, ["blk.21.attn_qkv.weight"])  # the DeltaNet's input, which the edit left alone
        self.assertEqual(found["kinds"][21], "D")
        self.assertEqual(found["readLayer"], 21)

    def test_the_script_is_finished(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"[A-Z]+-HERE", source), [])
        self.assertEqual(re.findall(r"\bimport (?:numpy|requests|socket|urllib)|\bsubprocess\b|http\.client", source), [])


if __name__ == "__main__":
    unittest.main()
