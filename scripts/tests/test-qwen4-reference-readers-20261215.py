"""Tests the readers of the Qwen4 reference scripts on small made-up files, valid and broken, and the byte-range fetcher
on made-up answers (no network). Needs numpy and torch. Writes only in a temporary folder.

Usage: python -I scripts/tests/test-qwen4-reference-readers-20261215.py
By Astra.
"""
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


files = load("read-qwen4-reference-edits-20261215.py", "reference_files")
rebuild = load("check-qwen4-reference-rebuild-20261215.py", "reference_rebuild")


def gguf_string(s):
    raw = s.encode() if isinstance(s, str) else s
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(version=3, kv=(), tensors=(("t", (3, 2), 0, 0),), data=None, align=32, magic=b"GGUF"):
    """kv: (key, type, packed value bytes); tensors: (name, dims, type, offset)."""
    out = magic + struct.pack("<IQQ", version, len(tensors), len(kv))
    for key, typ, packed in kv:
        out += gguf_string(key) + struct.pack("<I", typ) + packed
    for name, dims, typ, off in tensors:
        out += gguf_string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        out += struct.pack("<IQ", typ, off)
    out += b"\0" * (-len(out) % align)
    return out + (np.arange(6, dtype="<f4").tobytes() if data is None else data)


def make_safetensors(header, data=b"", length=None):
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw) if length is None else length) + raw + data


class Readers(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def write(self, raw):
        path = os.path.join(self.dir.name, f"f{len(os.listdir(self.dir.name))}")
        with open(path, "wb") as f:
            f.write(raw)
        return path

    def gguf_fails(self, raw):
        with self.assertRaises(files.FormatError):
            files.Gguf(self.write(raw))

    def test_gguf_valid(self):
        g = files.Gguf(self.write(make_gguf()))
        np.testing.assert_array_equal(g.tensor("t"), np.arange(6).reshape(2, 3))  # dims reversed: 2 rows of 3

    def test_gguf_alignment_honoured(self):
        kv = (("general.alignment", 4, struct.pack("<I", 64)),)
        g = files.Gguf(self.write(make_gguf(kv=kv, align=64)))
        np.testing.assert_array_equal(g.tensor("t"), np.arange(6).reshape(2, 3))

    def test_gguf_broken(self):
        self.gguf_fails(make_gguf(magic=b"GGUX"))
        self.gguf_fails(make_gguf(version=1))
        self.gguf_fails(make_gguf(kv=(("k", 8, struct.pack("<Q", 2**40)),)))  # a string far past the end
        self.gguf_fails(make_gguf(kv=(("k", 9, struct.pack("<IQ", 4, 2**40)),)))  # an array far past the end
        self.gguf_fails(make_gguf(kv=(("k", 9, struct.pack("<IQ", 9, 1)),)))  # an array of arrays
        self.gguf_fails(make_gguf(kv=(("k", 13, b""),)))  # an unknown value type
        self.gguf_fails(make_gguf(tensors=(("t", (3, 2), 8, 0),)))  # Q8_0: not F32 or F16
        self.gguf_fails(make_gguf(tensors=(("t", (3, 2), 0, 64),)))  # data past the end
        self.gguf_fails(make_gguf(tensors=(("t", (3, 2), 0, 4),)))  # not aligned
        self.gguf_fails(make_gguf(tensors=(("t", (3, 2), 0, 0), ("t", (3, 2), 0, 0))))  # the same name twice
        self.gguf_fails(make_gguf(kv=(("general.alignment", 4, struct.pack("<I", 24)),)))  # not a power of two
        self.gguf_fails(make_gguf()[:30])  # cut short

    def test_safetensors(self):
        header = {"__metadata__": {"format": "pt"}, "x": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
        data = np.array([1, -2, 3.5, 0], dtype="<f4").tobytes()
        meta, t = files.read_safetensors(self.write(make_safetensors(header, data)))
        self.assertEqual(meta, {"format": "pt"})
        np.testing.assert_array_equal(t["x"], [[1, -2], [3.5, 0]])
        broken = [
            make_safetensors(header, data, length=10**9),  # a header far past the end
            make_safetensors({"x": {"dtype": "F32", "shape": [2, 2], "data_offsets": [-4, 12]}}, data),
            make_safetensors({"x": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 32]}}, data),  # past the data
            make_safetensors({"x": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 16]}}, data),  # wrong size
            make_safetensors({"x": {"dtype": "Q4", "shape": [2], "data_offsets": [0, 16]}}, data),  # not a type
            make_safetensors({"x": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]}}, data),  # not decoded here
            make_safetensors({"x": {"dtype": "F32", "shape": [True, 4], "data_offsets": [0, 16]}}, data),
            make_safetensors(["not", "an", "object"], data),
        ]
        for raw in broken:
            with self.assertRaises(files.FormatError):
                files.read_safetensors(self.write(raw))
        # A tensor of another standard type (stock Qwen4 has an I64 table) passes the header check when its size is right.
        entries = files.check_safetensors_header({"m": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]}}, 16, "x")[1]
        self.assertEqual(list(entries), ["m"])


class Steps(unittest.TestCase):
    def test_ordered_counts_across_zero(self):
        bits = lambda *v: np.array(v, dtype=np.uint16)
        diff = lambda a, b: int(abs(rebuild.ordered(bits(a)) - rebuild.ordered(bits(b)))[0])
        self.assertEqual(diff(0x0000, 0x8000), 0)  # +0 and -0
        self.assertEqual(diff(0x0001, 0x8001), 2)  # the smallest positive and negative values
        self.assertEqual(diff(0x3F80, 0x3F81), 1)  # 1.0 and the next value up
        self.assertEqual(diff(0xBF80, 0xBF81), 1)  # -1.0 and the next value down


class FakeAnswer:
    def __init__(self, status, content_range, body):
        self.status, self.headers, self.body = status, {"Content-Range": content_range}, body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        return self.body[:n]


class Fetch(unittest.TestCase):
    def answer(self, *args, start=10, end=13):
        with mock.patch.object(rebuild.urllib.request, "urlopen", return_value=FakeAnswer(*args)):
            return rebuild.fetch("https://example.invalid/x", start, end)

    def test_exact_range(self):
        self.assertEqual(self.answer(206, "bytes 10-13/100", b"abcd"), (b"abcd", 100))

    def test_wrong_answers(self):
        for args in [(200, None, b"abcd"), (206, "bytes 0-3/100", b"abcd"), (206, "bytes 10-13/*", b"abcd"),
                     (206, "bytes 10-13/100", b"abc"), (206, "bytes 10-13/100", b"abcde")]:
            with self.assertRaises(rebuild.FetchError):
                self.answer(*args)

    def test_bad_range_asked(self):
        with self.assertRaises(rebuild.FetchError):
            rebuild.fetch("https://example.invalid/x", 5, 4)


if __name__ == "__main__":
    unittest.main(verbosity=1)
