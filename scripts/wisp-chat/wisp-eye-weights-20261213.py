#!/usr/bin/env python3
"""Wisp's Eye on the mini PC: small pictures of Wisp's weights, made where the model file is, which never leaves it.

Usage: python3 -I wisp-eye-weights-20261213.py MODEL.gguf OUT_DIR [--base BASE.gguf] [--tensor NAME]...

For each tensor it writes a heat map of the model's weight matrix in at most 256 by 256 cells. Each cell is the root
mean square (RMS) of a block of at least 256 weights (8 rows by 32 columns or more), drawn from black through Wisp's
blue to white, and the picture keeps the matrix's own shape. With --base (the original model's file) it also writes
the same map for the change, this model minus the base: a tensor the edit left alone is all black. A tensor of experts
(three dimensions) has those maps drawn for its first expert, and gets one more picture with one cell per expert
(16 by 16 for 256 experts), for the weights and, with --base, for the change. wisp-eye-index-YYYYMMDD.json lists every
picture with its tensor's shape, types and cell size, the RMS and mean of its weights, the RMS of the change, the
change's share of the weights' RMS, and the value each picture shows at full brightness.

Default tensors: the four parts the abliteration edited, at layer 21 (layer 23 for full attention, which is every
fourth layer from 3), and one it left alone for comparison, the DeltaNet attention's input at layer 21.

It opens the files read-only, maps them into memory and reads one row at a time. It needs only Python 3.9 or later
(no numpy) and the CPU, and lowers its own priority (nice 10). Timed on made-up files on Astra's PC: about 16 s for a
tensor of 256 experts (42 s with --base, every row changed), and about 50 s for the five default tensors with --base.
It writes only into OUT_DIR, which must not exist yet, and never overwrites a file; the index is written last, so a
folder without one is an unfinished run, and a run that fails or is stopped removes what it wrote. The pictures and
numbers are summaries: every cell holds at least 256 weights, so the weights can't be rebuilt from them. Between two
Q8_0 files the change includes their rounding, about 0.75% to 1.2% of the weights' RMS (measured on made-up weights),
on top of the edit (3.3% to 4.5% for the tensors edited to make Wisp): a 3.8% edit measures 3.87% to 3.97%. Tensor
types: F32, F16, BF16 and Q8_0 (the chat's file).

Exit codes: 0 done, 1 failed or stopped, 2 wrong arguments or a file this can't read.
By Astra.
"""
import argparse
import datetime
import json
import math
import mmap
import operator
import os
import re
import struct
import sys
import time
import zlib
from array import array

DEFAULT_TENSORS = ["blk.21.ssm_out.weight", "blk.23.attn_output.weight", "blk.21.ffn_down_exps.weight",
                   "blk.21.ffn_down_shexp.weight", "blk.21.attn_qkv.weight"]
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 30: ("BF16", 1, 2)}  # ggml type: name, block, bytes
SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value type: bytes
MAX_CELLS = 256
MIN_ROWS, MIN_COLS = 8, 32  # every cell is at least 8 rows by 32 columns, so at least 256 weights
MAX_RATIO = 8  # a cell is drawn at most 8 times wider than tall, or taller than wide
NAME_OK = re.compile(r"^[A-Za-z0-9_.]{1,96}$")
COLORS = [(0.0, (0, 0, 0)), (0.35, (10, 26, 110)), (0.7, (79, 195, 255)), (1.0, (255, 255, 255))]
ABOUT = ("Summaries only. Each cell of a weights or change picture is the root mean square (RMS) of a block of at "
         "least 256 weights; each cell of an experts picture, of one expert's whole matrix. Brightness grows "
         "linearly from black at 0 to white at full_brightness. Between two Q8_0 files the change includes their "
         "rounding, about 0.75% to 1.2% of the weights' RMS, on top of the edit itself.")
mul, sub = operator.mul, operator.sub


class Bad(Exception):
    """Wrong arguments, or a file this can't read (exit 2)."""


class GGUF:
    """A GGUF file's tensor table, with its data mapped read-only."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        try:
            self.file = open(path, "rb")
        except OSError as e:
            raise Bad(f"can't open {self.name}: {e.strerror}") from None
        try:
            self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        except (ValueError, OSError):
            self.file.close()
            raise Bad(f"{self.name} is empty or can't be mapped") from None
        try:
            self._read_header()
        except Bad:
            self.close()
            raise
        except (struct.error, UnicodeDecodeError, IndexError, OverflowError, ValueError):
            self.close()
            raise Bad(f"{self.name}: its header is cut off or damaged") from None
        except BaseException:
            self.close()
            raise

    def _need(self, p, n):
        if n < 0 or p + n > len(self.mm):
            raise Bad(f"{self.name}: its header is cut off or damaged")

    def _skip_string(self, p):
        self._need(p, 8)
        (n,) = struct.unpack_from("<Q", self.mm, p)
        self._need(p + 8, n)
        return p + 8 + n

    def _string(self, p):
        end = self._skip_string(p)
        return self.mm[p + 8:end].decode("utf-8"), end

    def _skip_value(self, kind, p, depth=0):
        if kind in SCALARS:
            self._need(p, SCALARS[kind])
            return p + SCALARS[kind]
        if kind == 8:
            return self._skip_string(p)  # metadata text is skipped, never decoded
        if kind == 9 and depth < 4:
            self._need(p, 12)
            item, n = struct.unpack_from("<IQ", self.mm, p)
            p += 12
            if item in SCALARS:
                self._need(p, SCALARS[item] * n)
                return p + SCALARS[item] * n
            if n > (len(self.mm) - p) // 8:
                raise Bad(f"{self.name}: its header is cut off or damaged")
            for _ in range(n):
                p = self._skip_value(item, p, depth + 1)
            return p
        raise Bad(f"{self.name}: metadata of a type this doesn't read ({kind})")

    def _read_header(self):
        if len(self.mm) < 24 or self.mm[:4] != b"GGUF":
            raise Bad(f"{self.name} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", self.mm, 4)
        if version not in (2, 3):
            raise Bad(f"{self.name}: GGUF version {version}; this reads versions 2 and 3")
        if n_tensors > 100_000 or n_kv > 100_000:
            raise Bad(f"{self.name}: its header is cut off or damaged")
        p, align = 24, 32
        for _ in range(n_kv):
            key, p = self._string(p)
            self._need(p, 4)
            (kind,) = struct.unpack_from("<I", self.mm, p)
            p += 4
            if key == "general.alignment" and kind == 4:
                self._need(p, 4)
                (align,) = struct.unpack_from("<I", self.mm, p)
            p = self._skip_value(kind, p)
        if align <= 0 or align & (align - 1):
            raise Bad(f"{self.name}: alignment {align} isn't a power of two")
        self.tensors = {}
        for _ in range(n_tensors):
            name, p = self._string(p)
            self._need(p, 4)
            (nd,) = struct.unpack_from("<I", self.mm, p)
            if not 1 <= nd <= 4:
                raise Bad(f"{self.name}: tensor {name} has {nd} dimensions")
            self._need(p + 4, 8 * nd + 12)
            dims = list(struct.unpack_from(f"<{nd}Q", self.mm, p + 4))
            kind, offset = struct.unpack_from("<IQ", self.mm, p + 4 + 8 * nd)
            p += 16 + 8 * nd
            self.tensors[name] = (dims, kind, offset)
        self.data = (p + align - 1) // align * align

    def tensor(self, name):
        if name not in self.tensors:
            raise Bad(f"{self.name} has no tensor {name}")
        dims, kind, offset = self.tensors[name]
        if kind not in TYPES:
            raise Bad(f"{name} in {self.name} is of a type this doesn't read (ggml type {kind})")
        type_name, block, size = TYPES[kind]
        if len(dims) not in (2, 3):
            raise Bad(f"{name} has {len(dims)} dimension(s): only matrices and tensors of experts are drawn")
        cols, rows = dims[0], dims[1]
        mats = dims[2] if len(dims) == 3 else 1
        if cols % 32:
            raise Bad(f"{name}: its rows aren't a whole number of 32-weight blocks")
        if rows < MIN_ROWS or cols < MIN_COLS or mats < 1:
            raise Bad(f"{name} is too small to draw in cells of at least {MIN_ROWS} by {MIN_COLS} weights")
        row_bytes = cols // block * size
        start = self.data + offset
        if start + row_bytes * rows * mats > len(self.mm):
            raise Bad(f"{name} runs past the end of {self.name}")
        return Tensor(self.mm, name, dims, type_name, start, row_bytes)

    def close(self):
        self.mm.close()
        self.file.close()


class Tensor:
    """One tensor's rows: a matrix, or one matrix per expert."""

    def __init__(self, mm, name, dims, kind, start, row_bytes):
        self.mm, self.name, self.dims, self.kind = mm, name, dims, kind
        self.cols, self.rows = dims[0], dims[1]
        self.mats = dims[2] if len(dims) == 3 else 1
        self.blocks = self.cols // 32
        self.start, self.row_bytes = start, row_bytes
        self.q8 = kind == "Q8_0"
        if self.q8:
            self.scales = struct.Struct("<" + "e32x" * self.blocks)

    def row(self, mat, i):
        o = self.start + (mat * self.rows + i) * self.row_bytes
        return self.mm[o:o + self.row_bytes]

    def decode(self, raw):
        """A row as (scales, quants) for Q8_0, where weight = scale * quant, or as (None, floats)."""
        if self.q8:
            return self.scales.unpack(raw), array("b", raw)
        if self.kind == "F32":
            return None, array("f", raw)
        if self.kind == "F16":
            return None, array("f", struct.unpack(f"<{self.cols}e", raw))
        return None, array("f", struct.pack(f"<{self.cols}I", *[h << 16 for h in array("H", raw)]))  # BF16


def block(row, j):
    """Block j of a decoded row: its 32 weights, as floats."""
    scales, values = row
    if scales is None:
        return values[j * 32:j * 32 + 32]
    return [scales[j] * q for q in values[j * 34 + 2:j * 34 + 34]]


def scan(t, base, mat, row_edges, block_edges):
    """Sums over one matrix (expert mat), per cell, with rows cut at row_edges and columns at block_edges (counted in
    blocks of 32 columns): the squared weights and, with base, the squared change. Also the weights' plain sum."""
    n_r, n_c = len(row_edges) - 1, len(block_edges) - 1
    cell_of_row = [r for r in range(n_r) for _ in range(row_edges[r + 1] - row_edges[r])]
    ss = [[0.0] * n_c for _ in range(n_r)]
    dd = [[0.0] * n_c for _ in range(n_r)]
    total = 0.0
    for i in range(t.rows):
        raw = t.row(mat, i)
        row = t.decode(raw)
        scales, values = row
        raw_b = base.row(mat, i) if base is not None else None
        changed = raw_b is not None and raw_b != raw
        if changed:
            row_b = base.decode(raw_b)
            exact = t.q8 and base.q8
        cells_ss, cells_dd = ss[cell_of_row[i]], dd[cell_of_row[i]]
        for c in range(n_c):
            s_ss = s_dd = 0.0
            for j in range(block_edges[c], block_edges[c + 1]):
                if t.q8:
                    d = scales[j]
                    q = values[j * 34 + 2:j * 34 + 34]
                    s_qq = sum(map(mul, q, q))
                    s_ss += d * d * s_qq
                    total += d * sum(q)
                else:
                    w = values[j * 32:j * 32 + 32]
                    s_ss += sum(map(mul, w, w))
                    total += sum(w)
                if changed:
                    if exact:  # the sum of (d q - e p) squared, from the integers
                        e, p = row_b[0][j], row_b[1][j * 34 + 2:j * 34 + 34]
                        s_dd += max(0.0, d * d * s_qq + e * e * sum(map(mul, p, p))
                                    - 2.0 * d * e * sum(map(mul, q, p)))
                    else:  # different types: block by block, in floats
                        diff = list(map(sub, block(row, j), block(row_b, j)))
                        s_dd += sum(map(mul, diff, diff))
            cells_ss[c] += s_ss
            cells_dd[c] += s_dd
    return ss, dd, total


def edges(n, cells):
    """Where to cut n things into a number of nearly equal cells."""
    return [k * n // cells for k in range(cells + 1)]


def pixel_size(n_rows, n_cols, cell_h, cell_w):
    """Whole pixels per cell (across, down), so the picture keeps the matrix's shape (a cell drawn at most MAX_RATIO
    times wider than tall, or taller than wide) and its longer side is at least 256 pixels."""
    ratio = cell_w / cell_h
    if ratio >= 1:
        kx, ky = min(MAX_RATIO, max(1, round(ratio))), 1
    else:
        kx, ky = 1, min(MAX_RATIO, max(1, round(1 / ratio)))
    m = max(1, -(-256 // max(n_cols * kx, n_rows * ky)))
    return kx * m, ky * m


def color(t):
    """Black through Wisp's blue to white, for t from 0 to 1."""
    t = min(1.0, max(0.0, t))
    for (t0, c0), (t1, c1) in zip(COLORS, COLORS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return bytes(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return bytes(COLORS[-1][1])


def full_brightness(values):
    """The value drawn white: the 99.5th percentile of the cells above 0, so one bright cell doesn't darken the rest."""
    flat = sorted(v for v in values if v > 0)
    return flat[min(len(flat) - 1, int(0.995 * len(flat)))] if flat else 0.0


def write_png(path, grid, top, kx, ky):
    """An RGB PNG in which each cell of grid is kx by ky pixels, black at 0 and white at top or more."""
    lines = []
    for row in grid:
        line = b"\x00" + b"".join(color(v / top if top > 0 else 0.0) * kx for v in row)
        lines.extend([line] * ky)
    width, height = len(grid[0]) * kx, len(grid) * ky

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(lines), 9)) + chunk(b"IEND", b""))
    with open(path, "xb") as f:
        f.write(png)


def stem(name):
    """blk.21.ssm_out.weight -> blk-21-ssm-out"""
    short = name[:-len(".weight")] if name.endswith(".weight") else name
    return re.sub(r"[^a-z0-9]+", "-", short.lower()).strip("-")


def denver_now():
    """Now, in Astra's time zone (America/Denver), or in local time where that zone isn't installed."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.datetime.now(ZoneInfo("America/Denver"))
    except Exception:  # noqa: BLE001: no zoneinfo module or no time zone data
        return datetime.datetime.now().astimezone()


def draw(model, base, name, out_dir, day, written):
    """The pictures of one tensor, and its entry in the index."""
    t = model.tensor(name)
    b = base.tensor(name) if base is not None else None
    row_edges = edges(t.rows, min(MAX_CELLS, t.rows // MIN_ROWS))
    block_edges = edges(t.blocks, min(MAX_CELLS, t.blocks))
    ss, dd, total = scan(t, b, 0, row_edges, block_edges)
    rows_per = [r1 - r0 for r0, r1 in zip(row_edges, row_edges[1:])]
    cols_per = [32 * (c1 - c0) for c0, c1 in zip(block_edges, block_edges[1:])]
    kx, ky = pixel_size(len(rows_per), len(cols_per), t.rows / len(rows_per), t.cols / len(cols_per))
    s = stem(name)
    entry = {"tensor": name, "shape": t.dims, "type": t.kind, "base_type": b.kind if b is not None else None,
             "cells": [len(rows_per), len(cols_per)], "cell_rows": [min(rows_per), max(rows_per)],
             "cell_columns": [min(cols_per), max(cols_per)], "min_weights_per_cell": min(rows_per) * min(cols_per),
             "expert_drawn": 0 if t.mats > 1 else None, "pictures": {}, "full_brightness": {}}

    def picture(what, grid, px, py):
        top = full_brightness(v for line in grid for v in line)
        file = f"{s}-{what}-{day}.png"
        written.append(file)  # before it is opened, so a failed write is removed too
        write_png(os.path.join(out_dir, file), grid, top, px, py)
        entry["pictures"][what] = file
        entry["full_brightness"][what] = top

    def rms(grid):
        return [[math.sqrt(v / (n * m)) for v, m in zip(line, cols_per)] for line, n in zip(grid, rows_per)]

    picture("weights", rms(ss), kx, ky)
    if b is not None:
        picture("change", rms(dd), kx, ky)
    sums = [(sum(map(sum, ss)), sum(map(sum, dd)), total)]
    if t.mats > 1:
        for m in range(1, t.mats):
            e_ss, e_dd, e_total = scan(t, b, m, [0, t.rows], [0, t.blocks])
            sums.append((e_ss[0][0], e_dd[0][0], e_total))
        side = math.ceil(math.sqrt(t.mats))
        n_rows = math.ceil(t.mats / side)
        per = t.rows * t.cols

        def mosaic(k):
            values = [math.sqrt(x[k] / per) for x in sums]
            return [[values[r * side + c] if r * side + c < t.mats else 0.0 for c in range(side)]
                    for r in range(n_rows)]

        mx, my = pixel_size(n_rows, side, 1, 1)
        picture("experts-weights", mosaic(0), mx, my)
        if b is not None:
            picture("experts-change", mosaic(1), mx, my)
    count = t.rows * t.cols * t.mats
    entry["weights_rms"] = math.sqrt(sum(x[0] for x in sums) / count)
    entry["weights_mean"] = sum(x[2] for x in sums) / count
    if b is not None:
        entry["change_rms"] = math.sqrt(sum(x[1] for x in sums) / count)
        entry["change_share"] = entry["change_rms"] / entry["weights_rms"] if entry["weights_rms"] else None
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description="Small pictures of a GGUF model's weights: summaries only.")
    ap.add_argument("model", help="the model's GGUF file")
    ap.add_argument("out_dir", help="a new folder for the pictures; it must not exist yet")
    ap.add_argument("--base", help="the original model's GGUF file, for pictures of the change")
    ap.add_argument("--tensor", action="append",
                    help="a tensor to draw (repeat for more); default: five of layers 21 and 23")
    args = ap.parse_args(argv)
    if sys.byteorder != "little":
        print("This reads GGUF files only on a little-endian computer.", file=sys.stderr)
        return 2
    names = args.tensor or list(DEFAULT_TENSORS)
    for name in names:
        if not NAME_OK.match(name):
            print(f"Not a tensor name: {name!r}", file=sys.stderr)
            return 2
    if len(set(names)) != len(names):
        print("A tensor is named twice.", file=sys.stderr)
        return 2
    out_dir = os.path.abspath(args.out_dir)
    if os.path.lexists(out_dir):
        print("OUT_DIR already exists: each run writes a new folder.", file=sys.stderr)
        return 2
    if not os.path.isdir(os.path.dirname(out_dir)):
        print("OUT_DIR's parent folder doesn't exist.", file=sys.stderr)
        return 2
    model = base = None
    written = []
    made = False
    try:
        model = GGUF(args.model)
        base = GGUF(args.base) if args.base else None
        for name in names:  # everything is checked before anything is written
            t = model.tensor(name)
            if base is not None:
                b = base.tensor(name)
                if b.dims != t.dims:
                    raise Bad(f"{name} has shape {t.dims} in {model.name} but {b.dims} in {base.name}")
        os.mkdir(out_dir)
        made = True
        now = denver_now()
        day = now.strftime("%Y%m%d")
        entries = []
        for name in names:
            started = time.monotonic()
            entries.append(draw(model, base, name, out_dir, day, written))
            print(f"{name}: {len(entries[-1]['pictures'])} picture(s) in {time.monotonic() - started:.1f} s",
                  flush=True)
        index = {"made": now.strftime("%Y-%m-%d %H:%M %z"), "model": model.name,
                 "base": base.name if base is not None else None, "about": ABOUT, "tensors": entries}
        index_name = f"wisp-eye-index-{day}.json"
        written.append(index_name)
        with open(os.path.join(out_dir, index_name), "x", encoding="utf-8") as f:
            json.dump(index, f, indent=1)
        print(f"Done: {len(written) - 1} pictures and {index_name} in {out_dir}")
        return 0
    except Bad as e:
        print(e, file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        code = 1
    except Exception as e:  # noqa: BLE001: say what failed, then remove what this run wrote
        print(f"Failed: {type(e).__name__}: {e}", file=sys.stderr)
        code = 1
    finally:
        for g in (model, base):
            if g is not None:
                g.close()
    if made:
        for file in written:
            try:
                os.remove(os.path.join(out_dir, file))
            except OSError:
                pass
        try:
            os.rmdir(out_dir)
        except OSError:
            pass
    return code


if __name__ == "__main__":
    if hasattr(os, "nice"):
        os.nice(10)
    sys.exit(main())
