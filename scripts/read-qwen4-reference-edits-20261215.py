"""Reads the edit files of two uncensored Qwen4-35B-A3B copies as data (nothing in them is run) and prints what they do:
OpenUncensored's edit.safetensors (a basis B and a strength s per edited weight), AtomicChat's 1.8 LoRA GGUF (rank 1)
and its Repair LoRA GGUF (rank 8 on the output head), and how AtomicChat's one direction sits in OpenUncensored's
per-layer planes. Needs numpy only. reports/qwen4-references-reverse-engineered-20261215.md explains the output.

The files are untrusted, so the readers below check every length, offset, type, layout and alignment against the file
and the limits before using it, cap how many bytes they read, and stop with FormatError instead of guessing.
check-qwen4-reference-rebuild-20261215.py uses the same readers.

Usage: python -I read-qwen4-reference-edits-20261215.py OPENUNCENSORED_EDIT_SAFETENSORS ATOMICCHAT_LORA_GGUF ATOMICCHAT_REPAIR_GGUF
By Astra.
"""
import json
import os
import re
import struct
import sys

import numpy as np

MAX_HEADER = 100 * 2**20  # bytes of JSON in one safetensors header
MAX_STRING = 2**20  # bytes in one GGUF string
MAX_ARRAY = 2**24  # elements in one GGUF metadata array
MAX_COUNT = 2**20  # tensors, or metadata entries, in one GGUF file
MAX_DIMS = 8
MAX_TENSOR_BYTES = 128 * 2**20  # bytes of one tensor read from a file
MAX_TOTAL_BYTES = 512 * 2**20  # bytes of tensors read from one file, in all


class FormatError(ValueError):
    """The file is not what it declares, or goes past a limit above; nothing from it is used."""


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise FormatError(f"the file ends early: wanted {n} bytes, got {len(data)}")
    return data


def product(dims):
    out = 1
    for d in dims:
        out *= d
    return out


def need(mapping, key, where):
    """mapping[key], or a FormatError that names what is missing."""
    if key not in mapping:
        raise FormatError(f"{where}: {key} is missing")
    return mapping[key]


def parse_json(raw, where):
    """A JSON header with every key unique; any problem with it is a FormatError."""
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise FormatError(f"{where}: key {key!r} appears twice")
            out[key] = value
        return out
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise FormatError(f"{where}: the header is not valid JSON ({type(e).__name__})") from None


class Budget:
    """Caps the bytes of tensors read from one file: each one, and all of them together."""

    def __init__(self, where):
        self.where, self.used = where, 0

    def take(self, n, name):
        if n > MAX_TENSOR_BYTES or self.used + n > MAX_TOTAL_BYTES:
            raise FormatError(f"{self.where}: {name}: {n} more bytes go past the read limit")
        self.used += n


# safetensors: an 8-byte little-endian header length, a JSON header, then the data. Every standard type is checked for
# size; read_safetensors decodes F32 and F16 (the rebuild check reads BF16 as raw bits itself).
SAFETENSORS_SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
                     "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
SAFETENSORS_READ = {"F32": "<f4", "F16": "<f2"}


def check_safetensors_header(header, payload, where):
    """Checks a parsed safetensors header against the data's size (payload bytes after the header): every entry, and
    that the entries cover the data exactly, with no overlap, hole or bytes left over. Returns (metadata, entries)."""
    if not isinstance(header, dict):
        raise FormatError(f"{where}: the header is not a JSON object")
    header = dict(header)
    meta = header.pop("__metadata__", None)
    if meta is not None and not (isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values())):
        raise FormatError(f"{where}: __metadata__ is not a map of strings")
    for name, info in header.items():
        if not isinstance(info, dict):
            raise FormatError(f"{where}: {name}: not a tensor entry")
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_SIZES:
            raise FormatError(f"{where}: {name}: dtype {dtype!r} is not a safetensors type")
        if not (isinstance(shape, list) and len(shape) <= MAX_DIMS and all(type(d) is int and d >= 0 for d in shape)):
            raise FormatError(f"{where}: {name}: bad shape {shape!r}")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(type(o) is int for o in offsets)
                and 0 <= offsets[0] <= offsets[1] <= payload):
            raise FormatError(f"{where}: {name}: data_offsets {offsets!r} are outside the data ({payload} bytes)")
        if offsets[1] - offsets[0] != product(shape) * SAFETENSORS_SIZES[dtype]:
            raise FormatError(f"{where}: {name}: {offsets[1] - offsets[0]} bytes don't hold shape {shape} of {dtype}")
    end = 0
    for name, info in sorted(header.items(), key=lambda item: tuple(item[1]["data_offsets"])):
        first, last = info["data_offsets"]
        if first != end:
            raise FormatError(f"{where}: {name} starts at byte {first} of the data, not {end}: a hole or an overlap")
        end = last
    if end != payload:
        raise FormatError(f"{where}: the tensors cover {end} of the data's {payload} bytes")
    return meta, header


def read_safetensors(path):
    """A local safetensors file of F32 or F16 tensors: (metadata, {name: float64 array}), each read by its checked range."""
    size = os.path.getsize(path)
    budget = Budget(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", read_exact(f, 8))[0]
        if n > min(MAX_HEADER, size - 8):
            raise FormatError(f"{path}: a header of {n} bytes is past the end of the file or the limit")
        meta, header = check_safetensors_header(parse_json(read_exact(f, n), path), size - 8 - n, path)
        out = {}
        for name, info in header.items():
            if info["dtype"] not in SAFETENSORS_READ:
                raise FormatError(f"{path}: {name}: {info['dtype']} is not expected in an edit file (F32 and F16 are)")
            first, last = info["data_offsets"]
            budget.take(last - first, name)
            f.seek(8 + n + first)
            raw = read_exact(f, last - first)
            out[name] = np.frombuffer(raw, dtype=SAFETENSORS_READ[info["dtype"]]).astype(np.float64).reshape(info["shape"])
    return meta, out


# GGUF v2 and v3: a header, metadata key/values, tensor declarations, then the data at the file's alignment.
GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING, GGUF_ARRAY = 8, 9
GGUF_TENSOR_TYPES = {0: ("<f4", 4), 1: ("<f2", 2)}  # F32 and F16: all these adapters hold


class Gguf:
    """A local GGUF file: its metadata (kv), its tensor declarations (infos: name -> (dims, type, offset)) and checked
    reads of its tensors. Use it in a with block, or call close()."""

    def __init__(self, path):
        self.path, self.size = path, os.path.getsize(path)
        self.budget = Budget(path)
        self.f = open(path, "rb")
        try:
            self._read_header()
        except BaseException:
            self.f.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.f.close()

    def _read_header(self):
        f, path = self.f, self.path
        if read_exact(f, 4) != b"GGUF":
            raise FormatError(f"{path}: not a GGUF file")
        self.version = struct.unpack("<I", read_exact(f, 4))[0]
        if self.version not in (2, 3):
            raise FormatError(f"{path}: GGUF version {self.version} is not supported (2 and 3 are)")
        n_tensors, n_kv = struct.unpack("<QQ", read_exact(f, 16))
        if n_tensors > MAX_COUNT or n_kv > MAX_COUNT:
            raise FormatError(f"{path}: {n_tensors} tensors and {n_kv} metadata entries go past the limit")
        self.kv = {}
        for _ in range(n_kv):
            key = self._string()
            if key in self.kv:
                raise FormatError(f"{path}: metadata key {key!r} appears twice")
            self.kv[key] = self._value(struct.unpack("<I", read_exact(f, 4))[0])
        self.infos = {}
        for _ in range(n_tensors):
            name = self._string()
            nd = struct.unpack("<I", read_exact(f, 4))[0]
            if not 1 <= nd <= MAX_DIMS:
                raise FormatError(f"{path}: {name}: {nd} dimensions")
            dims = struct.unpack("<" + "Q" * nd, read_exact(f, 8 * nd))
            typ, off = struct.unpack("<IQ", read_exact(f, 12))
            if typ not in GGUF_TENSOR_TYPES:
                raise FormatError(f"{path}: {name}: tensor type {typ} is not supported (F32 and F16 are)")
            if name in self.infos:
                raise FormatError(f"{path}: tensor {name!r} appears twice")
            self.infos[name] = (dims, typ, off)
        align = self.kv.get("general.alignment", 32)
        if type(align) is not int or align <= 0 or align & (align - 1):
            raise FormatError(f"{path}: general.alignment {align!r} is not a power of two")
        self.start = (f.tell() + align - 1) // align * align
        end = 0
        for name, (dims, typ, off) in sorted(self.infos.items(), key=lambda item: item[1][2]):
            size = product(dims) * GGUF_TENSOR_TYPES[typ][1]
            if off % align or off < end or self.start + off + size > self.size:
                raise FormatError(f"{path}: {name}: its data is not aligned, overlaps another tensor's, or goes past "
                                  "the end of the file")
            end = off + size

    def _remaining(self):
        return self.size - self.f.tell()

    def _string(self):
        n = struct.unpack("<Q", read_exact(self.f, 8))[0]
        if n > min(MAX_STRING, self._remaining()):
            raise FormatError(f"{self.path}: a string of {n} bytes is past the end of the file or the limit")
        try:
            return read_exact(self.f, n).decode("utf-8")
        except UnicodeDecodeError:
            raise FormatError(f"{self.path}: a string that is not UTF-8") from None

    def _value(self, t, nested=False):
        if t in GGUF_SCALARS:
            fmt = GGUF_SCALARS[t]
            return struct.unpack(fmt, read_exact(self.f, struct.calcsize(fmt)))[0]
        if t == GGUF_STRING:
            return self._string()
        if t == GGUF_ARRAY:
            if nested:
                raise FormatError(f"{self.path}: arrays of arrays are not supported")
            et = struct.unpack("<I", read_exact(self.f, 4))[0]
            n = struct.unpack("<Q", read_exact(self.f, 8))[0]
            if et not in GGUF_SCALARS and et != GGUF_STRING:
                raise FormatError(f"{self.path}: array element type {et} is not supported")
            smallest = struct.calcsize(GGUF_SCALARS[et]) if et in GGUF_SCALARS else 8  # a string has an 8-byte length
            if n > MAX_ARRAY or n * smallest > self._remaining():
                raise FormatError(f"{self.path}: an array of {n} elements is past the end of the file or the limit")
            return [self._value(et, nested=True) for _ in range(n)]
        raise FormatError(f"{self.path}: value type {t} is not supported")

    def tensor(self, name, dtype=np.float64):
        """The tensor as numpy; its shape is the GGUF dimensions reversed (GGUF lists the fastest-changing one first)."""
        dims, typ, off = need(self.infos, name, self.path)
        fmt, size = GGUF_TENSOR_TYPES[typ]
        n = product(dims) * size
        self.budget.take(n, name)
        self.f.seek(self.start + off)
        raw = read_exact(self.f, n)
        return np.frombuffer(raw, dtype=fmt).astype(dtype).reshape(tuple(reversed(dims)))


def orth(m):
    q, _ = np.linalg.qr(m)
    return q


def overlap(q1, q2):
    """Cosines of the principal angles between two subspaces (1 = same direction)."""
    return np.linalg.svd(q1.T @ q2, compute_uv=False)


EDIT_KEY = re.compile(r"(.+\.layers\.(\d+)\..+)\.(B|s)")


def main(ou_path, lora_path, repair_path):
    print("=== OpenUncensored edit.safetensors")
    meta, t = read_safetensors(ou_path)
    print("metadata:", meta)
    parts, layer_of = {}, {}
    for key, value in t.items():
        m = EDIT_KEY.fullmatch(key)
        if not m:
            raise FormatError(f"{ou_path}: unexpected tensor {key!r}")
        parts.setdefault(m[1], {})[m[3]] = value
        layer_of[m[1]] = int(m[2])
    for w, p in parts.items():
        if set(p) != {"B", "s"} or p["B"].ndim != 2 or p["B"].shape[0] != 2048 or p["s"].size != 1:
            raise FormatError(f"{ou_path}: {w}: needs a basis B of 2,048 rows and one strength s")
    writers = sorted(parts, key=lambda w: (layer_of[w], w))
    by_layer = {}
    for w in writers:
        by_layer.setdefault(layer_of[w], []).append(w)
    svals = sorted({round(float(t[w + ".s"].reshape(-1)[0]), 6) for w in writers})
    print(f"writers: {len(writers)} in layers {min(by_layer)}..{max(by_layer)}; distinct s values: {svals[:12]}")
    kinds = {}
    for w in writers:
        kind = w.split(".layers.")[1].split(".", 1)[1]
        kinds[kind] = kinds.get(kind, 0) + 1
    print("writer kinds:", kinds)
    k = {t[w + ".B"].shape[1] for w in writers}
    gram = [t[w + ".B"].T @ t[w + ".B"] for w in writers]
    print("B columns orthonormal (max |BtB - I|):",
          f"{max(float(np.abs(g - np.eye(g.shape[0])).max()) for g in gram):.2e}; columns per basis: {sorted(k)}")
    same_in_layer = []
    for ws in by_layer.values():
        q0 = orth(t[ws[0] + ".B"])
        same_in_layer.append(min(float(overlap(q0, orth(t[w + ".B"])).min()) for w in ws))
    print(f"same basis for every writer in a layer: lowest principal cosine across layers = {min(same_in_layer):.6f}")
    layers = sorted(by_layer)
    qs = {layer: orth(t[by_layer[layer][0] + ".B"]) for layer in layers}
    print("layer-to-next-layer plane overlap (both principal cosines):")
    print("  " + "  ".join(f"{a}->{b}: {overlap(qs[a], qs[b])[0]:.2f}/{overlap(qs[a], qs[b])[1]:.2f}"
                           for a, b in zip(layers, layers[1:])))
    col_cos = [abs(float(t[by_layer[layer][0] + ".B"][:, 0] @ t[by_layer[layer][0] + ".B"][:, 1])) for layer in layers]
    print(f"angle between a layer's two columns: max |cos| {max(col_cos):.2e} (0 = at right angles)")

    print("\n=== AtomicChat LoRA.gguf")
    with Gguf(lora_path) as g:
        print(f"GGUF v{g.version}, {len(g.infos)} tensors; metadata:")
        for key, v in g.kv.items():
            print(f"  {key} = {v if not isinstance(v, list) else v[:8]}")
        sites = {}
        for name in g.infos:
            base, ab = name.rsplit(".", 1) if "." in name else (name, "")
            sites.setdefault(base, {})[ab] = name
        if any(set(ab) != {"lora_a", "lora_b"} for ab in sites.values()):
            raise FormatError(f"{lora_path}: a site without exactly one lora_a and one lora_b")
        if "token_embd.weight" not in sites:
            raise FormatError(f"{lora_path}: no token embedding site")

        def kind_of(base):
            return base.split(".", 2)[2] if base.startswith("blk.") and base.count(".") >= 2 else base

        kinds = {}
        for base in sites:
            kinds[kind_of(base)] = kinds.get(kind_of(base), 0) + 1
        for base, ab in sites.items():
            if not base.startswith("blk."):
                print(f"  outside the blocks: {base}: lora_a dims {g.infos[ab['lora_a']][0]}, "
                      f"lora_b dims {g.infos[ab['lora_b']][0]}")
        print("sites:", len(sites), kinds)
        for kind in kinds:
            blocks = sorted(int(b.split(".")[1]) for b in sites if b.startswith("blk.") and kind_of(b) == kind)
            if len(blocks) < 40:
                print(f"  {kind} only in blocks {blocks}")
        bvecs, names = [], []
        for base, ab in sites.items():  # every site, the token embedding included
            dims = g.infos[ab["lora_b"]][0]
            if list(dims).count(2048) != 1:
                raise FormatError(f"{lora_path}: {base}: lora_b dims {dims} have no single hidden-size (2048) axis")
            b = g.tensor(ab["lora_b"])
            b = np.moveaxis(b, list(b.shape).index(2048), -1).reshape(-1, 2048)
            for row in b:
                bvecs.append(row / np.linalg.norm(row))
                names.append(base)
    bvecs = np.array(bvecs)
    r = bvecs[0]
    cos = np.abs(bvecs @ r)
    print(f"output vectors (lora_b), every site: {len(bvecs)}; |cos| with the first: min {cos.min():.6f}, max {cos.max():.6f}")
    print(f"  lowest at {names[int(cos.argmin())]}; the token embedding's: {cos[names.index('token_embd.weight')]:.6f}")
    print("AtomicChat's direction r inside OpenUncensored's per-layer plane (1 = lies in the plane):")
    print("  " + "  ".join(f"L{layer}: {float(np.linalg.norm(qs[layer].T @ r)):.2f}" for layer in layers))

    print("\n=== AtomicChat Repair-LoRA.gguf")
    with Gguf(repair_path) as g2:
        print(f"GGUF v{g2.version}; metadata: {g2.kv}")
        for name, (dims, typ, _) in g2.infos.items():
            print(f"  {name} dims {dims} type {typ}")
        a = g2.tensor("output.weight.lora_a")
        b = g2.tensor("output.weight.lora_b")
        alpha = need(g2.kv, "adapter.lora.alpha", repair_path)
    print(f"  lora_a numpy {a.shape}, lora_b numpy {b.shape}")
    print(f"  head correction = lora_b {b.shape} x lora_a {a.shape}, scale alpha/rank = {alpha}/{a.shape[0]}")
    print(f"  singular values of lora_a: {np.round(np.linalg.svd(a, compute_uv=False), 4)}; "
          f"lora_b column norms: {np.round(np.linalg.norm(b, axis=0), 3)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__.split("\n\n")[2])
    main(*sys.argv[1:4])
