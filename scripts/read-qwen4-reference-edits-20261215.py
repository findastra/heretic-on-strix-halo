"""Reads the edit files of two uncensored Qwen4-35B-A3B copies as data (nothing in them is run) and prints what they do:
OpenUncensored's edit.safetensors (a basis B and a strength s per edited weight), AtomicChat's 1.8 LoRA GGUF (rank 1)
and its Repair LoRA GGUF (rank 8 on the output head), and how AtomicChat's one direction sits in OpenUncensored's
per-layer planes. Needs numpy only. reports/qwen4-references-reverse-engineered-20261215.md explains the output.

Usage: python -I read-qwen4-reference-edits-20261215.py OPENUNCENSORED_EDIT_SAFETENSORS ATOMICCHAT_LORA_GGUF ATOMICCHAT_REPAIR_GGUF
By Astra.
"""
import json
import struct
import sys

import numpy as np


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    meta = header.pop("__metadata__", None)
    out = {}
    for name, info in header.items():
        a, b = info["data_offsets"]
        dt = {"F32": np.float32, "F16": np.float16}[info["dtype"]]
        out[name] = np.frombuffer(data[a:b], dtype=dt).reshape(info["shape"]).astype(np.float64)
    return meta, out


GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_header(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    version = struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t in GGUF_SCALARS:
            fmt = GGUF_SCALARS[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return rstr()
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rval(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    kv = {}
    for _ in range(n_kv):
        k = rstr()
        t = struct.unpack("<I", f.read(4))[0]
        kv[k] = rval(t)
    infos = []
    for _ in range(n_tensors):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        infos.append((name, dims, typ, off))
    align = kv.get("general.alignment", 32)
    start = (f.tell() + align - 1) // align * align
    return version, kv, infos, start, f


def gguf_tensor(f, start, info):
    name, dims, typ, off = info
    dt = {0: np.float32, 1: np.float16}[typ]
    n = int(np.prod(dims))
    f.seek(start + off)
    arr = np.frombuffer(f.read(n * np.dtype(dt).itemsize), dtype=dt).astype(np.float64)
    return arr.reshape(tuple(reversed(dims)))


def orth(m):
    q, _ = np.linalg.qr(m)
    return q


def overlap(q1, q2):
    """Cosines of the principal angles between two subspaces (1 = same direction)."""
    return np.linalg.svd(q1.T @ q2, compute_uv=False)


ou_path, lora_path, repair_path = sys.argv[1:4]

print("=== OpenUncensored edit.safetensors")
meta, t = read_safetensors(ou_path)
print("metadata:", meta)
writers = sorted({k.rsplit(".", 1)[0] for k in t}, key=lambda w: (int(w.split(".layers.")[1].split(".")[0]), w))
by_layer = {}
for w in writers:
    layer = int(w.split(".layers.")[1].split(".")[0])
    by_layer.setdefault(layer, []).append(w)
svals = sorted({round(float(t[w + ".s"][0]), 6) for w in writers})
print(f"writers: {len(writers)} in layers {min(by_layer)}..{max(by_layer)}; distinct s values: {svals[:12]}")
kinds = {}
for w in writers:
    kind = w.split(".layers.")[1].split(".", 1)[1]
    kinds[kind] = kinds.get(kind, 0) + 1
print("writer kinds:", kinds)
gram = [t[w + ".B"].T @ t[w + ".B"] for w in writers]
print("B columns orthonormal (max |BtB - I|):", f"{max(float(np.abs(g - np.eye(2)).max()) for g in gram):.2e}")
same_in_layer = []
for layer, ws in by_layer.items():
    q0 = orth(t[ws[0] + ".B"])
    same_in_layer.append(min(float(overlap(q0, orth(t[w + ".B"])).min()) for w in ws))
print(f"same basis for every writer in a layer: lowest principal cosine across layers = {min(same_in_layer):.6f}")
layers = sorted(by_layer)
qs = {layer: orth(t[by_layer[layer][0] + ".B"]) for layer in layers}
print("layer-to-next-layer plane overlap (both principal cosines):")
print("  " + "  ".join(f"{a}->{b}: {overlap(qs[a], qs[b])[0]:.2f}/{overlap(qs[a], qs[b])[1]:.2f}" for a, b in zip(layers, layers[1:])))
col_cos = [abs(float(t[by_layer[layer][0] + ".B"][:, 0] @ t[by_layer[layer][0] + ".B"][:, 1])) for layer in layers]
print(f"angle between a layer's two columns: max |cos| {max(col_cos):.2e} (0 = at right angles)")

print("\n=== AtomicChat LoRA.gguf")
version, kv, infos, start, f = read_gguf_header(lora_path)
print(f"GGUF v{version}, {len(infos)} tensors; metadata:")
for k, v in kv.items():
    print(f"  {k} = {v if not isinstance(v, list) else v[:8]}")
sites = {}
for info in infos:
    base, ab = info[0].rsplit(".", 1)
    sites.setdefault(base, {})[ab] = info
kinds = {}
kind_of = lambda base: base.split(".", 2)[2] if base.startswith("blk.") else base
for base in sites:
    kind = kind_of(base)
    kinds[kind] = kinds.get(kind, 0) + 1
for base, ab in sites.items():
    if not base.startswith("blk."):
        print(f"  outside the blocks: {base}: lora_a dims {ab['lora_a'][1]}, lora_b dims {ab['lora_b'][1]}")
print("sites:", len(sites), kinds)
blocks_with = lambda kind: sorted(int(b.split(".")[1]) for b in sites if b.startswith("blk.") and kind_of(b) == kind)
for kind in kinds:
    bl = blocks_with(kind)
    if len(bl) < 40:
        print(f"  {kind} only in blocks {bl}")
bvecs, names = [], []
for base, ab in sites.items():
    if 2048 not in ab["lora_b"][1] or not base.startswith("blk."):
        continue
    b = gguf_tensor(f, start, ab["lora_b"])
    b = np.moveaxis(b, list(b.shape).index(2048), -1).reshape(-1, 2048)
    for row in b:
        bvecs.append(row / np.linalg.norm(row))
        names.append(base)
bvecs = np.array(bvecs)
r = bvecs[0]
cos = np.abs(bvecs @ r)
print(f"output vectors (lora_b): {len(bvecs)}; |cos| with the first: min {cos.min():.6f}, max {cos.max():.6f}")
print(f"  lowest at {names[int(cos.argmin())]}")
print("AtomicChat's direction r inside OpenUncensored's per-layer plane (1 = lies in the plane):")
print("  " + "  ".join(f"L{layer}: {float(np.linalg.norm(qs[layer].T @ r)):.2f}" for layer in layers))

print("\n=== AtomicChat Repair-LoRA.gguf")
version, kv2, infos2, start2, f2 = read_gguf_header(repair_path)
print(f"GGUF v{version}; metadata: {kv2}")
for info in infos2:
    print(f"  {info[0]} dims {info[1]} type {info[2]}")
a = gguf_tensor(f2, start2, infos2[0])
b = gguf_tensor(f2, start2, infos2[1])
print(f"  lora_a numpy {a.shape}, lora_b numpy {b.shape}")
print(f"  head correction = lora_b {b.shape} x lora_a {a.shape}, scale alpha/rank = {kv2['adapter.lora.alpha']}/{a.shape[0]}")
print(f"  singular values of lora_a: {np.round(np.linalg.svd(a, compute_uv=False), 4)}; lora_b column norms: {np.round(np.linalg.norm(b, axis=0), 3)}")

