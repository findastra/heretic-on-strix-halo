"""Can the two uncensored Qwen4 copies be rebuilt from stock Qwen4 plus their small edit files, at the places tested?

Reads a few weight slices from Hugging Face by byte range (stock Qwen4 at c93e56b, OpenUncensored at 0b86787,
AtomicChat's merged 1.8 BF16 at 4facfd4; about 215 MB in all), applies each published edit to the stock slice, and
compares the result with the published edited slice, value by value, in BF16. Nothing downloaded is run. Every answer
must be exactly the byte range asked for (status 206, the same Content-Range, the same length), and every header is
checked against its file's size and must cover its data exactly, with the readers of
read-qwen4-reference-edits-20261215.py, and the three slices of each comparison must have the same shape. It checks
slices, not every weight. Needs numpy and torch.
reports/qwen4-references-reverse-engineered-20261215.md has the results.

Usage: python -I check-qwen4-reference-rebuild-20261215.py OPENUNCENSORED_EDIT_SAFETENSORS ATOMICCHAT_LORA_GGUF
By Astra.
"""
import importlib.util
import os
import re
import struct
import sys
import urllib.request

import numpy as np
import torch

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location(
    "reference_files", os.path.join(os.path.dirname(os.path.abspath(__file__)), "read-qwen4-reference-edits-20261215.py"))
files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(files)
FormatError, product, need = files.FormatError, files.product, files.need

STOCK = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b"
OU = "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/0b86787a3396095bc19ab2746ac58040ee53cc01"
AC = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/4facfd43a2c7e86ceca5197a7a20f86cee0939b5/bf16"
UA = {"User-Agent": "model-card-reader"}
MAX_FETCH = 512 * 2**20  # bytes in one answer
MAX_INDEX = 16 * 2**20  # bytes of one model.safetensors.index.json
fetched = 0


class FetchError(RuntimeError):
    pass


def fetch(url, start=None, end=None, limit=MAX_FETCH):
    """A whole small file (status 200, at most `limit` bytes), or exactly bytes start..end of one (status 206 with that
    Content-Range). Returns (data, the whole file's size, or None for a whole file)."""
    global fetched
    headers = dict(UA)
    want = None
    if start is not None:
        if not 0 <= start <= end or end - start + 1 > limit:
            raise FetchError(f"{url}: bad range {start}-{end}")
        headers["Range"] = f"bytes={start}-{end}"
        want = end - start + 1
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r:
        total = None
        if want is None:
            if r.status != 200:
                raise FetchError(f"{url}: HTTP {r.status}")
        else:
            if r.status != 206:
                raise FetchError(f"{url}: HTTP {r.status} instead of a byte range (206)")
            got = (r.headers.get("Content-Range") or "").strip()
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", got)
            if not m or (int(m[1]), int(m[2])) != (start, end):
                raise FetchError(f"{url}: Content-Range {got!r} is not bytes {start}-{end}")
            total = int(m[3])
        data = r.read((limit if want is None else want) + 1)
    if (want is None and len(data) > limit) or (want is not None and len(data) != want):
        raise FetchError(f"{url}: {len(data)} bytes, expected {want if want is not None else f'at most {limit}'}")
    fetched += len(data)
    return data, total


index_cache, header_cache = {}, {}


def locate(repo, name):
    """The shard that holds a tensor, where its data starts, and its checked header entry."""
    if repo not in index_cache:
        where = f"{repo}/model.safetensors.index.json"
        index = files.parse_json(fetch(where, limit=MAX_INDEX)[0], where)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise FormatError(f"{where}: no weight_map")
        index_cache[repo] = weight_map
    shard = index_cache[repo].get(name)
    if not isinstance(shard, str) or not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
        raise FormatError(f"{repo}: no usable shard named for {name}: {shard!r}")
    if (repo, shard) not in header_cache:
        where = f"{repo}/{shard}"
        raw, total = fetch(where, 0, 7)
        n = struct.unpack("<Q", raw)[0]
        if n > min(files.MAX_HEADER, total - 8):
            raise FormatError(f"{where}: a header of {n} bytes is past the end of the file or the limit")
        header = files.parse_json(fetch(where, 8, 8 + n - 1)[0], where)
        header_cache[(repo, shard)] = (8 + n, files.check_safetensors_header(header, total - 8 - n, where)[1])
    base, header = header_cache[(repo, shard)]
    if name not in header:
        raise FormatError(f"{repo}/{shard} does not hold {name}")
    return shard, base, header[name]


def read_rows(repo, name, first, count):
    """Rows [first, first + count) of a BF16 tensor's first dimension, as their raw bits (uint16), and its shard."""
    shard, base, info = locate(repo, name)
    if info["dtype"] != "BF16":
        raise FormatError(f"{repo}/{shard}: {name} is {info['dtype']}, not BF16")
    shape = info["shape"]
    if not shape or not (first >= 0 and count >= 1 and first + count <= shape[0]):
        raise FormatError(f"{name}: rows {first}..{first + count - 1} are outside its shape {shape}")
    row = product(shape[1:]) * 2  # the header check above makes the tensor's data exactly shape[0] rows of this size
    start = base + info["data_offsets"][0] + first * row
    raw, _ = fetch(f"{repo}/{shard}", start, start + count * row - 1)
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16).reshape([count] + shape[1:]), shard


def values(bits):
    """BF16 bits to float32 values (exact)."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def ordered(bits):
    """BF16 bits as integers in the same order as their values, with +0 and -0 both 0, so a difference counts the
    representable BF16 values between two numbers, across zero too."""
    b = bits.astype(np.int64)
    return np.where(b & 0x8000, -(b & 0x7FFF), b)


def compare(label, rebuilt_f32, published, stock):
    """rebuilt_f32: float32 torch tensor; published, stock: BF16 bits. Rounds the rebuild to BF16 (round to nearest
    even, as torch does) and compares bit patterns. All three must have the same shape: nothing is broadcast."""
    if not tuple(rebuilt_f32.shape) == published.shape == stock.shape:
        raise FormatError(f"{label}: shapes differ: rebuilt {tuple(rebuilt_f32.shape)}, published {published.shape}, "
                          f"stock {stock.shape}")
    rebuilt = rebuilt_f32.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    nonfinite = sum(int(((x & 0x7F80) == 0x7F80).sum()) for x in (rebuilt, published, stock))
    if nonfinite:
        raise FormatError(f"{label}: {nonfinite} values are infinite or not a number")
    same = float((rebuilt == published).mean())
    steps = int(np.abs(ordered(rebuilt) - ordered(published)).max())
    changed = float((stock != published).mean())
    leftover = np.linalg.norm((values(rebuilt) - values(published)).astype(np.float64))
    edit = np.linalg.norm((values(published) - values(stock)).astype(np.float64))
    print(f"  {label}: {same * 100:.4f}% identical, max {steps} BF16 steps apart, "
          f"the edit changed {changed * 100:.1f}% of values; leftover/edit size {leftover / max(edit, 1e-30):.2e}")


def main(ou_edit_path, lora_path):
    L = "model.language_model.layers"
    _, edit = files.read_safetensors(ou_edit_path)
    print("=== OpenUncensored, rebuilt as W' = W - s B B^T W")
    for name, first, count in [(f"{L}.17.mlp.experts.down_proj", 0, 1), (f"{L}.17.mlp.experts.down_proj", 255, 1),
                               (f"{L}.18.mlp.shared_expert.down_proj.weight", 0, 2048),
                               (f"{L}.20.linear_attn.out_proj.weight", 0, 2048), (f"{L}.11.self_attn.o_proj.weight", 0, 2048)]:
        w, shard = read_rows(STOCK, name, first, count)
        p, _ = read_rows(OU, name, first, count)
        B = torch.from_numpy(need(edit, name + ".B", ou_edit_path).astype(np.float32))
        s = float(need(edit, name + ".s", ou_edit_path).reshape(-1)[0])
        wf = torch.from_numpy(values(w))
        if wf.dim() == 3:  # one expert: [1, 2048, 512]
            rebuilt = wf - s * (B @ (B.T @ wf[0])).unsqueeze(0)
        else:
            rebuilt = wf - s * (B @ (B.T @ wf))
        compare(f"{name.split('layers.')[1]} rows {first}..{first + count - 1} ({shard})", rebuilt, p, w)
    w, _ = read_rows(STOCK, f"{L}.5.linear_attn.out_proj.weight", 0, 2048)
    p, _ = read_rows(OU, f"{L}.5.linear_attn.out_proj.weight", 0, 2048)
    if w.shape != p.shape:
        raise FormatError(f"control: shapes differ: stock {w.shape}, published {p.shape}")
    print(f"  control, layer 5 (not edited): {float((w == p).mean()) * 100:.4f}% identical to stock")

    # AtomicChat: W' = W + 1.8 b a, rank 1, from its LoRA GGUF
    g = files.Gguf(lora_path)  # closed when the check ends
    C = 1.8  # the release's strength: its merged BF16 weights are stock + 1.8 b a
    # llama.cpp stores the linear attention's 32 value heads (128 columns each) of ssm_out interleaved: its block k is
    # Hugging Face's block 2k for k < 16 and 2(k - 16) + 1 after, so Hugging Face's block j is llama.cpp's block ORDER[j].
    ORDER = [j // 2 + 16 * (j % 2) for j in range(32)]
    print("=== AtomicChat 1.8, rebuilt as W' = W + 1.8 b a")
    cases = [("blk.2.ffn_down_exps.weight", f"{L}.2.mlp.experts.down_proj", 0, 1),
             ("blk.20.ffn_down_shexp.weight", f"{L}.20.mlp.shared_expert.down_proj.weight", 0, 2048),
             ("blk.20.ssm_out.weight", f"{L}.20.linear_attn.out_proj.weight", 0, 2048),
             ("blk.11.attn_output.weight", f"{L}.11.self_attn.o_proj.weight", 0, 2048),
             ("blk.1.ple_value.weight", f"{L}.1.ple.value_proj.weight", 0, 2048)]
    for gname, hname, first, count in cases:
        a = torch.from_numpy(g.tensor(gname + ".lora_a", np.float32))
        b = torch.from_numpy(g.tensor(gname + ".lora_b", np.float32))
        w, shard = read_rows(STOCK, hname, first, count)
        p, _ = read_rows(AC, hname, first, count)
        wf = torch.from_numpy(values(w))
        if a.dim() == 3:  # one expert
            rebuilt = wf + C * (b[first] @ a[first]).unsqueeze(0)
        else:
            if "ssm_out" in gname:
                a = a.reshape(a.shape[0], 32, 128)[:, ORDER].reshape(a.shape[0], -1)
            rebuilt = wf + C * (b @ a)[first:first + count]
        compare(f"{hname.split('layers.')[1]} rows {first}..{first + count - 1} ({shard})", rebuilt, p, w)
    a = torch.from_numpy(g.tensor("token_embd.weight.lora_a", np.float32))  # (vocab, 1)
    b = torch.from_numpy(g.tensor("token_embd.weight.lora_b", np.float32))  # (2048, 1)
    w, shard = read_rows(STOCK, "model.language_model.embed_tokens.weight", 0, 1024)
    p, _ = read_rows(AC, "model.language_model.embed_tokens.weight", 0, 1024)
    compare(f"embed_tokens rows 0..1023 ({shard})", torch.from_numpy(values(w)) + C * (a[:1024] @ b.T), p, w)
    print(f"fetched {fetched / 1e6:.1f} MB by byte range")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[2])
    main(*sys.argv[1:3])
