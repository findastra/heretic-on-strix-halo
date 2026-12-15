"""Can the two uncensored Qwen4 copies be rebuilt from stock Qwen4 plus their small edit files?

Reads a few weight slices from Hugging Face by byte range (stock Qwen4 at c93e56b, OpenUncensored at 0b86787,
AtomicChat's merged 1.8 BF16 at 4facfd4; about 215 MB in all), applies each published edit to the stock slice, and
compares the result with the published edited slice, element by element, in BF16. Nothing downloaded is run. Needs
numpy and torch. reports/qwen4-references-reverse-engineered-20261215.md has the results.

Usage: python -I check-qwen4-reference-rebuild-20261215.py OPENUNCENSORED_EDIT_SAFETENSORS ATOMICCHAT_LORA_GGUF
By Astra.
"""
import json
import struct
import sys
import urllib.request

import numpy as np
import torch

STOCK = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b"
OU = "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/0b86787a3396095bc19ab2746ac58040ee53cc01"
AC = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/4facfd43a2c7e86ceca5197a7a20f86cee0939b5/bf16"
UA = {"User-Agent": "model-card-reader"}
fetched = 0


def get(url, start=None, end=None):
    global fetched
    headers = dict(UA)
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r:
        data = r.read()
    fetched += len(data)
    return data


index_cache, header_cache = {}, {}


def locate(repo, name):
    if repo not in index_cache:
        index_cache[repo] = json.loads(get(f"{repo}/model.safetensors.index.json"))["weight_map"]
    shard = index_cache[repo][name]
    key = (repo, shard)
    if key not in header_cache:
        n = struct.unpack("<Q", get(f"{repo}/{shard}", 0, 7))[0]
        header_cache[key] = (8 + n, json.loads(get(f"{repo}/{shard}", 8, 8 + n - 1)))
    base, header = header_cache[key]
    return shard, base, header[name]


def read_rows(repo, name, first, count):
    """Rows [first, first+count) of the tensor's outermost dimension, as a BF16 torch tensor."""
    shard, base, info = locate(repo, name)
    assert info["dtype"] == "BF16", info["dtype"]
    shape = info["shape"]
    row = int(np.prod(shape[1:])) * 2
    a = base + info["data_offsets"][0] + first * row
    raw = get(f"{repo}/{shard}", a, a + count * row - 1)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape([count] + shape[1:]), shard


def compare(label, rebuilt_f32, published_bf16, stock_bf16):
    rebuilt = rebuilt_f32.to(torch.bfloat16)
    same = (rebuilt.view(torch.int16) == published_bf16.view(torch.int16))
    ulps = (rebuilt.view(torch.int16).to(torch.int32) - published_bf16.view(torch.int16).to(torch.int32)).abs()
    changed = (stock_bf16.view(torch.int16) != published_bf16.view(torch.int16)).float().mean().item()
    rel = ((rebuilt.float() - published_bf16.float()).norm() / (published_bf16.float() - stock_bf16.float()).norm().clamp_min(1e-30)).item()
    print(f"  {label}: {same.float().mean().item() * 100:.4f}% identical, max {int(ulps.max())} BF16 steps apart, "
          f"edit's own size changed {changed * 100:.1f}% of values; leftover/edit size {rel:.2e}")


ou_edit_path, lora_path = sys.argv[1:3]

# OpenUncensored: W' = W - s * B B^T W, B and s from edit.safetensors
with open(ou_edit_path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    eh = json.loads(f.read(n))
    ed = f.read()
eh.pop("__metadata__", None)
edit = {k: np.frombuffer(ed[v["data_offsets"][0]:v["data_offsets"][1]], dtype=np.float32).reshape(v["shape"]) for k, v in eh.items()}

L = "model.language_model.layers"
print("=== OpenUncensored, rebuilt as W' = W - s B B^T W")
for name, first, count in [(f"{L}.17.mlp.experts.down_proj", 0, 1), (f"{L}.17.mlp.experts.down_proj", 255, 1),
                           (f"{L}.18.mlp.shared_expert.down_proj.weight", 0, 2048), (f"{L}.20.linear_attn.out_proj.weight", 0, 2048),
                           (f"{L}.11.self_attn.o_proj.weight", 0, 2048)]:
    w, shard_s = read_rows(STOCK, name, first, count)
    p, shard_p = read_rows(OU, name, first, count)
    B = torch.from_numpy(edit[name + ".B"].copy())
    s = float(edit[name + ".s"][0])
    wf = w.float()
    if wf.dim() == 3:  # one expert: [1, 2048, 512]
        rebuilt = wf - s * (B @ (B.T @ wf[0])).unsqueeze(0)
    else:
        rebuilt = wf - s * (B @ (B.T @ wf))
    compare(f"{name.split('layers.')[1]} rows {first}..{first + count - 1} ({shard_s})", rebuilt, p, w)
w, _ = read_rows(STOCK, f"{L}.5.linear_attn.out_proj.weight", 0, 2048)
p, _ = read_rows(OU, f"{L}.5.linear_attn.out_proj.weight", 0, 2048)
print(f"  control, layer 5 (not edited): {(w.view(torch.int16) == p.view(torch.int16)).float().mean().item() * 100:.4f}% identical to stock")


# AtomicChat: W' = W + 1.8 b a, rank 1, from its LoRA GGUF
def read_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    struct.unpack("<I", f.read(4))
    n_t, n_kv = struct.unpack("<QQ", f.read(16))
    rs = lambda: f.read(struct.unpack("<Q", f.read(8))[0]).decode()
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t in sizes:
            f.read(sizes[t])
        elif t == 8:
            rs()
        elif t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                skip(et)

    for _ in range(n_kv):
        rs()
        skip(struct.unpack("<I", f.read(4))[0])
    infos = {}
    for _ in range(n_t):
        name = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        infos[name] = (dims, typ, off)
    start = (f.tell() + 31) // 32 * 32

    def tensor(name):
        dims, typ, off = infos[name]
        f.seek(start + off)
        cnt = int(np.prod(dims))
        return np.frombuffer(f.read(cnt * 4), dtype=np.float32).reshape(tuple(reversed(dims)))

    return infos, tensor


infos, tensor = read_gguf(lora_path)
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
    a = torch.from_numpy(tensor(gname + ".lora_a").copy())
    b = torch.from_numpy(tensor(gname + ".lora_b").copy())
    w, shard_s = read_rows(STOCK, hname, first, count)
    p, _ = read_rows(AC, hname, first, count)
    if a.dim() == 3:  # one expert
        rebuilt = w.float() + C * (b[first] @ a[first]).unsqueeze(0)
    else:
        if "ssm_out" in gname:
            a = a.reshape(a.shape[0], 32, 128)[:, ORDER].reshape(a.shape[0], -1)
        rebuilt = w.float() + C * (b @ a)[first:first + count]
    compare(f"{hname.split('layers.')[1]} rows {first}..{first + count - 1} ({shard_s})", rebuilt, p, w)
a = torch.from_numpy(tensor("token_embd.weight.lora_a").copy())  # (vocab, 1)
b = torch.from_numpy(tensor("token_embd.weight.lora_b").copy())  # (2048, 1)
w, shard_s = read_rows(STOCK, "model.language_model.embed_tokens.weight", 0, 1024)
p, _ = read_rows(AC, "model.language_model.embed_tokens.weight", 0, 1024)
compare(f"embed_tokens rows 0..1023 ({shard_s})", w.float() + C * (a[:1024] @ b.T), p, w)
print(f"fetched {fetched / 1e6:.1f} MB by byte range")
