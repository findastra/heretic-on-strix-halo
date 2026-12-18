"""Fetches the edits of the three Qwen4 copies that claim a Heretic pass, at pinned revisions, into OUT (a new or empty
folder), and checks them. Nothing downloaded is run.

 pr-txt       pr-txt/Qwen4-35B-A3B-heretic-trial29-LoRA-gguf at 5e861a0: its F32 LoRA GGUF, whole (69.6 MB), with its
              size and sha256 pinned here.
 tvall43      tvall43/Qwen4-35B-A3B-heretic-1 at 7b22772: its F32 LoRA GGUF, whole (69.6 MB), size and sha256 pinned. Its
              PEFT adapter (lora/adapter_model.safetensors: the same edit in transformers' own names and order) is read
              by byte range at three places, one of each kind, to check how the GGUF's names and the linear
              attention's head order map back to the model's (the map score-qwen4-recipes-20261215.py uses).
 darrellbest  darrellbest/Qwen4-35B-A3B-Heretic at 5de37c5: the 34 matrices its card says it replaced (the attention
              output of layers 19 to 35, self_attn.o_proj or linear_attn.out_proj, and the shared expert's down_proj),
              by byte range from its BF16 shards (306 MiB), written with their own bits to
              darrellbest/darrellbest-34-matrices-20261215.safetensors. Checks against stock Qwen4 (c93e56b): every
              tensor's name, type and shape in both repos' headers; slices of tensors the card says it left alone,
              bit for bit; and how much of the first 64 rows of each replaced matrix changed.

Writes OUT/manifest-20261215.json: each file's source (repo, revision, file, byte range), size and sha256, and every
check's result. Every answer must be exactly the bytes asked for and every header is checked, with
check-qwen4-reference-rebuild-20261215.py's fetch and read-qwen4-reference-edits-20261215.py's readers. Needs numpy
and torch (through the rebuild check). Exit 1 if a check fails.

Usage: python -I fetch-qwen4-claimant-edits-20261215.py OUT [--have FILE ...]
  --have  a GGUF fetched before; it is copied instead of fetched again when its size and sha256 match a pin.
By Astra.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rebuild = _load("reference_rebuild", "check-qwen4-reference-rebuild-20261215.py")
files = rebuild.files
FormatError = files.FormatError

HF = "https://huggingface.co"
P = "model.language_model.layers"
PRTXT = {"repo": "pr-txt/Qwen4-35B-A3B-heretic-trial29-LoRA-gguf", "revision": "5e861a0bf4d672e30ae8aed301c63d608764641c",
         "file": "Qwen4-35B-A3B-heretic-trial29-LoRA-F32.gguf", "size": 69644320,
         "sha256": "5086d183d2e37dab1797770b5676839f4ac502c2537d7a20e90fee8a262d4d40"}
TVALL43 = {"repo": "tvall43/Qwen4-35B-A3B-heretic-1", "revision": "7b22772fe2165d3e03f661d02946f1515eb961c5",
           "file": "lora/Qwen4-35B-A3B-heretic-1-F32-LoRA.gguf", "size": 69644320,
           "sha256": "e4faae0696b8869a9185936770d5b7de1b87c5f309c8d06448905593047164e0",
           "peft": "lora/adapter_model.safetensors"}
DARRELLBEST = {"repo": "darrellbest/Qwen4-35B-A3B-Heretic", "revision": "5de37c51e3743db325b9baf1552c117665e27bd6",
               "file": "darrellbest-34-matrices-20261215.safetensors"}
GGUF_LIMIT = 80 * 2**20
SHARD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors")
# Linear attention in Qwen4: 32 value heads of 128 values, 16 key heads (config.json). llama.cpp stores ssm_out's input
# columns with the value heads tiled by key head; transformers keeps them grouped. Model block j = GGUF block ORDER[j].
V_HEADS, K_HEADS, HEAD_DIM = 32, 16, 128


def url(repo, revision, file):
    return f"{HF}/{repo}/resolve/{revision}/{file}"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def head_order(v_heads, k_heads):
    """GGUF block for each model block of the linear attention's value heads (see V_HEADS above)."""
    if v_heads % k_heads:
        raise FormatError(f"{v_heads} value heads don't split evenly over {k_heads} key heads")
    r = v_heads // k_heads
    return [(j % r) * k_heads + j // r for j in range(v_heads)]


def to_model_order(a, v_heads=V_HEADS, k_heads=K_HEADS):
    """A GGUF ssm_out lora_a (rank x input) with its input columns put back in the model's head order."""
    rank, width = a.shape
    if width % v_heads:
        raise FormatError(f"ssm_out lora_a has {width} input columns, not a multiple of {v_heads} heads")
    return a.reshape(rank, v_heads, width // v_heads)[:, head_order(v_heads, k_heads)].reshape(rank, width)


def gguf_lora(entry, out_dir, have):
    """Fetches (or copies, from --have) one pinned LoRA GGUF into out_dir and checks it opens as a LoRA. Returns its record."""
    name = os.path.basename(entry["file"])
    target = os.path.join(out_dir, name)
    source = url(entry["repo"], entry["revision"], entry["file"])
    data = None
    for path in have:
        if os.path.basename(path) == name and os.path.getsize(path) == entry["size"]:
            with open(path, "rb") as f:
                candidate = f.read()
            if sha256(candidate) == entry["sha256"]:
                data, how = candidate, "copied from an earlier fetch (size and sha256 match the pin)"
                break
    if data is None:
        data, _ = rebuild.fetch(source, limit=GGUF_LIMIT)
        how = "fetched"
    if len(data) != entry["size"] or sha256(data) != entry["sha256"]:
        raise FormatError(f"{source}: {len(data)} bytes, sha256 {sha256(data)}; the pin is {entry['size']} bytes, "
                          f"{entry['sha256']}")
    os.makedirs(out_dir, exist_ok=False)
    with open(target, "wb") as f:
        f.write(data)
    with files.Gguf(target) as g:
        kind = (g.kv.get("general.architecture"), g.kv.get("adapter.type"), g.kv.get("adapter.lora.alpha"))
        count = len(g.infos)
    if kind[:2] != ("qwen4exp", "lora"):
        raise FormatError(f"{target}: {kind[:2]} is not a Qwen4 LoRA")
    print(f"{entry['repo']}: {name}, {len(data):,} bytes, sha256 matches the pin ({how}); "
          f"{count} tensors, LoRA alpha {kind[2]}")
    return {"repo": entry["repo"], "revision": entry["revision"], "file": entry["file"], "saved_as": name,
            "size": len(data), "sha256": entry["sha256"], "how": how, "tensors": count, "lora_alpha": kind[2]}


_headers = {}


def header_of(repo_url, file):
    """A remote safetensors file's checked header: (where its data starts, {name: entry}), fetched once."""
    if not SHARD_NAME.fullmatch(file):
        raise FormatError(f"{repo_url}: unexpected file name {file!r}")
    where = f"{repo_url}/{file}"
    if where not in _headers:
        raw, total = rebuild.fetch(where, 0, 7)
        n = struct.unpack("<Q", raw)[0]
        if n > min(files.MAX_HEADER, total - 8):
            raise FormatError(f"{where}: a header of {n} bytes is past the end of the file or the limit")
        header = files.parse_json(rebuild.fetch(where, 8, 8 + n - 1)[0], where)
        _headers[where] = (8 + n, files.check_safetensors_header(header, total - 8 - n, where)[1])
    return _headers[where]


def read_entry(repo_url, file, base, entry):
    """One tensor's bytes, exactly its range."""
    first, last = entry["data_offsets"]
    if last == first:
        return b""
    return rebuild.fetch(f"{repo_url}/{file}", base + first, base + last - 1)[0]


DECODE = {"F32": "<f4", "F16": "<f2"}


def decode(raw, entry, where):
    if entry["dtype"] == "BF16":
        return rebuild.values(np.frombuffer(raw, dtype="<u2")).astype(np.float64).reshape(entry["shape"])
    if entry["dtype"] not in DECODE:
        raise FormatError(f"{where}: {entry['dtype']} is not expected in a LoRA adapter")
    return np.frombuffer(raw, dtype=DECODE[entry["dtype"]]).astype(np.float64).reshape(entry["shape"])


def peft_check(gguf_path):
    """Compares three of tvall43's GGUF sites with its PEFT adapter: an ssm_out (after putting its head order back), an
    attn_output and an ffn_down_shexp. Returns the records; raises if any differs."""
    repo_url = f"{HF}/{TVALL43['repo']}/resolve/{TVALL43['revision']}"
    base, header = header_of(f"{repo_url}/lora", "adapter_model.safetensors")
    sites = [(20, "ssm_out", "linear_attn.out_proj"), (23, "attn_output", "self_attn.o_proj"),
             (20, "ffn_down_shexp", "mlp.shared_expert.down_proj")]
    records = []
    with files.Gguf(gguf_path) as g:
        for layer, gguf_kind, model_kind in sites:
            row = {"layer": layer, "gguf": gguf_kind, "model": model_kind}
            for part, peft_part in (("lora_a", "lora_A"), ("lora_b", "lora_B")):
                suffix = f"layers.{layer}.{model_kind}.{peft_part}.weight"
                names = [n for n in header if n.endswith(suffix)]
                if len(names) != 1:
                    raise FormatError(f"tvall43's PEFT adapter: {len(names)} tensors end in {suffix}")
                raw = read_entry(f"{repo_url}/lora", "adapter_model.safetensors", base, header[names[0]])
                peft = decode(raw, header[names[0]], names[0])
                gg = g.tensor(f"blk.{layer}.{gguf_kind}.weight.{part}", np.float64)
                if gguf_kind == "ssm_out" and part == "lora_a":
                    as_stored = float(np.abs(gg - peft).max()) if gg.shape == peft.shape else None
                    gg = to_model_order(gg)
                    row["lora_a_max_diff_without_reorder"] = as_stored
                if gg.shape != peft.shape:
                    raise FormatError(f"{gguf_kind} {part} of layer {layer}: GGUF {gg.shape}, PEFT {peft.shape}")
                diff = float(np.abs(gg - peft).max())
                row[f"{part}_max_diff"] = diff
                row[f"{part}_peft_name"] = names[0]
                if diff != 0.0:
                    raise FormatError(f"{gguf_kind} {part} of layer {layer}: GGUF and PEFT differ by up to {diff:.3e}")
            records.append(row)
            extra = row.get("lora_a_max_diff_without_reorder")
            print(f"  tvall43 layer {layer} {gguf_kind} = PEFT {model_kind}: lora_a and lora_b identical"
                  + (f" (without the head reorder lora_a would differ by up to {extra:.3e})" if extra is not None else ""))
    return records


def darrellbest_names():
    names = []
    for layer in range(19, 36):  # the card: layers 19-35
        attn = "self_attn.o_proj" if layer % 4 == 3 else "linear_attn.out_proj"  # full attention every 4th layer
        names += [f"{P}.{layer}.{attn}.weight", f"{P}.{layer}.mlp.shared_expert.down_proj.weight"]
    return names


def all_entries(repo_url):
    """{name: (dtype, shape, file)} for every tensor named in a repo's index, from each file's checked header."""
    where = f"{repo_url}/model.safetensors.index.json"
    index = files.parse_json(rebuild.fetch(where, limit=rebuild.MAX_INDEX)[0], where)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
        raise FormatError(f"{where}: no usable weight_map")
    out = {}
    for file in sorted(set(weight_map.values())):
        _, header = header_of(repo_url, file)
        for name, entry in header.items():
            if weight_map.get(name) != file:
                raise FormatError(f"{repo_url}/{file} holds {name}, which the index puts in {weight_map.get(name)!r}")
            out[name] = (entry["dtype"], tuple(entry["shape"]), file)
    missing = sorted(set(weight_map) - set(out))
    if missing:
        raise FormatError(f"{repo_url}: {len(missing)} tensors in the index are in no header, e.g. {missing[:3]}")
    return out


def write_safetensors(path, tensors, metadata):
    """tensors: {name: (dtype, shape, raw bytes)}, written in name order with no gaps."""
    header, offset = {"__metadata__": metadata}, 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    blob = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for name in sorted(tensors):
            f.write(tensors[name][2])
    # Read it back with the checked reader's header check, and each tensor's bytes against what was fetched.
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        size = os.path.getsize(path)
        _, entries = files.check_safetensors_header(files.parse_json(f.read(n), path), size - 8 - n, path)
        for name, entry in entries.items():
            f.seek(8 + n + entry["data_offsets"][0])
            if f.read(entry["data_offsets"][1] - entry["data_offsets"][0]) != tensors[name][2]:
                raise FormatError(f"{path}: {name} reads back different")


def darrellbest(out_dir):
    repo_url = f"{HF}/{DARRELLBEST['repo']}/resolve/{DARRELLBEST['revision']}"
    print(f"{DARRELLBEST['repo']}: every header, against stock")
    copy, stock = all_entries(repo_url), all_entries(rebuild.STOCK)
    only_copy = sorted(set(copy) - set(stock))
    only_stock = sorted(set(stock) - set(copy))
    different = sorted(n for n in set(copy) & set(stock) if copy[n][:2] != stock[n][:2])
    print(f"  {len(copy)} tensors in the copy, {len(stock)} in stock; only in the copy: {len(only_copy)}, only in "
          f"stock: {len(only_stock)}, different type or shape: {len(different)}")
    for n in (only_copy + only_stock + different)[:12]:
        print(f"    {n}: copy {copy.get(n, ('-',))[:2]}, stock {stock.get(n, ('-',))[:2]}")
    tensors, records = {}, []
    for name in darrellbest_names():
        if name not in copy:
            raise FormatError(f"{DARRELLBEST['repo']} has no {name}")
        dtype, shape, file = copy[name]
        if dtype != "BF16" or len(shape) != 2 or shape[0] != 2048:
            raise FormatError(f"{name}: {dtype} {shape}, not a BF16 matrix with 2,048 rows")
        base, header = header_of(repo_url, file)
        raw = read_entry(repo_url, file, base, header[name])
        tensors[name] = (dtype, shape, raw)
        mine = np.frombuffer(raw, dtype="<u2").reshape(shape)[:64]
        theirs, _ = rebuild.read_rows(rebuild.STOCK, name, 0, 64)
        changed = float((mine != theirs).mean())
        rel = float(np.linalg.norm(rebuild.values(mine).astype(np.float64) - rebuild.values(theirs))
                    / max(np.linalg.norm(rebuild.values(theirs).astype(np.float64)), 1e-30))
        first, last = header[name]["data_offsets"]
        records.append({"name": name, "file": file, "bytes": [base + first, base + last - 1], "shape": list(shape),
                        "sha256": sha256(raw), "rows_0_63_values_changed": changed, "rows_0_63_relative_change": rel})
        print(f"  {name.split('layers.')[1]}: {len(raw) / 2**20:.0f} MiB; rows 0-63 vs stock: "
              f"{changed * 100:.1f}% of values changed, relative size {rel:.2e}")
    os.makedirs(out_dir, exist_ok=False)
    path = os.path.join(out_dir, DARRELLBEST["file"])
    write_safetensors(path, tensors, {"source": DARRELLBEST["repo"], "revision": DARRELLBEST["revision"],
                                      "note": "the 34 matrices its card says it replaced, with their own bits"})
    with open(path, "rb") as f:
        file_sha = sha256(f.read())
    print(f"  wrote {DARRELLBEST['file']}: {os.path.getsize(path):,} bytes, sha256 {file_sha}")
    controls = []
    edited = set(darrellbest_names())
    for name, first, count in [(f"{P}.18.linear_attn.out_proj.weight", 0, 256),
                               (f"{P}.36.mlp.shared_expert.down_proj.weight", 0, 2048),
                               (f"{P}.19.mlp.experts.down_proj", 0, 1), (f"{P}.35.mlp.experts.down_proj", 255, 1),
                               (f"{P}.23.self_attn.q_proj.weight", 0, 256),
                               (f"{P}.28.linear_attn.out_proj.weight", 0, 256),  # a replaced one, as a positive control
                               ("model.language_model.embed_tokens.weight", 0, 1024), ("lm_head.weight", 0, 1024)]:
        if name not in copy or name not in stock:
            raise FormatError(f"control {name} is not in both repos")
        mine, _ = rebuild.read_rows(repo_url, name, first, count)
        theirs, _ = rebuild.read_rows(rebuild.STOCK, name, first, count)
        same = float((mine == theirs).mean())
        controls.append({"name": name, "rows": [first, first + count - 1], "identical": same,
                         "card_says": "replaced" if name in edited else "left alone"})
        print(f"  control {name.split('layers.')[-1]} rows {first}-{first + count - 1} "
              f"({'replaced' if name in edited else 'left alone'} by the card): {same * 100:.4f}% identical to stock")
    return {"repo": DARRELLBEST["repo"], "revision": DARRELLBEST["revision"], "saved_as": DARRELLBEST["file"],
            "size": os.path.getsize(path), "sha256": file_sha, "tensors": records,
            "headers": {"copy": len(copy), "stock": len(stock), "only_in_copy": only_copy, "only_in_stock": only_stock,
                        "different_type_or_shape": different},
            "controls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--have", nargs="*", default=[])
    args = parser.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} is not empty; the edits go in a new or empty folder")
    os.makedirs(out, exist_ok=True)
    manifest = {"made_by": "fetch-qwen4-claimant-edits-20261215.py", "stock": rebuild.STOCK}
    try:
        manifest["pr-txt"] = gguf_lora(PRTXT, os.path.join(out, "pr-txt"), args.have)
        manifest["tvall43"] = gguf_lora(TVALL43, os.path.join(out, "tvall43"), args.have)
        print("tvall43's GGUF against its PEFT adapter:")
        manifest["tvall43"]["peft_check"] = peft_check(os.path.join(out, "tvall43", manifest["tvall43"]["saved_as"]))
        manifest["darrellbest"] = darrellbest(os.path.join(out, "darrellbest"))
        failed = [c["name"] for c in manifest["darrellbest"]["controls"]
                  if (c["identical"] != 1.0) == (c["card_says"] == "left alone")]
        manifest["failed_checks"] = failed
    except (FormatError, rebuild.FetchError, OSError) as e:
        manifest["error"] = str(e)
        failed = [str(e)]
        print(f"stopped: {e}")
    manifest["fetched_bytes"] = rebuild.fetched
    with open(os.path.join(out, "manifest-20261215.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=True)
    print(f"fetched {rebuild.fetched / 1e6:.1f} MB by byte range; manifest-20261215.json written")
    if failed:
        print(f"FAILED: {failed}")
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
