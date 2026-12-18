"""Tests score-qwen4-recipes-20261215.py on a tiny random Qwen4 (make-tiny-qwen4-20261215.py), on the CPU, in a few
minutes: no GPU and no 114 GB download.

 1. head_order: the real model's map is the one the rebuild check and tvall43's PEFT copy confirmed (model block j =
    GGUF block j // 2 + 16 x (j % 2)), and every map is a permutation.
 2. In this process, with the tiny model loaded through the Qwen4 port, three made-up recipes, one of each kind: a LoRA
    GGUF with every kind of place Qwen4's adapters use (attn_output, ssm_out, ffn_down_shexp, ffn_down_exps,
    ple_value, token_embd), a replace file, and a projection file on a matrix and on the routed experts. Each is
    applied with apply_recipe and compared with the same edit worked out here in float64: every edited weight matches,
    every other weight keeps its bytes, and after Snapshots.restore every weight has its stock bytes again.
 3. ssm_out's head order matters: the edit without to_model_order differs from what apply_recipe did.
 6. (run after 3) The same recipes on the model in BF16, the real run's type: within one BF16 step of the edit worked
    out here from the BF16 weights, every other weight untouched, and the stock bytes back after each.
 4. Refusals: a wrong sha256, a GGUF place the script doesn't know, a recipe that names a weight the model doesn't
    have (check_places), a strength on a recipe that isn't a LoRA, and a snapshots/ folder left from a stopped job.
 5. Heretic through the port, end to end: the scorer as a job in a folder with the tiny test config and the three
    recipes exits 0; scores-20261215.json has the stock baseline and each recipe's two scores, every edited weight put
    back; the weights it dumped (SCORE_RECIPES_DUMP=1) match check 2's; no snapshots/ is left; its log shows the
    port, the baseline, then the recipes.

Prints one line per check and exits 1 if any fails.
Usage: python test-score-qwen4-recipes-20261215.py [--tiny FOLDER] [--keep FOLDER]
  --tiny  a tiny Qwen4 made by make-tiny-qwen4-20261215.py; without it one is made first (about 12 MB of Qwen4's config
          and tokenizer files are downloaded, once).
  --keep  work in FOLDER (new or empty) and keep it; otherwise in a temporary folder, removed at the end.
Needs the port's environment (configs/qwen4-port-requirements-20261215.txt), and internet access the first time for
Heretic's prompt datasets.
By Astra.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent
SCORER = SCRIPTS / "score-qwen4-recipes-20261215.py"
MAKER = SCRIPTS / "make-tiny-qwen4-20261215.py"
TEST_CONFIG = REPO / "configs" / "tiny-qwen4-port-test-20261215.toml"
L = "model.language_model.layers"
failures = []


def check(label, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {label}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        failures.append(label)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def python(*args, cwd=None, env=None):
    return subprocess.run([sys.executable, "-I", "-X", "utf8", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors):
    """A GGUF v3 file: kv {key: str or float}, tensors {name: float32 array in numpy order}, aligned to 32 bytes."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for key, value in kv.items():
        out += gguf_string(key)
        out += struct.pack("<I", 8) + gguf_string(value) if isinstance(value, str) else struct.pack("<If", 6, value)
    blobs, offset = [], 0
    for name, array in tensors.items():
        array = np.ascontiguousarray(array, dtype="<f4")
        dims = tuple(reversed(array.shape))
        out += gguf_string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        out += struct.pack("<IQ", 0, offset)
        blobs.append(array.tobytes())
        offset += (array.nbytes + 31) // 32 * 32
    out += b"\0" * (-len(out) % 32)
    for raw in blobs:
        out += raw + b"\0" * (-len(raw) % 32)
    Path(path).write_bytes(bytes(out))


def write_safetensors(path, tensors):
    """tensors {name: (dtype, array)}: F32 arrays, or BF16 given as uint16 bits."""
    header, offset, blobs = {}, 0, []
    for name, (dtype, array) in tensors.items():
        raw = np.ascontiguousarray(array, dtype="<f4" if dtype == "F32" else "<u2").tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    blob = json.dumps(header).encode("ascii")
    blob += b" " * (-len(blob) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


def bf16_bits(x):
    """float32 values to BF16 bits, rounded to nearest even (as torch does)."""
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy() \
        .view(np.uint16)


def make_recipes(folder, params, heads, scorer):
    """Writes three made-up recipes into folder/recipes and recipes-20261215.json. Returns {recipe name: {weight name:
    the expected float64 result}} and the no-reorder expectation of the LoRA's ssm_out."""
    rng = np.random.default_rng(1215)
    rdir = folder / "recipes"
    rdir.mkdir(parents=True)
    stock = {name: p.detach().double().numpy() for name, p in params.items()}
    full = sorted(int(n.split(".")[3]) for n in params if n.endswith("self_attn.o_proj.weight"))
    linear = sorted(int(n.split(".")[3]) for n in params if n.endswith("linear_attn.out_proj.weight"))
    ple = sorted(int(n.split(".")[3]) for n in params if n.endswith("ple.value_proj.weight"))
    assert len(full) >= 2 and len(linear) >= 2 and ple, (full, linear, ple)
    expected = {}

    # 1. A LoRA GGUF, rank 3, alpha 6, strength 1.5: k = 1.5 x 6 / 3 = 3.
    rank, alpha, strength = 3, 6.0, 1.5
    k = strength * alpha / rank
    tensors, exp = {}, {}
    order = scorer.head_order(*heads)

    def site(base, target, a_model, b, gguf_a=None):
        tensors[base + ".lora_a"] = a_model if gguf_a is None else gguf_a
        tensors[base + ".lora_b"] = b
        w = stock[target]
        if w.ndim == 3:
            exp[target] = w + k * np.einsum("eor,eri->eoi", b, a_model)
        elif base == "token_embd.weight":
            exp[target] = w + k * a_model @ b.T
        else:
            exp[target] = w + k * b @ a_model

    def small(*shape):
        return rng.standard_normal(shape) * 0.02

    o = stock[f"{L}.{full[0]}.self_attn.o_proj.weight"]
    site(f"blk.{full[0]}.attn_output.weight", f"{L}.{full[0]}.self_attn.o_proj.weight", small(rank, o.shape[1]),
         small(o.shape[0], rank))
    s = stock[f"{L}.{linear[0]}.linear_attn.out_proj.weight"]
    a_model = small(rank, s.shape[1])
    blocks = a_model.reshape(rank, heads[0], -1)
    gguf_a = np.empty_like(blocks)
    gguf_a[:, order] = blocks  # GGUF block order[j] holds model block j
    gguf_a = gguf_a.reshape(rank, -1)
    b_ssm = small(s.shape[0], rank)
    site(f"blk.{linear[0]}.ssm_out.weight", f"{L}.{linear[0]}.linear_attn.out_proj.weight", a_model, b_ssm, gguf_a)
    no_reorder = s + k * b_ssm @ gguf_a
    d = stock[f"{L}.{linear[0]}.mlp.shared_expert.down_proj.weight"]
    site(f"blk.{linear[0]}.ffn_down_shexp.weight", f"{L}.{linear[0]}.mlp.shared_expert.down_proj.weight",
         small(rank, d.shape[1]), small(d.shape[0], rank))
    x = stock[f"{L}.{linear[1]}.mlp.experts.down_proj"]
    site(f"blk.{linear[1]}.ffn_down_exps.weight", f"{L}.{linear[1]}.mlp.experts.down_proj",
         small(x.shape[0], rank, x.shape[2]), small(x.shape[0], x.shape[1], rank))
    v = stock[f"{L}.{ple[0]}.ple.value_proj.weight"]
    site(f"blk.{ple[0]}.ple_value.weight", f"{L}.{ple[0]}.ple.value_proj.weight", small(rank, v.shape[1]),
         small(v.shape[0], rank))
    e = stock["model.language_model.embed_tokens.weight"]
    site("token_embd.weight", "model.language_model.embed_tokens.weight", small(e.shape[0], rank), small(e.shape[1], rank))
    write_gguf(rdir / "lora.gguf", {"general.architecture": "qwen4exp", "general.type": "adapter",
                                    "adapter.type": "lora", "adapter.lora.alpha": alpha}, tensors)
    expected["made-up LoRA"] = exp

    # 2. A replace file: two whole matrices in BF16.
    r1, r2 = f"{L}.{full[1]}.self_attn.o_proj.weight", f"{L}.{linear[1]}.mlp.shared_expert.down_proj.weight"
    bits = {name: bf16_bits(stock[name] + small(*stock[name].shape)) for name in (r1, r2)}
    write_safetensors(rdir / "replace.safetensors", {name: ("BF16", b) for name, b in bits.items()})
    expected["made-up replace"] = {name: (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                                   for name, b in bits.items()}

    # 3. A projection file: W' = W - s B B^T W on one matrix and on the routed experts, two directions each.
    p1, p2 = f"{L}.{linear[1]}.linear_attn.out_proj.weight", f"{L}.{linear[0]}.mlp.experts.down_proj"
    exp, tensors = {}, {}
    for name in (p1, p2):
        rows = stock[name].shape[0] if stock[name].ndim == 2 else stock[name].shape[1]
        B, _ = np.linalg.qr(rng.standard_normal((rows, 2)))
        tensors[name + ".B"], tensors[name + ".s"] = ("F32", B), ("F32", np.array([1.5]))
        B32 = B.astype(np.float32).astype(np.float64)  # the file holds float32
        w = stock[name]
        exp[name] = w - 1.5 * (B32 @ (B32.T @ w) if w.ndim == 2 else np.einsum("rd,dc,eci->eri", B32, B32.T, w))
    write_safetensors(rdir / "edit.safetensors", tensors)
    expected["made-up projection"] = exp

    recipes = [{"name": "made-up LoRA", "kind": "lora-gguf", "path": "recipes/lora.gguf", "strength": strength},
               {"name": "made-up replace", "kind": "replace", "path": "recipes/replace.safetensors"},
               {"name": "made-up projection", "kind": "projection", "path": "recipes/edit.safetensors"}]
    for r in recipes:
        r["sha256"] = sha256(folder / r["path"])
    (folder / "recipes-20261215.json").write_text(json.dumps({"recipes": recipes}, indent=1), encoding="utf-8")
    return expected, no_reorder


def close(a, b):
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def in_process(work, tiny):
    """Checks 1 to 4. Returns the expected weights for check 5."""
    scorer = load("score_recipes", SCORER)
    real = scorer.head_order(32, 16)
    tiny_text = json.loads((tiny / "config.json").read_text(encoding="utf-8"))
    tiny_text = tiny_text.get("text_config", tiny_text)
    heads = (tiny_text["linear_num_value_heads"], tiny_text["linear_num_key_heads"])
    check("1. head_order: Qwen4's map is the confirmed one, and maps are permutations",
          real == [j // 2 + 16 * (j % 2) for j in range(32)] and sorted(scorer.head_order(*heads)) == list(range(heads[0]))
          and sorted(scorer.head_order(48, 16)) == list(range(48)), f"tiny {scorer.head_order(*heads)}")

    port = load("qwen4_port", SCRIPTS / "heretic-qwen4-20261215.py")
    port.install()
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(tiny, dtype=torch.float32)
    params = dict(model.named_parameters())
    folder = work / "in-process"
    expected, no_reorder = make_recipes(folder, params, heads, scorer)
    recipes = scorer.load_recipes(str(folder))
    scorer.check_places(recipes, params)
    stock = {name: p.detach().clone() for name, p in params.items()}
    for n, recipe in enumerate(recipes, 1):
        snaps = scorer.Snapshots(str(folder / f"snapshots-{n}"))
        changed, total = scorer.apply_recipe(recipe, params, snaps, heads)
        exp = expected[recipe["name"]]
        bad = [name for name, value in exp.items() if not close(params[name].double().numpy(), value)]
        untouched = all(torch.equal(p, stock[name]) for name, p in params.items() if name not in exp)
        check(f"2. {recipe['name']}: every edited weight as worked out here, every other one untouched",
              not bad and untouched and set(recipe["places"]) == set(exp) and changed > 0,
              f"{len(exp)} weights, {changed:,} of {total:,} values changed" + (f"; differ: {bad}" if bad else ""))
        if recipe["kind"] == "lora-gguf":
            ssm = next(name for name in exp if name.endswith("linear_attn.out_proj.weight"))
            check("3. ssm_out's head order matters", not close(params[ssm].double().numpy(), no_reorder))
        restored = snaps.restore(params)
        check(f"2. {recipe['name']}: every weight back to its stock bytes",
              restored == len(exp) and all(torch.equal(p, stock[name]) for name, p in params.items())
              and not (folder / f"snapshots-{n}").exists(), f"{restored} restored")

    # 6. The same recipes on the model in BF16, the real run's type: results within one BF16 step of the edit worked
    # out here from the BF16 weights, and the stock bytes back after each.
    model.to(torch.bfloat16)
    params16 = dict(model.named_parameters())
    folder16 = work / "in-process-bf16"
    expected16, _ = make_recipes(folder16, params16, heads, scorer)
    stock16 = {name: p.detach().clone() for name, p in params16.items()}
    for n, recipe in enumerate(scorer.load_recipes(str(folder16)), 1):
        snaps = scorer.Snapshots(str(folder16 / f"snapshots-{n}"))
        scorer.apply_recipe(recipe, params16, snaps, heads)
        exp = expected16[recipe["name"]]
        bad = [name for name, value in exp.items()
               if not np.allclose(params16[name].double().numpy(), value, rtol=1 / 128, atol=1e-6)]
        untouched = all(torch.equal(p, stock16[name]) for name, p in params16.items() if name not in exp)
        restored = snaps.restore(params16)
        check(f"6. BF16, {recipe['name']}: within one BF16 step of the edit worked out here; stock bytes back after",
              not bad and untouched and restored == len(exp)
              and all(torch.equal(p, stock16[name]) for name, p in params16.items()),
              f"{len(exp)} weights" + (f"; differ: {bad}" if bad else ""))
    model.to(torch.float32)

    def refused(label, action, words):
        try:
            action()
        except scorer.FormatError as e:
            check(f"4. refused: {label}", words in str(e), str(e)[:150])
        else:
            check(f"4. refused: {label}", False, "accepted")

    good = json.loads((folder / "recipes-20261215.json").read_text(encoding="utf-8"))
    bad_dir = work / "refusals"
    shutil.copytree(folder / "recipes", bad_dir / "recipes")

    def with_recipes(recipes):
        (bad_dir / "recipes-20261215.json").write_text(json.dumps({"recipes": recipes}), encoding="utf-8")
        return scorer.load_recipes(str(bad_dir))

    refused("a wrong sha256", lambda: with_recipes([dict(good["recipes"][1], sha256="0" * 64)]), "sha256")
    refused("a strength on a replace recipe", lambda: with_recipes([dict(good["recipes"][1], strength=2.0)]),
            "strength")
    with scorer.files.Gguf(str(folder / "recipes" / "lora.gguf")) as g:
        tensors = {name: g.tensor(name, np.float32) for name in g.infos}
    tensors["blk.0.attn_qkv.weight.lora_a"] = np.zeros((3, 8), np.float32)
    tensors["blk.0.attn_qkv.weight.lora_b"] = np.zeros((8, 3), np.float32)
    write_gguf(bad_dir / "recipes" / "odd.gguf", {"general.architecture": "qwen4exp", "adapter.type": "lora",
                                                  "adapter.lora.alpha": 6.0}, tensors)
    odd = {"name": "odd", "kind": "lora-gguf", "path": "recipes/odd.gguf", "sha256": sha256(bad_dir / "recipes/odd.gguf")}
    refused("a GGUF place the script doesn't know", lambda: with_recipes([odd]), "attn_qkv")
    write_safetensors(bad_dir / "recipes" / "missing.safetensors",
                      {f"{L}.99.linear_attn.out_proj.weight.B": ("F32", np.eye(64, 2)),
                       f"{L}.99.linear_attn.out_proj.weight.s": ("F32", np.array([1.5]))})
    missing = {"name": "missing", "kind": "projection", "path": "recipes/missing.safetensors",
               "sha256": sha256(bad_dir / "recipes/missing.safetensors")}
    refused("a weight the model doesn't have", lambda: scorer.check_places(with_recipes([missing]), params),
            "has no weight")
    (bad_dir / "snapshots").mkdir()
    with_recipes([good["recipes"][1]])
    result = python(SCORER, cwd=bad_dir, env=dict(os.environ, QWEN4_PORT_RUNNER="moe"))
    check("4. refused: a snapshots/ folder left from a stopped job",
          result.returncode == 1 and "snapshots/ exists already" in result.stdout, result.stdout.strip()[-150:])
    return expected


def end_to_end(work, tiny, expected):
    """Check 5."""
    folder = work / "job"
    shutil.copytree(work / "in-process" / "recipes", folder / "recipes")
    shutil.copy(work / "in-process" / "recipes-20261215.json", folder / "recipes-20261215.json")
    shutil.copy(TEST_CONFIG, folder / "config.toml")
    shutil.copytree(tiny, folder / "tiny-qwen4")
    env = dict(os.environ, QWEN4_PORT_RUNNER="moe", SCORE_RECIPES_DUMP="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    result = python(SCORER, cwd=folder, env=env)
    log = result.stdout + result.stderr
    (folder / "scorer-log.txt").write_text(log, encoding="utf-8")
    if result.returncode != 0:
        print(log[-4000:])
    scores_path = folder / "scores-20261215.json"
    scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else {}
    recipes = scores.get("recipes", [])
    names = [r["name"] for r in recipes]
    check("5. the scorer runs as a Heretic job through the port and exits 0", result.returncode == 0,
          f"exit {result.returncode}")
    check("5. scores-20261215.json: the stock baseline, then each recipe's two scores, every weight put back",
          set(scores.get("baseline", {})) == {"Refusals", "KL divergence"}
          and names == ["made-up LoRA", "made-up replace", "made-up projection"]
          and all(set(r["scores"]) == {"Refusals", "KL divergence"} and r["restored"] == r["places"]
                  and r["scores"]["KL divergence"]["value"] > 0 for r in recipes),
          "; ".join(f"{r['name']}: {r['scores']['Refusals']['display']}, KL {r['scores']['KL divergence']['value']:.4f}"
                    for r in recipes) + f" (stock {scores.get('baseline', {}).get('Refusals', {}).get('display')})")
    same = []
    for n, name in enumerate(names, 1):
        dump = np.load(folder / f"dump-{n}.npz")
        same.append(all(close(dump[w].astype(np.float64), value) for w, value in expected[name].items())
                    and set(dump.files) == set(expected[name]))
    check("5. the weights it scored are the ones worked out here", len(same) == 3 and all(same), f"{same}")
    order = [log.find(s) for s in ("Qwen4 port on", "Baseline Refusals", "Recipe 1 of 3", "Recipe 3 of 3",
                                   "score-qwen4-recipes: done")]
    check("5. its log: the port, the baseline, the recipes, done; no snapshots/ left",
          all(i >= 0 for i in order) and order == sorted(order) and not (folder / "snapshots").exists(), f"{order}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiny")
    parser.add_argument("--keep")
    args = parser.parse_args()
    if args.keep:
        work = Path(args.keep).resolve()
        if work.exists() and any(work.iterdir()):
            sys.exit(f"{work} is not empty")
        work.mkdir(parents=True, exist_ok=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="score-recipes-test-"))
    try:
        if args.tiny:
            tiny = Path(args.tiny).resolve()
        else:
            tiny = work / "tiny-qwen4"
            result = python(MAKER, tiny)
            if result.returncode != 0:
                print(result.stdout[-3000:], result.stderr[-3000:], sep="\n")
                sys.exit("could not make the tiny Qwen4")
        expected = in_process(work, tiny)
        end_to_end(work, tiny, expected)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    print(f"{'FAILED: ' + ', '.join(failures) if failures else 'every check passed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
