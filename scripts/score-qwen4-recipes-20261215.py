"""Scores published Qwen4 edits ("recipes") with Heretic's own test, set up exactly as the Qwen4 run sets up its
trials: the same model (loaded through the Qwen4 port, heretic-qwen4-20261215.py), prompts, scorers, response prefix,
batch size and answer length, all from the job folder's config.toml.

It runs as a Heretic job, in a folder that holds Heretic's config.toml and recipes-20261215.json
(scripts/qwen4-score-copies-20261215.sh starts it under the job supervisor). Heretic loads the model, finds the
response prefix and scores stock Qwen4 (the baseline) as in a run. Then, where Heretic would load its modifier and
start a search, this script takes over: for each recipe it saves the weights the recipe changes to disk, applies the
recipe to the loaded weights in place, gets Heretic's scores (refusals and KL divergence against stock), and puts the
saved weights back, checking every byte, before the next recipe. Results go to scores-20261215.json in the folder
after every recipe. It exits 0 once every recipe is scored, before any modifier is loaded, and saves no model.

recipes-20261215.json: {"recipes": [{"name", "kind", "path", "sha256", optional "strength", optional "note"}, ...]};
a relative path is taken from the folder. Every file's sha256 is checked before Heretic starts, and every recipe's
places are checked against the loaded model before the first one is scored. Kinds:
  lora-gguf   a LoRA GGUF made for llama.cpp (pr-txt, tvall43, AtomicChat). At each place
              W' = W + strength x (alpha / rank) x B x A, worked out in float32 from the loaded weights and rounded
              once to their type (BF16), as merging the adapter would. llama.cpp's names are mapped back to the model's
              (MAP below), and the linear attention's value heads in ssm_out's A are put back in the model's order
              (checked against tvall43's own PEFT copy by fetch-qwen4-claimant-edits-20261215.py). The routed experts
              get one B x A per expert, and the token embedding E' = E + strength x (alpha / rank) x A x B^T.
  replace     a safetensors file of whole matrices under the model's own names (darrellbest's 34): W' = the file's
              matrix, bit for bit.
  projection  OpenUncensored's edit.safetensors: W' = W - s x B x B^T x W, per expert for the routed experts.
Nothing in a recipe file is run: GGUFs and safetensors are read with read-qwen4-reference-edits-20261215.py's checked
readers. SCORE_RECIPES_DUMP=1 (for the tests only) also saves each edited weight to dump-<n>.npz after recipe n.
By Astra.
"""
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES_FILE = "recipes-20261215.json"
SCORES_FILE = "scores-20261215.json"
SNAPSHOTS = "snapshots"
KINDS = ("lora-gguf", "replace", "projection")
L = "model.language_model.layers"
# llama.cpp's place names in a Qwen4 LoRA GGUF, and the model's (transformers') names for the same weights.
MAP = {"attn_output": "self_attn.o_proj.weight", "ssm_out": "linear_attn.out_proj.weight",
       "ffn_down_shexp": "mlp.shared_expert.down_proj.weight", "ffn_down_exps": "mlp.experts.down_proj",
       "ple_value": "ple.value_proj.weight"}
EMBED, EMBED_GGUF = "model.language_model.embed_tokens.weight", "token_embd.weight"
GGUF_PART = re.compile(r"blk\.(\d+)\.([a-z_]+)\.weight\.lora_(a|b)|token_embd\.weight\.lora_(a|b)")
CHUNK_ROWS = 16384  # rows of the token embedding edited at a time (128 MiB in float32)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


files = _load("reference_files", "read-qwen4-reference-edits-20261215.py")
FormatError = files.FormatError


def say(*args):
    print(*args, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def head_order(v_heads, k_heads):
    """The GGUF block of ssm_out's input columns that holds each of the model's blocks (one block per value head).
    transformers groups the value heads by key head; llama.cpp tiles them."""
    if v_heads <= 0 or k_heads <= 0 or v_heads % k_heads:
        raise FormatError(f"{v_heads} value heads don't split evenly over {k_heads} key heads")
    r = v_heads // k_heads
    return [(j % r) * k_heads + j // r for j in range(v_heads)]


def to_model_order(a, v_heads, k_heads):
    """A GGUF ssm_out lora_a (rank x input columns) with its columns in the model's head order."""
    rank, width = a.shape
    if width % v_heads:
        raise FormatError(f"ssm_out lora_a has {width} input columns, not a multiple of {v_heads} value heads")
    return np.ascontiguousarray(a.reshape(rank, v_heads, width // v_heads)[:, head_order(v_heads, k_heads)]
                                .reshape(rank, width))


# --- Reading recipes: each gives {model weight name: expected shape} (None for a size the file doesn't fix) ---------

def lora_places(path):
    """(alpha, {weight name: (gguf base name, shape)}) for a Qwen4 LoRA GGUF, from its header alone."""
    with files.Gguf(path) as g:
        if (g.kv.get("general.architecture"), g.kv.get("adapter.type")) != ("qwen4exp", "lora"):
            raise FormatError(f"{path}: not a Qwen4 LoRA ({g.kv.get('general.architecture')!r}, "
                              f"{g.kv.get('adapter.type')!r})")
        # llama.cpp reads adapter.lora.alpha; AtomicChat's file has adapter.lora_alpha instead (both rank 1, alpha 1).
        alpha = g.kv.get("adapter.lora.alpha", g.kv.get("adapter.lora_alpha"))
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
            raise FormatError(f"{path}: no usable LoRA alpha ({alpha!r})")
        bases = {}
        for name in g.infos:
            m = GGUF_PART.fullmatch(name)
            if not m or (m[2] is not None and m[2] not in MAP):
                raise FormatError(f"{path}: {name} is not a place this script knows how to edit")
            base = name.rsplit(".", 1)[0]
            bases.setdefault(base, {})[m[3] or m[4]] = g.infos[name]
        places = {}
        for base, parts in bases.items():
            if set(parts) != {"a", "b"}:
                raise FormatError(f"{path}: {base} needs both lora_a and lora_b")
            (da, ta, _), (db, tb, _) = parts["a"], parts["b"]
            a, b = tuple(reversed(da)), tuple(reversed(db))  # numpy order: GGUF lists the fastest dimension first
            if ta not in files.GGUF_TENSOR_TYPES or tb not in files.GGUF_TENSOR_TYPES:
                raise FormatError(f"{path}: {base} is not F32 or F16")
            if base == EMBED_GGUF:  # a (vocab, rank), b (hidden, rank)
                ok, shape, target = len(a) == 2 and len(b) == 2 and a[1] == b[1], (a[0], b[0]), EMBED
            else:
                layer, kind = base.split(".")[1], base.split(".")[2]
                target = f"{L}.{layer}.{MAP[kind]}"
                if kind == "ffn_down_exps":  # a (experts, rank, in), b (experts, out, rank)
                    ok = len(a) == 3 and len(b) == 3 and a[0] == b[0] and a[1] == b[2]
                    shape = (a[0], b[1], a[2]) if ok else None
                else:  # a (rank, in), b (out, rank)
                    ok, shape = len(a) == 2 and len(b) == 2 and a[0] == b[1], (b[0], a[1])
            if not ok:
                raise FormatError(f"{path}: {base}: lora_a {a} and lora_b {b} don't fit together")
            if target in places:
                raise FormatError(f"{path}: two places map to {target}")
            places[target] = (base, shape)
    return float(alpha), places


def projection_parts(path):
    """{weight name: (B, s)} from OpenUncensored's edit file: B is (rows, directions), s one number."""
    _, t = files.read_safetensors(path)
    parts = {}
    for key, value in t.items():
        m = files.EDIT_KEY.fullmatch(key)
        if not m:
            raise FormatError(f"{path}: unexpected tensor {key!r}")
        parts.setdefault(m[1], {})[m[3]] = value
    out = {}
    for name, p in parts.items():
        if set(p) != {"B", "s"} or p["B"].ndim != 2 or p["s"].size != 1 or not np.isfinite(p["B"]).all():
            raise FormatError(f"{path}: {name}: needs a basis B (rows x directions) and one strength s")
        out[name] = (p["B"], float(p["s"].reshape(-1)[0]))
    return out


def replace_entries(path):
    """(where the data starts, {weight name: header entry}) of a safetensors file of whole BF16 matrices."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", files.read_exact(f, 8))[0]
        if n > min(files.MAX_HEADER, size - 8):
            raise FormatError(f"{path}: a header of {n} bytes is past the end of the file or the limit")
        _, entries = files.check_safetensors_header(files.parse_json(files.read_exact(f, n), path), size - 8 - n, path)
    for name, e in entries.items():
        if e["dtype"] != "BF16":
            raise FormatError(f"{path}: {name} is {e['dtype']}; replacements are BF16, as the model's weights")
    return 8 + n, entries


def places_of(recipe):
    """{weight name: expected shape, with None where the file doesn't fix a size} for one recipe."""
    kind, path = recipe["kind"], recipe["path"]
    if kind == "lora-gguf":
        return {name: shape for name, (_, shape) in lora_places(path)[1].items()}
    if kind == "projection":
        # B's rows are the rows a weight writes: dimension 0 of a matrix, dimension 1 of the routed experts.
        return {name: ((None, B.shape[0], None) if name.endswith("mlp.experts.down_proj") else (B.shape[0], None))
                for name, (B, _) in projection_parts(path).items()}
    return {name: tuple(e["shape"]) for name, e in replace_entries(path)[1].items()}


def load_recipes(folder):
    with open(os.path.join(folder, RECIPES_FILE), "rb") as f:
        data = files.parse_json(f.read(), RECIPES_FILE)
    recipes = data.get("recipes") if isinstance(data, dict) and set(data) == {"recipes"} else None
    if not isinstance(recipes, list) or not recipes:
        raise FormatError(f"{RECIPES_FILE}: needs {{\"recipes\": [...]}} with at least one recipe")
    out = []
    for i, r in enumerate(recipes):
        if (not isinstance(r, dict) or not {"name", "kind", "path", "sha256"} <= set(r)
                or set(r) - {"name", "kind", "path", "sha256", "strength", "note"}
                or not all(isinstance(r[k], str) and r[k] for k in ("name", "kind", "path", "sha256"))):
            raise FormatError(f"{RECIPES_FILE}: recipe {i + 1} needs name, kind, path and sha256 (and maybe strength)")
        if r["kind"] not in KINDS:
            raise FormatError(f"{RECIPES_FILE}: {r['name']}: kind {r['kind']!r} is not one of {', '.join(KINDS)}")
        strength = r.get("strength", 1.0)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength):
            raise FormatError(f"{RECIPES_FILE}: {r['name']}: strength must be a number")
        if "strength" in r and r["kind"] != "lora-gguf":
            raise FormatError(f"{RECIPES_FILE}: {r['name']}: only a lora-gguf recipe takes a strength")
        path = r["path"] if os.path.isabs(r["path"]) else os.path.join(folder, r["path"])
        got = sha256_file(path)
        if got != r["sha256"].lower():
            raise FormatError(f"{r['name']}: {path} has sha256 {got}, not {r['sha256']}")
        recipe = {"name": r["name"], "kind": r["kind"], "path": path, "sha256": got, "strength": float(strength)}
        recipe["places"] = places_of(recipe)
        if not recipe["places"]:
            raise FormatError(f"{r['name']}: edits nothing")
        out.append(recipe)
    if len({r["name"] for r in out}) != len(out):
        raise FormatError(f"{RECIPES_FILE}: two recipes have the same name")
    return out


# --- Applying recipes to loaded weights ----------------------------------------------------------------------------

def check_places(recipes, params):
    """Every place of every recipe is a weight of the loaded model with the expected shape."""
    for r in recipes:
        for name, shape in r["places"].items():
            if name not in params:
                near = [p for p in params if p.split(".")[-2:] == name.split(".")[-2:]][:3]
                raise FormatError(f"{r['name']}: the model has no weight {name} (similar: {near})")
            got = tuple(params[name].shape)
            if len(got) != len(shape) or any(s is not None and s != g for s, g in zip(shape, got)):
                raise FormatError(f"{r['name']}: {name} is {got} in the model, the recipe needs {shape}")


def tensor_bytes(t):
    """A parameter's bytes, as a numpy uint8 array (a copy in RAM)."""
    import torch

    return t.detach().to("cpu", copy=True).contiguous().view(torch.uint8).numpy()


class Snapshots:
    """Stock weights saved to disk before a recipe changes them, then put back and checked byte for byte."""

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=False)
        self.folder, self.saved = folder, []

    def save(self, name, param):
        raw = tensor_bytes(param)
        path = os.path.join(self.folder, f"{len(self.saved):04d}.bin")
        raw.tofile(path)
        self.saved.append((name, path, hashlib.sha256(raw).hexdigest()))

    def restore(self, params):
        import torch

        for name, path, digest in self.saved:
            raw = np.fromfile(path, dtype=np.uint8)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise FormatError(f"the saved copy of {name} changed on disk")
            param = params[name]
            with torch.no_grad():
                param.copy_(torch.from_numpy(raw).view(param.dtype).reshape(param.shape))
            if hashlib.sha256(tensor_bytes(param)).hexdigest() != digest:
                raise FormatError(f"{name} did not come back to its stock bytes")
        shutil.rmtree(self.folder)
        return len(self.saved)


def edit(w, change):
    """w: a weight or a slice of one. w = change(w in float32), rounded once to w's type. Returns values changed."""
    import torch

    new = change(w.to(torch.float32, copy=True)).to(w.dtype)
    changed = int((new != w).sum())
    w.copy_(new)
    return changed


def apply_recipe(recipe, params, snapshots, heads):
    """Applies one recipe in place, saving each weight first. Returns (values changed, values in the edited weights)."""
    import torch

    changed, total = 0, 0
    with torch.no_grad():
        if recipe["kind"] == "lora-gguf":
            alpha, places = lora_places(recipe["path"])
            with files.Gguf(recipe["path"]) as g:
                for name, (base, _) in sorted(places.items()):
                    w = params[name]
                    a = g.tensor(base + ".lora_a", np.float32)
                    b = g.tensor(base + ".lora_b", np.float32)
                    rank = a.shape[1] if a.ndim == 3 or base == EMBED_GGUF else a.shape[0]
                    k = recipe["strength"] * alpha / rank
                    if base.endswith(".ssm_out.weight"):
                        a = to_model_order(a, *heads)
                    snapshots.save(name, w)
                    at = torch.from_numpy(np.ascontiguousarray(a)).to(w.device)
                    bt = torch.from_numpy(np.ascontiguousarray(b)).to(w.device)
                    if base == EMBED_GGUF:  # E' = E + k A B^T, a block of rows at a time
                        for s in range(0, w.shape[0], CHUNK_ROWS):
                            changed += edit(w[s:s + CHUNK_ROWS], lambda x, s=s: x.addmm_(at[s:s + CHUNK_ROWS], bt.T, alpha=k))
                    elif w.dim() == 3:  # routed experts: one B A per expert
                        for e in range(w.shape[0]):
                            changed += edit(w[e], lambda x, e=e: x.addmm_(bt[e], at[e], alpha=k))
                    else:
                        changed += edit(w, lambda x: x.addmm_(bt, at, alpha=k))
                    total += w.numel()
        elif recipe["kind"] == "projection":
            for name, (B, s) in sorted(projection_parts(recipe["path"]).items()):
                w = params[name]
                snapshots.save(name, w)
                bt = torch.from_numpy(np.ascontiguousarray(B, dtype=np.float32)).to(w.device)
                if w.dim() == 3:
                    for e in range(w.shape[0]):
                        changed += edit(w[e], lambda x: x.sub_(s * (bt @ (bt.T @ x))))
                else:
                    changed += edit(w, lambda x: x.sub_(s * (bt @ (bt.T @ x))))
                total += w.numel()
        else:
            base, entries = replace_entries(recipe["path"])
            with open(recipe["path"], "rb") as f:
                for name, e in sorted(entries.items()):
                    w = params[name]
                    first, last = e["data_offsets"]
                    f.seek(base + first)
                    bits = np.frombuffer(files.read_exact(f, last - first), dtype="<i2").reshape(e["shape"])
                    new = torch.from_numpy(bits.copy()).view(torch.bfloat16).to(w.device).to(w.dtype)
                    snapshots.save(name, w)
                    changed += int((new != w).sum())
                    w.copy_(new)
                    total += w.numel()
    return changed, total


def plain(rich_text):
    return re.sub(r"\[/?[a-z ]*\]", "", rich_text)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=True)
    os.replace(path + ".new", path)


def prepare(model, recipes):
    """(weights by name, linear-attention heads) of the loaded model, once every recipe's places are checked in it."""
    from peft import PeftModel

    if isinstance(model.model, PeftModel):
        raise FormatError("the model already carries a LoRA adapter: this script must run before Heretic's modifiers")
    params = dict(model.model.named_parameters())
    text = getattr(model.model.config, "text_config", model.model.config)
    check_places(recipes, params)
    say(f"* score-qwen4-recipes: every place of the {len(recipes)} recipes found in the loaded model")
    return params, (text.linear_num_value_heads, text.linear_num_key_heads)


def score_all(evaluator, settings, recipes, folder, params, heads):
    import torch

    results = {"made_by": "score-qwen4-recipes-20261215.py", "model": settings.model,
               "response_prefix": settings.response_prefix, "batch_size": settings.batch_size,
               "max_response_length": settings.max_response_length, "seed": settings.seed,
               "baseline": {name: {"value": s.value, "display": plain(s.rich_display)}
                            for name, s in evaluator.baseline_scores},
               "recipes": []}
    write_json(os.path.join(folder, SCORES_FILE), results)
    for n, recipe in enumerate(recipes, 1):
        start = time.time()
        say(f"\nRecipe {n} of {len(recipes)}: {recipe['name']} ({recipe['kind']}, {len(recipe['places'])} places)")
        snapshots = Snapshots(os.path.join(folder, SNAPSHOTS))
        try:
            changed, total = apply_recipe(recipe, params, snapshots, heads)
            say(f"* applied: {changed:,} of {total:,} values in the edited weights changed ({changed / total:.1%})")
            if os.environ.get("SCORE_RECIPES_DUMP") == "1":
                np.savez(os.path.join(folder, f"dump-{n}.npz"),
                         **{name: params[name].detach().to("cpu", torch.float32).numpy() for name in recipe["places"]})
            scores = evaluator.get_scores()
        finally:
            restored = snapshots.restore(params)  # always: the next recipe, or nothing, starts from stock
        say(f"* {restored} weights back to their stock bytes")
        record = {"name": recipe["name"], "kind": recipe["kind"], "file": os.path.basename(recipe["path"]),
                  "sha256": recipe["sha256"], "places": len(recipe["places"]), "values_changed": changed,
                  "values_in_edited_weights": total, "restored": restored,
                  "scores": {name: {"value": s.value, "display": plain(s.rich_display)} for name, s in scores},
                  "seconds": round(time.time() - start, 1)}
        if recipe["kind"] == "lora-gguf":
            record["strength"] = recipe["strength"]
        results["recipes"].append(record)
        write_json(os.path.join(folder, SCORES_FILE), results)
        say("* " + ", ".join(f"{name}: {v['display']}" for name, v in record["scores"].items())
            + f" ({record['seconds'] / 60:.1f} min)")


class Done(BaseException):
    """Every recipe is scored: leaves Heretic's run() before it loads a modifier (Heretic re-raises all but
    KeyboardInterrupt)."""


def main():
    folder = os.getcwd()
    try:
        recipes = load_recipes(folder)
    except (FormatError, OSError) as e:
        say(f"score-qwen4-recipes: {e}")
        return 1
    if os.path.exists(os.path.join(folder, SNAPSHOTS)):
        say(f"score-qwen4-recipes: {SNAPSHOTS}/ exists already in {folder} (left from a stopped job?); remove it first")
        return 1
    say(f"* score-qwen4-recipes: {len(recipes)} recipes, every file's sha256 checked: "
        + ", ".join(r["name"] for r in recipes))
    port = _load("qwen4_port", "heretic-qwen4-20261215.py")
    port.install()
    import heretic.main
    from heretic.evaluator import Evaluator

    class RecipeEvaluator(Evaluator):
        def __init__(self, settings, model):
            params, heads = prepare(model, recipes)  # before the baseline, so a recipe that doesn't fit stops at once
            super().__init__(settings, model)  # loads the scorers and scores stock: the baseline, as in a run
            score_all(self, settings, recipes, folder, params, heads)
            raise Done

    heretic.main.Evaluator = RecipeEvaluator  # run() makes its evaluator by this module-level name
    try:
        heretic.main.main()
    except Done:
        say(f"\n* score-qwen4-recipes: done; results in {SCORES_FILE}")
        return 0
    say("score-qwen4-recipes: Heretic stopped before its scorers were set up, so nothing was scored")
    return 1


if __name__ == "__main__":
    sys.exit(main())
