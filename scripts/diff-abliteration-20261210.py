"""Reverse engineers an abliteration edit by diffing the edited model against its base, tensor by tensor.

Usage: python -I diff-abliteration-20261210.py BASE_DIR EDITED_DIR OUT_JSON [--threads N]

Reads weights only (CPU, read-only, numbers only). For every tensor it reports whether it changed. For each changed
matrix that writes to the residual stream (its first dimension, or the middle one for fused experts, equals
hidden_size) it reports:
  direction   the top left singular vector of the change, i.e. the residual-stream direction that was edited
  rank1       the share of the change's energy in that one direction (1.0 = a pure rank-one edit)
  alpha       how much of that direction's component was removed: alpha = -(r.dW).(r.W) / |r.W|^2,
              so 1.0 removes it fully, 0 leaves it, above 1 overshoots
  norms       how far column and row norms moved (MPOA keeps one of them at 1.000); for fused experts, over every
              column and every row of every expert
and finally how alike the edited directions are: across layers (|cosine| with their sign-aligned mean), and
within each layer, between the parts that layer edited.

It checks the two models first, and the report's "problems" list says what failed:
  - an index names the same tensor twice, names a shard that is missing, or disagrees with what a shard holds
    (then nothing is compared),
  - two of the edited model's names map to the same base name,
  - a tensor's shape or dtype differs between the models,
  - a base tensor is missing from the edited model, other than the multi-token-prediction head (mtp.*), which a
    Hugging Face save leaves out of every saved copy,
  - the edited model has a tensor the base doesn't.
Exit 0 when there are no problems ("ok": true), 1 when there are (the report is still written, with "ok": false),
2 when OUT_JSON already exists: each diff gets a new file, so an old report can never stand in for a new one. The
report and its direction file (OUT_JSON with .pt) are written under temporary names and renamed when complete.

By Astra.
"""
import argparse
import itertools
import json
import os
import re
import sys
import time

import torch
from safetensors import safe_open

ALLOWED_ONLY_IN_BASE = re.compile(r"^mtp\.")  # the MTP head: transformers doesn't load it, so saves leave it out


def no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(f"the index names {repeated[0]} more than once")
    return dict(pairs)


def load_index(folder):
    with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=no_duplicates)["weight_map"]


def check_index(folder, weight_map, label):
    """Problems between an index and the shards it names (each shard must hold exactly the names mapped to it)."""
    problems, by_shard = [], {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, set()).add(name)
    for shard, names in sorted(by_shard.items()):
        path = os.path.join(folder, shard)
        if not os.path.isfile(path):
            problems.append(f"{label}: its index names {shard}, which is missing")
            continue
        with safe_open(path, framework="pt", device="cpu") as f:
            held = set(f.keys())
        if held != names:
            problems.append(f"{label}: {shard} holds {len(held - names)} tensor(s) its index doesn't put there and "
                            f"lacks {len(names - held)} it does")
    return problems


class Shards:
    def __init__(self, folder):
        self.folder, self.handles = folder, {}

    def get(self, shard, name):
        if shard not in self.handles:
            self.handles[shard] = safe_open(os.path.join(self.folder, shard), framework="pt", device="cpu")
        return self.handles[shard].get_tensor(name)


def top_direction(gram):
    values, vectors = torch.linalg.eigh(gram.double())
    values = values.clamp_min(0)
    total = float(values.sum())
    return vectors[:, -1].float(), (float(values[-1]) / total if total > 0 else 0.0), values.flip(0)[:4].sqrt().tolist()


def removal(r, base, delta):
    p = r @ base
    q = r @ delta
    denominator = float((p * p).sum())
    return -float((q * p).sum()) / denominator if denominator > 0 else float("nan")


def norm_drift(base, edited, dim):
    """Edited length over base length for every row or column; ones that are all zero in the base (some experts
    have dead columns) have no ratio and are counted apart, so they can't show as a 0 or a huge ratio."""
    a = base.norm(dim=dim)
    b = edited.norm(dim=dim)
    live = a > 0
    ratio = b[live] / a[live]
    numbers = ({"mean": float(ratio.mean()), "min": float(ratio.min()), "max": float(ratio.max())} if live.any()
               else {"mean": float("nan"), "min": float("nan"), "max": float("nan")})
    numbers["zero_in_base"] = int((~live).sum())
    numbers["nonzero_where_base_zero"] = int(((~live) & (b > 0)).sum())
    return numbers


def component(name):
    for key in ("linear_attn.out_proj", "self_attn.o_proj", "mlp.shared_expert.down_proj", "mlp.experts.down_proj",
                "mlp.experts.gate_up_proj", "embed_tokens", "lm_head"):
        if key in name:
            return key
    return re.sub(r"\.\d+\.", ".N.", name)


def write_atomically(path, write):
    part = path + ".part"
    write(part)
    os.replace(part, path)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("edited")
    parser.add_argument("out")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.out.endswith(".json"):
        print("OUT_JSON must end in .json (the direction file is written beside it, with .pt)", file=sys.stderr)
        sys.exit(2)
    if os.path.exists(args.out):
        print(f"{args.out} already exists: give this diff a new file name", file=sys.stderr)
        sys.exit(2)
    torch.set_num_threads(args.threads)
    with open(os.path.join(args.base, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    text = config.get("text_config") or config
    hidden = text["hidden_size"]

    base_map, edited_map = load_index(args.base), load_index(args.edited)
    report = {"base": os.path.basename(args.base.rstrip("/")), "edited": os.path.basename(args.edited.rstrip("/")),
              "hidden_size": hidden, "num_hidden_layers": text.get("num_hidden_layers"),
              "num_experts": text.get("num_experts"), "moe_intermediate_size": text.get("moe_intermediate_size"),
              "tensors": []}
    problems = check_index(args.base, base_map, "base") + check_index(args.edited, edited_map, "edited")

    def finish():
        report["problems"] = problems
        report["ok"] = not problems
        write_atomically(args.out, lambda p: write_json(p, report))
        if problems:
            print(f"{len(problems)} problem(s):", file=sys.stderr)
            for problem in problems[:20]:
                print("  " + problem, file=sys.stderr)
        sys.exit(1 if problems else 0)

    if problems:
        finish()

    pairs, mapped_from = [], {}
    for name in edited_map:
        mapped = name.replace("model.language_model.visual.", "model.visual.")
        if mapped in mapped_from:
            problems.append(f"{mapped_from[mapped]} and {name} both map to {mapped}")
            continue
        mapped_from[mapped] = name
        if mapped in base_map:
            pairs.append((mapped, name))
    layer_of = lambda n: int(m.group(1)) if (m := re.search(r"\.layers\.(\d+)\.", n)) else -1
    pairs.sort(key=lambda p: (layer_of(p[0]), p[0]))
    only_in_base = sorted(set(base_map) - {p[0] for p in pairs})
    unexpected = [n for n in only_in_base if not ALLOWED_ONLY_IN_BASE.search(n)]
    only_in_edited = sorted(set(mapped_from.values()) - {p[1] for p in pairs})
    report.update(only_in_base=only_in_base, only_in_base_allowed=len(only_in_base) - len(unexpected),
                  only_in_edited=only_in_edited)
    if unexpected:
        problems.append(f"{len(unexpected)} base tensor(s) missing from the edited model, e.g. {unexpected[0]}")
    if only_in_edited:
        problems.append(f"{len(only_in_edited)} edited tensor(s) the base doesn't have, e.g. {only_in_edited[0]}")

    base, edited = Shards(args.base), Shards(args.edited)
    directions = []
    started = time.time()
    for base_name, edited_name in pairs:
        a = base.get(base_map[base_name], base_name)
        b = edited.get(edited_map[edited_name], edited_name)
        entry = {"name": base_name, "component": component(base_name), "layer": layer_of(base_name),
                 "shape": list(a.shape), "dtype": str(a.dtype).replace("torch.", "")}
        if a.shape != b.shape or a.dtype != b.dtype:
            entry.update(changed=True, mismatch=f"{list(b.shape)} {b.dtype}")
            problems.append(f"{base_name}: base {list(a.shape)} {a.dtype}, edited {list(b.shape)} {b.dtype}")
            report["tensors"].append(entry)
            continue
        if torch.equal(a, b):
            entry["changed"] = False
            report["tensors"].append(entry)
            continue
        af, bf = a.float(), b.float()
        d = bf - af
        entry.update(changed=True, share_of_elements_changed=float((d != 0).float().mean()),
                     relative_change=float(d.norm() / af.norm().clamp_min(1e-12)))
        if a.dim() == 2 and a.shape[0] == hidden:
            r, rank1, singular = top_direction(d @ d.T)
            entry.update(rank1=rank1, top_singular_values=singular, alpha=removal(r, af, d),
                         column_norms=norm_drift(af, bf, 0), row_norms=norm_drift(af, bf, 1))
            directions.append((base_name, r))
        elif a.dim() == 3 and a.shape[1] == hidden:
            changed_experts = int((d.flatten(1) != 0).any(dim=1).sum())
            r, rank1, singular = top_direction(torch.einsum("eik,ejk->ij", d, d))
            alphas = torch.tensor([removal(r, af[e], d[e]) for e in range(a.shape[0])])
            # Each expert is a [hidden, k] matrix: its columns are norms over hidden (dim 1), its rows over k (dim 2).
            entry.update(experts_changed=changed_experts, experts=a.shape[0], rank1=rank1,
                         top_singular_values=singular,
                         alpha={"mean": float(alphas.nanmean()), "min": float(alphas.min()),
                                "max": float(alphas.max()), "missing": int(alphas.isnan().sum())},
                         column_norms=norm_drift(af, bf, 1), row_norms=norm_drift(af, bf, 2))
            directions.append((base_name, r))
        report["tensors"].append(entry)
        print(f"{time.time() - started:7.1f}s {base_name} rel {entry['relative_change']:.5f}"
              + (f" rank1 {entry['rank1']:.4f}" if "rank1" in entry else ""), flush=True)

    stack = None
    if directions:
        stack = torch.stack([r for _, r in directions])
        signs = torch.sign(stack @ stack[0])
        signs[signs == 0] = 1
        mean = (stack * signs[:, None]).mean(0)
        mean = mean / mean.norm()
        similarity = (stack @ mean).abs()
        report["direction_similarity_to_mean"] = {name: float(s) for (name, _), s in zip(directions, similarity)}
        pairwise = (stack @ stack.T).abs()
        report["direction_pairwise_abs_cosine"] = {"min": float(pairwise.min()), "mean": float(pairwise.mean())}
        by_layer = {}
        for name, r in directions:
            by_layer.setdefault(layer_of(name), {})[component(name)] = r
        report["same_layer_direction_abs_cosine"] = {
            str(layer): {f"{a}|{b}": float((ra @ rb).abs())
                         for (a, ra), (b, rb) in itertools.combinations(sorted(parts.items()), 2)}
            for layer, parts in sorted(by_layer.items()) if len(parts) > 1}
    counts = {}
    for t in report["tensors"]:
        c = counts.setdefault(t["component"], [0, 0])
        c[0] += 1
        c[1] += bool(t["changed"])
    report["changed_by_component"] = {k: {"tensors": v[0], "changed": v[1]} for k, v in sorted(counts.items())}
    if stack is not None:
        write_atomically(args.out.replace(".json", ".pt"),
                         lambda p: torch.save({"names": [n for n, _ in directions], "directions": stack}, p))
    print("changed by component:")
    for k, v in report["changed_by_component"].items():
        if v["changed"]:
            print(f"  {k}: {v['changed']} of {v['tensors']}")
    print("unchanged components:", sum(1 for v in report["changed_by_component"].values() if not v["changed"]))
    print("only in base:", len(only_in_base), f"({report['only_in_base_allowed']} of them the MTP head)",
          "only in edited:", len(only_in_edited))
    print(f"done in {time.time() - started:.0f}s")
    finish()


if __name__ == "__main__":
    main()
