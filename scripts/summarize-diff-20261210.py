"""Prints a compact, per-layer summary of diff-abliteration-20261210.py's report (numbers only).

Usage: python -I summarize-diff-20261210.py REPORT.json
Columns per edited component: a = alpha (share of the edited direction's component removed; mean over experts for the
fused experts), r1 = rank-one share of the change, sim = |cosine| of the edited direction with the mean direction.

By Astra.
"""
import json
import sys

SHORT = {"linear_attn.out_proj": "deltanet.out", "self_attn.o_proj": "fullattn.o",
         "mlp.shared_expert.down_proj": "shared.down", "mlp.experts.down_proj": "experts.down"}

report = json.load(open(sys.argv[1], encoding="utf-8"))
changed = {k: v for k, v in report["changed_by_component"].items() if v["changed"]}
print("changed:", json.dumps(changed))
print("unchanged components:", sum(1 for v in report["changed_by_component"].values() if not v["changed"]),
      "| only in stock:", len(report["only_in_base"]), "| only in llmfan46:", len(report["only_in_edited"]))
print("directions, pairwise |cos|:", report.get("direction_pairwise_abs_cosine"))
similarity = report.get("direction_similarity_to_mean", {})
layers = {}
for t in report["tensors"]:
    if t.get("changed") and t["component"] in SHORT:
        alpha = t["alpha"]["mean"] if isinstance(t.get("alpha"), dict) else t.get("alpha")
        layers.setdefault(t["layer"], []).append(
            f"{SHORT[t['component']]} a={alpha:.3f} r1={t['rank1']:.3f} sim={similarity.get(t['name'], 0):.3f}"
            + (f" experts={t['experts_changed']}/{t['experts']}" if "experts_changed" in t else ""))
for layer in sorted(layers):
    print(f"L{layer:02d} " + " | ".join(layers[layer]))
for t in report["tensors"]:
    if t.get("changed") and t["layer"] == 22 and t["component"] in SHORT:
        print("L22", SHORT[t["component"]], "column norms", t.get("column_norms"), "row norms", t.get("row_norms"),
              "alpha", t.get("alpha"))
others = [t for t in report["tensors"] if t.get("changed") and t["component"] not in SHORT]
print("other changed tensors:", len(others), [(t["name"], round(t["relative_change"], 6)) for t in others[:8]])
