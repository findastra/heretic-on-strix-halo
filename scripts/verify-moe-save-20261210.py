"""Checks that a saved trial of the MoE experiments carries its routed-expert edit, layer by layer.

Usage: python -I verify-moe-save-20261210.py DIFF_JSON JOURNAL TRIAL [--base NAME] [--edited NAME]

DIFF_JSON   what scripts/diff-abliteration-20261210.py wrote for the stock model against the saved one
JOURNAL     the run's checkpoints/<model>.jsonl (read from a copy, so it is safe while Heretic runs)
TRIAL       the saved trial's number (Heretic's "Running trial N"), as the scoreboard prints it
--base, --edited  the model folders' names the report must name (where the report came from)

First the report itself; exit 2 when any of this fails, before any layer is judged:
  - the diff passed its own checks ("ok": every index matches its shards, no name collides, no shape or dtype
    differs, nothing is missing but the MTP head),
  - it compares the --base and --edited models, when they are given,
  - the model has LAYERS layers and EXPERTS routed experts, and the report has exactly one routed-expert tensor
    (mlp.experts.down_proj) for each layer 0 to LAYERS - 1, each [EXPERTS, hidden_size, moe_intermediate_size] in
    bfloat16,
  - the journal has the trial, finished.

Then each layer against the trial's own mlp.down_proj curve (during a trial the routed experts are edited by
forward hooks; only the save writes the edit into their fused tensors); exit 1 when one fails:
  - outside the curve: unchanged,
  - inside it: every expert changed, the removed share (alpha, as the diff measures it, which equals the weight for
    plain directional ablation) measured for every expert and equal to the curve's weight,
  - and, where the weight is at least SMALL, the change is one direction (rank1 at least RANK1: nothing else
    changed) and that direction is the one this layer's other edited parts moved along (|cosine| at least COSINE
    with the shared expert's or the attention's change; two unrelated directions in 2,048 dimensions are near 0.02).

BF16 keeps 2 to 3 significant digits, so the saved weights hold only part of a small edit: an element changes
only when its edit is at least half the step between BF16 numbers at that element's size. Where the curve's weight
is under SMALL, a layer that passes the structure checks is reported as "partial" (alpha measured, between 0 and
the weight) instead of failing; the saved model's own refusals and KL, measured after the save, are what count.

Thresholds: trial 74's save (2026-12-10) had rank1 0.9973 to 0.9980 and a best same-layer |cosine| of 0.88 to 0.99
at weights 1.37 to 1.49; RANK1 and COSINE leave room below those. The other parts were edited by MPOA, whose norm
preservation turns their change a little away from the plain direction, so their cosine with the routed experts'
change is high but not 1.

By Astra.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import optuna
from optuna.storages.journal import JournalFileBackend, JournalStorage
from optuna.trial import TrialState

SMALL = 0.3  # below this weight BF16 rounding can drop a visible share of the edit (see above)
RANK1 = 0.95
COSINE = 0.80
LAYERS = 40
EXPERTS = 256
DTYPE = "bfloat16"
ROUTED = "mlp.experts.down_proj"


def refuse(message):
    print("report check failed:", message)
    sys.exit(2)


def trial_parameters(journal, index):
    folder = tempfile.mkdtemp()
    try:
        copy = os.path.join(folder, "journal.jsonl")
        shutil.copyfile(journal, copy)
        with open(copy, "rb+") as f:  # whole records only: Heretic may be writing the last one
            f.truncate(f.read().rfind(b"\n") + 1)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = JournalStorage(JournalFileBackend(copy))
        studies = storage.get_all_studies()
        if len(studies) != 1:
            refuse(f"the journal holds {len(studies)} studies, not 1")
        study = optuna.load_study(study_name=studies[0].study_name, storage=storage)
        found = [t for t in study.trials if t.user_attrs.get("index") == index]
        if len(found) != 1 or found[0].state != TrialState.COMPLETE or "parameters" not in found[0].user_attrs:
            refuse(f"the journal has no single finished trial {index} with its parameters")
        return found[0].user_attrs["parameters"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def curve_of(parameters, component):
    """The component's four curve numbers, from either a nested or a flattened parameters record."""
    keys = ("max_weight", "max_weight_position", "min_weight", "min_weight_distance")
    nested = (parameters.get("weight_distributions") or {}).get(component) or parameters.get(component)
    if isinstance(nested, dict):
        return {k: float(nested[k]) for k in keys}
    return {k: float(parameters[f"{component}.{k}"]) for k in keys}


def weight(curve, layer):
    """Heretic's weight for a layer: None where the curve doesn't reach (or the weight is 0)."""
    distance = abs(layer - curve["max_weight_position"])
    if distance > curve["min_weight_distance"]:
        return None
    w = curve["max_weight"] + (distance / curve["min_weight_distance"]) * (curve["min_weight"] - curve["max_weight"])
    return None if w == 0 else w


def check_report(diff, args):
    """The structure checks; returns the routed-expert entries by layer."""
    if "ok" not in diff:
        refuse("the report predates the diff's own checks: run diff-abliteration-20261210.py again")
    if diff["ok"] is not True or diff.get("problems"):
        refuse(f"the diff found problems: {(diff.get('problems') or ['?'])[0]}")
    for flag, key in ((args.base, "base"), (args.edited, "edited")):
        if flag is not None and diff.get(key) != flag:
            refuse(f"the report's {key} model is {diff.get(key)!r}, not {flag!r}")
    if diff.get("num_hidden_layers") != LAYERS or diff.get("num_experts") != EXPERTS:
        refuse(f"the model has {diff.get('num_hidden_layers')} layers and {diff.get('num_experts')} experts, "
               f"not {LAYERS} and {EXPERTS}")
    if any("mismatch" in t for t in diff["tensors"]):
        refuse("the report has shape or dtype mismatches")
    routed = [t for t in diff["tensors"] if t["name"].endswith(ROUTED)]
    names = [t["name"] for t in routed]
    if len(set(names)) != len(names):
        refuse("a routed-expert tensor appears twice")
    by_layer = {}
    for t in routed:
        if t["layer"] in by_layer:
            refuse(f"layer {t['layer']} has two routed-expert tensors")
        by_layer[t["layer"]] = t
    if sorted(by_layer) != list(range(LAYERS)):
        missing = sorted(set(range(LAYERS)) - set(by_layer))
        refuse(f"routed-expert tensors for layers {missing[:5] or sorted(by_layer)[:5]}... are missing or extra")
    shape = [EXPERTS, diff["hidden_size"], diff.get("moe_intermediate_size")]
    for layer, t in by_layer.items():
        if t["shape"] != shape or t["dtype"] != DTYPE:
            refuse(f"layer {layer}: {t['shape']} {t['dtype']}, not {shape} {DTYPE}")
        if t["changed"] and t.get("experts") != EXPERTS:
            refuse(f"layer {layer}: the report counts {t.get('experts')} experts, not {EXPERTS}")
    return by_layer


def best_cosine(diff, layer):
    """The routed experts' change against this layer's other edited parts: the highest |cosine|, or None."""
    pairs = (diff.get("same_layer_direction_abs_cosine") or {}).get(str(layer)) or {}
    values = [v for k, v in pairs.items() if ROUTED in k.split("|")]
    return max(values) if values else None


def number(value):
    return "-" if value is None else f"{value:.4f}"


def alpha_of(t):
    a = t.get("alpha")
    if not isinstance(a, dict) or a.get("missing", 0) or not all(
            isinstance(a.get(k), (int, float)) and math.isfinite(a[k]) for k in ("mean", "min", "max")):
        return None
    return a


def main():
    parser = argparse.ArgumentParser(description="Check that a saved trial carries its routed-expert edit.")
    parser.add_argument("diff_json")
    parser.add_argument("journal")
    parser.add_argument("trial", type=int)
    parser.add_argument("--base")
    parser.add_argument("--edited")
    args = parser.parse_args()
    with open(args.diff_json, encoding="utf-8") as f:
        diff = json.load(f)
    routed = check_report(diff, args)
    parameters = trial_parameters(args.journal, args.trial)
    curve = curve_of(parameters, "mlp.down_proj")
    print("report: ok;", diff["base"], "against", diff["edited"])
    print("trial", args.trial, "mlp.down_proj curve:", {k: round(v, 4) for k, v in curve.items()})
    failures = 0
    print(f"{'layer':>5} {'curve w':>8} {'alpha mean':>10} {'min':>7} {'max':>7} {'experts':>8} {'rank1':>6} "
          f"{'cosine':>6}  verdict")
    for layer in range(LAYERS):
        t, w = routed[layer], weight(curve, layer)
        if w is None:
            ok = not t["changed"]
            verdict = "unchanged, as it should" if ok else "CHANGED outside the curve"
            print(f"{layer:>5} {'-':>8} {'-':>10} {'':>7} {'':>7} {'':>8} {'':>6} {'':>6}  {verdict}")
            failures += not ok
            continue
        a, cosine, rank1 = alpha_of(t), best_cosine(diff, layer), t.get("rank1")
        large = abs(w) >= SMALL
        tolerance = max(1.0, abs(w))
        if t["changed"] and a is None:
            ok, verdict = False, "WRONG: alpha not measured for every expert"
        elif t["changed"] and large and (rank1 is None or rank1 < RANK1):  # first: without one direction,
            ok, verdict = False, f"WRONG: more than one direction changed (rank1 {number(rank1)})"  # alpha means little
        elif t["changed"] and large and (cosine is None or cosine < COSINE):
            ok, verdict = False, f"WRONG: not the direction the layer's other parts moved along (|cosine| {number(cosine)})"
        elif (t["changed"] and t.get("experts_changed") == EXPERTS and abs(a["mean"] - w) <= 0.02 * tolerance
              and abs(a["min"] - w) <= 0.05 * tolerance and abs(a["max"] - w) <= 0.05 * tolerance):
            ok, verdict = True, "ok"
        elif not large and (not t["changed"] or -0.02 <= a["mean"] * (1 if w > 0 else -1) <= abs(w) + 0.02):
            ok, verdict = True, "partial (small edit, BF16)"
        elif not t["changed"]:
            ok, verdict = False, "WRONG: unchanged inside the curve"
        elif t.get("experts_changed") != EXPERTS:
            ok, verdict = False, f"WRONG: {t.get('experts_changed')} of {EXPERTS} experts changed"
        else:
            ok, verdict = False, "WRONG: alpha is not the curve's weight"
        shown = a or {}
        print(f"{layer:>5} {w:>8.4f} {shown.get('mean', float('nan')):>10.4f} {shown.get('min', float('nan')):>7.4f} "
              f"{shown.get('max', float('nan')):>7.4f} {t.get('experts_changed', 0):>4}/{t.get('experts', 0):<3} "
              f"{number(rank1):>6} {number(cosine):>6}  {verdict}")
        failures += not ok
    print("all routed-expert layers match the trial's curve" if failures == 0 else f"{failures} layer(s) do not match")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
