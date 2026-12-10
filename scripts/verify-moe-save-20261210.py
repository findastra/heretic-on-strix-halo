"""Checks that a saved trial of the MoE experiments carries its routed-expert edit, layer by layer.

Usage: python -I verify-moe-save-20261210.py DIFF_JSON JOURNAL TRIAL_INDEX

DIFF_JSON   what scripts/diff-abliteration-20261210.py wrote for the stock model against the saved one
JOURNAL     the run's checkpoints/<model>.jsonl (read from a copy, so it is safe while Heretic runs)
TRIAL_INDEX the saved trial's number (Heretic's "Running trial N"), as the scoreboard prints it

During a trial the routed experts are edited by forward hooks; only the save writes the edit into their fused
tensors. With the trial's own mlp.down_proj curve this checks, for every layer, that the routed experts changed
exactly where the curve reaches, that each layer removed the share the curve gives (alpha, as the diff measures
it, equals the weight for plain directional ablation), and that every expert in a changed layer changed.

BF16 keeps 2 to 3 significant digits, so the saved weights hold only part of a small edit: an element changes
only when its edit is at least half the step between BF16 numbers at that element's size. Where the curve's weight
is under SMALL, a layer is reported as "partial" (alpha between 0 and the weight) instead of failing; the
saved model's own refusals and KL, measured after the save, are what count.

By Astra.
"""
import json
import os
import shutil
import sys
import tempfile

import optuna
from optuna.storages.journal import JournalFileBackend, JournalStorage

SMALL = 0.3  # below this weight BF16 rounding can drop a visible share of the edit (see above)


def trial_parameters(journal, index):
    folder = tempfile.mkdtemp()
    try:
        copy = os.path.join(folder, "journal.jsonl")
        shutil.copyfile(journal, copy)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = JournalStorage(JournalFileBackend(copy))
        study = optuna.load_study(study_name=storage.get_all_studies()[0].study_name, storage=storage)
        trial = next(t for t in study.trials if t.user_attrs.get("index") == index)
        return trial.user_attrs["parameters"]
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


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        diff = json.load(f)
    parameters = trial_parameters(sys.argv[2], int(sys.argv[3]))
    curve = curve_of(parameters, "mlp.down_proj")
    print("trial", sys.argv[3], "mlp.down_proj curve:", {k: round(v, 4) for k, v in curve.items()})
    routed = {t["layer"]: t for t in diff["tensors"] if t["name"].endswith("mlp.experts.down_proj")}
    failures = 0
    print(f"{'layer':>5} {'curve w':>8} {'alpha mean':>10} {'min':>7} {'max':>7} {'experts':>8}  verdict")
    for layer in sorted(routed):
        t, w = routed[layer], weight(curve, layer)
        if w is None:
            ok = not t["changed"]
            print(f"{layer:>5} {'-':>8} {'-':>10} {'':>7} {'':>7} {'':>8}  {'unchanged, as it should' if ok else 'CHANGED outside the curve'}")
        else:
            a = t.get("alpha") or {}
            exact = (t["changed"] and t.get("experts_changed") == t.get("experts")
                     and abs(a.get("mean", 0) - w) <= 0.02 * max(1.0, abs(w))
                     and abs(a.get("min", 0) - w) <= 0.05 * max(1.0, abs(w))
                     and abs(a.get("max", 0) - w) <= 0.05 * max(1.0, abs(w)))
            partial = (not exact and abs(w) < SMALL
                       and (not t["changed"] or -0.02 <= a.get("mean", 0) * (1 if w > 0 else -1) <= abs(w) + 0.02))
            ok = exact or partial
            print(f"{layer:>5} {w:>8.4f} {a.get('mean', float('nan')):>10.4f} {a.get('min', float('nan')):>7.4f} "
                  f"{a.get('max', float('nan')):>7.4f} {t.get('experts_changed', 0):>4}/{t.get('experts', 0):<3}  "
                  f"{'ok' if exact else 'partial (small edit, BF16)' if partial else 'WRONG'}")
        failures += not ok
    print("all routed-expert layers match the trial's curve" if failures == 0 else f"{failures} layer(s) do not match")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
