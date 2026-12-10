"""Adds trials built on llmfan46's published Heretic 1.2 settings (its model card, to two decimals) to a running study.

Usage: python -I enqueue-llmfan46-settings-20261210.py JOURNAL VARIANT [VARIANT ...]

VARIANT is one of (first a 2 x 2 experiment: the direction's scope, crossed with the curves' shape; then a 2 x 2
around "flat", the best of those: attn.o_proj flat too, crossed with the longest reach Heretic allows):
  card                  the card's 13 settings: one global direction (direction_index 19.93) and its three curves
  card-per-layer        the same curves, with each layer's own direction
  flat                  one global direction; attn.out_proj and mlp.down_proj held at their peak weight on every layer
                        the card's curve reaches (min_weight = max_weight); attn.o_proj as on the card
  flat-per-layer        the flat curves with each layer's own direction
  flat-all              "flat", with attn.o_proj held at its peak weight too
  flat-reach            "flat", with every component reaching as far as Heretic allows (min_weight_distance = 23.4,
                        0.6 x the last layer's index): the routed and shared experts from layer 5, not 10
  flat-all-reach        both
Any variant with a global direction also takes "@" and a layer for the direction, for a sweep: flat@23.5 is "flat"
with direction_index 23.5 (Heretic's range on this model: 15.6 to 35.1).

The running Heretic process runs waiting trials next, in the order added, with its own refusal directions, on its own
test. It uses Heretic's own lock on the journal file, so the two processes never write at the same time. A variant whose
settings are already waiting is not added twice.

By Astra.
"""
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

CARD = {  # component: (max_weight, max_weight_position, min_weight, min_weight_distance), as the card prints them
    "attn.o_proj": (1.47, 24.35, 0.07, 22.58),
    "attn.out_proj": (1.49, 23.45, 1.08, 16.54),
    "mlp.down_proj": (1.46, 28.05, 1.27, 18.79),
}
FLAT = ("attn.out_proj", "mlp.down_proj")  # held at their peak weight in the "flat" variants
LONGEST_REACH = 23.4  # Heretic's upper bound for min_weight_distance on this model: 0.6 x 39
VARIANTS = ("card", "card-per-layer", "flat", "flat-per-layer", "flat-all", "flat-reach", "flat-all-reach")


def settings(variant):
    variant, _, layer = variant.partition("@")
    params = {"direction_scope": "per layer" if variant.endswith("per-layer") else "global",
              "direction_index": float(layer) if layer else 19.93}
    for component, (top, position, bottom, distance) in CARD.items():
        if variant.startswith("flat-all") or (variant.startswith("flat") and component in FLAT):
            bottom = top
        if variant.endswith("reach"):
            distance = LONGEST_REACH
        params[f"{component}.max_weight"] = top
        params[f"{component}.max_weight_position"] = position
        params[f"{component}.min_weight"] = bottom / top  # Heretic samples min_weight as a fraction of max_weight
        params[f"{component}.min_weight_distance"] = distance
    return params


def main():
    variants = sys.argv[2:]
    def valid(v):
        name, at, layer = v.partition("@")
        if name not in VARIANTS or (at and name.endswith("per-layer")):
            return False
        try:
            return not at or 15.6 <= float(layer) <= 35.1
        except ValueError:
            return False

    if len(sys.argv) < 3 or not all(valid(v) for v in variants):
        sys.exit(__doc__)
    path = sys.argv[1]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    study = optuna.load_study(study_name="heretic", storage=storage)
    for variant in variants:
        params = settings(variant)
        waiting = [t for t in study.trials if t.state == TrialState.WAITING]
        if any(t.system_attrs.get("fixed_params") == params for t in waiting):
            print(f"{variant}: already waiting, not added")
            continue
        study.enqueue_trial(params)
        print(f"{variant}: added as trial number {len(study.trials) - 1}")
    states = [t.state.name for t in study.trials]
    print(f"{states.count('COMPLETE')} complete, {states.count('RUNNING')} running, {states.count('WAITING')} waiting")


if __name__ == "__main__":
    main()
