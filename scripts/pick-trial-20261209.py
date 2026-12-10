"""List Heretic's best trials in the order its save menu shows them, so trial_index can be set without a console.

Heretic 2.1 ends a run with a menu of the Pareto-best trials, sorted by their objective scores (refusals first).
Run headless, that menu cannot be answered, so the run stops there on purpose. This script prints the same list:
put the chosen row's trial_index in config.toml and run Heretic again (through heretic_headless.py, whose fix 5
keeps that answer on the resumed run) to save that trial.

Usage: python pick-trial-20261209.py RUN_FOLDER/checkpoints/<model>.jsonl
It reads a private copy of the journal, so it never writes to the run's files and is safe to use while Heretic
runs. Until the run has finished, the list is provisional: later trials can change the Pareto front.
"""
import os
import shutil
import sys
import tempfile

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState


def objective_names(trials):
    """Heretic's objective names, in its order. Each trial's Optuna values are Heretic's objective scores in that
    order (evaluator.get_objective_values), so every position is matched to the recorded score with that value."""
    names = None
    for trial in trials:
        matches = [{r["name"] for r in trial.user_attrs["scores"] if r["score"]["value"] == value} for value in trial.values]
        names = matches if names is None else [a & b for a, b in zip(names, matches)]
    if not names or any(len(candidates) != 1 for candidates in names):
        sys.exit(f"Cannot tell which recorded scores are the objectives (candidates per objective: {names}).")
    return [next(iter(candidates)) for candidates in names]


def menu_key(trial, names):
    """The key of Heretic 2.1's save menu (heretic/main.py): each objective's first recorded score, in order."""
    first = {}
    for record in trial.user_attrs["scores"]:
        first.setdefault(record["name"], record["score"]["value"])
    missing = [name for name in names if name not in first]
    if missing:
        sys.exit(f"Trial {trial.user_attrs['index']} has no recorded score for {missing}; Heretic's menu would fail on it too.")
    return tuple(first[name] for name in names)


def main():
    path = sys.argv[1]
    if not os.path.isfile(path):
        sys.exit(f"No journal at {path}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with tempfile.TemporaryDirectory() as folder:
        copy = os.path.join(folder, "journal.jsonl")
        shutil.copyfile(path, copy)
        storage = JournalStorage(JournalFileBackend(copy, lock_obj=JournalFileOpenLock(copy)))
        study = optuna.load_study(study_name="heretic", storage=storage)
        complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
        finished = study.user_attrs.get("finished")
        print(f"{len(complete)} complete trials ({len(study.trials)} started); finished: {finished}"
              + ("" if finished else " -> provisional: the list can still change"))
        if not complete:
            return
        names = objective_names(complete)
        for position, trial in enumerate(sorted(study.best_trials, key=lambda t: menu_key(t, names))):
            scores = ", ".join(f"{name} {value:.4g}" for name, value in zip(names, menu_key(trial, names)))
            print(f"trial_index {position:>3} | trial {trial.user_attrs['index']:>3} | {scores}")


if __name__ == "__main__":
    main()
