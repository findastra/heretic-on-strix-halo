"""List Heretic's best trials in the order its save menu shows them, so trial_index can be set without a console.

Heretic 2.1 ends a run with a menu of the Pareto-best trials, sorted by their objective scores (refusals first).
Run headless, that menu cannot be answered, so the run stops there on purpose. This script prints the same list:
put the chosen row's trial_index in config.toml and run Heretic again (through heretic_headless.py, whose fix 5
keeps that answer on the continued run) to save that trial.

Usage: python pick-trial-20261209.py RUN_FOLDER/checkpoints/<model>.jsonl
It reads a private copy of the journal, so it never writes to the run's files and is safe to use while Heretic
runs; a last record still being written is left out of the copy. Until the run has finished, the list is
provisional: later trials can change the Pareto front.
"""
import json
import os
import shutil
import sys
import tempfile

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState


def objective_names(study, trials):
    """Heretic's objective names, in its order: the scorers configured with an optimization direction (the
    "scorers" setting stored in the study), named as in each trial's score records, which Heretic writes in that
    same configured order (evaluator.get_paired_score_records). As a check, each trial's Optuna values must be
    those records' values, in that order (evaluator.get_objective_values); anything else stops the script."""
    try:
        settings = json.loads(study.user_attrs.get("settings") or "{}")
    except (TypeError, ValueError):  # not JSON text
        settings = None
    scorers = settings.get("scorers") if isinstance(settings, dict) else None
    if not isinstance(scorers, list) or not all(isinstance(s, dict) and "optimization" in s for s in scorers):
        sys.exit("The checkpoint has no scorer settings, so the order of Heretic's objectives cannot be told.")
    positions = [i for i, scorer in enumerate(scorers) if scorer["optimization"] != "none"]
    names = None
    for trial in trials:
        records = trial.user_attrs["scores"]
        if len(records) != len(scorers):
            sys.exit(f"Trial {trial.user_attrs['index']} has {len(records)} score records for {len(scorers)} scorers.")
        trial_names = [records[i]["name"] for i in positions]
        names = trial_names if names is None else names
        values = tuple(records[i]["score"]["value"] for i in positions)
        if trial_names != names or values != tuple(trial.values):
            sys.exit(f"Trial {trial.user_attrs['index']}: score records {trial_names} {values} do not match the "
                     f"objectives {names} {tuple(trial.values)}.")
    return names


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
        with open(copy, "rb+") as journal:  # keep whole records only: Heretic may be writing the last one
            journal.truncate(journal.read().rfind(b"\n") + 1)
        storage = JournalStorage(JournalFileBackend(copy, lock_obj=JournalFileOpenLock(copy)))
        study = optuna.load_study(study_name="heretic", storage=storage)
        complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
        finished = study.user_attrs.get("finished")
        print(f"{len(complete)} complete trials ({len(study.trials)} started); finished: {finished}"
              + ("" if finished else " -> provisional: the list can still change"))
        if not complete:
            return
        names = objective_names(study, complete)
        for position, trial in enumerate(sorted(study.best_trials, key=lambda t: menu_key(t, names))):
            scores = ", ".join(f"{name} {value:.4g}" for name, value in zip(names, menu_key(trial, names)))
            print(f"trial_index {position:>3} | trial {trial.user_attrs['index']:>3} | {scores}")


if __name__ == "__main__":
    main()
