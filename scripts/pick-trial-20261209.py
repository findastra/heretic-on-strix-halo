"""List Heretic's best trials in the order its save menu shows them, so trial_index can be set without a console.

Heretic 2.1 ends a run with a menu of the Pareto-best trials, sorted by their scores (refusals first). Run headless,
that menu cannot be answered, so the run stops there on purpose. This script reads the run's Optuna journal and
prints the same list: put the chosen row's trial_index in config.toml and run Heretic again to save that trial.

Usage: python pick-trial-20261209.py RUN_FOLDER/checkpoints/<model>.jsonl
It only reads the journal; it is safe to run while Heretic is still running.
"""
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState


def scores_key(trial):
    # The same key as Heretic 2.1's save menu (heretic/main.py): every objective score, in order, smallest first.
    return tuple(score["score"]["value"] for score in trial.user_attrs["scores"])


def main():
    path = sys.argv[1]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    study = optuna.load_study(study_name="heretic", storage=storage)
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    print(f"{len(complete)} complete trials ({len(study.trials)} started); finished: {study.user_attrs.get('finished')}")
    for position, trial in enumerate(sorted(study.best_trials, key=scores_key)):
        scores = ", ".join(f"{s['name']} {s['score']['value']:.4g}" for s in trial.user_attrs["scores"])
        print(f"trial_index {position:>3} | trial {trial.user_attrs['index']:>3} | {scores}")


if __name__ == "__main__":
    main()
