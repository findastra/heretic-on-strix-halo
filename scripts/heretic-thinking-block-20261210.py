#!/usr/bin/env python3
"""Run heretic-moe-experiments-20261210.py (Heretic 2.1.0 headless, with its two MoE changes) with two more changes,
for one question: is llmfan46's Heretic 1.2 copy of Qwen3.6-35B-A3B cleaner than our runs at the same refusals (KL
0.0423 at 15 refused on our test, against about 0.054 for ours) because Heretic 1.2 read the refusal direction
inside the thinking block?

Where the direction is read. Qwen3.6's chat template ends every prompt with "<think>\n", which opens the thinking
block. Heretic 2.1.0 checks for that (main.py, "Checking chat template for a closed Chain-of-Thought block") and adds
a response prefix, "</think>\n\n", to every prompt. So the residuals it works out the refusal direction from, the
answers it counts refusals in and the first-token probabilities its KL divergence compares all come from after the
thinking block, where the answer starts. Heretic 1.2 had no such check, so on this model all three came from inside
the thinking block (reports/llmfan46-reverse-engineered-20261210.md).

C. The direction read inside the thinking block. While the abliteration modifier works out its refusal directions
   (Abliteration.init: the mean residuals of the good prompts and of the bad prompts), the response prefix is set
   aside, so each residual is read at the prompt's last token, the "\n" after "<think>", as Heretic 1.2 read it on
   this model. The prefix is back before anything else runs, so refusals and KL divergence are measured exactly as
   in the MoE run, after the thinking block, and the scores compare directly with its trials and with llmfan46's
   copy on our test. With "read_direction": "answer" this change stays off: the control, Heretic 2.1.0's reading.

D. Fixed trials. The run evaluates exactly the trials listed in its folder's fixed-trials-20261210.json, in that
   order, added with Optuna's own enqueue_trial just before the optimization starts, instead of trials the
   optimizer picks. n_trials in config.toml must equal their number (checked before the model loads). A continued
   run (after a crash) adds only the fixed trials its study has not completed and has not got waiting.

fixed-trials-20261210.json, beside config.toml:
  {"read_direction": "thinking" or "answer",
   "trials": [{"label": "trial47", "params": {"direction_scope": "global", "direction_index": 19.93, ...}}, ...]}
The params are Optuna's, as a Heretic checkpoint stores them (each min_weight is a fraction of its max_weight), so
a trial copied from a checkpoint runs with exactly its settings. Each trial's label is kept in its user_attrs
("fixed_trial"). Other keys in the file are notes and are ignored.

Usage: python heretic-thinking-block-20261210.py [heretic arguments...]   (from the folder holding config.toml and
fixed-trials-20261210.json; start-heretic-job-20261210.sh takes this file as its WRAPPER)

By Astra.
"""
import functools
import importlib.util
import json
import pathlib
import sys
import tomllib

FIXED_TRIALS = "fixed-trials-20261210.json"
READINGS = ("thinking", "answer")

_spec = importlib.util.spec_from_file_location(
    "heretic_moe_experiments", pathlib.Path(__file__).resolve().parent / "heretic-moe-experiments-20261210.py"
)
moe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(moe)
headless = moe.headless

_INSTALLED = False


def load_fixed_trials(folder="."):
    """FOLDER's fixed-trials-20261210.json, checked: (where the direction is read, [(label, params), ...])."""
    path = pathlib.Path(folder) / FIXED_TRIALS
    if not path.is_file():
        raise SystemExit(f"no {FIXED_TRIALS} in {pathlib.Path(folder).resolve()}: this wrapper runs only fixed trials")
    data = json.loads(path.read_text(encoding="utf-8"))
    reading = data.get("read_direction") if isinstance(data, dict) else None
    if reading not in READINGS:
        raise SystemExit(f'{FIXED_TRIALS}: read_direction must be "thinking" or "answer", not {reading!r}')
    trials = data.get("trials")
    if not isinstance(trials, list) or not trials:
        raise SystemExit(f"{FIXED_TRIALS}: trials must be a list of at least one trial")
    fixed = []
    for number, trial in enumerate(trials):
        label = trial.get("label") if isinstance(trial, dict) else None
        params = trial.get("params") if isinstance(trial, dict) else None
        if not isinstance(label, str) or not label or not isinstance(params, dict) or not params:
            raise SystemExit(f"{FIXED_TRIALS}: trial {number} needs a label and its params")
        if any(label == other for other, _ in fixed):
            raise SystemExit(f"{FIXED_TRIALS}: two trials have the label {label!r}")
        fixed.append((label, params))
    return reading, fixed


def check_trial_count(fixed, folder="."):
    """n_trials in FOLDER/config.toml must equal the number of fixed trials: no trial the optimizer picks, none left out."""
    with open(pathlib.Path(folder) / "config.toml", "rb") as file:
        n_trials = tomllib.load(file).get("n_trials")
    if n_trials != len(fixed):
        raise SystemExit(f"config.toml has n_trials = {n_trials}, but {FIXED_TRIALS} lists {len(fixed)} trials")


def directions_inside_thinking_block(init):
    """Change C: the abliteration modifier's init, run with the response prefix set aside."""

    @functools.wraps(init)
    def wrapped(self, ctx):
        settings = ctx.get_model().settings
        prefix = settings.response_prefix
        if not prefix:
            # Without a prefix the residuals are read where Heretic 2.1.0 reads them anyway: the run would only
            # repeat the control, so it stops here rather than report that as the test.
            raise RuntimeError(f"no response prefix to set aside ({prefix!r}): this model's prompts do not end "
                               "inside an open thinking block")
        headless._note_once(f"refusal directions read inside the thinking block: response prefix {prefix!r} set "
                            "aside while they are worked out")
        settings.response_prefix = ""
        try:
            return init(self, ctx)
        finally:
            settings.response_prefix = prefix
            headless._note_once(f"response prefix {prefix!r} back: refusals and KL divergence measured as before")

    return wrapped


def run_fixed_trials(optimize, fixed):
    """Change D: Study.optimize that first enqueues the fixed trials it still needs, then runs just those."""
    from optuna.trial import TrialState

    @functools.wraps(optimize)
    def wrapped(self, func, n_trials=None, **kwargs):
        complete = [trial.params for trial in self.trials if trial.state == TrialState.COMPLETE]
        waiting = [trial.system_attrs.get("fixed_params") for trial in self.trials
                   if trial.state == TrialState.WAITING]
        todo = []
        for label, params in fixed:
            if params in complete:
                headless._note_once(f"fixed trial {label}: already complete in this study")
                continue
            if params not in waiting:
                self.enqueue_trial(params, user_attrs={"fixed_trial": label})
            todo.append(label)
        headless._note_once(f"fixed trials to run, in this order: {', '.join(todo) or 'none'}")
        # Heretic asks for n_trials minus the trials already in the study; only the fixed ones run here.
        return optimize(self, func, n_trials=len(todo), **kwargs)

    return wrapped


def install(folder="."):
    """heretic-moe-experiments-20261210.py's changes (with heretic_headless.py's fixes), then change C (unless the
    folder's fixed trials read the direction after the thinking block) and change D. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    reading, fixed = load_fixed_trials(folder)
    check_trial_count(fixed, folder)
    moe.install()
    import optuna
    from heretic.modifiers.abliteration import Abliteration

    if reading == "thinking":
        Abliteration.init = directions_inside_thinking_block(Abliteration.init)
    else:
        headless._note_once("refusal directions read after the thinking block, as Heretic 2.1.0 reads them (control)")
    optuna.study.Study.optimize = run_fixed_trials(optuna.study.Study.optimize, fixed)
    headless._note_once(f"{len(fixed)} fixed trial(s) from {FIXED_TRIALS}: {', '.join(label for label, _ in fixed)}")
    _INSTALLED = True


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
