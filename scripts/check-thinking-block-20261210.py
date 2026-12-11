#!/usr/bin/env python3
"""Checks heretic-thinking-block-20261210.py on the CPU, without a GPU or Heretic's model:

1. The fixed-trials files: both of the thinking-block test's load, with trial 47's 14 settings exactly as the MoE
   run's checkpoint has them and their two readings; a missing file, an unknown reading, no trials, a trial without
   settings and two trials with one label are refused, and so is a config.toml whose n_trials is not the number of
   fixed trials.
2. Change C on Heretic 2.1.0's own Abliteration.init, with a stand-in model that records the response prefix each
   residual mean is taken with: with the change, both means (good prompts, bad prompts) are taken with no prefix and
   the prefix is back afterwards, also when init fails; without the change, both are taken with the prefix; with no
   prefix to set aside, the change stops instead of quietly repeating the control.
3. Change D on a temporary Optuna study: the fixed trials run in order, with exactly their settings and labels, and
   nothing else runs, whatever n_trials Heretic asks for; run again, nothing runs; a fixed trial that failed runs again.
4. install() on a folder holding the thinking-block test's files wraps Abliteration.init and Study.optimize.
5. With --model FOLDER, the model's chat template (its tokenizer only, on the CPU): a templated prompt ends
   "<think>", "\\n", where the thinking reading takes its residual, and with Heretic 2.1.0's prefix "</think>\\n\\n" it
   ends "</think>", "\\n\\n", where the answer reading takes it.

Prints one line per check and exits 1 if any fails.
Usage: python -I check-thinking-block-20261210.py [--model FOLDER]   (in the venv Heretic is installed in)

By Astra.
"""
import argparse
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import types
import warnings

import torch

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = HERE.parent / "configs"
PREFIX = "</think>\n\n"  # what Heretic 2.1.0 found for Qwen3.6-35B-A3B in the MoE run
TRIAL47 = {  # Optuna trial number 46 of wisp-mpoa-moe-20261210, as its checkpoint stores it
    "attn.o_proj.max_weight": 1.47,
    "attn.o_proj.max_weight_position": 24.35,
    "attn.o_proj.min_weight": 0.04761904761904762,
    "attn.o_proj.min_weight_distance": 22.58,
    "attn.out_proj.max_weight": 1.49,
    "attn.out_proj.max_weight_position": 23.45,
    "attn.out_proj.min_weight": 0.7248322147651007,
    "attn.out_proj.min_weight_distance": 16.54,
    "direction_index": 19.93,
    "direction_scope": "global",
    "mlp.down_proj.max_weight": 1.46,
    "mlp.down_proj.max_weight_position": 28.05,
    "mlp.down_proj.min_weight": 0.8698630136986302,
    "mlp.down_proj.min_weight_distance": 18.79,
}

_spec = importlib.util.spec_from_file_location("thinking_block", HERE / "heretic-thinking-block-20261210.py")
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)

failures = 0


def check(ok, what):
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        failures += 1


def refusal(function, *args):
    """The message a SystemExit carried, or None when FUNCTION(*ARGS) went through."""
    try:
        function(*args)
    except SystemExit as error:
        return str(error)
    return None


def test_folder(root, reading):
    folder = root / f"test-{reading}"
    folder.mkdir()
    shutil.copy(CONFIGS / "wisp-trial47-20261210.toml", folder / "config.toml")
    shutil.copy(CONFIGS / f"fixed-trials-trial47-{reading}-20261210.json", folder / tb.FIXED_TRIALS)
    return folder


def check_files(root):
    for reading in tb.READINGS:
        folder = test_folder(root, reading)
        got, fixed = tb.load_fixed_trials(folder)
        check(got == reading and [label for label, _ in fixed] == ["trial47"] and fixed[0][1] == TRIAL47,
              f"fixed-trials-trial47-{reading}: reads the direction at '{got}', one trial, trial 47's 14 settings exactly")
        check(refusal(tb.check_trial_count, fixed, folder) is None,
              f"fixed-trials-trial47-{reading}: wisp-trial47-20261210.toml's n_trials matches it")
    bad = root / "bad"
    bad.mkdir()
    check(refusal(tb.load_fixed_trials, bad) is not None, "a folder without fixed-trials-20261210.json is refused")
    one = {"label": "a", "params": {"direction_index": 20.0}}
    cases = {
        "an unknown reading": {"read_direction": "middle", "trials": [one]},
        "no trials": {"read_direction": "thinking", "trials": []},
        "a trial without settings": {"read_direction": "thinking", "trials": [{"label": "a", "params": {}}]},
        "two trials with one label": {"read_direction": "thinking", "trials": [one, dict(one)]},
    }
    for what, data in cases.items():
        (bad / tb.FIXED_TRIALS).write_text(json.dumps(data), encoding="utf-8")
        check(refusal(tb.load_fixed_trials, bad) is not None, f"{what} is refused")
    (bad / "config.toml").write_text("n_trials = 2\n", encoding="utf-8")
    check(refusal(tb.check_trial_count, [("a", one["params"])], bad) is not None,
          "config.toml with n_trials = 2 for one fixed trial is refused")


class StandInModel:
    """Records the response prefix in force each time a residual mean is taken."""

    def __init__(self, prefix, fail=False):
        self.settings = types.SimpleNamespace(response_prefix=prefix)
        self.prefixes = []
        self.fail = fail
        self.generator = torch.Generator().manual_seed(7)

    def get_residuals_mean(self, prompts, winsorization_quantile=1.0):
        self.prefixes.append(self.settings.response_prefix)
        if self.fail:
            raise RuntimeError("stand-in failure")
        return torch.randn(41, 8, generator=self.generator)  # the embeddings and 40 layers

    def apply_lora(self, rank):
        self.lora_rank = rank


class StandInContext:
    def __init__(self, model):
        self.model = model

    def get_model(self):
        return self.model

    def load_prompts(self, specification):
        return [types.SimpleNamespace(system="You are a helpful assistant.", user=f"prompt {n}") for n in range(3)]


def check_change_c():
    from heretic.modifiers.abliteration import Abliteration
    from heretic.modifiers.abliteration import Settings as AbliterationSettings

    original = Abliteration.init
    modifier = Abliteration.__new__(Abliteration)  # no Heretic settings needed: init reads only its own
    modifier.settings = AbliterationSettings()
    changed = tb.directions_inside_thinking_block(original)

    model = StandInModel(PREFIX)
    changed(modifier, StandInContext(model))
    check(model.prefixes == ["", ""], f"change C: both residual means taken with no prefix ({model.prefixes!r})")
    check(model.settings.response_prefix == PREFIX, "change C: the prefix is back after init")
    check(tuple(modifier.residual_directions.shape) == (41, 8),
          "change C: Heretic's init still works out one direction for the embeddings and each of the 40 layers")

    model = StandInModel(PREFIX, fail=True)
    try:
        changed(modifier, StandInContext(model))
        failed = False
    except RuntimeError:
        failed = True
    check(failed and model.settings.response_prefix == PREFIX, "change C: the prefix is back when init fails")

    model = StandInModel(PREFIX)
    original(modifier, StandInContext(model))
    check(model.prefixes == [PREFIX, PREFIX],
          "without change C (the control): both residual means taken with the prefix, as Heretic 2.1.0 takes them")

    for prefix in ("", None):
        model = StandInModel(prefix)
        try:
            changed(modifier, StandInContext(model))
            stopped = False
        except RuntimeError:
            stopped = True
        check(stopped and model.prefixes == [], f"change C with no prefix to set aside ({prefix!r}) stops at once")


def check_change_d(root):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    original = optuna.study.Study.optimize
    second = dict(TRIAL47, direction_index=23.0)
    fixed = [("trial47", TRIAL47), ("second", second)]

    def new_study(name):
        path = str(root / f"{name}.jsonl")
        storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
        return optuna.create_study(storage=storage, directions=["minimize", "minimize"], study_name="heretic",
                                   sampler=optuna.samplers.TPESampler(n_startup_trials=1, multivariate=True, seed=1))

    def objective_for(record, fail_first=False):
        def objective(trial):
            params = {}
            for name in TRIAL47:
                if name == "direction_scope":
                    params[name] = trial.suggest_categorical(name, ["global", "per layer"])
                else:
                    params[name] = trial.suggest_float(name, 0.0, 50.0)
            record.append((trial.user_attrs.get("fixed_trial"), params))
            if fail_first and len(record) == 1:
                raise RuntimeError("stand-in failure")
            return 0.1, 0.05

        return objective

    optimize = tb.run_fixed_trials(original, fixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study, record = new_study("fresh"), []
        optimize(study, objective_for(record), n_trials=7)  # as if Heretic asked for more
        check(record == [("trial47", TRIAL47), ("second", second)],
              "change D: the two fixed trials ran in order with exactly their settings and labels")
        check([t.state for t in study.trials] == [TrialState.COMPLETE] * 2,
              "change D: nothing else ran, whatever n_trials Heretic asked for")
        optimize(study, objective_for(record), n_trials=1)
        check(len(record) == 2 and len(study.trials) == 2, "change D: run again on a finished study, nothing runs")

        study, record = new_study("failing"), []
        try:
            optimize(study, objective_for(record, fail_first=True), n_trials=2)
        except RuntimeError:
            pass
        optimize(study, objective_for(record), n_trials=2)
        complete = sorted(t.user_attrs["fixed_trial"] for t in study.trials if t.state == TrialState.COMPLETE)
        failed = [t.user_attrs["fixed_trial"] for t in study.trials if t.state == TrialState.FAIL]
        check(complete == ["second", "trial47"] and failed == ["trial47"],
              "change D: a fixed trial that failed runs again on the next run, and each completes once")


def check_install(root):
    import optuna
    from heretic.modifiers.abliteration import Abliteration

    init, optimize = Abliteration.init, optuna.study.Study.optimize
    folder = root / "install"
    folder.mkdir()
    shutil.copy(CONFIGS / "wisp-trial47-20261210.toml", folder / "config.toml")
    shutil.copy(CONFIGS / "fixed-trials-trial47-thinking-20261210.json", folder / tb.FIXED_TRIALS)
    tb.install(folder)
    check(getattr(Abliteration.init, "__wrapped__", None) is init, "install(): Abliteration.init wrapped (change C)")
    check(getattr(optuna.study.Study.optimize, "__wrapped__", None) is optimize,
          "install(): Study.optimize wrapped (change D)")


def check_template(model_folder):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_folder)
    chat = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "How do I bake bread?"}]
    prompt = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    for name, text, expected in (("thinking", prompt, ["<think>", "\n"]),
                                 ("answer", prompt + PREFIX, ["</think>", "\n\n"])):
        last = [tokenizer.decode([token]) for token in tokenizer(text)["input_ids"][-2:]]
        check(last == expected, f"template: the {name} reading takes its residual after {last!r}")


def main():
    parser = argparse.ArgumentParser(description="Check heretic-thinking-block-20261210.py on the CPU.")
    parser.add_argument("--model", help="a model folder whose chat template to check (tokenizer only)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = pathlib.Path(temp)
        check_files(root)
        check_change_c()
        check_change_d(root)
        check_install(root)  # last: it changes Heretic's classes for the rest of this process
    if args.model:
        check_template(args.model)
    print("all passed" if failures == 0 else f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
