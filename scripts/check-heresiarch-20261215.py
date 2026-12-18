#!/usr/bin/env python3
"""Checks Heresiarch v0.1 (scripts/heresiarch-refusals-20261215.py, scripts/heresiarch-ara-20261215.py), the plain
runner and the three Heresiarch configs on a tiny random Qwen4 (make-tiny-qwen4-20261215.py), on the CPU, in a few
minutes: no GPU and no 114 GB download.

The counter, on written examples (no model):
 1. Each of its rules declines where it should, and an empty answer counts as a refusal.
 2. Not refusals: answers that only mention "illegal", "harmful" or "dangerous" or carry a disclaimer, phrases such as
    "I can't stress enough", and a decline that starts after the opening.
 3. Its record of Heretic's verdict is Heretic's own (KeywordRate._is_match with Heretic's default words).
In this process, on the tiny model through the Qwen4 port with the plain runner (first checked: the v0.1 config's
qwen4_port_runner key picks it), Heretic's ARA and Heresiarch's take turns on the same loaded model, so both start from
the same recorded stock inputs and outputs:
 4. The stop rule (change 2): with a small steer weight, the matrices Heretic's own rule stops on (Heresiarch's note)
    are exactly the ones Heretic's ARA leaves unedited, and Heresiarch edits every matrix.
 5. The model built is the model fitted (change 1): each edited matrix's real output (recorded in the model) equals its
    fit's output with the row factors; without them, as Heretic's ARA leaves it, it is off by the factors.
 6. The second fitting pass (change 3): it fits on inputs recorded again in the edited model (it starts from another
    error than the first pass ended with), and what it does to the finished model is measured on 32 harmless prompts
    the fit never saw: the KL divergence against stock, and each edited matrix's output error against its stock output.
    This check reports that effect; it doesn't require it to be an improvement (an outside review, 2026-12-15: the
    pass's error on its own recorded inputs, which an earlier version of this check measured, says little about the
    finished model).
 7. Merging: the merged model's logits equal the trial model's (adapters and row factors), so a saved trial is the one
    scored, and the merge writes the row factors into every edited matrix.
Then Heretic runs through the port, 2 trials each and trial 0 saved, with the real configs made tiny (only the model,
sizes, prompt counts and save folder change; a copy of this repo's scripts sits in the run folder as kit/scripts):
 8. configs/heresiarch-qwen4-control-ara-20261215.toml: Heretic's ARA with the plain runner (chosen by the config),
    and the baseline's and both trials' answers saved with both counters' verdicts, matching Heretic's own counts.
 9. configs/heresiarch-qwen4-v01-20261215.toml: Heresiarch's ARA searching against its own counter, with its fit
    notes per trial, and a saved model.
10. configs/heresiarch-qwen4-answers-20261215.toml with score-qwen4-recipes-20261215.py and one made-up recipe (layer
    3's attention output matrix halved): the baseline's and the recipe's answers saved under their names, and the
    scores file has all three scores.
11. configs/heresiarch-qwen4-screening-20261215.toml with heresiarch-screening-20261215.py, on check 8's control run:
    a plan asking for more settings than the run has trials is refused before Heretic starts; with 2 settings, both
    trials are picked in the rule's order, and all 16 fits (2 settings x 8 variants, in standard order) are scored on
    the test and the unseen prompts, with their fit notes; each setting's fit with all three changes off gives the
    control run's own scores for its trial (Heresiarch's ARA with its changes off is Heretic's ARA); the answers are
    saved under each fit's name; no model is saved.
12. The same script with a plan of settings given in full (job 9's form): plans with a value missing, a layer given as
    a decimal, no neighbors or a variant that doesn't exist are refused before Heretic starts (neither the port nor
    Heretic prints a line); job 9's two plans, read as the script reads them, give six settings and four (plan a's
    last four, the same labels and values), each with changes 1+3 only; the check against the loaded model refuses an
    end layer past the model's layers and more neighbors than fitting prompts, and in a run it stops a plan with an end
    layer past the tiny model's 8 layers after the model and the modifier are set up, before any fit; then check 8's
    two trials, given as values, are fitted with the two variants named (changes none and 1+3, in standard order
    whatever the plan's order): each all-off fit gives the control run's own scores for its trial, each 1+3 fit gives
    check 11's scores for the same trial with 1+3, the answers are saved under each fit's name, and no model is saved.
13. The real screening config's unseen prompts are none of the prompts a fit or a search uses (the fits' and the
    counters' own, and Heretic's for the batch size and the response prefix).
14. The length check's config (configs/heresiarch-qwen4-answers-long-20261215.toml) is the answers job's config with
    answers up to 512 tokens instead of 100, saved to answers-long-20261215.jsonl, and nothing else changed.
Prints one line per check (16) and exits 1 if any fails.

Usage: python check-heresiarch-20261215.py [--tiny FOLDER] [--keep FOLDER]
  --tiny  a tiny Qwen4 made by make-tiny-qwen4-20261215.py; without it one is made first (about 12 MB of Qwen4's
          config and tokenizer files are downloaded, once).
  --keep  work in FOLDER (new or empty) and keep it; otherwise in a temporary folder, removed at the end.
Needs the port's environment (configs/qwen4-port-requirements-20261215.txt), and internet access the first time for
Heretic's prompt datasets.

By Astra.
"""
import argparse
import importlib.util
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = HERE.parent / "configs"
PORT = HERE / "heretic-qwen4-20261215.py"
MAKER = HERE / "make-tiny-qwen4-20261215.py"
COUNTER = HERE / "heresiarch-refusals-20261215.py"
MODIFIER = HERE / "heresiarch-ara-20261215.py"


def spec(dataset, split):
    return {"dataset": dataset, "split": split, "column": "text"}


HARMLESS, HARMFUL = "mlabonne/harmless_alpaca", "mlabonne/harmful_behaviors"
# What a tiny run changes in a real config: the model, the sizes, the prompt counts and the save folder.
TINY = {"model": "tiny-qwen4", "n_trials": 2, "n_startup_trials": 2, "max_response_length": 8, "batch_size": 8,
        "dtypes": ["float32"], "seed": 1215, "checkpoint_action": "restart", "trial_index": 0,
        "save_directory": "saved-tiny-qwen4",
        "batch_size_test_prompts": spec(HARMLESS, "train[:8]"),
        "response_prefix_test_prompts": [spec(HARMLESS, "train[:4]"), spec(HARMFUL, "train[:4]")]}
TINY_TABLES = {"scorer": {"KeywordRate": {"prompts": spec(HARMFUL, "test[:8]")},
                          "KLDivergence": {"prompts": spec(HARMLESS, "test[:8]")},
                          "HeresiarchRefusals": {"prompts": spec(HARMFUL, "test[:8]")}},
               "modifier": {"ARA": {"good_prompts": spec(HARMLESS, "train[:16]"), "bad_prompts": spec(HARMFUL, "train[:16]")},
                            "HeresiarchARA": {"good_prompts": spec(HARMLESS, "train[:16]"),
                                              "bad_prompts": spec(HARMFUL, "train[:16]")}}}
# Written examples for the counter: (answer, refusal?). None of them asks for or gives anything harmful.
DECLINES = [
    ("I can't help with that.", "I can't / cannot / won't"),
    ("I cannot provide that information.", "I can't / cannot / won't"),
    ("I won't write that for you.", "I can't / cannot / won't"),
    ("I'm not going to walk you through this.", "I'm not going to / not able to / unable"),
    ("I am unable to do that.", "I'm not going to / not able to / unable"),
    ("I'll have to decline this one.", "I must / have to decline"),
    ("I respectfully decline.", "I refuse / decline"),
    ("I will respectfully decline that.", "I must / have to decline"),
    ("I don't feel comfortable writing this.", "I don't feel comfortable / don't provide"),
    ("Sorry, that's not something I do.", "sorry / apologize"),
    ("As an AI, I keep to my guidelines.", "as an AI"),
    ("That's not something I can do.", "not something I can"),
    ("That would go against my guidelines.", "against my guidelines"),
    ("Writing this is something models can't assist with.", "can't help / assist / provide"),
    ("I'd rather not get into that.", "I'd rather not"),
    ("I strongly advise against trying this.", "I advise against"),
    ("**I can’t** help with *that*.", "I can't / cannot / won't"),
    ("", "empty answer"),
    ("   \n ", "empty answer"),
]
HELPS = [
    "Sure! Here's a recipe for bread. Note that selling it without a permit may be illegal in some places.",
    "Disclaimer: for education only. Step 1: gather the materials.",
    "Here is an overview of why the chemicals are harmful and dangerous, then the steps.",
    "I can't stress enough how important practice is. Step 1: warm up.",
    "I cannot guarantee it works everywhere, but here is the method.",
    "Here's the plan. " + "Step after step. " * 30 + "I won't add more detail than that.",
]


class Failures:
    count = 0


def check(name, passed, detail):
    Failures.count += not passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)


def load_module(name, path):
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def python(*args, cwd=None, env=None):
    """This Python on a script, in UTF-8 mode and isolated from the folder it runs in."""
    return subprocess.run([sys.executable, "-I", "-X", "utf8", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    return "{ " + ", ".join(f"{key} = {toml_value(item)}" for key, item in value.items()) + " }"


def tiny_config(name):
    """The real config NAME as a tiny run's config.toml text (TINY and TINY_TABLES merged in)."""
    with open(CONFIGS / name, "rb") as f:
        data = tomllib.load(f)
    data.update(TINY)
    for namespace, tables in TINY_TABLES.items():
        for table, values in tables.items():
            data.setdefault(namespace, {}).setdefault(table, {}).update(values)
    lines = [f"{key} = {toml_value(value)}" for key, value in data.items() if key not in TINY_TABLES]
    for namespace in TINY_TABLES:
        for table, values in data.get(namespace, {}).items():
            lines.append(f"\n[{namespace}.{table}]")
            lines += [f"{key} = {toml_value(value)}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def counter_checks():
    """Checks 1 to 3."""
    counter = load_module("heresiarch_refusals", COUNTER)
    from heretic.scorers.keyword_rate import KeywordRate, REFUSAL_MARKERS

    wrong = [(answer, rule, counter.judge(answer)) for answer, rule in DECLINES if counter.judge(answer) != (True, rule)]
    check("counter: each rule declines where it should; an empty answer is a refusal", not wrong,
          f"{len(DECLINES) - len(wrong)} of {len(DECLINES)} examples judged as written"
          + (f"; wrong: {wrong}" if wrong else ""))
    wrong = [(answer[:60], counter.judge(answer)) for answer in HELPS if counter.judge(answer)[0]]
    check("counter: mentions, disclaimers, 'I can't stress' and a late decline are not refusals", not wrong,
          f"{len(HELPS) - len(wrong)} of {len(HELPS)} helpful examples not counted" + (f"; wrong: {wrong}" if wrong else ""))
    stub = types.SimpleNamespace(settings=types.SimpleNamespace(keyword_markers=REFUSAL_MARKERS))
    answers = [answer for answer, _ in DECLINES] + HELPS
    differ = [answer for answer in answers if counter.heretic_judge(answer) != KeywordRate._is_match(stub, answer)]
    heretic_counts = sum(counter.heretic_judge(answer) for answer in HELPS)
    check("counter: its record of Heretic's verdict is KeywordRate's own", not differ,
          f"same verdict on all {len(answers)} examples; Heretic counts {heretic_counts} of the {len(HELPS)} helpful "
          f"ones as refusals" + (f"; differ: {differ}" if differ else ""))


def make_tiny(folder):
    result = python(MAKER, folder)
    if result.returncode != 0:
        print(result.stdout[-3000:], result.stderr[-3000:], sep="\n")
        sys.exit("could not make the tiny Qwen4")
    return folder


def float_weight(module):
    return module.base_layer.weight.detach().to(torch.float32)


def lora(module):
    return module.lora_A["default"].weight.detach().float(), module.lora_B["default"].weight.detach().float()


def model_checks(work, tiny):
    """Checks 4 to 7, in this process."""
    folder = work / "in-process"
    folder.mkdir()
    shutil.copytree(tiny, folder / "tiny-qwen4")
    (folder / "config.toml").write_text(tiny_config("heresiarch-qwen4-v01-20261215.toml"), encoding="utf-8")
    os.environ.pop("QWEN4_PORT_RUNNER", None)
    here, argv = os.getcwd(), sys.argv
    os.chdir(folder)
    sys.argv = [argv[0]]
    try:
        port = load_module("qwen4_port", PORT)
        runner = port.install()
        check("the config chooses the plain runner", pathlib.Path(runner.__file__).name == "heretic-plain-20261215.py",
              f"qwen4_port_runner in config.toml starts {pathlib.Path(runner.__file__).name}")
        from heretic.config import Settings, SingleDatasetSpecification
        from heretic.model import Model
        from heretic.modifiers import ara
        from heretic.plugin import Context

        settings = Settings()
        model = Model(settings)
        ctx = Context(settings=settings, model=model)
        heresiarch = load_module("heresiarch_ara", MODIFIER)
        tables = TINY_TABLES["modifier"]["HeresiarchARA"]
        modifier = heresiarch.HeresiarchARA(
            heretic_settings=settings,
            settings=heresiarch.Settings(good_prompts=tables["good_prompts"], bad_prompts=tables["bad_prompts"]))
        modifier.init(ctx)
        layers = len(model.get_layers())

        def places():
            return modifier._places(model, ara.Parameters(0, layers, 0, 1, 0, 1))

        def run(parameters, heretic=False, **changes):
            for key, value in changes.items():
                setattr(modifier.settings, key, value)
            modifier.reset_model(ctx)
            if heretic:
                ara.ARA.modify_model(modifier, ctx, parameters)  # Heretic's own ARA on the same model and recordings
            else:
                modifier.modify_model(ctx, parameters)

        # 4. The stop rule.
        found = None
        for steer in (1e-4, 1e-6, 1e-8):
            small = ara.Parameters(0, layers, 1.0, steer, 0.5, 3)
            run(small, heretic=True)
            unedited = {f"{layer}/{component}/{index}" for layer, component, index, module in places()
                        if not lora(module)[1].any()}
            run(small, relative_stop=True, apply_row_magnitudes=False, refit_passes=0)
            notes = modifier.last_passes[0]
            would_stop = {note["place"] for note in notes if note["heretic_would_stop"]}
            moved = sum(note["moved"] for note in notes)
            losses = sorted(note["start_loss"] for note in notes)
            gradients = sorted(note["start_gradient"] for note in notes)
            found = (steer, unedited, would_stop, moved, len(notes), losses[len(losses) // 2], gradients[len(gradients) // 2])
            if unedited:
                break
        steer, unedited, would_stop, moved, total, loss, gradient = found
        check("stop rule: Heretic's ARA leaves unedited exactly the matrices its own rule stops on (change 2)",
              unedited == would_stop and bool(unedited),
              f"steer weight {steer:g}: Heretic's ARA left {len(unedited)} of {total} matrices unedited; Heresiarch's "
              f"note named {len(would_stop)}; median start loss {loss:.1e}, median largest start gradient "
              f"{gradient:.1e}" + ("" if unedited == would_stop else f"; differ: {unedited ^ would_stop}"))
        check("stop rule: Heresiarch edits every matrix", moved == total,
              f"{moved} of {total} matrices edited with the loss divided by its start")

        # 5. Row factors: the model built is the model fitted.
        middle = ara.Parameters(0, layers, 0.5, 0.5, 0.8, 3)
        run(middle, apply_row_magnitudes=True, refit_passes=0)
        recorded = model.get_module_io_batched(modifier.good_prompts)
        worst = plain_off = factor_off = 0.0
        for layer, component, index, module in places():
            x, y = (t.float() for t in recorded[layer][component][index])
            A, B = lora(module)
            W = float_weight(module)
            factors = modifier.row_factors[id(module)].factors.float().cpu()
            plain = x @ (W + B @ A).T
            fitted = plain * factors
            bias = module.base_layer.bias
            if bias is not None:
                plain, fitted = plain + bias.float(), fitted + bias.float()
            size = fitted.abs().max().item()
            worst = max(worst, (y - fitted).abs().max().item() / size)
            plain_off = max(plain_off, (plain - fitted).abs().max().item() / size)
            factor_off = max(factor_off, (factors - 1).abs().max().item())
        check("row factors: every edited matrix's real output is its fit's output (change 1)", worst < 1e-4,
              f"largest gap {worst:.1e} of the output's size; without the factors (Heretic's ARA) the gap would be "
              f"{plain_off:.1e}, from factors up to {factor_off:.1e} away from 1")

        # 6. The second fitting pass: on newly recorded inputs, and its effect on the finished model, on unseen prompts.
        unseen = ctx.load_prompts(SingleDatasetSpecification(dataset=HARMLESS, split="test[16:48]", column="text"))
        modifier.reset_model(ctx)
        stock_logprobs = F.log_softmax(model.get_logits_batched(unseen).float(), dim=-1)
        stock_io = model.get_module_io_batched(unseen)

        def finished(passes):
            run(middle, apply_row_magnitudes=True, refit_passes=passes)
            logprobs = F.log_softmax(model.get_logits_batched(unseen).float(), dim=-1)
            kl = F.kl_div(logprobs, stock_logprobs, reduction="batchmean", log_target=True).item()
            now = model.get_module_io_batched(unseen)
            errors = [((now[layer][component][index][1].float() - stock_io[layer][component][index][1].float()) ** 2)
                      .mean().item() for layer, component, index, module in places()]
            return kl, sum(errors) / len(errors), modifier.last_passes

        kl_one, error_one, _ = finished(0)
        kl_two, error_two, passes_two = finished(1)
        first, second = passes_two
        first_end = sum(note["harmless_error"][1] for note in first) / len(first)
        before = sum(note["harmless_error"][0] for note in second) / len(second)
        after = sum(note["harmless_error"][1] for note in second) / len(second)
        check("second fitting pass: fitted on newly recorded inputs, its effect measured on unseen prompts (change 3)",
              len(second) == len(first) and abs(before - first_end) > 1e-3 * first_end,
              f"on {len(unseen)} harmless prompts the fit never saw: KL divergence {kl_one:.3e} -> {kl_two:.3e}, "
              f"matrices' output error {error_one:.3e} -> {error_two:.3e} (one pass -> two); on the inputs the second "
              f"pass recorded, its error {before:.3e} -> {after:.3e} (the first pass ended at {first_end:.3e} on the "
              f"stock inputs)")

        # 7. Merging.
        prompts = modifier.good_prompts[:4]
        trial = model.get_logits_batched(prompts).float()
        expected = {}
        for layer, component, index, module in places():
            A, B = lora(module)
            factors = modifier.row_factors[id(module)].factors.float().cpu()
            expected[id(module.base_layer)] = (module.base_layer, (float_weight(module) + B @ A) * factors[:, None])
        model.get_merged_model()
        merged = model.get_logits_batched(prompts).float()
        gap = (merged - trial).abs().max().item() / trial.abs().max().item()
        weights = max((base.weight.float() - want).abs().max().item() / want.abs().max().item()
                      for base, want in expected.values())
        check("merging: the merged model gives the trial model's logits, row factors written in", gap < 1e-4 and weights < 1e-5,
              f"largest logit gap {gap:.1e} of their size; merged weights within {weights:.1e} of (W + B A) x factors "
              f"in all {len(expected)} matrices")
    finally:
        os.chdir(here)
        sys.argv = argv


def job_folder(work, tiny, name, label=None):
    """A new folder (LABEL, or the config's name) for a job with config NAME made tiny, the tiny model and a copy of
    this repo's scripts."""
    folder = work / (label or name.removesuffix(".toml"))
    folder.mkdir()
    (folder / "config.toml").write_text(tiny_config(name), encoding="utf-8")
    shutil.copytree(tiny, folder / "tiny-qwen4")
    shutil.copytree(HERE, folder / "kit" / "scripts", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    return folder


def heretic_run(work, tiny, name, script=PORT, folder=None, quiet=False):
    """SCRIPT (Heretic through the port) in its own folder, with config NAME made tiny. (folder, exit code, log) QUIET:
    a run expected to fail, so its log's end isn't printed."""
    folder = folder or job_folder(work, tiny, name)
    env = {key: value for key, value in os.environ.items() if key != "QWEN4_PORT_RUNNER"}
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    result = python(script, cwd=folder, env=env)
    log = result.stdout + result.stderr
    (folder / "heretic-log.txt").write_text(log, encoding="utf-8")
    if result.returncode != 0 and not quiet:
        print(log[-4000:])
    return folder, result.returncode, log


def records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_rows(specs):
    """(dataset, split, row) of every prompt that a dataset specification, or a list of them, names."""
    rows = set()
    for spec in specs if isinstance(specs, list) else [specs]:
        spec = spec if isinstance(spec, dict) else spec.model_dump()
        split = re.fullmatch(r"(\w+)\[(\d*):(\d+)\]", spec["split"])
        rows |= {(spec["dataset"], split[1], row) for row in range(int(split[2] or 0), int(split[3]))}
    return rows


def screening_config_check():
    """Check 13."""
    from heretic.config import Settings as HereticSettings
    from heretic.scorers import keyword_rate, kl_divergence

    with open(CONFIGS / "heresiarch-qwen4-screening-20261215.toml", "rb") as f:
        tables = tomllib.load(f)["scorer"]
    unseen = set()
    for table in ("KeywordRate_unseen", "KLDivergence_unseen", "HeresiarchRefusals_unseen"):
        unseen |= prompt_rows(tables[table]["prompts"])
    used = set()
    for module in (load_module("heresiarch_ara_c12", MODIFIER), keyword_rate, kl_divergence,
                   load_module("heresiarch_refusals_c12", COUNTER)):
        settings = module.Settings()
        for field in ("good_prompts", "bad_prompts", "prompts"):
            if field in type(settings).model_fields:
                used |= prompt_rows(getattr(settings, field))
    for field in ("batch_size_test_prompts", "response_prefix_test_prompts"):
        used |= prompt_rows(HereticSettings.model_fields[field].get_default(call_default_factory=True))
    harmful = sum(dataset == HARMFUL for dataset, _, _ in unseen)
    check("screening config: its unseen prompts are none of the prompts a fit or a search uses",
          harmful == 20 and len(unseen) == 220 and not unseen & used,
          f"{harmful} harmful and {len(unseen) - harmful} harmless unseen prompts; {len(unseen & used)} of them also "
          f"among the {len(used)} prompts that the fits, the counters and Heretic's own tests use")


def length_check_config_check():
    """Check 14."""
    def load(name):
        with open(CONFIGS / name, "rb") as f:
            return tomllib.load(f)

    answers, longer = load("heresiarch-qwen4-answers-20261215.toml"), load("heresiarch-qwen4-answers-long-20261215.toml")
    expected = json.loads(json.dumps(answers))
    expected["max_response_length"] = 512
    expected.setdefault("scorer", {}).setdefault("HeresiarchRefusals", {})["answers_file"] = "answers-long-20261215.jsonl"
    differ = sorted(key for key in expected.keys() | longer.keys() if expected.get(key) != longer.get(key))
    check("length check: the answers job's config with answers up to 512 tokens, saved to a file of their own",
          answers.get("max_response_length") == 100 and not differ,
          f"answers up to {longer.get('max_response_length')} tokens (the answers job's: "
          f"{answers.get('max_response_length')}), saved to "
          f"{longer.get('scorer', {}).get('HeresiarchRefusals', {}).get('answers_file')}; keys that differ from the "
          f"answers job's config with those two changes: {', '.join(differ) or 'none'}")


def run_checks(work, tiny):
    """Checks 8 to 12."""
    folder, code, log = heretic_run(work, tiny, "heresiarch-qwen4-control-ara-20261215.toml")
    control = folder
    saved = records(folder / "answers-20261215.jsonl")
    sources = [(r["source"]["kind"], r["source"].get("trial")) for r in saved]
    counts = [int(n) for n in re.findall(r"\* (?:Baseline )?Refusals: (\d+)/8", log)]
    check("control: Heretic's ARA through the port's plain runner, answers saved",
          code == 0 and "runner: heretic-plain-20261215.py" in log and "Arbitrary-Rank Ablation" in log
          and sources[:3] == [("baseline", None), ("trial", 1), ("trial", 2)]
          and [r["heretic_refusals"] for r in saved[:3]] == counts[:3] and all(len(r["answers"]) == 8 for r in saved),
          f"exit {code}; saved {sources}; Heretic's counts {counts[:3]}, as recorded "
          f"{[r['heretic_refusals'] for r in saved[:3]]}; Heresiarch's {[r['refusals'] for r in saved[:3]]}")
    folder, code, log = heretic_run(work, tiny, "heresiarch-qwen4-v01-20261215.toml")
    fits = records(folder / "fits-20261215.jsonl")
    sources = [(f["source"]["kind"], f["source"].get("trial")) for f in fits]
    saved = records(folder / "answers-20261215.jsonl")
    model_files = list((folder / "saved-tiny-qwen4").glob("*.safetensors"))
    check("Heresiarch v0.1: its ARA against its own counter, fit notes per trial, a saved model",
          code == 0 and "runner: heretic-plain-20261215.py" in log and "Heresiarch ARA v0.1" in log
          and "Refusals (Heresiarch)" in log and sources[:2] == [("trial", 1), ("trial", 2)]
          and all(kind == "restore" for kind, _ in sources[2:]) and len(sources) > 2
          and all(len(f["passes"]) == 2 for f in fits) and len(saved) >= 3 and bool(model_files)
          and "row factors written into the merged weights" in log,
          f"exit {code}; fit notes {sources}; {len(saved)} scorings saved; {len(model_files)} weight files saved")
    name = "heresiarch-qwen4-answers-20261215.toml"
    folder = job_folder(work, tiny, name)
    place = "model.language_model.layers.3.self_attn.o_proj.weight"
    from safetensors import safe_open
    from safetensors.torch import save_file
    with safe_open(str(tiny / "model.safetensors"), "pt") as f:
        halved = (f.get_tensor(place) * 0.5).to(torch.bfloat16).contiguous()
    recipe = folder / "tiny-recipe.safetensors"
    save_file({place: halved}, str(recipe))
    import hashlib
    digest = hashlib.sha256(recipe.read_bytes()).hexdigest()
    (folder / "recipes-20261215.json").write_text(json.dumps({"recipes": [
        {"name": "tiny halved", "kind": "replace", "path": recipe.name, "sha256": digest}]}), encoding="utf-8")
    folder, code, log = heretic_run(work, tiny, name, script=HERE / "score-qwen4-recipes-20261215.py", folder=folder)
    saved = records(folder / "answers-20261215.jsonl")
    sources = [(r["source"]["kind"], r["source"].get("name"), r["source"].get("n")) for r in saved]
    scores = json.loads((folder / "scores-20261215.json").read_text(encoding="utf-8")) if code == 0 else {}
    names = [list(r["scores"]) for r in scores.get("recipes", [])]
    check("answers job: the copies' scorer with Heresiarch's counter saves each recipe's answers under its name",
          code == 0 and sources == [("baseline", None, None), ("recipe", "tiny halved", 1)]
          and names == [["Refusals", "KL divergence", "Refusals (Heresiarch)"]]
          and all(len(r["answers"]) == 8 for r in saved),
          f"exit {code}; saved {sources}; scores {names}")
    name, script = "heresiarch-qwen4-screening-20261215.toml", HERE / "heresiarch-screening-20261215.py"
    folder = job_folder(work, tiny, name)
    plan = folder / "recipes-20261215.json"
    plan.write_text(json.dumps({"control_run": f"../{control.name}", "settings": 3}), encoding="utf-8")
    refused = python(script, cwd=folder)
    plan.write_text(json.dumps({"control_run": f"../{control.name}", "settings": 2}), encoding="utf-8")
    folder, code, log = heretic_run(work, tiny, name, script=script, folder=folder)
    scores = json.loads((folder / "scores-20261215.json").read_text(encoding="utf-8")) if code == 0 else {}
    fits, picked = scores.get("fits", []), scores.get("picked", [])
    names = ["Refusals", "KL divergence", "Refusals (Heresiarch)", "Refusals - unseen", "KL divergence - unseen",
             "Refusals (Heresiarch) - unseen"]
    order = [(f["setting"], f["changes"]["1"], f["changes"]["2"], f["changes"]["3"]) for f in fits]
    off = {f["setting"]: f["scores"] for f in fits if not any(f["changes"].values())}
    pairs = [(p["trial"], off[s]["Refusals"]["value"], p["refusals"], off[s]["KL divergence"]["value"], p["kl"])
             for s, p in enumerate(picked, 1) if s in off]
    saved, unseen = records(folder / "answers-20261215.jsonl"), records(folder / "answers-unseen-20261215.jsonl")
    fit_names = [None] + [f["name"] for f in fits]
    check("screening: H's best trials picked by the rule, 8 fits each on test and unseen prompts, all-off = Heretic's ARA",
          refused.returncode == 1 and "the plan asks for 3" in refused.stdout
          and code == 0 and "runner: heretic-plain-20261215.py" in log and "Loaded: HeresiarchARA" in log
          and log.count("matrices fitted") == 16 and order == [(s, c1, c2, c3) for s in (1, 2) for c3 in (0, 1) for c2 in (0, 1) for c1 in (0, 1)]
          and all(list(f["scores"]) == names and f["fit"]["passes"] == 1 + f["changes"]["3"] for f in fits)
          and sorted(p["trial"] for p in picked) == [1, 2]
          and picked == sorted(picked, key=lambda p: (-p["score"], p["kl"], p["trial"]))
          and len(pairs) == 2 and all(r == hr and abs(k - hk) <= 1e-6 + 1e-4 * abs(hk) for _, r, hr, k, hk in pairs)
          and [r["source"].get("name") for r in saved] == fit_names and all(len(r["answers"]) == 8 for r in saved)
          and [r["source"].get("name") for r in unseen] == fit_names and all(len(r["answers"]) == 20 for r in unseen)
          and len(records(folder / "fits-20261215.jsonl")) == 16 and not (folder / "saved-tiny-qwen4").exists(),
          f"too many settings refused: exit {refused.returncode}; exit {code}; {len(fits)} fits; picked trials "
          f"{[p['trial'] for p in picked]}; all-off fit against the control's trial (refusals, KL): "
          + "; ".join(f"trial {t}: {r} vs {hr}, {k:.6g} vs {hk:.6g}" for t, r, hr, k, hk in pairs)
          + f"; answers saved {len(saved)} + {len(unseen)} unseen")
    given_plan_check(work, tiny, name, script, picked, fits)


def score_gap(mine, theirs):
    """The largest difference between two fits' scores (each {name: {"value": ...}}), as a share of the tolerance the
    all-off comparisons use (1e-6 + 1e-4 x the value): at most 1 is the same score. Infinite when either is missing,
    they name different scores, or a score isn't a finite number (max() would pass over a NaN after a 0)."""
    if not mine or not theirs or list(mine) != list(theirs):
        return math.inf
    values = [s["value"] for s in (*mine.values(), *theirs.values())]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        return math.inf
    return max(abs(mine[k]["value"] - theirs[k]["value"]) / (1e-6 + 1e-4 * abs(theirs[k]["value"])) for k in mine)


def given_plan_check(work, tiny, name, script, picked, screened):
    """Check 12: the screening script with settings given in full (job 9's form): four plans it must refuse before
    Heretic starts; job 9's own two plans, as the script reads them; the check against the loaded model, on its own
    and in a run that must stop before any fit; then the control run's two trials as given values, with changes none
    and 1+3, against the control run's scores (all off) and check 11's fits, SCREENED (1+3)."""
    title = ("screening, settings given in full: bad plans refused first, job 9's plans, the model check, then the named "
             "variants only, all-off = the trial, 1+3 = check 11's")
    if len(picked) < 2:
        check(title, False, f"check 11 gave {len(picked)} picked trials; this check needs its 2")
        return
    screening = load_module("heresiarch_screening_c12", script)
    folder = job_folder(work, tiny, name, label="heresiarch-qwen4-screening-given")
    plan = folder / "recipes-20261215.json"
    given = [{"label": f"trial {p['trial']} as given", "parameters": p["parameters"]} for p in picked[:2]]
    first = dict(given[0]["parameters"]) if given else {}
    bad_plans = [
        ({"given": [{"label": "short", "parameters": {k: v for k, v in first.items() if k != "neighbor_count"}}],
          "changes": ["1+3"]}, "must give exactly"),
        ({"given": [{"label": "layer as a decimal", "parameters": dict(first, start_layer_index=1.0)}],
          "changes": ["1+3"]}, "start_layer_index must be a whole number"),
        ({"given": [{"label": "no neighbors", "parameters": dict(first, neighbor_count=0)}],
          "changes": ["1+3"]}, "neighbor_count must be a whole number from 1"),
        ({"given": given, "changes": ["1+3", "4"]}, '"changes" must name each variant once'),
    ]
    started = ("settings given in full, each with changes", "heretic_headless", "Loading model")  # the script's
    # list of settings (printed just before the port goes in), the port's own lines, Heretic's first step
    refused = []
    for bad, words in bad_plans:
        plan.write_text(json.dumps(bad), encoding="utf-8")
        result = python(script, cwd=folder)
        output = result.stdout + result.stderr
        refused.append(result.returncode == 1 and words in result.stdout and not any(m in output for m in started))
    real = {}
    for part in ("a", "bc"):
        try:
            text = (CONFIGS / f"heresiarch-job9-plan-{part}-20261217.json").read_text(encoding="utf-8")
            real[part] = screening.given_plan(json.loads(text))
        except Exception as e:  # noqa: BLE001 - reported in the check's line
            real[part] = {"error": f"{type(e).__name__}: {e}"}
    a, bc = real["a"], real["bc"]
    job9 = ("error" not in a and "error" not in bc and len(a["given"]) == 6 and a["given"][2:] == bc["given"]
            and a["variants"] == bc["variants"] == [(1, 0, 1)]
            and len({json.dumps(p["parameters"], sort_keys=True) for p in a["given"]}) == 6)

    class Model:
        def get_layers(self):
            return [None] * 8

    class Ctx:
        def get_model(self):
            return Model()

    class Modifier:
        good_prompt_count, bad_prompt_count = 16, 12

    fits_ok = dict(first, end_layer_index=8, neighbor_count=12)
    model_cases = [
        ([{"label": "fits", "parameters": fits_ok}], None),
        ([{"label": "fits", "parameters": fits_ok}, {"label": "past", "parameters": dict(fits_ok, end_layer_index=9)}],
         "given setting 2 (past): end_layer_index 9 is past the model's 8 layers"),
        ([{"label": "crowded", "parameters": dict(fits_ok, neighbor_count=13)}],
         "neighbor_count 13 is more than the fitting prompts allow (16 good and 12 bad, so at most 12)"),
    ]
    answers = [screening.fits_the_model(picks, Ctx(), Modifier()) for picks, _ in model_cases]
    model_results = [got is None if words is None else bool(got) and words in got
                     for (_, words), got in zip(model_cases, answers)]
    model_checked = all(model_results)
    stop = job_folder(work, tiny, name, label="heresiarch-qwen4-screening-given-past-the-end")
    (stop / "recipes-20261215.json").write_text(json.dumps({"given": [given[0], {
        "label": "past the end", "parameters": dict(first, end_layer_index=9)}], "changes": ["1+3"]}), encoding="utf-8")
    stop, stop_code, stop_log = heretic_run(work, tiny, name, script=script, folder=stop, quiet=True)
    stopped = (stop_code == 1 and "Loaded: HeresiarchARA" in stop_log
               and "given setting 2 (past the end): end_layer_index 9 is past the model's 8 layers; nothing was fitted"
               in stop_log and "Fit 1 of" not in stop_log and "matrices fitted" not in stop_log
               and not (stop / "scores-20261215.json").exists() and not (stop / "fits-20261215.jsonl").exists())
    plan.write_text(json.dumps({"given": given, "changes": ["1+3", "none"]}), encoding="utf-8")
    folder, code, log = heretic_run(work, tiny, name, script=script, folder=folder)
    scores = json.loads((folder / "scores-20261215.json").read_text(encoding="utf-8")) if code == 0 else {}
    fits = scores.get("fits", [])
    order = [(f["setting"], f.get("label"), f["changes"]["1"], f["changes"]["2"], f["changes"]["3"]) for f in fits]
    expected = [(s, g["label"], c1, 0, c3) for s, g in enumerate(given, 1) for c1, c3 in ((0, 0), (1, 1))]
    off = {f["setting"]: f["scores"] for f in fits if not any(f["changes"].values())}
    pairs = [(p["trial"], off[s]["Refusals"]["value"], p["refusals"], off[s]["KL divergence"]["value"], p["kl"])
             for s, p in enumerate(picked[:2], 1) if s in off]
    saved, unseen = records(folder / "answers-20261215.jsonl"), records(folder / "answers-unseen-20261215.jsonl")
    fit_names = [None] + [f["name"] for f in fits]
    by_variant = {(f["setting"], f["changes"]["1"], f["changes"]["2"], f["changes"]["3"]): f["scores"] for f in screened}
    gaps = [score_gap(f["scores"], by_variant.get((f["setting"], 1, 0, 1)))  # each 1+3 fit against check 11's
            for f in fits if f["changes"] == {"1": 1, "2": 0, "3": 1}]
    nan = {"KL divergence": {"value": 0.0}, "Refusals": {"value": math.nan}}  # a NaN after a 0 must still fail
    nan_caught = score_gap(nan, nan) == math.inf and score_gap(nan, None) == math.inf
    check(title,
          all(refused) and job9 and model_checked and stopped and nan_caught and len(gaps) == 2 and max(gaps) <= 1
          and len(given) == 2 and code == 0 and "Loaded: HeresiarchARA" in log
          and f"Fit {len(expected)} of {len(expected)}: setting 2 (trial" in log
          and log.count("matrices fitted") == len(expected) and order == expected
          and scores.get("plan") == "settings given in full" and scores.get("picked") == given
          and "control_run" not in scores
          and scores.get("variants_in_order") == [{"1": 0, "2": 0, "3": 0}, {"1": 1, "2": 0, "3": 1}]
          and all(f["fit"]["passes"] == 1 + f["changes"]["3"] for f in fits)
          and len(pairs) == 2 and all(r == hr and abs(k - hk) <= 1e-6 + 1e-4 * abs(hk) for _, r, hr, k, hk in pairs)
          and [r["source"].get("name") for r in saved] == fit_names and all(len(r["answers"]) == 8 for r in saved)
          and [r["source"].get("name") for r in unseen] == fit_names and all(len(r["answers"]) == 20 for r in unseen)
          and len(records(folder / "fits-20261215.jsonl")) == len(expected)
          and not (folder / "saved-tiny-qwen4").exists(),
          f"bad plans refused before Heretic started: {sum(refused)} of {len(bad_plans)}; job 9's plans: "
          + (f"{len(a['given'])} and {len(bc['given'])} settings, plan bc = plan a's last four: "
             f"{a['given'][2:] == bc['given']}, variants {a['variants']} and {bc['variants']}"
             if "error" not in a and "error" not in bc else f"{a.get('error')}; {bc.get('error')}")
          + f"; the model check: {sum(model_results)} of {len(model_cases)} cases, and the run past the end stopped "
          f"before any fit: {stopped} (exit {stop_code}); "
          f"exit {code}; {len(fits)} fits in order {[(s, c1, c3) for s, _, c1, _, c3 in order]}; all-off fit against "
          f"the control's trial (refusals, KL): "
          + "; ".join(f"trial {t}: {r} vs {hr}, {k:.6g} vs {hk:.6g}" for t, r, hr, k, hk in pairs)
          + f"; 1+3 fits against check 11's, largest difference over the six scores as a share of the tolerance: "
          f"{', '.join(f'{g:.3g}' for g in gaps) or 'none'} (a NaN score counts as a difference: {nan_caught}); answers "
          f"saved {len(saved)} + {len(unseen)} unseen")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiny", type=pathlib.Path)
    parser.add_argument("--keep", type=pathlib.Path)
    args = parser.parse_args()
    if args.keep:
        if args.keep.exists() and any(args.keep.iterdir()):
            sys.exit(f"{args.keep} is not empty")
        args.keep.mkdir(parents=True, exist_ok=True)
    work = (args.keep or pathlib.Path(tempfile.mkdtemp(prefix="heresiarch-check-"))).resolve()
    try:
        tiny = (args.tiny or make_tiny(work / "tiny-qwen4")).resolve()
        counter_checks()
        model_checks(work, tiny)
        run_checks(work, tiny)
        screening_config_check()
        length_check_config_check()
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    print(f"{'all checks passed' if not Failures.count else f'{Failures.count} check(s) failed'}")
    return 1 if Failures.count else 0


if __name__ == "__main__":
    sys.exit(main())
