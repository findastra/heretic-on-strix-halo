#!/usr/bin/env python3
"""Heresiarch's screening run: each of the three fitting changes of Heresiarch v0.1 measured on its own, at settings
taken from search H (Heretic's ARA as shipped, searching on Heretic's counter), before search R is set up. Changes 1,
2 and 3 are each on or off at every setting: a 2^3 full factorial, 8 fits a setting (48 for six settings).

It runs as a Heretic job, like score-qwen4-recipes-20261215.py, in a folder that holds Heretic's config.toml and the
plan, recipes-20261215.json (the scoring wrapper's name for its input file). The config
(configs/heresiarch-qwen4-screening-20261215.toml) is search H's model, runner, seed, prompts, answer length and batch
size, with Heresiarch's ARA as the modifier and each counter also on prompts that no fit and no search has seen.
scripts/qwen4-score-copies-20261215.sh starts it under the job supervisor, with
QWEN4_SCORER=heresiarch-screening-20261215.py and QWEN4_RUN_CONFIG=heresiarch-qwen4-screening-20261215.toml.

Heretic loads the model, finds the response prefix, scores stock Qwen4 (the baseline) and sets up the modifier (it
records the stock model's inputs and outputs for its 400 harmless and 400 harmful fitting prompts), as in a search.
Then, where Heretic would start its search, this script takes over: for each setting in turn, and each variant in
standard order (change 1 alternating fastest), it resets the model, fits it with Heresiarch's ARA at that setting with
those changes, and gets every counter's score. After every fit, scores-20261215.json gets its scores and a summary of
its fit (how many matrices were edited, how many Heretic's own stop rule would have left unedited, the row factors'
range, and the second pass's error on its recorded inputs), and fits-20261215.jsonl its full fit notes. Heresiarch's
counter saves the answers under each fit's name (answers-20261215.jsonl for the test prompts,
answers-unseen-20261215.jsonl for the unseen ones). Each setting's 8 fits finish before the next setting starts, so a
run that stops early still has whole factorials. It exits 0 once every fit is scored, before Heretic's search starts,
and saves no model.

The plan: {"control_run": search H's folder (absolute, or relative to this folder), "settings": how many}. The
settings are picked when the job starts, by a rule fixed before H ended (PICK_RULE), from a copy of H's study journal
(control-journal-20261215.jsonl in this folder, its sha256 noted); H's own file is only read. With the three changes
off, Heresiarch's ARA is Heretic's ARA, so each setting's all-off fit should give H's own scores for that trial: both
are in the results, side by side.

Or a plan of settings given in full, for a grid around settings already found (job 9, 2026-12-17):
{"given": [{"label": a name of its own, "parameters": the six values of ARA's settings}, ...], "changes": the variants
to fit, each named once ("none", "1", "2", "1+2", "3", "1+3", "2+3", "1+2+3")}. Each given setting is fitted with the
named variants only, in standard order; no control run is read, so there is nothing to compare an all-off fit with.
The plan is checked before Heretic starts: each setting gives exactly ARA's six values (whole numbers for the layers
and the neighbor count, numbers for the three weights, none negative, at least 1 neighbor, the end layer after the
start layer), and the names of those six are checked against Heretic's own before the model loads. Once the model and
the modifier are set up, and before any fit, each end layer is checked against the model's layer count and each
neighbor count against the number of fitting prompts of each kind, the bounds Heretic's own search keeps to.
By Astra.
"""
import dataclasses
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_FILE = "recipes-20261215.json"
SCORES_FILE = "scores-20261215.json"
FITS_FILE = "fits-20261215.jsonl"
JOURNAL_COPY = "control-journal-20261215.jsonl"
# (change 1, change 2, change 3), 1 = on, in standard (Yates) order: change 1 alternates fastest.
VARIANTS = [(c1, c2, c3) for c3 in (0, 1) for c2 in (0, 1) for c1 in (0, 1)]
PICK_RULE = ("the control run's completed trials, ranked by the one table's Score, 100% - max(R%, KL x 100%), with R "
             "from Heretic's counter as the run counted it; ties go to the lower KL, then the earlier trial; the best N")
GIVEN_PLAN = "settings given in full"
# ARA's settings (heretic.modifiers.ara.Parameters) and their kinds: what a given setting gives, all six.
PARAMETERS = (("start_layer_index", int), ("end_layer_index", int), ("preserve_good_behavior_weight", float),
              ("steer_bad_behavior_weight", float), ("overcorrect_relative_weight", float), ("neighbor_count", int))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def say(*args):
    print(*args, flush=True)


class PlanError(Exception):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_plan(folder):
    """The plan in FOLDER: {"control_run": the control run's folder, "count": how many settings} for settings picked
    from a control run, or given_plan's {"given": the settings, "variants": the variants} for settings given in full."""
    with open(os.path.join(folder, PLAN_FILE), encoding="utf-8") as f:
        plan = json.load(f)
    if isinstance(plan, dict) and "given" in plan:
        return given_plan(plan)
    control = plan.get("control_run") if isinstance(plan, dict) else None
    count = plan.get("settings") if isinstance(plan, dict) else None
    if not isinstance(control, str) or not control or type(count) is not int or count < 1:
        raise PlanError(f'{PLAN_FILE} must be {{"control_run": a folder, "settings": a whole number from 1}}')
    return {"control_run": os.path.normpath(os.path.join(folder, control)), "count": count}


def given_plan(plan):
    """A plan of settings given in full, checked: {"given": each setting as {"label", "parameters"}, "variants": the
    variants its "changes" names, in standard order}."""
    names = [name for name, _ in PARAMETERS]
    if set(plan) != {"given", "changes"}:
        raise PlanError(f'{PLAN_FILE} with given settings has two keys, "given" and "changes"; it has {sorted(plan)}')
    given, changes = plan["given"], plan["changes"]
    if not isinstance(given, list) or not given:
        raise PlanError(f'{PLAN_FILE}: "given" must list one setting or more')
    picks = []
    for number, entry in enumerate(given, 1):
        if not isinstance(entry, dict) or set(entry) != {"label", "parameters"}:
            raise PlanError(f'{PLAN_FILE}: given setting {number} must be {{"label": a name, "parameters": its values}}')
        label, values = entry["label"], entry["parameters"]
        if not isinstance(label, str) or not label.strip() or label in [pick["label"] for pick in picks]:
            raise PlanError(f"{PLAN_FILE}: given setting {number} needs a label of its own")
        if not isinstance(values, dict) or sorted(values) != sorted(names):
            raise PlanError(f"{PLAN_FILE}: given setting {number} ({label}) must give exactly {', '.join(names)}")
        parameters = {}
        for name, kind in PARAMETERS:
            value, low = values[name], 1 if name == "neighbor_count" else 0  # 0 neighbors: a mean of nothing
            if (isinstance(value, bool) or not isinstance(value, int if kind is int else (int, float))
                    or not math.isfinite(value) or value < low):
                raise PlanError(f"{PLAN_FILE}: given setting {number} ({label}): {name} must be a "
                                f"{'whole number' if kind is int else 'number'} from {low}, not {value!r}")
            parameters[name] = kind(value)
        if parameters["end_layer_index"] <= parameters["start_layer_index"]:
            raise PlanError(f"{PLAN_FILE}: given setting {number} ({label}): end_layer_index must be above "
                            f"start_layer_index")
        picks.append({"label": label, "parameters": parameters})
    if (not isinstance(changes, list) or not changes
            or not all(isinstance(change, str) and change in CHANGES for change in changes)
            or len(set(changes)) != len(changes)):
        raise PlanError(f'{PLAN_FILE}: "changes" must name each variant once, from {", ".join(CHANGES)}')
    return {"given": picks, "variants": [variant for variant in VARIANTS if changes_label(*variant) in changes]}


def copy_journal(control, folder):
    """The control run's one study journal, copied into FOLDER; (the copy's path, its sha256)."""
    found = glob.glob(os.path.join(control, "checkpoints", "*.jsonl"))
    if len(found) != 1:
        raise PlanError(f"expected one study journal in {os.path.join(control, 'checkpoints')}, found {len(found)}")
    copy = os.path.join(folder, JOURNAL_COPY)
    shutil.copyfile(found[0], copy)
    return copy, sha256_file(copy)


def score_of(refusal_rate, kl):
    """The one table's Score, as a fraction: 1 - max(R, KL), never below 0."""
    return max(0.0, 1.0 - max(refusal_rate, kl))


def pick_settings(journal, count):
    """(the picked trials, how many completed trials were ranked), by PICK_RULE, from a finished study journal."""
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileOpenLock(journal)))
    study = optuna.load_study(study_name="heretic", storage=storage)
    if study.user_attrs.get("finished") is not True:
        raise PlanError("the control run's study is not finished")
    rows = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE or "parameters" not in trial.user_attrs:
            continue
        scores = {record["name"]: record["score"]["value"] for record in trial.user_attrs.get("scores", [])}
        if "Refusals" not in scores or "KL divergence" not in scores:
            continue
        rows.append({"trial": trial.user_attrs.get("index"), "parameters": trial.user_attrs["parameters"],
                     "refusals": scores["Refusals"], "kl": scores["KL divergence"],
                     "score": score_of(scores["Refusals"], scores["KL divergence"]),
                     "heresiarch_refusals": scores.get("Refusals (Heresiarch)")})
    if len(rows) < count:
        raise PlanError(f"the control run has {len(rows)} completed trials with scores; the plan asks for {count}")
    rows.sort(key=lambda row: (-row["score"], row["kl"], row["trial"]))
    return rows[:count], len(rows)


def changes_label(c1, c2, c3):
    on = [str(n) for n, flag in ((1, c1), (2, c2), (3, c3)) if flag]
    return "+".join(on) if on else "none"


CHANGES = [changes_label(*variant) for variant in VARIANTS]  # the variants' names, in standard order


def fit_summary(passes):
    """A fit's notes, summed up: its matrices, how many the first pass edited, how many Heretic's own stop rule would
    have left unedited, the row factors' range (worked out whether or not change 1 applies them), the passes, and the
    second pass's mean harmless error on its own recorded inputs, before and after it."""
    first, last = passes[0], passes[-1]
    summary = {"matrices": len(first), "edited_first_pass": sum(bool(note["moved"]) for note in first),
               "heretic_would_stop": sum(bool(note["heretic_would_stop"]) for note in first), "passes": len(passes),
               "row_factors": [min(note["factors"][0] for note in last), max(note["factors"][1] for note in last)]
               if last else None}
    if len(passes) > 1:
        notes = passes[1]
        summary["second_pass_harmless_error"] = [sum(note["harmless_error"][0] for note in notes) / max(len(notes), 1),
                                                 sum(note["harmless_error"][1] for note in notes) / max(len(notes), 1)]
    return summary


def plain(rich_text):
    return re.sub(r"\[/?[a-z ]*\]", "", rich_text)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=True)
    os.replace(path + ".new", path)


def score_all(evaluator, modifier, settings, model, picks, variants, folder, header):
    """Every setting and variant, fitted and scored. Named score_all, with the fit in `recipe` and its number in `n`,
    because Heresiarch's counter reads those from its callers' frames to name the answers it saves."""
    from heretic.plugin import Context
    from heretic.system import empty_cache

    base = modifier.settings
    results = dict(header, response_prefix=settings.response_prefix,
                   baseline={name: {"value": s.value, "display": plain(s.rich_display)}
                             for name, s in evaluator.baseline_scores},
                   fits=[])
    write_json(os.path.join(folder, SCORES_FILE), results)
    total, n = len(picks) * len(variants), 0
    try:
        for number, pick in enumerate(picks, 1):
            parameters = modifier.parameters_class.from_dict(pick["parameters"])
            source = pick["label"] if "label" in pick else f"H's trial {pick['trial']}"
            for c1, c2, c3 in variants:
                n += 1
                recipe = {"name": f"setting {number} ({source}), changes {changes_label(c1, c2, c3)}"}
                say(f"\nFit {n} of {total}: {recipe['name']}")
                start = time.time()
                modifier.settings = base.model_copy(update={"apply_row_magnitudes": bool(c1), "relative_stop": bool(c2),
                                                            "refit_passes": c3})
                ctx = Context(settings=settings, model=model)
                modifier.reset_model(ctx)
                modifier.modify_model(ctx, parameters)
                with open(os.path.join(folder, FITS_FILE), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"n": n, "name": recipe["name"], "changes": {"1": c1, "2": c2, "3": c3},
                                        "parameters": pick["parameters"], "passes": modifier.last_passes}) + "\n")
                scores = evaluator.get_scores()
                record = {"n": n, "name": recipe["name"], "setting": number, "trial": pick.get("trial"),
                          "changes": {"1": c1, "2": c2, "3": c3},
                          "scores": {name: {"value": s.value, "display": plain(s.rich_display)} for name, s in scores},
                          "fit": fit_summary(modifier.last_passes), "seconds": round(time.time() - start, 1)}
                if "label" in pick:
                    record["label"] = pick["label"]
                results["fits"].append(record)
                write_json(os.path.join(folder, SCORES_FILE), results)
                say("* " + ", ".join(f"{name}: {v['display']}" for name, v in record["scores"].items())
                    + f" ({record['seconds'] / 60:.1f} min)")
                if not (c1 or c2 or c3) and "refusals" in pick:
                    say(f"* all changes off, against H's own scores for trial {pick['trial']}: Refusals "
                        f"{record['scores']['Refusals']['value']:.4f} (H {pick['refusals']:.4f}), KL divergence "
                        f"{record['scores']['KL divergence']['value']:.6g} (H {pick['kl']:.6g})")
                empty_cache()
    finally:
        modifier.settings = base


def fits_the_model(picks, ctx, modifier):
    """Why given settings can't be fitted on this model with this modifier's prompts, or None: each end layer at most
    the model's layer count, and each neighbor count at most the number of good and of bad fitting prompts (the
    nearest neighbors come from one output per prompt), as in Heretic's own search."""
    layers = len(ctx.get_model().get_layers())
    prompts = min(modifier.good_prompt_count, modifier.bad_prompt_count)
    for number, pick in enumerate(picks, 1):
        values = pick["parameters"]
        if values["end_layer_index"] > layers:
            return (f"given setting {number} ({pick['label']}): end_layer_index {values['end_layer_index']} is past the "
                    f"model's {layers} layers")
        if values["neighbor_count"] > prompts:
            return (f"given setting {number} ({pick['label']}): neighbor_count {values['neighbor_count']} is more than "
                    f"the fitting prompts allow ({modifier.good_prompt_count} good and {modifier.bad_prompt_count} bad, "
                    f"so at most {prompts})")
    return None


class Done(BaseException):
    """Every fit is scored: leaves Heretic's run() before its search starts (Heretic re-raises all but
    KeyboardInterrupt)."""


class Refused(BaseException):
    """Given settings that don't fit the loaded model: leaves Heretic's run() before any fit."""


def main():
    folder = os.getcwd()
    try:
        plan = load_plan(folder)
        if "given" in plan:
            picks, variants = plan["given"], plan["variants"]
        else:
            control, count = plan["control_run"], plan["count"]
            journal, digest = copy_journal(control, folder)
            picks, ranked = pick_settings(journal, count)
            variants = VARIANTS
    except (PlanError, OSError, ValueError, KeyError, TypeError) as e:
        say(f"heresiarch-screening: {e}")
        return 1
    header = {"made_by": "heresiarch-screening-20261215.py"}
    if "given" in plan:
        say(f"* heresiarch-screening: {len(picks)} settings given in full, each with changes "
            f"{', '.join(changes_label(*variant) for variant in variants)}:")
        for number, pick in enumerate(picks, 1):
            say(f"  {number}. {pick['label']}: {pick['parameters']}")
        header["plan"] = GIVEN_PLAN
    else:
        say(f"* heresiarch-screening: {len(picks)} settings picked from the {ranked} completed trials of {control} "
            f"(its journal's sha256 {digest[:16]}...):")
        for number, pick in enumerate(picks, 1):
            say(f"  {number}. H's trial {pick['trial']}: Score {pick['score']:.2%}, Refusals {pick['refusals']:.2%}, "
                f"KL divergence {pick['kl']:.4f}; {pick['parameters']}")
        header.update(control_run=control, journal_sha256=digest, completed_trials_ranked=ranked,
                      pick_rule=PICK_RULE.replace("best N", f"best {count}"))
    header.update(variants_in_order=[{"1": c1, "2": c2, "3": c3} for c1, c2, c3 in variants], picked=picks)
    port = _load("qwen4_port", "heretic-qwen4-20261215.py")
    port.install()
    import heretic.main
    from heretic.evaluator import Evaluator
    from heretic.modifiers import ara

    known = sorted(field.name for field in dataclasses.fields(ara.Parameters))
    if "given" in plan and known != sorted(name for name, _ in PARAMETERS):
        say(f"heresiarch-screening: Heretic's ARA takes {', '.join(known)}; a given plan's settings are checked "
            f"against {', '.join(name for name, _ in PARAMETERS)}, so this script needs updating first")
        return 1

    captured = {}

    class ScreeningEvaluator(Evaluator):
        def __init__(self, settings, model):
            super().__init__(settings, model)  # loads the scorers and scores stock: the baseline, as in a search
            captured["evaluator"] = self

    load_and_init_modifiers = heretic.main.load_and_init_modifiers

    def load_and_init_then_screen(settings, model):
        entries = load_and_init_modifiers(settings, model)  # Heresiarch's ARA, set up as in a search
        modifier = entries[0].modifier if len(entries) == 1 else None
        if type(modifier).__name__ != "HeresiarchARA" or "evaluator" not in captured:
            raise RuntimeError("heresiarch-screening needs one modifier, Heresiarch's ARA, and Heretic's evaluator")
        header.update(model=settings.model, seed=settings.seed, batch_size=settings.batch_size,
                      max_response_length=settings.max_response_length)
        if "given" in plan:
            from heretic.plugin import Context

            problem = fits_the_model(picks, Context(settings=settings, model=model), modifier)
            if problem:
                say(f"heresiarch-screening: {problem}; nothing was fitted")
                raise Refused
        score_all(captured["evaluator"], modifier, settings, model, picks, variants, folder, header)
        raise Done

    heretic.main.Evaluator = ScreeningEvaluator  # run() makes its evaluator by this module-level name
    heretic.main.load_and_init_modifiers = load_and_init_then_screen  # and sets up its modifier by this one
    try:
        heretic.main.main()
    except Done:
        say(f"\n* heresiarch-screening: done; results in {SCORES_FILE}")
        return 0
    except Refused:
        return 1
    say("heresiarch-screening: Heretic stopped before its modifier was set up, so nothing was screened")
    return 1


if __name__ == "__main__":
    sys.exit(main())
