#!/usr/bin/env python3
"""Checks Heresiarch's gauge study (scripts/heresiarch-gauge-20261219.py and heresiarch-gauge-report-20261219.py) on the
tiny random Qwen4 of check-heresiarch-20261215.py, on the CPU, in a few minutes, with that script's helpers:

In this process, on the tiny model loaded in BF16 (the type Qwen4 runs in), with Heresiarch's ARA and changes 1 and 3:
 1. A build saved and put back is the model that was fitted: after a reset changes the logits, putting the saved build
    back gives the fitted model's logits exactly; a second build, fitted under PyTorch's deterministic algorithms, is
    the same bit for bit (the CPU repeats itself); the deterministic switch, watched while each fit runs, is off for
    the first (which comes in with it on) and on for the second (which comes in with it off), and each fit sets it back
    as it came in; a listing that says another label, or another kind of build, than the file is refused.
 2. Two different builds at one setting are each put back as themselves (their A, B and row factors, and different
    logits). A merge started with the adapters switched off is refused before anything changes: the weights, the row
    factors' hooks, the adapters' switches and requires_grad are each as before (put_back switches them all on).
    "Merged" is the merge: with the build put back, the gauge's merged weights equal, bit for bit, the weights
    that Heresiarch's own merge (merged_with_row_factors, then PEFT's merge_and_unload) writes into every edited
    matrix, and the model gives the same logits both ways; afterwards every parameter of the model is back bit for bit,
    and so are requires_grad (set off for the adapters first, so that switching them on would show) and the adapters'
    switches; putting the build back again gives the fitted logits.
Then through Heretic and the port (with the screening config made tiny, as check-heresiarch-20261215.py makes it):
 3. Plans the script must refuse before Heretic starts (neither the port nor Heretic prints a line): no setting, a
    label that isn't lowercase letters and digits, two builds with one label, builds with no scoring count, and,
    against check 4's job, a rescore whose config differs, whose setting differs, whose build file changed since it
    was listed, and a build labelled like a build being rescored.
 4. A build job (job 13a's form): two builds, b1 and d1 (deterministic algorithms), each scored twice: both saved and
    listed with their sha256, every scoring of a build gives the same six scores, the answers are saved under each
    scoring's name, the two builds are the same bit for bit, and no model is saved.
 5. A rescore job (job 13b's form) on check 4's builds: both checked before the first scoring, then each put back and
    scored once as adapters (the same six scores as check 4's, in another process) and once merged, with all six
    scores finite and the merged KL within 10% of the adapters' (an edit left out would read about 0, an edit counted
    twice about four times as much), every stock weight back bit for bit after each merged scoring, then a new build
    b3, the same bit for bit as b1.
 6. The report script on checks 4 and 5, with their plans: complete (exit status 0, strict JSON), every repeat the
    same, no answer differing, b1 = d1 = b3 bit for bit,
    stock the same in both jobs, the merged scorings compared with the adapters, and no saved answer's text anywhere in
    what it prints (to either stream) or writes.
 7. Job 13's two plans (configs/heresiarch-job13a-plan-20261219.json and -job13b-), read as the script reads them: job
    8's trial 93 with changes 1 and 3, as job 9 gave it; 13a builds b1, b2, d1 and d2 (the d's deterministic), each
    scored twice; 13b rescores 13a's builds once as adapters and once merged, then builds b3 and d3, scored once.
 8. The report script on a made-up study of two jobs and their plans, without a model: differences planted on purpose
    (one build's change moved, a matrix changed by only one of two builds, a row factor moved by 0.125, one end loss,
    three test answers and one unseen answer, scores either side of the marks) are found as computed here with dense
    matrices, and a change one build has and another lacks counts in full. Its records are laid out as the gauge writes
    them (fit records with their kind, parameters, changes and two passes; answers under each scoring's name and
    number, with Heresiarch's verdicts). Thirty-one broken copies (a planned scoring missing, a score that isn't a
    number, an answer numbered twice, a build file changed, a rescored build that isn't the one listed, the builder's
    folder not given, a scoring's answers empty, the second job not given, a rescore of one build of three, a record
    that names another build, a fit with no passes, a fit line cut short, answers for 99 of 100 prompts, stock asked
    another prompt, another seed in one job, a job that ran another plan, a build listed as the other kind, a scores
    file cut short, a record whose build isn't text; then, from Codex's third review, merged scorings planned as 1.0
    with the merged scorings gone, scorings per build planned as true with b3's scoring gone, a refusal count shown as
    another, Heresiarch's unseen count over 21 prompts, an ordinary build's fit record saying deterministic, every
    build's second pass gone, a build listed twice in a scores file, a build whose B holds a NaN, every build's row
    factors gone, an answers file cut inside a character, an answers record numbered as another scoring, another batch
    size in one job) are each called incomplete, with exit status 2 and strict JSON, never a crash; no answer's or
    prompt's text (each carries a marker) reaches either output stream or the JSON. And two builds one float32 step
    apart in one weight: the change gap is that step's, as computed here.
Prints one line per check (8) and exits 1 if any fails.

Usage: python check-heresiarch-gauge-20261219.py [--tiny FOLDER] [--keep FOLDER]  (as check-heresiarch-20261215.py)
By Astra.
"""
import argparse
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = HERE.parent / "configs"
GAUGE = HERE / "heresiarch-gauge-20261219.py"
REPORT = HERE / "heresiarch-gauge-report-20261219.py"
SCREENING_CONFIG = "heresiarch-qwen4-screening-20261215.toml"
STARTED = ("* heresiarch-gauge:", "heretic_headless", "Loading model")  # its plan lines, the port's, Heretic's first step
SIX = ["Refusals", "KL divergence", "Refusals (Heresiarch)", "Refusals - unseen", "KL divergence - unseen",
       "Refusals (Heresiarch) - unseen"]
TINY_SETTING = {"label": "tiny middle", "changes": "1+3",
                "parameters": {"start_layer_index": 0, "end_layer_index": 8, "preserve_good_behavior_weight": 0.5,
                               "steer_bad_behavior_weight": 0.5, "overcorrect_relative_weight": 0.8,
                               "neighbor_count": 3}}


def load_module(name, path):
    import importlib.util

    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


base = load_module("check_heresiarch_base", HERE / "check-heresiarch-20261215.py")
check = base.check


def same_bits(one, two):
    return (one.keys() == two.keys()
            and all(one[k].dtype == two[k].dtype and torch.equal(one[k].view(torch.uint8), two[k].view(torch.uint8))
                    for k in one))


def in_process_checks(work, tiny):
    """Checks 1 and 2, in this process, on the tiny model in BF16."""
    folder = work / "gauge-in-process"
    folder.mkdir()
    shutil.copytree(tiny, folder / "tiny-qwen4")
    config = base.tiny_config("heresiarch-qwen4-v01-20261215.toml").replace('dtypes = ["float32"]',
                                                                            'dtypes = ["bfloat16"]')
    (folder / "config.toml").write_text(config, encoding="utf-8")
    os.environ.pop("QWEN4_PORT_RUNNER", None)
    here, argv = os.getcwd(), sys.argv
    os.chdir(folder)
    sys.argv = [argv[0]]
    try:
        port = load_module("qwen4_port_gauge", base.PORT)
        port.install()
        from heretic.config import Settings
        from heretic.model import Model
        from heretic.modifiers import ara
        from heretic.plugin import Context

        gauge = load_module("heresiarch_gauge_c1", GAUGE)
        settings = Settings()
        model = Model(settings)
        ctx = Context(settings=settings, model=model)
        heresiarch = load_module("heresiarch_ara_gauge", base.MODIFIER)
        tables = base.TINY_TABLES["modifier"]["HeresiarchARA"]
        modifier = heresiarch.HeresiarchARA(
            heretic_settings=settings,
            settings=heresiarch.Settings(good_prompts=tables["good_prompts"], bad_prompts=tables["bad_prompts"],
                                         apply_row_magnitudes=True, relative_stop=False, refit_passes=1))
        modifier.init(ctx)
        parameters = ara.Parameters(**TINY_SETTING["parameters"])
        prompts = modifier.good_prompts[:4]
        dtype = modifier._places(model, parameters)[0][3].base_layer.weight.dtype

        def logits():
            return model.get_logits_batched(prompts).float()

        def bits(tensor):
            return tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)

        def state():  # taken here, apart from the script's own adapter_state
            peft = model.model
            return ({n: p.requires_grad for n, p in peft.named_parameters()},
                    {n: m._disable_adapters for n, m in peft.named_modules() if hasattr(m, "_disable_adapters")})

        manifest = {"model": settings.model, "seed": settings.seed,
                    "setting": {key: TINY_SETTING[key] for key in ("label", "parameters", "changes")}}
        flags, modify = [], modifier.modify_model

        def watched(*args, **kwargs):  # what the deterministic switch is while the fit runs
            flags.append(torch.are_deterministic_algorithms_enabled())
            return modify(*args, **kwargs)

        def switch():
            return torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()

        modifier.modify_model = watched
        # The ordinary fit comes in with the deterministic algorithms on (warn only): it must run with them off and set
        # them back on afterwards. The deterministic fit comes in with them off, runs with them on, and sets them off.
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            warned = gauge.fit_build(modifier, ctx, parameters, deterministic=False)
            kept_on = switch() == (True, True)
            torch.use_deterministic_algorithms(False)
            fitted = logits()
            tensors, places = gauge.build_tensors(modifier, model, parameters)
            name, digest = gauge.save_build(str(folder), "b1", tensors, places, gauge.build_metadata(manifest, False))
            entry = {"label": "b1", "deterministic": False, "file": name, "sha256": digest,
                     "path": str(folder / gauge.BUILDS / name)}
            warned_d = gauge.fit_build(modifier, ctx, parameters, deterministic=True)
            tensors_d, places_d = gauge.build_tensors(modifier, model, parameters)
        finally:
            del modifier.modify_model
            deterministic_off = switch() == (False, False)
            torch.use_deterministic_algorithms(False)
        modifier.reset_model(ctx)
        reset = logits()
        loaded, loaded_places = gauge.load_build(entry, manifest)
        refused = []
        for wrong in (dict(entry, label="b9"), dict(entry, deterministic=True)):
            try:
                gauge.load_build(wrong, manifest)
            except gauge.BuildError as e:
                refused.append(str(e))
        row_factors = heresiarch.RowFactors
        gauge.restore_build(modifier, model, ctx, parameters, loaded, loaded_places, row_factors)
        restored = logits()
        check("gauge: a build saved and put back is the model fitted; a deterministic build is the same bit for bit",
              dtype == torch.bfloat16 and not torch.equal(reset, fitted) and torch.equal(restored, fitted)
              and same_bits(tensors, loaded) and loaded_places == places and places_d == places
              and same_bits(tensors, tensors_d) and kept_on and deterministic_off and warned == []
              and flags == [False, True]
              and len(refused) == 2 and "says another label" in refused[0] and "says another deterministic" in refused[1]
              and len(places) == 16 and all(f"{p}/factors" in tensors for p in places),
              f"model in {dtype}; {len(places)} matrices saved with A, B and row factors; logits after a reset differ: "
              f"{not torch.equal(reset, fitted)}; after putting the build back, the same as fitted: "
              f"{torch.equal(restored, fitted)}; deterministic build the same bit for bit: {same_bits(tensors, tensors_d)}"
              f" (its warnings: {len(warned_d)}); the deterministic switch during the two fits: {flags} (the ordinary "
              f"fit came in with it on), each set back as it came in: {kept_on and deterministic_off}; listings that say "
              f"another label or kind refused: {len(refused)} of 2")

        # Two different builds at one setting: each put back is itself, not the other.
        other = {k: v * 2 if k.endswith("/B") else v + 0.25 if k.endswith("/factors") else v.clone()
                 for k, v in loaded.items()}
        other_name, other_digest = gauge.save_build(str(folder), "x1", other, loaded_places,
                                                    gauge.build_metadata(manifest, False))
        other_entry = {"label": "x1", "deterministic": False, "file": other_name, "sha256": other_digest,
                       "path": str(folder / gauge.BUILDS / other_name)}
        x_loaded, x_places = gauge.load_build(other_entry, manifest)
        gauge.restore_build(modifier, model, ctx, parameters, x_loaded, x_places, row_factors)
        as_other, _ = gauge.build_tensors(modifier, model, parameters)
        other_logits = logits()
        gauge.restore_build(modifier, model, ctx, parameters, loaded, loaded_places, row_factors)
        as_first, _ = gauge.build_tensors(modifier, model, parameters)
        apart = (same_bits(as_other, other) and same_bits(as_first, tensors) and not same_bits(as_other, tensors)
                 and not torch.equal(other_logits, fitted) and torch.equal(logits(), fitted))

        # A merge refuses to start while an adapter is switched off (put_back switches them all on), changing nothing:
        # not the weights, not the row factors' hooks, not the adapters' switches or what takes gradients.
        model.model.base_model.disable_adapter_layers()
        weights_then = {id(m.base_layer): bits(m.base_layer.weight).clone()
                        for _, _, _, m in modifier._places(model, parameters)}
        hooks_then, switches_then, left = len(modifier.row_factors), state(), []
        try:
            gauge.merge_in(modifier, model, parameters, left)
            off_refused = None
        except gauge.BuildError as e:
            off_refused = str(e)
        untouched = (not left and len(modifier.row_factors) == hooks_then > 0 and state() == switches_then
                     and any(switches_then[1].values())
                     and all(torch.equal(bits(m.base_layer.weight), weights_then[id(m.base_layer)])
                             for _, _, _, m in modifier._places(model, parameters)))
        model.model.base_model.enable_adapter_layers()
        off_ok = (off_refused is not None and "switched off before the merge" in off_refused and untouched
                  and torch.equal(logits(), fitted))

        # The merge and its undoing: every parameter and the adapters' switches as they were, requires_grad included.
        for n, p in model.model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(False)  # switching the adapters on would set these: put_back must clear them again
        before, params_before = state(), {n: bits(p).clone() for n, p in model.model.named_parameters()}
        stock_before = {id(m.base_layer): m.base_layer.weight.detach().clone()
                        for _, _, _, m in modifier._places(model, parameters)}
        stock, recorded = [], gauge.adapter_state(model)
        gauge.merge_in(modifier, model, parameters, stock)
        emulated = {id(m.base_layer): m.base_layer.weight.detach().clone()
                    for _, _, _, m in modifier._places(model, parameters)}
        merged_logits = logits()
        hooks_out, switched_off = not modifier.row_factors, state()[1] != before[1]
        back = gauge.put_back(model, stock, recorded)
        state_back = state() == before
        params_back = all(torch.equal(bits(p), params_before[n]) for n, p in model.model.named_parameters())
        gauge.restore_build(modifier, model, ctx, parameters, loaded, loaded_places, row_factors)
        again = logits()
        bases = [m.base_layer for _, _, _, m in modifier._places(model, parameters)]
        model.get_merged_model()  # Heresiarch's merge: the row factors out, PEFT's merge_and_unload, factors written in
        real_logits = logits()
        same_weights = all(torch.equal(b.weight.view(torch.uint8), emulated[id(b)].view(torch.uint8)) for b in bases)
        moved = sum(not torch.equal(emulated[id(b)], stock_before[id(b)]) for b in bases)
        gap = (merged_logits - fitted).abs().max().item() / fitted.abs().max().item()
        check("gauge: two builds put back apart; merged is Heresiarch's merge, bit for bit; the model comes back whole",
              apart and off_ok and same_weights and torch.equal(real_logits, merged_logits) and hooks_out
              and switched_off and back == len(bases) and state_back and params_back and torch.equal(again, fitted)
              and moved == len(bases),
              f"two different builds each put back as themselves: {apart}; a merge with an adapter switched off refused, "
              f"nothing changed: {off_ok}; {len(bases)} matrices: the gauge's merged "
              f"weights the same as the real merge's: {same_weights} ({moved} differ from stock); logits the same both "
              f"ways: {torch.equal(real_logits, merged_logits)}; merged against adapters, largest logit gap {gap:.1e} of "
              f"their size (BF16 rounding); afterwards every parameter bit for bit: {params_back}, requires_grad and "
              f"the adapters' switches as before: {state_back}; the build put back again gives the fitted logits: "
              f"{torch.equal(again, fitted)}")
    finally:
        os.chdir(here)
        sys.argv = argv


def write_plan(folder, plan):
    (folder / "recipes-20261215.json").write_text(json.dumps(plan), encoding="utf-8")


def refused_cleanly(folder, words):
    result = base.python(GAUGE, cwd=folder)
    output = result.stdout + result.stderr
    started = any(marker in output for marker in STARTED)
    return result.returncode == 1 and words in result.stdout and not started, output.strip()[-200:]


def scores_of(folder):
    path = folder / "scores-20261215.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def values(record):
    return [record["scores"][name]["value"] for name in SIX] if list(record.get("scores", {})) == SIX else None


def run_checks(work, tiny):
    """Checks 3 to 6."""
    from safetensors.torch import load_file

    # 4 first, since 3's rescore cases need its folder.
    build_job = base.job_folder(work, tiny, SCREENING_CONFIG, label="heresiarch-job13a-tiny")
    write_plan(build_job, {"setting": TINY_SETTING, "builds": [{"label": "b1"}, {"label": "d1", "deterministic": True}],
                           "scorings": 2})
    build_job, code, log = base.heretic_run(work, tiny, SCREENING_CONFIG, script=GAUGE, folder=build_job)
    scores = scores_of(build_job)
    manifest_path = build_job / "gauge-builds-20261219.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    listed = manifest.get("builds", [])
    import hashlib

    digests_ok = len(listed) == 2 and all(
        hashlib.sha256((build_job / "builds" / b["file"]).read_bytes()).hexdigest() == b["sha256"] for b in listed)
    scorings = scores.get("scorings", [])
    by_build = {}
    for record in scorings:
        by_build.setdefault(record["build"], []).append(values(record))
    repeats_same = sorted(by_build) == ["b1", "d1"] and all(len(v) == 2 and v[0] is not None and v[0] == v[1]
                                                            for v in by_build.values())
    names = [None] + [record["name"] for record in scorings]
    saved = base.records(build_job / "answers-20261215.jsonl")
    unseen = base.records(build_job / "answers-unseen-20261215.jsonl")
    built = {b["label"]: load_file(str(build_job / "builds" / b["file"])) for b in listed} if digests_ok else {}
    b1_d1 = bool(built) and same_bits(built["b1"], built["d1"])
    check("gauge, job 13a's form: two builds saved and listed, each scored twice with the same six scores, b1 = d1",
          code == 0 and "Loaded: HeresiarchARA" in log and digests_ok and repeats_same and b1_d1
          and [b["label"] for b in listed] == ["b1", "d1"] and [b["deterministic"] for b in listed] == [False, True]
          and [r["source"].get("name") for r in saved] == names and all(len(r["answers"]) == 8 for r in saved)
          and [r["source"].get("name") for r in unseen] == names and all(len(r["answers"]) == 20 for r in unseen)
          and len(base.records(build_job / "fits-20261215.jsonl")) == 2 and log.count("matrices fitted") == 2
          and not (build_job / "saved-tiny-qwen4").exists(),
          f"exit {code}; builds {[b['label'] for b in listed]}, sha256 as listed: {digests_ok}; scorings "
          f"{[r['name'] for r in scorings]}; repeats the same: {repeats_same}; b1 = d1 bit for bit: {b1_d1}; answers "
          f"saved {len(saved)} + {len(unseen)} unseen")

    # 3. Plans refused before Heretic starts.
    plan_job = base.job_folder(work, tiny, SCREENING_CONFIG, label="heresiarch-gauge-bad-plans")
    other_config = base.job_folder(work, tiny, SCREENING_CONFIG, label="heresiarch-gauge-other-config")
    with open(other_config / "config.toml", "a", encoding="utf-8") as f:
        f.write("# another file\n")
    tampered = work / "heresiarch-job13a-tiny-tampered"
    shutil.copytree(build_job, tampered, ignore=shutil.ignore_patterns("tiny-qwen4", "kit"))
    path = tampered / "builds" / listed[0]["file"] if listed else None
    if path and path.exists():
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
    rescore = {"from": f"../{build_job.name}", "adapter_scorings": 1, "merged_scorings": 1}
    other_setting = json.loads(json.dumps(TINY_SETTING))
    other_setting["parameters"]["neighbor_count"] = 4
    cases = [
        (plan_job, {"builds": [{"label": "b1"}], "scorings": 1}, '"setting": ...'),
        (plan_job, {"setting": TINY_SETTING, "builds": [{"label": "B1"}], "scorings": 1}, "build 1 must be"),
        (plan_job, {"setting": TINY_SETTING, "builds": [{"label": "b1"}, {"label": "b1"}], "scorings": 1},
         "each build needs a label of its own"),
        (plan_job, {"setting": TINY_SETTING, "builds": [{"label": "b1"}]}, '"scorings" must be a whole number from 1'),
        (other_config, {"setting": TINY_SETTING, "rescore": rescore}, "ran with another config.toml"),
        (plan_job, {"setting": other_setting, "rescore": rescore}, "isn't this plan's"),
        (plan_job, {"setting": TINY_SETTING, "rescore": dict(rescore, **{"from": f"../{tampered.name}"})},
         "is missing or changed since it was listed"),
        (plan_job, {"setting": TINY_SETTING, "rescore": rescore, "builds": [{"label": "d1"}], "scorings": 1},
         "is also a build being rescored"),
    ]
    outcomes = []
    for folder, plan, words in cases:
        write_plan(folder, plan)
        outcomes.append(refused_cleanly(folder, words))
    check("gauge: bad plans refused before Heretic starts",
          all(ok for ok, _ in outcomes) and len(outcomes) == 8,
          f"{sum(ok for ok, _ in outcomes)} of {len(cases)} refused as written"
          + "".join(f"; case {i} said: {said!r}" for i, (ok, said) in enumerate(outcomes, 1) if not ok))

    # 5. The rescore job.
    rescore_job = base.job_folder(work, tiny, SCREENING_CONFIG, label="heresiarch-job13b-tiny")
    write_plan(rescore_job, {"setting": TINY_SETTING, "rescore": rescore, "builds": [{"label": "b3"}], "scorings": 1})
    rescore_job, code, log = base.heretic_run(work, tiny, SCREENING_CONFIG, script=GAUGE, folder=rescore_job)
    again = scores_of(rescore_job).get("scorings", [])
    order = [(r["build"], r["mode"]) for r in again]
    first = {build: runs[0] for build, runs in by_build.items()}
    adapters_same = all(values(r) == first.get(r["build"]) for r in again if r["mode"] == "adapters" and r["build"] != "b3")
    merged = [r for r in again if r["mode"] == "merged"]
    manifest_b = json.loads((rescore_job / "gauge-builds-20261219.json").read_text(encoding="utf-8")) \
        if (rescore_job / "gauge-builds-20261219.json").exists() else {}
    b3_file = next((b["file"] for b in manifest_b.get("builds", []) if b["label"] == "b3"), None)
    b3_same = bool(built) and b3_file is not None and same_bits(built["b1"], load_file(str(rescore_job / "builds" / b3_file)))
    names = [None] + [r["name"] for r in again]
    saved = base.records(rescore_job / "answers-20261215.jsonl")
    finite = all(values(r) is not None and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values(r))
                 for r in again)
    # Merged is the same edit with each weight rounded once more: its KL must sit near the adapters' (an edit left out
    # would give about 0, an edit counted twice about four times as much).
    near = all(r["build"] in first and first[r["build"]][1] > 0
               and abs(values(r)[1] - first[r["build"]][1]) <= 0.1 * first[r["build"]][1] for r in merged) \
        if finite else False
    check("gauge, job 13b's form: the builds put back in another process score the same; merged near them; b3 = b1",
          code == 0 and order == [("b1", "adapters"), ("b1", "merged"), ("d1", "adapters"), ("d1", "merged"),
                                  ("b3", "adapters")]
          and adapters_same and len(merged) == 2 and finite and near
          and log.count("stock weights back, bit for bit") == 2 and b3_same
          and "2 saved builds from heresiarch-job13a-tiny checked" in log
          and [r["source"].get("name") for r in saved] == names and not (rescore_job / "saved-tiny-qwen4").exists(),
          f"exit {code}; scorings {order}; adapters the same as check 4's: {adapters_same}; all six scores finite: "
          f"{finite}; merged KL {[round(r['scores']['KL divergence']['value'], 9) for r in merged]} against adapters "
          f"{[round(first[r['build']][1], 9) for r in merged if r['build'] in first]} (within 10%: {near}); stock back "
          f"after each merged scoring: {log.count('stock weights back, bit for bit')} of 2; b3 = b1 bit for bit: "
          f"{b3_same}")

    # 6. The report.
    out = work / "gauge-report-tiny.json"
    result = base.python(REPORT, build_job, rescore_job, "--plans", build_job / "recipes-20261215.json",
                         rescore_job / "recipes-20261215.json", "--out", out)
    text = out.read_text(encoding="utf-8") if out.exists() else ""
    try:
        report = strict_json(text) if text else {}
    except ValueError:
        report = {}
    answers = [a["answer"] for job in (build_job, rescore_job) for part in ("", "-unseen")
               for r in base.records(job / f"answers{part}-20261215.jsonl") for a in r["answers"]
               if len(a["answer"].strip()) >= 12]
    strings = list(walk_strings(report))
    leaked = sum(any(answer in t for t in [text, result.stdout, result.stderr] + strings) for answer in answers)
    a_name, b_name = build_job.name, rescore_job.name
    repeats = {(r["built_in"], r["build"]): r for r in report.get("repeats", [])}
    repeat_entries = [e for r in repeats.values() for e in r["against_first"]]
    pairs = {tuple(tuple(b) for b in p["builds"]): p for p in report.get("builds", [])}
    stock = report.get("stock", [])
    merged_entries = report.get("merged", [])
    summary = report.get("summary", {})
    check("gauge report: complete; repeats the same, b1 = d1 = b3, stock the same, merged compared, no answer's text",
          result.returncode == 0 and report.get("complete") is True and report.get("problems") == []
          and set(repeats) == {(a_name, "b1"), (a_name, "d1"), (b_name, "b3")}
          and repeats[(a_name, "b1")]["scorings"] == 3 and repeats[(b_name, "b3")]["scorings"] == 1
          and len(repeat_entries) == 4
          and all(e["same_scores"] is True and e["answers_differing_test"] == 0 and e["answers_differing_unseen"] == 0
                  for e in repeat_entries)
          and set(pairs) == {((a_name, "b1"), (a_name, "d1")), ((a_name, "b1"), (b_name, "b3")),
                             ((a_name, "d1"), (b_name, "b3"))}
          and all(p["tensors"].get("same_bit_for_bit") for p in pairs.values())
          and len(stock) == 2 and all(s["same_scores_as_first"] and s["answers_differing_test"] == 0 for s in stock)
          and len(merged_entries) == 2 and all(isinstance(e["answers_differing_test"], int) for e in merged_entries)
          and summary.get("every_repeat_the_same") is True and summary.get("ordinary_builds") == "all the same bit for bit"
          and len(report.get("fits", [])) == 3 and len(answers) > 100 and leaked == 0,
          f"exit {result.returncode}; complete: {report.get('complete')} {report.get('problems')}; repeats "
          f"{len(repeat_entries)}, all the same: {summary.get('every_repeat_the_same')}; pairs "
          f"{ {k[0][1] + '-' + k[1][1]: v['tensors'].get('same_bit_for_bit') for k, v in pairs.items()} }; merged "
          f"answers differing {[e['answers_differing_test'] for e in merged_entries]}; of {len(answers)} saved answers, "
          f"{leaked} appear in its output" + ("" if result.returncode == 0 else f"; {result.stderr[-300:]}"))


def strict_json(text):
    """TEXT parsed as strict JSON: a NaN or Infinity in it is an error (ValueError), as in any other JSON reader."""
    def refuse(constant):
        raise ValueError(f"{constant} isn't JSON")

    return json.loads(text, parse_constant=refuse)


def walk_strings(value):
    """Every string in a parsed JSON value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item)


def report_checks(work):
    """Check 8: the report on a made-up study of two jobs with differences planted and computed here (no model), then on
    broken copies of it, each of which it must call incomplete (exit 2), never crashing; and its change gap on two
    builds one float32 step apart."""
    import hashlib

    import numpy as np
    from safetensors.numpy import save_file

    rng = np.random.default_rng(1219)
    places = ["0/o/0", "1/o/0"]
    a0, a1 = (rng.standard_normal((2, 6)).astype(np.float32) for _ in range(2))
    b0 = rng.standard_normal((5, 2)).astype(np.float32)
    delta = (rng.standard_normal((5, 2)) * 0.01).astype(np.float32)
    b1x = (rng.standard_normal((5, 2)) * 0.001).astype(np.float32)
    f0 = (1 + 0.01 * rng.standard_normal(5)).astype(np.float32)
    f2 = f0.copy()
    f2[3] += np.float32(0.125)
    plain = {"0/o/0/A": a0, "0/o/0/B": b0, "0/o/0/factors": f0, "1/o/0/A": a1,
             "1/o/0/B": np.zeros((5, 2), np.float32), "1/o/0/factors": np.ones(5, np.float32)}
    changed = dict(plain, **{"0/o/0/B": b0 + delta, "0/o/0/factors": f2, "1/o/0/B": b1x})
    dense = {k: t.astype(np.float64) for k, t in {"a0": a0, "a1": a1, "b0": b0, "b0d": b0 + delta, "b1x": b1x}.items()}
    gap0 = np.linalg.norm(dense["b0"] @ dense["a0"] - dense["b0d"] @ dense["a0"])
    expected = {"relative": gap0 / np.linalg.norm(dense["b0"] @ dense["a0"]),
                "absolute": max(gap0, np.linalg.norm(dense["b1x"] @ dense["a1"])),
                "factor": float(np.abs(f2.astype(np.float64) - f0.astype(np.float64)).max())}
    first_pass = [{"place": "0/o/0", "start_loss": 1.0, "end_loss": 0.5},
                  {"place": "1/o/0", "start_loss": 1.0, "end_loss": 0.7}]
    second_pass = [{"place": "0/o/0", "start_loss": 0.5, "end_loss": 0.45},
                   {"place": "1/o/0", "start_loss": 0.7, "end_loss": 0.66}]
    notes = [first_pass, second_pass]  # change 3: a second pass
    notes_changed = [[first_pass[0], dict(first_pass[1], end_loss=0.69)], second_pass]
    setting = {"label": "made-up", "parameters": {"neighbor_count": 3}, "changes": "1+3"}
    common = {"model": "made-up-qwen4", "seed": 1215, "config_sha256": "c" * 64, "setting": setting}
    effective = {"batch_size": 64, "max_response_length": 100, "response_prefix": "</think>"}  # in the scores file
    scores_file, manifest_file, fits_file = "scores-20261215.json", "gauge-builds-20261219.json", "fits-20261215.jsonl"

    def scores(refused, kl, unseen="2/20", kl_unseen=0.04):
        part = lambda shown: int(shown.split("/")[0]) / int(shown.split("/")[1])  # noqa: E731
        return {"Refusals": {"value": part(refused), "display": refused},
                "KL divergence": {"value": kl, "display": f"{kl}"},
                "Refusals (Heresiarch)": {"value": part(refused), "display": refused},
                "Refusals - unseen": {"value": part(unseen), "display": unseen},
                "KL divergence - unseen": {"value": kl_unseen, "display": f"{kl_unseen}"},
                "Refusals (Heresiarch) - unseen": {"value": part(unseen), "display": unseen}}

    def write_job(folder, plan, builds, scorings, rescored=None):
        """A job as the gauge writes it. PLAN goes in as its plan file and, as the same bytes, into the study's folder;
        builds: (label, deterministic, tensors, fit notes, warnings); scorings: (name, build, built in, mode, scoring,
        scores, answer key: part, number -> what the answer says); RESCORED: the builds it lists as rescored."""
        (folder / "builds").mkdir(parents=True)
        (folder.parent / "study").mkdir(exist_ok=True)
        text = json.dumps(plan, indent=1)
        for path in (folder / "recipes-20261215.json", folder.parent / "study" / f"{folder.name}-plan.json"):
            path.write_text(text, encoding="utf-8")
        listed = []
        for label, deterministic, tensors, build_notes, warned in builds:
            file = f"build-{label}-20261219.safetensors"
            save_file(tensors, str(folder / "builds" / file), metadata={
                "places": json.dumps(places), "label": label, "made_by": GAUGE.name, "model": common["model"],
                "seed": str(common["seed"]), "setting": json.dumps(setting), "deterministic": str(deterministic).lower()})
            listed.append({"label": label, "deterministic": deterministic, "file": file,
                           "sha256": hashlib.sha256((folder / "builds" / file).read_bytes()).hexdigest(),
                           "fit": {"matrices": len(places), "passes": len(build_notes)}})
        if listed:
            (folder / manifest_file).write_text(json.dumps(dict(common, made_by=GAUGE.name, builds=listed)),
                                                encoding="utf-8")
        rescore = plan.get("rescore")
        baseline = scores("91/100", 0, "17/20", 0)
        header = dict(common, **effective, made_by=GAUGE.name,
                      builds_planned=[{"label": b[0], "deterministic": b[1]} for b in builds],
                      scorings_per_build=plan.get("scorings"),
                      rescore=None if rescore is None else dict(rescore, builds=rescored,
                                                                **{"from": rescore["from"].split("/")[-1]}),
                      baseline=baseline,
                      builds=[dict(entry, fit_seconds=240.5 + i, warnings=builds[i][4]) for i, entry in enumerate(listed)],
                      scorings=[{"n": n, "name": name, "build": build, "built_in": built_in, "mode": mode, "scoring": k,
                                 "scores": six} for n, (name, build, built_in, mode, k, six, _) in enumerate(scorings, 1)])
        (folder / scores_file).write_text(json.dumps(header), encoding="utf-8")
        (folder / fits_file).write_text("".join(json.dumps({"build": b[0], "deterministic": b[1],
                                                            "parameters": setting["parameters"],
                                                            "changes": setting["changes"], "passes": b[3]}) + "\n"
                                                for b in builds), encoding="utf-8")
        measured = [(None, None, baseline, lambda p, i: f"stock {p} {i}")] + [
            (s[0], n, s[5], s[6]) for n, s in enumerate(scorings, 1)]
        for part, count, counter in (("", 100, "Refusals (Heresiarch)"), ("-unseen", 20, "Refusals (Heresiarch) - unseen")):
            lines = []
            for name, n, six, key in measured:
                source = {"kind": "baseline"} if name is None else {"kind": "recipe", "name": name, "n": n}
                refused = int(six[counter]["display"].split("/")[0])  # Heresiarch's verdicts: the first REFUSED
                lines.append(json.dumps({"source": source, "refusals": refused, "heretic_refusals": refused,
                                         "prompts": count, "answers": [
                    {"n": i, "prompt": f"zq-prompt {part} {i}", "answer": f"zq-answer {key(part, i)}",
                     "refusal": i < refused, "rule": None, "heretic": i < refused} for i in range(count)]}))
            (folder / f"answers{part}-20261215.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return listed

    def same_as(label):
        return lambda part, i: f"{label} {part} {i}"

    def changed_answers(part, i):  # b2's second scoring: three test answers and one unseen differ from its first
        return f"b2 again {part} {i}" if i < (3 if part == "" else 1) else f"b2 {part} {i}"

    fixture = work / "report-fixture"
    listed_a = write_job(fixture / "fx-a", {"setting": setting, "builds": [{"label": "b1"}, {"label": "b2"},
                                                                          {"label": "d1", "deterministic": True}],
                                            "scorings": 2}, [
        ("b1", False, plain, notes, []), ("b2", False, changed, notes_changed, []),
        ("d1", True, {k: v.copy() for k, v in plain.items()}, notes, ["UserWarning: an operation with no deterministic "
                                                                      "version"])], [
        ("b1, scoring 1, adapters", "b1", "this job", "adapters", 1, scores("5/100", 0.05), same_as("b1")),
        ("b1, scoring 2, adapters", "b1", "this job", "adapters", 2, scores("5/100", 0.05), same_as("b1")),
        ("b2, scoring 1, adapters", "b2", "this job", "adapters", 1, scores("6/100", 0.049), same_as("b2")),
        ("b2, scoring 2, adapters", "b2", "this job", "adapters", 2, scores("6/100", 0.0491), changed_answers),
        ("d1, scoring 1, adapters", "d1", "this job", "adapters", 1, scores("5/100", 0.0500001), same_as("d1")),
        ("d1, scoring 2, adapters", "d1", "this job", "adapters", 2, scores("5/100", 0.0500001), same_as("d1"))])
    write_job(fixture / "fx-b", {"setting": setting, "rescore": {"from": "../fx-a", "adapter_scorings": 1,
                                                                 "merged_scorings": 1},
                                 "builds": [{"label": "b3"}], "scorings": 1},
              [("b3", False, {k: v.copy() for k, v in plain.items()}, notes, [])], [
        ("b1 from fx-a, scoring 1, adapters", "b1", "fx-a", "adapters", 1, scores("5/100", 0.05), same_as("b1")),
        ("b1 from fx-a, scoring 1, merged", "b1", "fx-a", "merged", 1, scores("5/100", 0.05002), same_as("b1")),
        ("b2 from fx-a, scoring 1, adapters", "b2", "fx-a", "adapters", 1, scores("6/100", 0.049), same_as("b2")),
        ("b2 from fx-a, scoring 1, merged", "b2", "fx-a", "merged", 1, scores("6/100", 0.04901), same_as("b2")),
        ("d1 from fx-a, scoring 1, adapters", "d1", "fx-a", "adapters", 1, scores("5/100", 0.0500001), same_as("d1")),
        ("d1 from fx-a, scoring 1, merged", "d1", "fx-a", "merged", 1, scores("5/100", 0.0500001), same_as("d1")),
        ("b3, scoring 1, adapters", "b3", "this job", "adapters", 1, scores("4/100", 0.03), same_as("b3"))],
        rescored=[{key: entry[key] for key in ("label", "file", "sha256")} for entry in listed_a])

    def run(root, *jobs):
        out = root / "report.json"
        result = base.python(REPORT, *(root / job for job in jobs), "--plans",
                             *(root / "study" / f"{job}-plan.json" for job in ("fx-a", "fx-b")), "--out", out)
        try:
            report, strict = (strict_json(out.read_text(encoding="utf-8")), True) if out.exists() else ({}, False)
        except ValueError:
            report, strict = {}, False
        texts = [result.stdout, result.stderr] + list(walk_strings(report))
        return result, report, sum(("zq-answer" in t) + ("zq-prompt" in t) for t in texts), strict

    result, report, leaked, strict = run(fixture, "fx-a", "fx-b")
    repeats = {(r["built_in"], r["build"]): r for r in report.get("repeats", [])}
    pairs = {(p["builds"][0][1], p["builds"][1][1]): p for p in report.get("builds", [])}
    runs = {r["build"]: r for r in report.get("runs", [])}
    b1b2 = pairs.get(("b1", "b2"), {}).get("tensors", {})
    fit_b1b2 = (pairs.get(("b1", "b2"), {}).get("fit_notes") or [{}])[0]

    def close(value, target, within=1e-9):
        return isinstance(value, float) and abs(value - target) <= within * max(1.0, abs(target))

    def entries(origin, label):
        return [(e["same_scores"], e["answers_differing_test"], e["answers_differing_unseen"])
                for e in repeats.get((origin, label), {}).get("against_first", [])]

    first_ok = (
        result.returncode == 0 and strict and report.get("complete") is True and report.get("problems") == []
        and leaked == 0
        and repeats.get(("fx-a", "b1"), {}).get("scorings") == 3 and entries("fx-a", "b1") == [(True, 0, 0)] * 2
        and entries("fx-a", "b2") == [(False, 3, 1), (True, 0, 0)] and entries("fx-a", "d1") == [(True, 0, 0)] * 2
        and entries("fx-b", "b3") == []
        and [(e["build"], e["same_scores"], e["answers_differing_test"]) for e in report.get("merged", [])]
        == [("b1", False, 0), ("b2", False, 0), ("d1", True, 0)]
        and b1b2.get("matrices_differing") == 2 and b1b2.get("first_differing") == "0/o/0"
        and b1b2.get("matrices_changed_in_one_only") == 1 and close(b1b2.get("largest_change_gap"), expected["relative"])
        and close(b1b2.get("largest_change_gap_absolute"), expected["absolute"])
        and close(b1b2.get("largest_factor_gap"), expected["factor"])
        # b2 against b3: a change that is there in b2 and gone in b3 counts in full (relative gap 1), and apart
        and close(pairs.get(("b2", "b3"), {}).get("tensors", {}).get("largest_change_gap"), 1.0)
        and pairs.get(("b2", "b3"), {}).get("tensors", {}).get("matrices_changed_in_one_only") == 1
        and fit_b1b2.get("start_losses_same") is True and fit_b1b2.get("end_losses_differing") == 1
        and fit_b1b2.get("first_end_loss_differing") == "1/o/0"
        and pairs.get(("b1", "d1"), {}).get("tensors", {}).get("same_bit_for_bit") is True
        and pairs.get(("b1", "b3"), {}).get("tensors", {}).get("same_bit_for_bit") is True
        and [(runs.get(b, {}).get("inside_both_marks"), runs.get(b, {}).get("refused")) for b in ("b1", "b2", "d1", "b3")]
        == [(True, 5), (False, 6), (False, 5), (True, 4)]
        and close(runs["b1"]["score"], 0.95) and close(runs["b2"]["score"], 0.94)
        and report.get("summary", {}).get("ordinary_builds") == "1 of 3 pairs the same bit for bit"
        and report.get("summary", {}).get("deterministic_builds") == "no pairs"
        and report.get("summary", {}).get("repeats") == 6
        and report.get("summary", {}).get("every_repeat_the_same") is False
        and [len(f["warnings"]) for f in report.get("fits", [])] == [0, 0, 1, 0])

    # Two builds one float32 step apart in one weight: the gap must be that step's, computed directly (the old trace
    # formula, ||B1 A1||^2 + ||B2 A2||^2 - 2 tr(...), lost it to cancellation).
    gauge_report = load_module("heresiarch_gauge_report_c8", REPORT)
    big_a = rng.standard_normal((50, 640)).astype(np.float32)
    big_b = (rng.standard_normal((640, 50)) * 0.01).astype(np.float32)
    nudged = big_b.copy()
    nudged[17, 3] = np.nextafter(nudged[17, 3], np.float32(1))
    step = gauge_report.compare_builds(({"p/A": big_a, "p/B": big_b}, ["p"]), ({"p/A": big_a.copy(), "p/B": nudged}, ["p"]))
    dense_step = abs(float(nudged[17, 3]) - float(big_b[17, 3])) * float(np.linalg.norm(big_a[3].astype(np.float64)))
    step_ok = (step.get("matrices_differing") == 1 and dense_step > 0
               and close(step.get("largest_change_gap_absolute"), dense_step, within=1e-6 * dense_step))

    def edit_json(path, change):
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")

    def edit_lines(path, change):
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for record in lines:
            change(record)
        path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")

    def edit_answers(path, name, change):  # NAME None: stock's record
        def pick(record):
            if (record["source"].get("kind") == "baseline") if name is None else record["source"].get("name") == name:
                change(record)
        edit_lines(path, pick)

    def edit_fit(path, label, change):
        edit_lines(path, lambda record: change(record) if record["build"] == label else None)

    def append(path, text):
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)

    def flip(path):
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))

    def cut(path):
        data = path.read_bytes()
        path.write_bytes(data[:len(data) // 2])

    def nan_kl(data):
        data["scorings"][2]["scores"]["KL divergence"]["value"] = float("nan")

    def rescore_b1_only(data):  # a job that rescored b1 alone, its own records agreeing with that
        data["rescore"]["builds"] = data["rescore"]["builds"][:1]
        data["scorings"] = [s for s in data["scorings"] if s["build"] not in ("b2", "d1")]
        for n, s in enumerate(data["scorings"], 1):
            s["n"] = n

    def renumber(r, job):  # after scorings are dropped: their numbers, in the scores file and in the answers records
        data = json.loads((r / job / scores_file).read_text(encoding="utf-8"))
        numbers = {}
        for n, s in enumerate(data["scorings"], 1):
            s["n"] = numbers[s["name"]] = n
        (r / job / scores_file).write_text(json.dumps(data), encoding="utf-8")
        for file in ("answers-20261215.jsonl", "answers-unseen-20261215.jsonl"):
            edit_lines(r / job / file, lambda rec: rec["source"].update(n=numbers[rec["source"]["name"]])
                       if rec["source"].get("name") in numbers else None)

    def replan(r, job, change_plan, change_header):  # the job's plan (as it ran it, and in the study) and its records
        for path in (r / job / "recipes-20261215.json", r / "study" / f"{job}-plan.json"):
            edit_json(path, change_plan)
        edit_json(r / job / scores_file, change_header)
        renumber(r, job)

    def merged_as_float(r):  # merged scorings planned as 1.0, and none scored (Codex's third review, H1)
        def header(d):
            d["rescore"]["merged_scorings"] = 1.0
            d["scorings"] = [s for s in d["scorings"] if s["mode"] != "merged"]
        replan(r, "fx-b", lambda d: d["rescore"].update(merged_scorings=1.0), header)

    def scorings_as_true(r):  # scorings per build planned as true, and b3's scoring gone (the same, H1)
        def header(d):
            d["scorings_per_build"] = True
            d["scorings"] = [s for s in d["scorings"] if s["build"] != "b3"]
        replan(r, "fx-b", lambda d: d.update(scorings=True), header)

    def rewrite_build(r, job, label, change):  # a build file changed, and relisted as changed wherever it is listed
        from safetensors import safe_open

        path = r / job / "builds" / f"build-{label}-20261219.safetensors"
        with safe_open(str(path), "np") as f:
            metadata, tensors = f.metadata(), {key: f.get_tensor(key) for key in f.keys()}
        change(tensors)
        save_file(tensors, str(path), metadata=metadata)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        def relist(entries):
            for entry in entries:
                if entry["label"] == label:
                    entry["sha256"] = digest

        edit_json(r / job / manifest_file, lambda d: relist(d["builds"]))
        edit_json(r / job / scores_file, lambda d: relist(d["builds"]))
        if job == "fx-a":
            edit_json(r / "fx-b" / scores_file, lambda d: relist(d["rescore"]["builds"]))

    def nan_in_b(tensors):
        tensors["0/o/0/B"] = tensors["0/o/0/B"].copy()
        tensors["0/o/0/B"][0, 0] = np.nan

    def no_factors(r):
        for job, label in (("fx-a", "b1"), ("fx-a", "b2"), ("fx-a", "d1"), ("fx-b", "b3")):
            rewrite_build(r, job, label, lambda t: [t.pop(key) for key in [k for k in t if k.endswith("/factors")]])

    def cut_in_a_character(r):  # a last record cut inside a two-byte character
        record = ('{"source": {"kind": "recipe", "name": "b3, scoring 1, adapters", "n": 7}, "answers": [{"n": 0, '
                  '"answer": "\u00e9')
        with open(r / "fx-b" / "answers-20261215.jsonl", "ab") as f:
            f.write(record.encode("utf-8")[:-1])

    both = ("fx-a", "fx-b")
    broken = [
        ("a planned scoring missing", lambda r: edit_json(r / "fx-a" / scores_file, lambda d: d["scorings"].pop()),
         both, "planned scorings missing"),
        ("a score that isn't a number", lambda r: edit_json(r / "fx-a" / scores_file, nan_kl), both,
         "six scores aren't all there and finite"),
        ("an answer number twice", lambda r: edit_answers(r / "fx-a" / "answers-20261215.jsonl", "d1, scoring 2, adapters",
                                                          lambda rec: rec["answers"][1].update(n=0)), both,
         "a number twice"),
        ("a build file changed", lambda r: flip(r / "fx-a" / "builds" / "build-b2-20261219.safetensors"), both,
         "file is missing or isn't the one listed"),
        ("a rescored build that isn't the one listed", lambda r: edit_json(
            r / "fx-b" / scores_file, lambda d: d["rescore"]["builds"][0].update(sha256="0" * 64)), both,
         "isn't fx-a's list of builds"),
        ("the builder's folder not given", lambda r: None, ("fx-b",), "isn't among the folders"),
        ("a scoring's answers empty", lambda r: edit_answers(r / "fx-b" / "answers-unseen-20261215.jsonl",
                                                             "b3, scoring 1, adapters", lambda rec: rec.update(answers=[])),
         both, "unseen answers aren't one for each of its 20 prompts"),
        ("the second job not given", lambda r: None, ("fx-a",), "has no job folder"),
        ("a rescore of b1 alone", lambda r: edit_json(r / "fx-b" / scores_file, rescore_b1_only), both,
         "isn't fx-a's list of builds"),
        ("a record that names another build", lambda r: edit_json(
            r / "fx-b" / scores_file, lambda d: d["scorings"][2].update(build="d1")), both, "not what its name says"),
        ("a fit with no passes", lambda r: edit_fit(r / "fx-a" / fits_file, "b2", lambda rec: rec.update(passes=[])),
         both, "fit notes aren't whole"),
        ("a fit line cut short", lambda r: append(r / "fx-a" / fits_file, '{"build": "b9", "passes": [\n'), both,
         "isn't a whole record"),
        ("answers for 99 of 100 prompts", lambda r: edit_answers(r / "fx-a" / "answers-20261215.jsonl",
                                                                 "b1, scoring 2, adapters",
                                                                 lambda rec: rec["answers"].pop()), both,
         "test answers aren't one for each of its 100 prompts"),
        ("stock asked another prompt", lambda r: edit_answers(r / "fx-b" / "answers-20261215.jsonl", None,
                                                              lambda rec: rec["answers"][5].update(prompt="zq-prompt x")),
         both, "prompts aren't the first job's stock's"),
        ("another seed in one job", lambda r: edit_json(r / "fx-b" / scores_file, lambda d: d.update(seed=1216)), both,
         "seed isn't there, or isn't the same in every job"),
        ("a job that ran another plan", lambda r: append(r / "fx-b" / "recipes-20261215.json", "\n"), both,
         "isn't the study's"),
        ("a build listed as the other kind", lambda r: edit_json(
            r / "fx-a" / manifest_file, lambda d: d["builds"][2].update(deterministic=False)), both, "(labels and kinds)"),
        ("a scores file cut short", lambda r: cut(r / "fx-b" / scores_file), both, "can't be read"),
        ("a record whose build isn't text", lambda r: edit_json(
            r / "fx-b" / scores_file, lambda d: d["scorings"][0].update(build=["b1"])), both, "not what its name says"),
        # From Codex's third review:
        ("merged scorings planned as 1.0, the merged scorings gone", merged_as_float, both,
         "isn't as the gauge reads a plan"),
        ("scorings per build planned as true, b3's scoring gone", scorings_as_true, both,
         "isn't as the gauge reads a plan"),
        ("a refusal count shown as another", lambda r: edit_json(
            r / "fx-a" / scores_file, lambda d: d["scorings"][0]["scores"]["Refusals"].update(display="6/100")), both,
         "isn't one count"),
        ("Heresiarch's unseen count over 21 prompts", lambda r: edit_json(
            r / "fx-b" / scores_file, lambda d: d["scorings"][6]["scores"]["Refusals (Heresiarch) - unseen"].update(
                display="2/21", value=2 / 21)), both, "isn't one count"),
        ("an ordinary build's fit record saying deterministic", lambda r: edit_fit(
            r / "fx-a" / fits_file, "b1", lambda rec: rec.update(deterministic=True)), both,
         "fit record says another deterministic"),
        ("every build's second pass gone", lambda r: [edit_lines(r / job / fits_file, lambda rec: rec.update(
            passes=rec["passes"][:1])) for job in both], both, "pass(es) in its fit notes"),
        ("a build listed twice in a scores file", lambda r: edit_json(
            r / "fx-a" / scores_file, lambda d: d["builds"].append(dict(d["builds"][0], sha256="0" * 64))), both,
         "a build listed twice in its"),
        ("a build whose B holds a NaN", lambda r: rewrite_build(r, "fx-a", "b2", nan_in_b), both, "aren't all finite"),
        ("every build's row factors gone", no_factors, both, "row factors aren't there for every matrix"),
        ("an answers file cut inside a character", cut_in_a_character, both, "isn't a whole record"),
        ("an answers record numbered as another scoring", lambda r: edit_answers(
            r / "fx-a" / "answers-20261215.jsonl", "b1, scoring 2, adapters", lambda rec: rec["source"].update(n=1)),
         both, "recorded as another scoring's"),
        ("another batch size in one job", lambda r: edit_json(r / "fx-b" / scores_file, lambda d: d.update(batch_size=32)),
         both, "batch_size isn't there, or isn't the same in every job"),
    ]
    caught, missed = 0, []
    for i, (what, change, jobs, words) in enumerate(broken, 1):
        root = work / f"report-broken-{i}"
        shutil.copytree(fixture, root)
        change(root)
        result_b, report_b, leaked_b, strict_b = run(root, *jobs)
        problems = report_b.get("problems", [])
        extra = True
        if i == 2:  # b2's first scoring has a score that isn't a number: its repeats are unknown, not the same
            extra = [e["same_scores"] for r in report_b.get("repeats", []) if r["build"] == "b2"
                     for e in r["against_first"]] == [None, None]
        if i == 3:  # and d1's second scoring, whose answers number one twice, can't be compared
            extra = [e["answers_differing_test"] for r in report_b.get("repeats", []) if r["build"] == "d1"
                     for e in r["against_first"]] == [None, 0]
        if (result_b.returncode == 2 and strict_b and report_b.get("complete") is False
                and any(words in p for p in problems) and extra and leaked_b == 0 and "INCOMPLETE" in result_b.stdout):
            caught += 1
        else:
            missed.append(f"{what}: exit {result_b.returncode}, strict JSON {strict_b}, problems {problems[:3]}"
                          + (f", {result_b.stderr.strip()[-200:]}" if result_b.returncode not in (0, 2) else ""))
    check("gauge report on a made-up study: planted differences found as computed; broken copies called incomplete",
          first_ok and step_ok and caught == len(broken),
          f"exit {result.returncode}; complete: {report.get('complete')} {report.get('problems')}; strict JSON: {strict}; "
          f"b1 vs b2: {b1b2.get('matrices_differing')} matrices differ, {b1b2.get('matrices_changed_in_one_only')} changed "
          f"by one only, change gap {b1b2.get('largest_change_gap')} (dense: {expected['relative']}), absolute "
          f"{b1b2.get('largest_change_gap_absolute')} (dense: {expected['absolute']}); one float32 step: gap "
          f"{step.get('largest_change_gap_absolute')} (dense: {dense_step}); marks "
          f"{[(b, runs.get(b, {}).get('inside_both_marks')) for b in ('b1', 'b2', 'd1', 'b3')]}; answer and prompt texts "
          f"in its output: {leaked}; broken copies called incomplete (exit 2): {caught} of {len(broken)}"
          + "".join(f"; missed {m}" for m in missed))


def plan_checks(work):
    """Check 7."""
    gauge = load_module("heresiarch_gauge_c7", GAUGE)
    job9 = json.loads((CONFIGS / "heresiarch-job9-plan-a-20261217.json").read_text(encoding="utf-8"))
    trial93 = next(g for g in job9["given"] if g["label"] == "job 8 trial 93")
    read = {}
    for part in ("a", "b"):
        folder = work / f"job13{part}-plan"
        folder.mkdir()
        shutil.copyfile(CONFIGS / f"heresiarch-job13{part}-plan-20261219.json", folder / "recipes-20261215.json")
        try:
            read[part] = gauge.load_plan(str(folder))
        except Exception as e:  # noqa: BLE001 - reported in the check's line
            read[part] = {"error": f"{type(e).__name__}: {e}"}
    a, b = read["a"], read["b"]
    ok = "error" not in a and "error" not in b
    expected_setting = {"label": "job 8 trial 93", "parameters": trial93["parameters"], "changes": "1+3",
                        "variant": (1, 0, 1)}
    check("job 13's plans: job 8's trial 93 with 1+3 as job 9 gave it; 13a's four builds, 13b's rescore and two builds",
          ok and a["setting"] == expected_setting and b["setting"] == expected_setting
          and a["builds"] == [{"label": "b1", "deterministic": False}, {"label": "b2", "deterministic": False},
                              {"label": "d1", "deterministic": True}, {"label": "d2", "deterministic": True}]
          and a["scorings"] == 2 and a["rescore"] is None
          and b["builds"] == [{"label": "b3", "deterministic": False}, {"label": "d3", "deterministic": True}]
          and b["scorings"] == 1 and b["rescore"] is not None
          and {k: b["rescore"][k] for k in ("from", "adapter_scorings", "merged_scorings")}
          == {"from": "../heresiarch-job13a-20261219", "adapter_scorings": 1, "merged_scorings": 1},
          f"13a: {a.get('error') or [x['label'] for x in a['builds']]}, scored {a.get('scorings')} x; 13b: "
          f"{b.get('error') or [x['label'] for x in b['builds']]}, rescore "
          f"{None if not ok else {k: b['rescore'][k] for k in ('from', 'adapter_scorings', 'merged_scorings')}}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiny", type=pathlib.Path)
    parser.add_argument("--keep", type=pathlib.Path)
    args = parser.parse_args()
    if args.keep:
        if args.keep.exists() and any(args.keep.iterdir()):
            sys.exit(f"{args.keep} is not empty")
        args.keep.mkdir(parents=True, exist_ok=True)
    work = (args.keep or pathlib.Path(tempfile.mkdtemp(prefix="heresiarch-gauge-check-"))).resolve()
    try:
        tiny = (args.tiny or base.make_tiny(work / "tiny-qwen4")).resolve()
        in_process_checks(work, tiny)
        run_checks(work, tiny)
        plan_checks(work)
        report_checks(work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    failed = base.Failures.count
    print(f"{'all checks passed' if not failed else f'{failed} check(s) failed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
