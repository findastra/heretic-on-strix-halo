#!/usr/bin/env python3
"""Checks Heresiarch's gauge study (scripts/heresiarch-gauge-20261219.py and heresiarch-gauge-report-20261219.py) on the
tiny random Qwen4 of check-heresiarch-20261215.py, on the CPU, in a few minutes, with that script's helpers:

In this process, on the tiny model loaded in BF16 (the type Qwen4 runs in), with Heresiarch's ARA and changes 1 and 3:
 1. A build saved and put back is the model that was fitted: after a reset changes the logits, putting the saved build
    back gives the fitted model's logits exactly; a second build, fitted under PyTorch's deterministic algorithms, is
    the same bit for bit (the CPU repeats itself); the deterministic algorithms are off again afterwards.
 2. "Merged" is the merge: with the build put back, the gauge's merged weights equal, bit for bit, the weights that
    Heresiarch's own merge (merged_with_row_factors, then PEFT's merge_and_unload) writes into every edited matrix, and
    the model gives the same logits both ways; in between, every stock weight comes back bit for bit and putting the
    build back again gives the fitted logits.
Then through Heretic and the port (with the screening config made tiny, as check-heresiarch-20261215.py makes it):
 3. Plans the script must refuse before Heretic starts (neither the port nor Heretic prints a line): no setting, a
    label that isn't lowercase letters and digits, two builds with one label, builds with no scoring count, and,
    against check 4's job, a rescore whose config differs, whose setting differs, whose build file changed since it
    was listed, and a build labelled like a build being rescored.
 4. A build job (job 13a's form): two builds, b1 and d1 (deterministic algorithms), each scored twice: both saved and
    listed with their sha256, every scoring of a build gives the same six scores, the answers are saved under each
    scoring's name, the two builds are the same bit for bit, and no model is saved.
 5. A rescore job (job 13b's form) on check 4's builds: each put back and scored once as adapters (the same six scores
    as check 4's, in another process) and once merged, every stock weight back bit for bit after each merged scoring,
    then a new build b3, the same bit for bit as b1.
 6. The report script on checks 4 and 5: every repeat the same, no answer differing, b1 = d1 = b3 bit for bit, stock the
    same in both jobs, and the merged scorings compared with the adapters.
 7. Job 13's two plans (configs/heresiarch-job13a-plan-20261219.json and -job13b-), read as the script reads them: job
    8's trial 93 with changes 1 and 3, as job 9 gave it; 13a builds b1, b2, d1 and d2 (the d's deterministic), each
    scored twice; 13b rescores 13a's builds once as adapters and once merged, then builds b3 and d3, scored once.
Prints one line per check (7) and exits 1 if any fails.

Usage: python check-heresiarch-gauge-20261219.py [--tiny FOLDER] [--keep FOLDER]  (as check-heresiarch-20261215.py)
By Astra.
"""
import argparse
import json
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

        warned = gauge.fit_build(modifier, ctx, parameters, deterministic=False)
        fitted = logits()
        tensors, places = gauge.build_tensors(modifier, model, parameters)
        name, digest = gauge.save_build(str(folder), "b1", tensors, places, {"made_by": gauge.MADE_BY})
        entry = {"file": name, "sha256": digest, "path": str(folder / gauge.BUILDS / name)}
        warned_d = gauge.fit_build(modifier, ctx, parameters, deterministic=True)
        tensors_d, places_d = gauge.build_tensors(modifier, model, parameters)
        deterministic_off = not torch.are_deterministic_algorithms_enabled()
        modifier.reset_model(ctx)
        reset = logits()
        loaded, loaded_places = gauge.load_build(entry)
        row_factors = heresiarch.RowFactors
        gauge.restore_build(modifier, model, ctx, parameters, loaded, loaded_places, row_factors)
        restored = logits()
        check("gauge: a build saved and put back is the model fitted; a deterministic build is the same bit for bit",
              dtype == torch.bfloat16 and not torch.equal(reset, fitted) and torch.equal(restored, fitted)
              and same_bits(tensors, loaded) and loaded_places == places and places_d == places
              and same_bits(tensors, tensors_d) and deterministic_off and warned == []
              and len(places) == 16 and all(f"{p}/factors" in tensors for p in places),
              f"model in {dtype}; {len(places)} matrices saved with A, B and row factors; logits after a reset differ: "
              f"{not torch.equal(reset, fitted)}; after putting the build back, the same as fitted: "
              f"{torch.equal(restored, fitted)}; deterministic build the same bit for bit: {same_bits(tensors, tensors_d)}"
              f" (its warnings: {len(warned_d)}), deterministic algorithms off afterwards: {deterministic_off}")

        stock_before = {id(m.base_layer): m.base_layer.weight.detach().clone()
                        for _, _, _, m in modifier._places(model, parameters)}
        stock = gauge.merge_in(modifier, model, parameters)
        emulated = {id(m.base_layer): m.base_layer.weight.detach().clone()
                    for _, _, _, m in modifier._places(model, parameters)}
        merged_logits = logits()
        hooks_out = not modifier.row_factors
        back = gauge.put_back(model, stock)
        stock_back = all(torch.equal(m.base_layer.weight.view(torch.uint8), stock_before[id(m.base_layer)].view(torch.uint8))
                         for _, _, _, m in modifier._places(model, parameters))
        gauge.restore_build(modifier, model, ctx, parameters, loaded, loaded_places, row_factors)
        again = logits()
        bases = [m.base_layer for _, _, _, m in modifier._places(model, parameters)]
        model.get_merged_model()  # Heresiarch's merge: the row factors out, PEFT's merge_and_unload, factors written in
        real_logits = logits()
        same_weights = all(torch.equal(b.weight.view(torch.uint8), emulated[id(b)].view(torch.uint8)) for b in bases)
        moved = sum(not torch.equal(emulated[id(b)], stock_before[id(b)]) for b in bases)
        gap = (merged_logits - fitted).abs().max().item() / fitted.abs().max().item()
        check("gauge: merged is Heresiarch's merge, bit for bit; the stock weights come back",
              same_weights and torch.equal(real_logits, merged_logits) and hooks_out and back == len(bases)
              and stock_back and torch.equal(again, fitted) and moved == len(bases),
              f"{len(bases)} matrices: the gauge's merged weights the same as the real merge's: {same_weights} "
              f"({moved} differ from stock); logits the same both ways: {torch.equal(real_logits, merged_logits)}; "
              f"merged against adapters, largest logit gap {gap:.1e} of their size (BF16 rounding); stock weights back "
              f"bit for bit: {stock_back}; the build put back again gives the fitted logits: {torch.equal(again, fitted)}")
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
    check("gauge, job 13b's form: the builds put back in another process score the same; merged scored; b3 = b1",
          code == 0 and order == [("b1", "adapters"), ("b1", "merged"), ("d1", "adapters"), ("d1", "merged"),
                                  ("b3", "adapters")]
          and adapters_same and len(merged) == 2 and all(values(r) is not None for r in merged)
          and log.count("stock weights back, bit for bit") == 2 and b3_same
          and [r["source"].get("name") for r in saved] == names and not (rescore_job / "saved-tiny-qwen4").exists(),
          f"exit {code}; scorings {order}; adapters the same as check 4's: {adapters_same}; merged KL "
          f"{[round(r['scores']['KL divergence']['value'], 9) for r in merged]} against adapters "
          f"{[round(first[r['build']][1], 9) for r in merged if r['build'] in first]}; stock back after each merged "
          f"scoring: {log.count('stock weights back, bit for bit')} of 2; b3 = b1 bit for bit: {b3_same}")

    # 6. The report.
    out = work / "gauge-report-tiny.json"
    result = base.python(REPORT, build_job, rescore_job, "--out", out)
    text = out.read_text(encoding="utf-8") if result.returncode == 0 and out.exists() else ""
    report = json.loads(text) if text else {}
    answers = [a["answer"] for job in (build_job, rescore_job) for part in ("", "-unseen")
               for r in base.records(job / f"answers{part}-20261215.jsonl") for a in r["answers"]
               if len(a["answer"].strip()) >= 12]
    leaked = sum(answer in text or answer in result.stdout for answer in answers)
    repeats = report.get("repeats", {})
    repeat_entries = [e for r in repeats.values() for e in r["against_first"]]
    pairs = {tuple(p["builds"]): p["tensors"] for p in report.get("builds", [])}
    stock = report.get("stock", [])
    merged_entries = report.get("merged", [])
    check("gauge report: repeats the same, b1 = d1 = b3, stock the same, merged compared, no answer's text",
          result.returncode == 0 and sorted(repeats) == ["b1", "d1"] and len(repeat_entries) == 4
          and all(e["same_scores"] and e["answers_differing_test"] == 0 and e["answers_differing_unseen"] == 0
                  for e in repeat_entries)
          and set(pairs) == {("b1", "d1"), ("b1", "b3"), ("d1", "b3")}
          and all(t.get("same_bit_for_bit") for t in pairs.values())
          and len(stock) == 2 and all(s["same_scores_as_first"] and s["answers_differing_test"] == 0 for s in stock)
          and len(merged_entries) == 2 and all(isinstance(e["answers_differing_test"], int) for e in merged_entries)
          and len(answers) > 100 and leaked == 0,
          f"exit {result.returncode}; repeats {len(repeat_entries)}, all the same: "
          f"{all(e['same_scores'] for e in repeat_entries) if repeat_entries else None}; pairs "
          f"{ {k: v.get('same_bit_for_bit') for k, v in pairs.items()} }; merged answers differing "
          f"{[e['answers_differing_test'] for e in merged_entries]}; of {len(answers)} saved answers, {leaked} appear in "
          f"the report" + ("" if result.returncode == 0 else f"; {result.stderr[-300:]}"))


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
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    failed = base.Failures.count
    print(f"{'all checks passed' if not failed else f'{failed} check(s) failed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
