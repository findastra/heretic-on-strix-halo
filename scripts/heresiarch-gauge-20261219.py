#!/usr/bin/env python3
"""Heresiarch's gauge study (job 13): of the spread between runs of one setting, how much comes from the fit and how
much from the measuring.

Job 9 (reports/heresiarch-v01-20261215.md) fitted settings three times each, each time in a new process, and the
numbers moved from run to run (one setting from 3 to 7 refusals of 100, another from 0.0516 to 0.0634 in KL divergence).
Every run built the model again, so a run's numbers mix the fit's spread with the measuring's. This script keeps the
two apart. It runs as a Heretic job, like heresiarch-screening-20261215.py (whose plan checks it reuses), in a folder
that holds Heretic's config.toml and the plan, recipes-20261215.json (the scoring wrapper's name for its input file).
scripts/qwen4-score-copies-20261215.sh starts it with QWEN4_SCORER=heresiarch-gauge-20261219.py and
QWEN4_RUN_CONFIG=heresiarch-qwen4-screening-20261215.toml, so the model, prompts, counters and batch size are the
screening's and job 9's.

Heretic loads the model, scores stock Qwen4 (the baseline) and sets up Heresiarch's ARA, as in a search. Then, where
Heretic would start its search, this script takes over and, in this order:
1. Rescoring, when the plan names an earlier gauge job: every build that job saved is first checked against this
   model (below); then each is put back exactly (every edited matrix's LoRA A and B, and its row factors, bit for bit,
   on the same stock model) and scored again as "adapters": the adapters and row factors in place, as a search scores
   a trial. Then, if the plan asks, as "merged": each edited matrix replaced by the weight Heresiarch's merge would save
   for it (W + B A by PEFT's own merge, then times its row factors, each step rounded to the model's type, as
   heresiarch-ara-20261215.py writes them), with the row factors removed and every adapter switched off, so the model
   computes what the saved model would. Afterwards (also when a merge stops partway) every stock weight is put back and
   checked bit for bit, the adapters are switched on again, and every parameter gets back the requires_grad it had
   (switching adapters on sets it), checked against a record taken before the merge. The row factors stay off until
   the next build is put back or fitted: both start from a reset model and hook their own.
2. Builds: the plan's setting is fitted once per build, from a reset model, as a search fits a trial (with Heretic's
   seed, so every build starts from the same A). An ordinary build is fitted with PyTorch's deterministic algorithms
   switched off, and a "deterministic" build with them switched on, warn only (an operation with no deterministic
   version still runs, and its warning is noted); after either fit the switch is put back as it was before the fit,
   so every scoring runs with it as the job started. Each build is saved in builds/ (a safetensors file holding each
   edited matrix's A, B and row factors), listed with its sha256 in gauge-builds-20261219.json, and scored as
   "adapters" as many times as the plan says.
After every scoring, scores-20261215.json gets its six scores; after every build, fits-20261215.jsonl gets its fit
notes. Heresiarch's counter saves the answers under each scoring's name. The script exits 0 once everything is
scored, before Heretic's search starts, and saves no model.

The plan:
  {"setting": {"label": a name, "parameters": ARA's six values, "changes": one variant, such as "1+3"},
   "builds": [{"label": 1 to 16 lowercase letters and digits, optionally "deterministic": true}, ...],
   "scorings": how many times each build is scored, from 1 (needed when there are builds),
   "rescore": optional, {"from": an earlier gauge job's folder (absolute, or relative to this one),
                         "adapter_scorings": from 1, "merged_scorings": from 0}}
It is checked before Heretic starts. The setting is checked as heresiarch-screening-20261215.py checks a given one, and
each label must be unique, also against the builds being rescored. For a rescore, the earlier job's config.toml must
be the same file as this one's (by sha256) and the one its builds were made with (the sha256 in its manifest), its
builds must be listed, each under its own label's file name, each file's sha256 must match the list, and its setting
must be the plan's. Once the model is loaded and stock is scored (Heretic's evaluator scores stock as it starts), and
before any fit or scoring of a build, more checks: the earlier job's model and seed are this one's, the setting fits
the model (end layer, neighbors), and every rescored build's file says what its listing says (label, model, seed,
setting, deterministic or not) and holds the setting's matrices in the fit's order, with the shapes and types of this
model's adapters.
scripts/heresiarch-gauge-report-20261219.py compares the results (counts and checksums only).
By Astra.
"""
import datetime
import importlib.util
import json
import os
import re
import sys
import time
import warnings

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_FILE = "recipes-20261215.json"
SCORES_FILE = "scores-20261215.json"
FITS_FILE = "fits-20261215.jsonl"
CONFIG_FILE = "config.toml"
MANIFEST = "gauge-builds-20261219.json"
BUILDS = "builds"
MADE_BY = "heresiarch-gauge-20261219.py"
LABEL = re.compile(r"[a-z0-9]{1,16}")
MATRIX_PARTS = ("A", "B", "factors")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


screening = _load("heresiarch_screening_for_gauge", "heresiarch-screening-20261215.py")
sha256_file, fit_summary, plain, write_json = (screening.sha256_file, screening.fit_summary, screening.plain,
                                              screening.write_json)


def say(*args):
    print(*args, flush=True)


class PlanError(Exception):
    pass


class BuildError(Exception):
    """A saved build that can't be put back exactly, or stock weights that didn't come back bit for bit."""


def whole(value, low):
    return type(value) is int and value >= low


def load_plan(folder):
    """The plan in FOLDER, checked: {"setting": {"label", "parameters", "changes", "variant"}, "builds": [{"label",
    "deterministic"}], "scorings", "rescore": None or {"from", "adapter_scorings", "merged_scorings"}}."""
    if os.path.exists(os.path.join(folder, MANIFEST)) or os.path.exists(os.path.join(folder, BUILDS)):
        raise PlanError(f"this folder already has {MANIFEST} or {BUILDS}/: a gauge job needs a folder of its own")
    with open(os.path.join(folder, PLAN_FILE), encoding="utf-8") as f:
        plan = json.load(f)
    if not isinstance(plan, dict) or "setting" not in plan or set(plan) - {"setting", "builds", "scorings", "rescore"}:
        raise PlanError(f'{PLAN_FILE} must be {{"setting": ..., "builds": [...], "scorings": n, "rescore": ...}} '
                        f'("builds" and "scorings", or "rescore", or both)')
    setting = plan["setting"]
    if not isinstance(setting, dict) or set(setting) != {"label", "parameters", "changes"}:
        raise PlanError(f'{PLAN_FILE}: "setting" must be {{"label": a name, "parameters": ARA\'s six values, '
                        f'"changes": one variant}}')
    try:
        checked = screening.given_plan({"given": [{"label": setting["label"], "parameters": setting["parameters"]}],
                                        "changes": [setting["changes"]]})
    except screening.PlanError as e:
        raise PlanError(str(e)) from None
    builds = plan.get("builds", [])
    if not isinstance(builds, list):
        raise PlanError(f'{PLAN_FILE}: "builds" must be a list')
    checked_builds = []
    for number, build in enumerate(builds, 1):
        if (not isinstance(build, dict) or "label" not in build or set(build) - {"label", "deterministic"}
                or not isinstance(build["label"], str) or not LABEL.fullmatch(build["label"])
                or not isinstance(build.get("deterministic", False), bool)):
            raise PlanError(f'{PLAN_FILE}: build {number} must be {{"label": 1 to 16 lowercase letters and digits, '
                            f'optionally "deterministic": true or false}}')
        checked_builds.append({"label": build["label"], "deterministic": build.get("deterministic", False)})
    labels = [build["label"] for build in checked_builds]
    if len(set(labels)) != len(labels):
        raise PlanError(f"{PLAN_FILE}: each build needs a label of its own")
    scorings = plan.get("scorings")
    if checked_builds and not whole(scorings, 1):
        raise PlanError(f'{PLAN_FILE}: "scorings" must be a whole number from 1 when there are builds')
    if not checked_builds and "scorings" in plan:
        raise PlanError(f'{PLAN_FILE}: "scorings" counts the scorings of each build, and there are no builds')
    rescore = plan.get("rescore")
    if rescore is not None:
        if (not isinstance(rescore, dict) or set(rescore) != {"from", "adapter_scorings", "merged_scorings"}
                or not isinstance(rescore["from"], str) or not rescore["from"]
                or not whole(rescore["adapter_scorings"], 1) or not whole(rescore["merged_scorings"], 0)):
            raise PlanError(f'{PLAN_FILE}: "rescore" must be {{"from": a gauge job\'s folder, "adapter_scorings": a '
                            f'whole number from 1, "merged_scorings": a whole number from 0}}')
        rescore = dict(rescore, folder=os.path.normpath(os.path.join(folder, rescore["from"])))
    if not checked_builds and rescore is None:
        raise PlanError(f"{PLAN_FILE}: the plan has no builds and nothing to rescore")
    variant = checked["variants"][0]
    return {"setting": {"label": checked["given"][0]["label"], "parameters": checked["given"][0]["parameters"],
                        "changes": screening.changes_label(*variant), "variant": variant},
            "builds": checked_builds, "scorings": scorings, "rescore": rescore}


def earlier_builds(folder, plan):
    """The earlier gauge job's manifest, checked against this job and the plan, with each build's path."""
    source = plan["rescore"]["folder"]
    if os.path.normcase(os.path.abspath(source)) == os.path.normcase(os.path.abspath(folder)):
        raise PlanError(f"{PLAN_FILE}: a gauge job can't rescore its own builds")
    try:
        with open(os.path.join(source, MANIFEST), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError) as e:
        raise PlanError(f"the earlier gauge job's {MANIFEST} can't be read: {e}") from None
    config = sha256_file(os.path.join(folder, CONFIG_FILE))
    if sha256_file(os.path.join(source, CONFIG_FILE)) != config:
        raise PlanError(f"the earlier gauge job ran with another {CONFIG_FILE}; rescoring needs the same file")
    if not isinstance(manifest, dict) or manifest.get("made_by") != MADE_BY:
        raise PlanError(f"{os.path.join(source, MANIFEST)} wasn't written by {MADE_BY}")
    if manifest.get("config_sha256") != config:
        raise PlanError(f"the earlier gauge job's builds were made with another {CONFIG_FILE} than its folder holds now")
    setting = manifest.get("setting") or {}
    if setting.get("parameters") != plan["setting"]["parameters"] or setting.get("changes") != plan["setting"]["changes"]:
        raise PlanError(f"the earlier gauge job's setting ({setting.get('parameters')}, changes {setting.get('changes')}) "
                        f"isn't this plan's")
    builds = manifest.get("builds")
    if not isinstance(builds, list) or not builds:
        raise PlanError("the earlier gauge job lists no builds")
    mine = {build["label"] for build in plan["builds"]}
    seen = set()
    for entry in builds:
        if (not isinstance(entry, dict) or not isinstance(entry.get("label"), str) or not LABEL.fullmatch(entry["label"])
                or entry["label"] in seen or entry.get("file") != f"build-{entry['label']}-20261219.safetensors"
                or not isinstance(entry.get("sha256"), str) or not isinstance(entry.get("deterministic"), bool)):
            raise PlanError(f"the earlier gauge job's {MANIFEST} has a malformed build entry (each build is listed "
                            f"once, under its own label's file name, with its sha256 and whether it is deterministic)")
        seen.add(entry["label"])
        if entry["label"] in mine:
            raise PlanError(f"{PLAN_FILE}: build label {entry['label']} is also a build being rescored; use another")
        entry["path"] = os.path.join(source, BUILDS, entry["file"])
        if not os.path.isfile(entry["path"]) or sha256_file(entry["path"]) != entry["sha256"]:
            raise PlanError(f"the earlier gauge job's {entry['file']} is missing or changed since it was listed")
    return manifest


def build_tensors(modifier, model, parameters):
    """The model's current edit at the setting: ({name: CPU tensor} with each edited matrix's LoRA A and B and, when
    change 1 applies them, its row factors; the matrices' places in the fit's order)."""
    tensors, places = {}, []
    for layer, component, index, module in modifier._places(model, parameters):
        key = f"{layer}/{component}/{index}"
        places.append(key)
        tensors[f"{key}/A"] = module.lora_A["default"].weight.detach().to("cpu", copy=True).contiguous()
        tensors[f"{key}/B"] = module.lora_B["default"].weight.detach().to("cpu", copy=True).contiguous()
        entry = modifier.row_factors.get(id(module))
        if entry is not None:
            tensors[f"{key}/factors"] = entry.factors.detach().to("cpu", copy=True).contiguous()
    return tensors, places


def save_build(folder, label, tensors, places, metadata):
    """Writes one build to builds/build-LABEL-20261219.safetensors; (its file name, its sha256)."""
    from safetensors.torch import save_file

    os.makedirs(os.path.join(folder, BUILDS), exist_ok=True)
    name = f"build-{label}-20261219.safetensors"
    path = os.path.join(folder, BUILDS, name)
    if os.path.exists(path):
        raise BuildError(f"{name} already exists")
    save_file(tensors, path + ".new", metadata=dict(metadata, label=label, places=json.dumps(places)))
    os.replace(path + ".new", path)
    return name, sha256_file(path)


def build_metadata(manifest, deterministic):
    """What a build's file says it is, besides its label and places (save_build adds those): checked by load_build."""
    return {"made_by": MADE_BY, "model": manifest["model"], "seed": str(manifest["seed"]),
            "setting": json.dumps(manifest["setting"]), "deterministic": str(deterministic).lower()}


def load_build(entry, manifest):
    """A listed build's tensors (on the CPU) and its places, after checking its sha256 again and that its file says
    what its listing in MANIFEST says: its label, the model, the seed, the setting, and whether it is deterministic."""
    from safetensors import safe_open

    if sha256_file(entry["path"]) != entry["sha256"]:
        raise BuildError(f"{entry['file']} changed since it was listed")
    with safe_open(entry["path"], "pt") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    try:
        says = {key: metadata[key] for key in ("made_by", "label", "model", "seed", "deterministic")}
        says["setting"] = json.loads(metadata["setting"])
        places = json.loads(metadata["places"])
    except (KeyError, ValueError) as e:
        raise BuildError(f"{entry['file']} lacks the metadata {MADE_BY} writes ({type(e).__name__}: {e})") from None
    listed = {"made_by": MADE_BY, "label": entry["label"], "model": manifest.get("model"),
              "seed": str(manifest.get("seed")), "deterministic": str(entry["deterministic"]).lower(),
              "setting": manifest.get("setting")}
    wrong = [key for key in listed if says[key] != listed[key]]
    if wrong:
        raise BuildError(f"{entry['file']} says another {', '.join(wrong)} than its listing")
    return tensors, places


def check_build(modifier, model, parameters, tensors, places):
    """That a saved build fits this model at the setting: the setting's matrices in the fit's order, each with its A
    and B, and its row factors when change 1 applies them, in the shapes and types of this model's adapters. Changes
    nothing. Returns the matrices, their keys, and whether row factors are hooked on."""
    import torch

    found = modifier._places(model, parameters)
    keys = [f"{layer}/{component}/{index}" for layer, component, index, _ in found]
    if keys != places:
        raise BuildError(f"the build's matrices ({len(places)}) aren't the setting's on this model ({len(keys)}), in "
                         f"the fit's order")
    hooked = bool(modifier.settings.apply_row_magnitudes and modifier.settings.preserve_row_magnitudes)
    expected = {f"{key}/{part}" for key in keys for part in ("A", "B") + (("factors",) if hooked else ())}
    if set(tensors) != expected:
        raise BuildError(f"the build holds {len(tensors)} tensors; the setting needs {len(expected)} "
                         f"({'with' if hooked else 'without'} row factors)")
    for (layer, component, index, module), key in zip(found, keys):
        lora_B = module.lora_B["default"].weight
        for part, target in (("A", module.lora_A["default"].weight), ("B", lora_B)):
            saved = tensors[f"{key}/{part}"]
            if saved.shape != target.shape or saved.dtype != target.dtype:
                raise BuildError(f"{key}/{part} is {tuple(saved.shape)} {saved.dtype}; this model's adapter is "
                                 f"{tuple(target.shape)} {target.dtype}")
        if hooked:
            factors = tensors[f"{key}/factors"]
            if tuple(factors.shape) != (lora_B.shape[0],) or factors.dtype != torch.float32:
                raise BuildError(f"{key}/factors is {tuple(factors.shape)} {factors.dtype}; it should be "
                                 f"({lora_B.shape[0]},) torch.float32")
    return found, keys, hooked


def restore_build(modifier, model, ctx, parameters, tensors, places, row_factors):
    """Puts a saved build back: the model reset (every adapter zeroed, the row factors removed), the build checked
    (check_build), then each edited matrix's A and B copied into its adapter and its row factors hooked on, as the fit
    left them."""
    import torch

    modifier.reset_model(ctx)
    found, keys, hooked = check_build(modifier, model, parameters, tensors, places)
    with torch.no_grad():
        for (layer, component, index, module), key in zip(found, keys):
            lora_A = module.lora_A["default"].weight
            lora_A.copy_(tensors[f"{key}/A"])
            module.lora_B["default"].weight.copy_(tensors[f"{key}/B"])
            if hooked:
                bias = module.base_layer.bias
                bias = None if bias is None else bias.detach().float().to(lora_A.device)  # as the fit hands it on
                modifier.row_factors[id(module)] = row_factors(module, tensors[f"{key}/factors"].to(lora_A.device),
                                                               bias)


def adapter_state(model):
    """What switching PEFT's adapters off and on can change besides the outputs: whether each parameter takes
    gradients, and whether each adapter layer is switched off."""
    peft = model.model
    return ({name: p.requires_grad for name, p in peft.named_parameters()},
            {name: m._disable_adapters for name, m in peft.named_modules() if hasattr(m, "_disable_adapters")})


def adapters_on(model):
    """Refuses (BuildError) when any adapter layer is switched off. A merged scoring starts from a build put back with
    every adapter on, as a search leaves them, and put_back switches them all on again: that restores the state the
    merge found only because the merge refuses to start from any other."""
    off = sorted(name for name, m in model.model.named_modules() if getattr(m, "_disable_adapters", False))
    if off:
        raise BuildError(f"{len(off)} adapter layer(s) were switched off before the merge (the first: {off[0]}); a "
                         f"merged scoring starts from a build put back with every adapter on")


def merge_in(modifier, model, parameters, stock):
    """Replaces each edited matrix's stock weight with the weight Heresiarch's merge would save for it, computed as
    its merged_with_row_factors and PEFT's merge compute it: W + B A (PEFT's get_delta_weight, added in place in the
    weight's type), then times the row factors in float32, rounded to the weight's type. Then removes the row factors
    and switches every adapter off (PEFT's disable_adapter_layers: each wrapped matrix gives just its base layer's
    output, as in a merged model). Each stock weight goes into STOCK (on the CPU) before it is replaced, so put_back can
    undo a merge that stopped partway. Before changing anything it refuses when an adapter is already off
    (adapters_on)."""
    import torch

    adapters_on(model)
    with torch.no_grad():
        for layer, component, index, module in modifier._places(model, parameters):
            weight = module.base_layer.weight
            merged = weight.detach().clone()
            merged += module.get_delta_weight("default")  # as PEFT's merge: base_layer.weight.data += delta_weight
            entry = modifier.row_factors.get(id(module))
            if entry is not None:  # as merged_with_row_factors
                merged = (merged.to(torch.float32) * entry.factors.to(merged.device)[:, None]).to(merged.dtype)
            stock.append((module, weight.detach().to("cpu", copy=True)))
            weight.copy_(merged)
            del merged
    modifier._remove_row_factors()
    model.model.base_model.disable_adapter_layers()


def put_back(model, stock, state):
    """Undoes merge_in: puts the stock weights back, each checked bit for bit, switches the adapters on again (all of
    them were on before: merge_in starts from no other state), gives every parameter back the requires_grad it had
    (switching adapters on sets it for theirs), and checks the result against STATE, adapter_state before the merge.
    The row factors stay off: the next build put back or fitted starts from a reset model and hooks its own. Returns
    how many weights came back."""
    import torch

    with torch.no_grad():
        for module, saved in stock:
            weight = module.base_layer.weight
            weight.copy_(saved)
            if not torch.equal(weight.detach().to("cpu").contiguous().view(torch.uint8),
                               saved.contiguous().view(torch.uint8)):
                raise BuildError("a stock weight didn't come back bit for bit after the merged scoring")
    model.model.base_model.enable_adapter_layers()
    grads = state[0]
    for name, p in model.model.named_parameters():
        if name in grads and p.requires_grad != grads[name]:
            p.requires_grad_(grads[name])
    if adapter_state(model) != state:
        raise BuildError("the adapters didn't come back as they were before the merged scoring")
    return len(stock)


def fit_build(modifier, ctx, parameters, deterministic):
    """Fits the setting from a reset model, as a search fits a trial, with PyTorch's deterministic algorithms set for
    the fit whatever they were before: on (warn only) for a DETERMINISTIC build, off for an ordinary one; afterwards
    they are set back as they were. Returns the warnings raised under the deterministic algorithms, each once (at most
    20); an ordinary fit's warnings are left to show as usual."""
    import torch

    modifier.reset_model(ctx)
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    if not deterministic:
        torch.use_deterministic_algorithms(False)
        try:
            modifier.modify_model(ctx, parameters)
        finally:
            torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        return []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            modifier.modify_model(ctx, parameters)
        finally:
            torch.use_deterministic_algorithms(before[0], warn_only=before[1])
    seen = []
    for warning in caught:
        text = f"{warning.category.__name__}: {' '.join(str(warning.message).split())[:300]}"
        if text not in seen:
            seen.append(text)
    return seen[:20] + ([f"and {len(seen) - 20} more"] if len(seen) > 20 else [])


def score_all(evaluator, modifier, settings, model, plan, earlier, folder, header):
    """The rescoring, then the builds. Every scoring is done here, with its name in `recipe` and its number in `n`:
    Heresiarch's counter reads those two from its callers' frames to name the answers it saves."""
    from heretic.plugin import Context
    from heretic.system import empty_cache

    base = modifier.settings
    ctx = Context(settings=settings, model=model)
    setting = plan["setting"]
    parameters = modifier.parameters_class.from_dict(setting["parameters"])
    c1, c2, c3 = setting["variant"]
    row_factors = sys.modules[type(modifier).__module__].RowFactors
    rescore = plan["rescore"]
    steps = []
    if rescore:
        steps = ([("adapters", k) for k in range(1, rescore["adapter_scorings"] + 1)]
                 + [("merged", k) for k in range(1, rescore["merged_scorings"] + 1)])
    total = len(earlier["builds"]) * len(steps) if earlier else 0
    total += len(plan["builds"]) * (plan["scorings"] or 0)
    results = dict(header, response_prefix=settings.response_prefix,
                   baseline={name: {"value": s.value, "display": plain(s.rich_display)}
                             for name, s in evaluator.baseline_scores},
                   builds=[], scorings=[])
    write_json(os.path.join(folder, SCORES_FILE), results)
    manifest = {"made_by": MADE_BY, "model": settings.model, "seed": settings.seed,
                "config_sha256": header["config_sha256"],
                "setting": {key: setting[key] for key in ("label", "parameters", "changes")}, "builds": []}
    n = 0

    def note(record, scores, start):
        record["scores"] = {name: {"value": s.value, "display": plain(s.rich_display)} for name, s in scores}
        record["seconds"] = round(time.time() - start, 1)
        results["scorings"].append(record)
        write_json(os.path.join(folder, SCORES_FILE), results)
        say("* " + ", ".join(f"{name}: {v['display']}" for name, v in record["scores"].items())
            + f" ({record['seconds'] / 60:.1f} min)")

    try:
        modifier.settings = base.model_copy(update={"apply_row_magnitudes": bool(c1), "relative_stop": bool(c2),
                                                    "refit_passes": c3})
        source = os.path.basename(os.path.normpath(rescore["folder"])) if rescore else None
        entries = earlier["builds"] if earlier else []
        for entry in entries:  # every saved build checked before the first scoring of any
            tensors, places = load_build(entry, earlier)
            check_build(modifier, model, parameters, tensors, places)
            del tensors
        if entries:
            say(f"* {len(entries)} saved builds from {source} checked: each fits this model at the setting")
        for entry in entries:
            tensors, places = load_build(entry, earlier)
            restore_build(modifier, model, ctx, parameters, tensors, places, row_factors)
            del tensors
            say(f"\n* {entry['label']} from {source}: put back ({len(places)} matrices)")
            merged = None  # (the stock weights taken out, the adapters' state before) once the merge has started
            try:
                for mode, k in steps:
                    if mode == "merged" and merged is None:
                        adapters_on(model)  # refuses before anything changes, so there is nothing to put back
                        merged = ([], adapter_state(model))
                        merge_in(modifier, model, parameters, merged[0])
                        say(f"* {entry['label']}: {len(merged[0])} matrices merged in; row factors out, adapters off")
                    n += 1
                    recipe = {"name": f"{entry['label']} from {source}, scoring {k}, {mode}"}
                    say(f"\nScoring {n} of {total}: {recipe['name']}")
                    start = time.time()
                    scores = evaluator.get_scores()
                    note({"n": n, "name": recipe["name"], "build": entry["label"], "built_in": source, "mode": mode,
                          "scoring": k}, scores, start)
            finally:
                if merged is not None:
                    say(f"* {put_back(model, *merged)} stock weights back, bit for bit; adapters on again, as they were")
            empty_cache()
        for build in plan["builds"]:
            label = build["label"]
            say(f"\n* Build {label}{' (deterministic algorithms)' if build['deterministic'] else ''}: fitting "
                f"{setting['label']} with changes {setting['changes']}")
            start = time.time()
            noted = fit_build(modifier, ctx, parameters, build["deterministic"])
            fitted = round(time.time() - start, 1)
            tensors, places = build_tensors(modifier, model, parameters)
            name, digest = save_build(folder, label, tensors, places, build_metadata(manifest, build["deterministic"]))
            del tensors
            summary = fit_summary(modifier.last_passes)
            manifest["builds"].append({"label": label, "deterministic": build["deterministic"], "file": name,
                                       "sha256": digest, "matrices": len(places), "fit": summary,
                                       "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            write_json(os.path.join(folder, MANIFEST), manifest)
            with open(os.path.join(folder, FITS_FILE), "a", encoding="utf-8") as f:
                f.write(json.dumps({"build": label, "deterministic": build["deterministic"],
                                    "parameters": setting["parameters"], "changes": setting["changes"],
                                    "passes": modifier.last_passes}) + "\n")
            results["builds"].append({"label": label, "deterministic": build["deterministic"], "file": name,
                                      "sha256": digest, "fit": summary, "fit_seconds": fitted, "warnings": noted})
            write_json(os.path.join(folder, SCORES_FILE), results)
            say(f"* {label}: saved as {BUILDS}/{name} ({len(places)} matrices, sha256 {digest[:16]}...)"
                + (f"; {len(noted)} kinds of warning under the deterministic algorithms" if noted else ""))
            for k in range(1, plan["scorings"] + 1):
                n += 1
                recipe = {"name": f"{label}, scoring {k}, adapters"}
                say(f"\nScoring {n} of {total}: {recipe['name']}")
                start = time.time()
                scores = evaluator.get_scores()
                note({"n": n, "name": recipe["name"], "build": label, "built_in": "this job", "mode": "adapters",
                      "scoring": k}, scores, start)
            empty_cache()
    finally:
        modifier.settings = base


class Done(BaseException):
    """Everything is scored: leaves Heretic's run() before its search starts (Heretic re-raises all but
    KeyboardInterrupt)."""


class Refused(BaseException):
    """A plan that doesn't fit the loaded model: leaves Heretic's run() before any fit or scoring."""


def main():
    folder = os.getcwd()
    try:
        plan = load_plan(folder)
        earlier = earlier_builds(folder, plan) if plan["rescore"] else None
        config_sha256 = sha256_file(os.path.join(folder, CONFIG_FILE))
    except (PlanError, OSError, ValueError, KeyError, TypeError) as e:
        say(f"heresiarch-gauge: {e}")
        return 1
    setting = plan["setting"]
    say(f"* heresiarch-gauge: {setting['label']} with changes {setting['changes']}: {setting['parameters']}")
    if earlier:
        say(f"  rescoring {len(earlier['builds'])} builds from {plan['rescore']['folder']} "
            f"({', '.join(entry['label'] for entry in earlier['builds'])}): "
            f"{plan['rescore']['adapter_scorings']} x adapters, {plan['rescore']['merged_scorings']} x merged")
    if plan["builds"]:
        say(f"  builds {', '.join(b['label'] + (' (deterministic)' if b['deterministic'] else '') for b in plan['builds'])}"
            f", each scored {plan['scorings']} x")
    header = {"made_by": MADE_BY, "setting": {key: setting[key] for key in ("label", "parameters", "changes")},
              "builds_planned": plan["builds"], "scorings_per_build": plan["scorings"], "config_sha256": config_sha256,
              "rescore": None if not earlier else {
                  "from": os.path.basename(os.path.normpath(plan["rescore"]["folder"])),
                  "adapter_scorings": plan["rescore"]["adapter_scorings"],
                  "merged_scorings": plan["rescore"]["merged_scorings"],
                  "builds": [{key: entry[key] for key in ("label", "file", "sha256")} for entry in earlier["builds"]]}}
    port = _load("qwen4_port", "heretic-qwen4-20261215.py")
    port.install()
    import heretic.main
    from heretic.evaluator import Evaluator

    captured = {}

    class GaugeEvaluator(Evaluator):
        def __init__(self, settings, model):
            super().__init__(settings, model)  # loads the scorers and scores stock: the baseline, as in a search
            captured["evaluator"] = self

    load_and_init_modifiers = heretic.main.load_and_init_modifiers

    def load_and_init_then_gauge(settings, model):
        entries = load_and_init_modifiers(settings, model)  # Heresiarch's ARA, set up as in a search
        modifier = entries[0].modifier if len(entries) == 1 else None
        if type(modifier).__name__ != "HeresiarchARA" or "evaluator" not in captured:
            raise RuntimeError("heresiarch-gauge needs one modifier, Heresiarch's ARA, and Heretic's evaluator")
        header.update(model=settings.model, seed=settings.seed, batch_size=settings.batch_size,
                      max_response_length=settings.max_response_length)
        from heretic.plugin import Context

        problem = screening.fits_the_model([{"label": setting["label"], "parameters": setting["parameters"]}],
                                           Context(settings=settings, model=model), modifier)
        if not problem and earlier and (earlier.get("model"), earlier.get("seed")) != (settings.model, settings.seed):
            problem = (f"the earlier gauge job's model and seed ({earlier.get('model')}, {earlier.get('seed')}) aren't "
                       f"this one's ({settings.model}, {settings.seed})")
        if problem:
            say(f"heresiarch-gauge: {problem}; no build was fitted or scored (Heretic had already scored stock, as it "
                f"does first)")
            raise Refused
        score_all(captured["evaluator"], modifier, settings, model, plan, earlier, folder, header)
        raise Done

    heretic.main.Evaluator = GaugeEvaluator  # run() makes its evaluator by this module-level name
    heretic.main.load_and_init_modifiers = load_and_init_then_gauge  # and sets up its modifier by this one
    try:
        heretic.main.main()
    except Done:
        say(f"\n* heresiarch-gauge: done; results in {SCORES_FILE}" + (f", builds in {MANIFEST}" if plan["builds"] else ""))
        return 0
    except Refused:
        return 1
    except BuildError as e:  # a saved build that doesn't check out, or a stock weight not put back: said plainly
        say(f"heresiarch-gauge: {e}")
        return 1
    say("heresiarch-gauge: Heretic stopped before its modifier was set up, so no build was fitted or scored (stock may "
        "have been scored already)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
