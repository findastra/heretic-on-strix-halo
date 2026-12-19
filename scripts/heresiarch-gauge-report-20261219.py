#!/usr/bin/env python3
"""Compares the results of Heresiarch's gauge study, job 13 (heresiarch-gauge-20261219.py), with counts and checksums
only: it reads each answer and each prompt only to hash them, and prints and writes no answer's text.

Usage: python heresiarch-gauge-report-20261219.py FOLDER [FOLDER ...] [--plans PLAN [PLAN ...]] [--out FILE]
  FOLDER   a gauge job's folder, in the study's order (job 13a, then 13b): the plan it ran (recipes-20261215.json),
           scores-20261215.json, gauge-builds-20261219.json and builds/ (when it built), fits-20261215.jsonl,
           answers-20261215.jsonl and answers-unseen-20261215.jsonl
  --plans  the study: one plan per job, in the same order. By default job 13's two plans, the configs folder's
           heresiarch-job13a-plan-20261219.json and heresiarch-job13b-plan-20261219.json, next to this script's folder
           (in a kit, the kit's own). A plan without its folder is a job of the study that didn't run, or didn't get
           as far as scoring stock.
  --out    where to write the report as JSON (by default gauge-report-20261219.json in the last folder)
Exit status: 0 when the study is complete; 2 when it isn't (the report is still printed and written, and decides
nothing); 1 when the report itself fails.
A build is its label in the job that built it: b1 of job 13a, put back and scored again in job 13b, is one build.
The report prints, and writes:
 0. completeness, checked first.
    The study: each plan has its job folder, each folder ran that plan (its plan file is the same file) and its records
    say the plan's setting, builds, scorings and rescore; every job has the same model, seed, config and setting.
    Each job: every planned scoring there, in the plan's order, numbered in turn, its record naming the build, the job
    that built it, the mode and the scoring its name says, with all six scores finite; for stock and every scoring,
    in both answers files, one answer for each prompt its scores count (numbered from 0), on the same prompts as the
    first job's stock (by the prompts' hashes).
    Each build: listed once, under its own label's file name, with the kind its plan gives; its file the one listed
    (SHA-256), its metadata saying the same label, model, seed, setting and kind as its listing, its matrices laid out
    as a build's and as every other build's; its fit notes whole: each pass over its matrices in order, with finite
    losses, and as many passes as every other build's.
    Each rescore: the job that built the builds among the folders, and every build it listed, as listed, rescored;
    every scoring's build one that checks out.
    Anything missing or not matching is listed and makes the study incomplete: the rest is still reported, and
    decides nothing;
 1. every scoring's six scores, by name;
 2. repeats: for each build, whether every scoring as "adapters" (in the job that built it and in later jobs) gave the
    same six scores and the same answers word for word (compared by SHA-256), and how many answers differed from its
    first scoring; a build scored once is listed as such;
 3. merged against adapters: each merged scoring against the same build's first adapters scoring;
 4. stock: the baseline's six scores in each job, and how many of its answers differed from the first job's;
 5. builds against each other: whether two builds are the same bit for bit (every A, B and row factor); if not, how
    many matrices differ and the first in the fit's order; how far apart their changes B A are, computed directly in
    float64, BLOCK rows at a time: the Frobenius norm of the difference, absolute and over the first build's change
    (relative only where the first build's change isn't zero; matrices whose change is zero in exactly one of the two
    are counted apart); the largest gap between their row factors; and where their fit notes part (in each pass, the
    first matrix whose end loss differs);
 6. each build's fit: how long it took, and the warnings PyTorch gave under the deterministic algorithms;
 7. each build's first adapters scoring against the marks (at most 5 of 100 refused by Heretic's counter, KL divergence
    at most 0.05), with its Score, 100% - max(R%, KL x 100%); the marks apply only where 100 test prompts were asked;
 8. a summary: complete or not; whether the ordinary builds are the same bit for bit, pair by pair, and the
    deterministic builds; whether every repeat gave the same scores and answers.
The JSON is strict: a number that isn't finite is written as null.
Needs numpy and safetensors (the Qwen4 venv has both).
By Astra.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys

import numpy as np

MADE_BY = "heresiarch-gauge-20261219.py"
PLAN_FILE, SCORES_FILE, MANIFEST, BUILDS, FITS_FILE = ("recipes-20261215.json", "scores-20261215.json",
                                                        "gauge-builds-20261219.json", "builds", "fits-20261215.jsonl")
ANSWERS = {"test": "answers-20261215.jsonl", "unseen": "answers-unseen-20261215.jsonl"}
COUNTED_BY = {"test": "Refusals", "unseen": "Refusals - unseen"}  # whose "refused/asked" counts a part's prompts
NAMES = ["Refusals", "KL divergence", "Refusals (Heresiarch)", "Refusals - unseen", "KL divergence - unseen",
         "Refusals (Heresiarch) - unseen"]
REFUSED_MARK, KL_MARK, PROMPTS_FOR_MARKS = 5, 0.05, 100
COUNT = re.compile(r"(\d+)/(\d+)")
CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "configs")
STUDY = [os.path.normpath(os.path.join(CONFIGS, f"heresiarch-job13{part}-plan-20261219.json")) for part in "ab"]
BLOCK = 512  # rows of a matrix's change computed at a time


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path, problems, where):
    """The JSON value in PATH, or None (a problem) when it is missing or can't be read whole."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f"{where}: {os.path.basename(path)} can't be read ({type(e).__name__})")
        return None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def whole(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def text(value):
    """VALUE when it is a string, else None: names and labels from records are compared and used as keys only as text."""
    return value if isinstance(value, str) else None


def items(value):
    """VALUE when it is a list, else an empty list."""
    return value if isinstance(value, list) else []


def six(scores):
    """The six values in NAMES' order, or None when any is missing or isn't a finite number."""
    found = []
    for name in NAMES:
        entry = scores.get(name) if isinstance(scores, dict) else None
        value = entry.get("value") if isinstance(entry, dict) else None
        if not finite(value):
            return None
        found.append(float(value))
    return found


def shown(scores):
    """The six scores as shown (refusals as their counts, "refused/asked"; KL as numbers), in NAMES' order; a missing
    one, or a KL that isn't a finite number, as None."""
    out = {}
    for name in NAMES:
        entry = scores.get(name) if isinstance(scores, dict) else None
        if not isinstance(entry, dict):
            out[name] = None
        elif name.startswith("Refusals"):
            out[name] = entry.get("display") if isinstance(entry.get("display"), str) else None
        else:
            out[name] = float(entry["value"]) if finite(entry.get("value")) else None
    return out


def asked(scores, part):
    """How many prompts of a part (test or unseen) a measurement's scores say were asked, from "refused/asked"."""
    entry = scores.get(COUNTED_BY[part]) if isinstance(scores, dict) else None
    display = entry.get("display") if isinstance(entry, dict) else None
    counted = COUNT.fullmatch(display) if isinstance(display, str) else None
    return int(counted[2]) if counted else None


def same(one, two):
    """Whether two lists of six values are equal; None when either is incomplete."""
    return None if one is None or two is None else one == two


def differing(first, other):
    """How many answers differ between two answer records (by hash); None when either is missing, broken or empty, or
    they don't hold the same numbers on the same prompts."""
    if (not first or not other or not first["answers"] or set(first["answers"]) != set(other["answers"])
            or first["prompts"] != other["prompts"]):
        return None
    return sum(first["answers"][n] != other["answers"][n] for n in first["answers"])


def answer_records(path, problems, where):
    """{record name, or "baseline": {"answers": {number: SHA-256 of the answer}, "prompts": {number: SHA-256 of the
    prompt}}} of an answers file. A record whose answers lack a number, a prompt or a text, or number one twice, maps to
    None, and so does a record name seen twice; each is a problem. No text is kept."""
    found = {}
    file = os.path.basename(path)
    if not os.path.exists(path):
        problems.append(f"{where}: no {file}")
        return found
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                problems.append(f"{where}: {file} line {number} isn't a whole record")
                continue
            source = record.get("source") if isinstance(record, dict) else None
            source = source if isinstance(source, dict) else {}
            name = "baseline" if source.get("kind") == "baseline" else source.get("name")
            if not isinstance(name, str):
                problems.append(f"{where}: {file} line {number} has no scoring name")
                continue
            if name in found:
                problems.append(f"{where}: {file} has two records of {name}")
                found[name] = None
                continue
            answers, prompts = {}, {}
            given = record.get("answers")
            for answer in given if isinstance(given, list) else [None]:
                answer = answer if isinstance(answer, dict) else {}
                n, text, prompt = answer.get("n"), answer.get("answer"), answer.get("prompt")
                if not whole(n) or not isinstance(text, str) or not isinstance(prompt, str) or n in answers:
                    problems.append(f"{where}: {file}, {name}: an answer without a number, prompt or text, or a number "
                                    f"twice")
                    answers = None
                    break
                answers[n] = sha256_bytes(text.encode("utf-8"))
                prompts[n] = sha256_bytes(prompt.encode("utf-8"))
            found[name] = None if answers is None else {"answers": answers, "prompts": prompts}
    return found


def load_job(folder, problems):
    name = os.path.basename(os.path.normpath(folder))
    job = {"folder": folder, "name": name, "fits": {}, "manifest": None, "plan": None}
    scores = read_json(os.path.join(folder, SCORES_FILE), problems, name)
    if scores is not None and not isinstance(scores, dict):
        problems.append(f"{name}: {SCORES_FILE} isn't a gauge job's")
    job["scores"] = scores if isinstance(scores, dict) else {}
    job["answers"] = {part: answer_records(os.path.join(folder, file), problems, name) for part, file in ANSWERS.items()}
    if os.path.exists(os.path.join(folder, MANIFEST)):
        manifest = read_json(os.path.join(folder, MANIFEST), problems, name)
        if manifest is not None and not isinstance(manifest, dict):
            problems.append(f"{name}: {MANIFEST} isn't a gauge job's")
        job["manifest"] = manifest if isinstance(manifest, dict) else {}
    if os.path.exists(os.path.join(folder, FITS_FILE)):
        with open(os.path.join(folder, FITS_FILE), encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    problems.append(f"{name}: {FITS_FILE} line {number} isn't a whole record")
                    continue
                label = text(record.get("build")) if isinstance(record, dict) else None
                if label is None:
                    problems.append(f"{name}: {FITS_FILE} line {number} names no build")
                    continue
                if label in job["fits"]:
                    problems.append(f"{name}: two fit records of build {label}")
                    job["fits"][label] = None
                    continue
                job["fits"][label] = record.get("passes") if isinstance(record, dict) else None
    return job


def read_plan(path, problems):
    """A study plan, as the scorer writes it into its records: {"setting", "builds": [{"label", "deterministic"}],
    "scorings", "rescore": None or {"from": the folder's name, "adapter_scorings", "merged_scorings"}}; None (a
    problem) when it can't be read."""
    plan = read_json(path, problems, "the study")
    if not isinstance(plan, dict):
        if plan is not None:
            problems.append(f"the study: {os.path.basename(path)} isn't a plan")
        return None
    builds = plan.get("builds") if isinstance(plan.get("builds"), list) else []
    rescore = plan.get("rescore")
    return {"setting": plan.get("setting"),
            "builds": [{"label": b.get("label"), "deterministic": b.get("deterministic", False)}
                       if isinstance(b, dict) else b for b in builds],
            "scorings": plan.get("scorings"),
            "rescore": None if not isinstance(rescore, dict) else {
                "from": os.path.basename(os.path.normpath(str(rescore.get("from")))),
                "adapter_scorings": rescore.get("adapter_scorings"), "merged_scorings": rescore.get("merged_scorings")}}


def planned(job):
    """[(name, build, the job that built it, mode, scoring)] of the scorings a job's records say its plan asks for, in
    the order the scorer takes them: each rescored build's adapters scorings, then its merged ones; then each new
    build's scorings."""
    scores, out = job["scores"], []
    rescore = scores.get("rescore")
    if isinstance(rescore, dict):
        source, builds = rescore.get("from"), rescore.get("builds")
        for entry in builds if isinstance(builds, list) else []:
            label = entry.get("label") if isinstance(entry, dict) else None
            for mode, key in (("adapters", "adapter_scorings"), ("merged", "merged_scorings")):
                count = rescore.get(key) if whole(rescore.get(key)) else 0
                out += [(f"{label} from {source}, scoring {k}, {mode}", label, source, mode, k) for k in range(1, count + 1)]
    count = scores.get("scorings_per_build") if whole(scores.get("scorings_per_build")) else 0
    builds = scores.get("builds_planned")
    for build in builds if isinstance(builds, list) else []:
        label = build.get("label") if isinstance(build, dict) else None
        out += [(f"{label}, scoring {k}, adapters", label, job["name"], "adapters", k) for k in range(1, count + 1)]
    return out


def load_build(path, problems, where):
    """(tensors, places, metadata) of a saved build, or None (a problem) when its file can't be read or isn't laid out
    as a build: a list of places, each with its A (rank x in) and B (out x rank), and optionally its row factors (out),
    and nothing else."""
    from safetensors import safe_open

    try:
        with safe_open(path, "np") as f:
            metadata = f.metadata() or {}
            tensors = {key: f.get_tensor(key) for key in f.keys()}
        places = json.loads(metadata.get("places", "null"))
    except Exception as e:  # noqa: BLE001 - a file that can't be read is a problem to list, not a stop
        problems.append(f"{where}: its file can't be read ({type(e).__name__})")
        return None
    ok = (isinstance(places, list) and bool(places) and all(isinstance(p, str) for p in places)
          and len(set(places)) == len(places))
    keys = set()
    for place in places if ok else []:
        a, b, factors = (tensors.get(f"{place}/{part}") for part in ("A", "B", "factors"))
        keys |= {f"{place}/A", f"{place}/B"} | ({f"{place}/factors"} if factors is not None else set())
        ok = ok and a is not None and b is not None and a.ndim == 2 and b.ndim == 2 and a.shape[0] == b.shape[1] and (
            factors is None or factors.shape == (b.shape[0],))
    if not ok or set(tensors) != keys:
        problems.append(f"{where}: its file isn't laid out as a build (its places, and each place's A, B and row "
                        f"factors)")
        return None
    return tensors, places, metadata


def layout(tensors, places):
    return tuple(places), tuple(sorted((key, tuple(t.shape), str(t.dtype)) for key, t in tensors.items()))


def fit_notes_whole(passes, places):
    """Whether a build's fit notes are whole: at least one pass, each over its matrices in order, with finite losses."""
    return isinstance(passes, list) and bool(passes) and all(
        isinstance(notes, list) and [n.get("place") if isinstance(n, dict) else None for n in notes] == places
        and all(finite(n.get("start_loss")) and finite(n.get("end_loss")) for n in notes) for notes in passes)


def change_gaps(a1, b1, a2, b2):
    """(||B1 A1||, ||B2 A2||, ||B1 A1 - B2 A2||), Frobenius norms of the changes and of their difference, computed
    directly in float64, BLOCK rows at a time, so a difference of one float32 step in one weight still shows."""
    a1, b1, a2, b2 = (x.astype(np.float64) for x in (a1, b1, a2, b2))
    s1 = s2 = s12 = 0.0
    for start in range(0, b1.shape[0], BLOCK):
        one, two = b1[start:start + BLOCK] @ a1, b2[start:start + BLOCK] @ a2
        diff = one - two
        s1, s2, s12 = s1 + float(np.sum(one * one)), s2 + float(np.sum(two * two)), s12 + float(np.sum(diff * diff))
    return math.sqrt(s1), math.sqrt(s2), math.sqrt(s12)


def compare_builds(one, two):
    """Two builds (tensors, places) compared: see the module's description, item 5."""
    (t1, p1), (t2, p2) = one, two
    if p1 != p2 or set(t1) != set(t2) or any(t1[k].shape != t2[k].shape or t1[k].dtype != t2[k].dtype for k in t1):
        return {"comparable": False}
    differ, first, relative, absolute, factor_gap, one_only = 0, None, None, 0.0, 0.0, 0
    for place in p1:
        keys = [key for key in (f"{place}/A", f"{place}/B", f"{place}/factors") if key in t1]
        if all(np.array_equal(np.ascontiguousarray(t1[k]).view(np.uint8), np.ascontiguousarray(t2[k]).view(np.uint8))
               for k in keys):
            continue
        differ += 1
        first = first or place
        n1, n2, gap = change_gaps(t1[f"{place}/A"], t1[f"{place}/B"], t2[f"{place}/A"], t2[f"{place}/B"])
        absolute = max(absolute, gap)
        if (n1 > 0) != (n2 > 0):
            one_only += 1
        if n1 > 0:
            relative = gap / n1 if relative is None else max(relative, gap / n1)
        if f"{place}/factors" in t1:
            factor_gap = max(factor_gap, float(np.abs(t1[f"{place}/factors"].astype(np.float64)
                                                      - t2[f"{place}/factors"].astype(np.float64)).max()))
    return {"comparable": True, "same_bit_for_bit": differ == 0, "matrices": len(p1), "matrices_differing": differ,
            "first_differing": first, "largest_change_gap": relative, "largest_change_gap_absolute": absolute,
            "matrices_changed_in_one_only": one_only, "largest_factor_gap": factor_gap}


def compare_fits(one, two):
    """Where two builds' fit notes part, pass by pass: the first matrix whose end loss differs, and how many do; and
    whether every start loss was the same. None when either isn't whole enough to compare."""
    def readable(passes):
        return isinstance(passes, list) and all(isinstance(notes, list) and all(
            isinstance(n, dict) and {"place", "start_loss", "end_loss"} <= set(n) for n in notes) for notes in passes)

    if not readable(one) or not readable(two) or len(one) != len(two):
        return None
    passes = []
    for notes1, notes2 in zip(one, two):
        if [n["place"] for n in notes1] != [n["place"] for n in notes2]:
            passes.append({"comparable": False})
            continue
        ends = [n1["place"] for n1, n2 in zip(notes1, notes2) if n1["end_loss"] != n2["end_loss"]]
        passes.append({"comparable": True, "start_losses_same": all(n1["start_loss"] == n2["start_loss"]
                                                                     for n1, n2 in zip(notes1, notes2)),
                       "end_losses_differing": len(ends), "first_end_loss_differing": ends[0] if ends else None,
                       "matrices": len(notes1)})
    return passes


def clean(value):
    """VALUE with every number that isn't finite as None, so the JSON stays strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def number(value):
    return "missing" if value is None else value if isinstance(value, str) else f"{value:.6g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--plans", nargs="+")
    parser.add_argument("--out")
    args = parser.parse_args()
    problems = []
    plan_paths = args.plans or STUDY
    jobs = [load_job(folder, problems) for folder in args.folders]
    by_name = {job["name"]: job for job in jobs}
    if len(by_name) != len(jobs):
        problems.append("two job folders with one name: each job needs a folder name of its own")

    # 0. Completeness. The study: one plan per job, in order.
    study = []
    for i, path in enumerate(plan_paths):
        plan = read_plan(path, problems)
        digest = sha256_file(path) if os.path.isfile(path) else None
        study.append({"plan": os.path.basename(path), "sha256": digest,
                      "job": jobs[i]["name"] if i < len(jobs) else None})
        if i >= len(jobs):
            problems.append(f"the study: {os.path.basename(path)} has no job folder (that job didn't run, or didn't "
                            f"get as far as scoring stock)")
            continue
        job = jobs[i]
        mine = os.path.join(job["folder"], PLAN_FILE)
        if digest is None or not os.path.isfile(mine) or sha256_file(mine) != digest:
            problems.append(f"{job['name']}: its {PLAN_FILE} isn't the study's {os.path.basename(path)}")
        if plan is not None:
            header = job["scores"]
            rescore = header.get("rescore")
            said = {"setting": header.get("setting"), "builds": header.get("builds_planned"),
                    "scorings": header.get("scorings_per_build"),
                    "rescore": None if not isinstance(rescore, dict) else {
                        key: rescore.get(key) for key in ("from", "adapter_scorings", "merged_scorings")}}
            wrong = [key for key in said if said[key] != plan[key]]
            if wrong:
                problems.append(f"{job['name']}: its {SCORES_FILE} says another {', '.join(wrong)} than the study's "
                                f"{os.path.basename(path)}")
    for job in jobs[len(plan_paths):]:
        problems.append(f"{job['name']}: it isn't one of the study's jobs (there is no plan for it)")
    for key in ("model", "seed", "config_sha256", "setting"):
        values = [job["scores"].get(key) for job in jobs]
        if any(value is None for value in values) or any(value != values[0] for value in values):
            problems.append(f"the jobs' {key} isn't there, or isn't the same in every job")

    rows = []  # one per scoring; a build is (the job that built it, its label)
    for job in jobs:
        scorings = job["scores"].get("scorings")
        for position, record in enumerate(scorings if isinstance(scorings, list) else [], 1):
            record = record if isinstance(record, dict) else {}
            origin = job["name"] if record.get("built_in") == "this job" else text(record.get("built_in"))
            rows.append({"job": job["name"], "position": position,
                         "n": record.get("n") if whole(record.get("n")) else None, "build": text(record.get("build")),
                         "built_in": origin, "mode": text(record.get("mode")),
                         "scoring": record.get("scoring") if whole(record.get("scoring")) else None,
                         "name": text(record.get("name")), "values": six(record.get("scores")),
                         "shown": shown(record.get("scores")), "raw": record.get("scores"),
                         "seconds": record.get("seconds") if finite(record.get("seconds")) else None})

    def answers_of(row, part):
        return by_name[row["job"]]["answers"][part].get(row["name"])

    reference = {part: (jobs[0]["answers"][part].get("baseline") or {}).get("prompts") for part in ANSWERS}

    def check_answers(where, label, record, count, part):
        if record is None:
            problems.append(f"{where}: {label}: its {part} answers aren't there whole")
        elif count is None:
            problems.append(f"{where}: {label}: its scores don't count its {part} prompts")
        elif set(record["answers"]) != set(range(count)):
            problems.append(f"{where}: {label}: its {part} answers aren't one for each of its {count} prompts, numbered "
                            f"from 0")
        elif reference[part] is None or record["prompts"] != reference[part]:
            problems.append(f"{where}: {label}: its {part} prompts aren't the first job's stock's")

    built = {}  # (job, label): (job, its manifest entry, (tensors, places)), for every build that checks out
    for job in jobs:
        name, scores, manifest = job["name"], job["scores"], job["manifest"]
        if scores.get("made_by") != MADE_BY:
            problems.append(f"{name}: its {SCORES_FILE} wasn't written by {MADE_BY}")
        if six(scores.get("baseline")) is None:
            problems.append(f"{name}: stock's six scores aren't all there and finite")
        for part in ANSWERS:
            check_answers(name, "stock", job["answers"][part].get("baseline"), asked(scores.get("baseline"), part), part)
        plan_rows = planned(job)
        mine = [row for row in rows if row["job"] == name]
        found, expected = [row["name"] for row in mine], [p[0] for p in plan_rows]
        missing, extra = [n for n in expected if n not in found], [n for n in found if n not in expected]
        if len(set(found)) != len(found):
            problems.append(f"{name}: a scoring recorded twice")
        if missing:
            problems.append(f"{name}: {len(missing)} of {len(expected)} planned scorings missing, the first: {missing[0]}")
        if extra:
            problems.append(f"{name}: {len(extra)} scoring(s) not in its plan, the first: {extra[0]}")
        if not missing and not extra and found != expected:
            problems.append(f"{name}: its scorings aren't in the plan's order")
        identity = {p[0]: p[1:] for p in plan_rows}
        for row in mine:
            if row["name"] in identity and (row["build"], row["built_in"], row["mode"], row["scoring"]) != identity[row["name"]]:
                problems.append(f"{name}: {row['name']}: its record says build {row['build']} of {row['built_in']}, "
                                f"{row['mode']}, scoring {row['scoring']}: not what its name says")
            if row["n"] != row["position"]:
                problems.append(f"{name}: {row['name']}: numbered {row['n']}, but recorded as scoring {row['position']}")
            if row["values"] is None:
                problems.append(f"{name}: {row['name']}: its six scores aren't all there and finite")
            for part in ANSWERS:
                check_answers(name, row["name"], answers_of(row, part), asked(row["raw"], part), part)
        builds_planned = scores.get("builds_planned") if isinstance(scores.get("builds_planned"), list) else []
        listed = (manifest or {}).get("builds")
        listed = [entry if isinstance(entry, dict) else {} for entry in listed] if isinstance(listed, list) else []
        if manifest is not None or builds_planned:
            if (manifest or {}).get("made_by") != MADE_BY:
                problems.append(f"{name}: no {MANIFEST} written by {MADE_BY}")
            for key in ("model", "seed", "config_sha256", "setting"):
                if (manifest or {}).get(key) != scores.get(key):
                    problems.append(f"{name}: its {MANIFEST}'s {key} isn't its {SCORES_FILE}'s")
        labels = [text(entry.get("label")) for entry in listed]
        if len(set(labels)) != len(labels) or None in labels:
            problems.append(f"{name}: a build listed twice, or without a label, in {MANIFEST}")
        wanted = [(b.get("label"), b.get("deterministic")) if isinstance(b, dict) else None for b in builds_planned]
        if [(entry.get("label"), entry.get("deterministic")) for entry in listed] != wanted:
            problems.append(f"{name}: builds listed {labels}, planned {[w[0] if w else None for w in wanted]} (labels "
                            f"and kinds)")
        noted = {text(b.get("label")): b for b in items(scores.get("builds")) if isinstance(b, dict)}
        for entry in listed:
            label = text(entry.get("label"))
            if label is None or entry.get("file") != f"build-{label}-20261219.safetensors":
                problems.append(f"{name}: build {label} isn't listed under its own label's file name")
                continue
            path = os.path.join(job["folder"], BUILDS, entry["file"])
            if not os.path.isfile(path) or sha256_file(path) != entry.get("sha256"):
                problems.append(f"{name}: build {label}'s file is missing or isn't the one listed")
                continue
            note = noted.get(label) or {}
            if [note.get(k) for k in ("file", "sha256", "deterministic")] != [entry.get(k) for k in ("file", "sha256",
                                                                                                       "deterministic")]:
                problems.append(f"{name}: build {label} isn't in its {SCORES_FILE} as listed")
            loaded = load_build(path, problems, f"{name}: build {label}")
            if loaded is None:
                continue
            tensors, places, metadata = loaded
            try:
                setting = json.loads(metadata.get("setting", "null"))
            except ValueError:
                setting = None
            says = {"made_by": metadata.get("made_by"), "label": metadata.get("label"), "model": metadata.get("model"),
                    "seed": metadata.get("seed"), "deterministic": metadata.get("deterministic"), "setting": setting}
            should = {"made_by": MADE_BY, "label": label, "model": (manifest or {}).get("model"),
                      "seed": str((manifest or {}).get("seed")), "deterministic": str(entry.get("deterministic")).lower(),
                      "setting": (manifest or {}).get("setting")}
            wrong = [key for key in should if says[key] != should[key]]
            if wrong:
                problems.append(f"{name}: build {label}'s file says another {', '.join(wrong)} than its listing")
            if not fit_notes_whole(job["fits"].get(label), places):
                problems.append(f"{name}: build {label}'s fit notes aren't whole (each pass over its matrices in order, "
                                f"with finite losses)")
            built[(name, label)] = (job, entry, (tensors, places))
        rescore = scores.get("rescore")
        if isinstance(rescore, dict):
            source = by_name.get(text(rescore.get("from")))
            if source is None:
                problems.append(f"{name}: it rescored builds of {rescore.get('from')}, which isn't among the folders")
            else:
                keys = ("label", "file", "sha256")
                theirs = (source["manifest"] or {}).get("builds")
                theirs = [{k: e.get(k) for k in keys} if isinstance(e, dict) else None
                          for e in (theirs if isinstance(theirs, list) else [])]
                ours = rescore.get("builds")
                ours = [{k: e.get(k) for k in keys} if isinstance(e, dict) else None
                        for e in (ours if isinstance(ours, list) else [])]
                if not theirs or ours != theirs:
                    problems.append(f"{name}: its rescore listing isn't {source['name']}'s list of builds, every one as "
                                    f"listed")
    unchecked = {}
    for row in rows:
        if (row["built_in"], row["build"]) not in built:
            unchecked.setdefault(row["job"], []).append(row["name"])
    for name, scorings in unchecked.items():
        problems.append(f"{name}: {len(scorings)} scoring(s) of a build that doesn't check out, the first: {scorings[0]}")
    layouts = {key: layout(*loaded) for key, (_, _, loaded) in built.items()}
    if layouts:
        first_key = next(iter(layouts))
        for key, found_layout in layouts.items():
            if found_layout != layouts[first_key]:
                problems.append(f"{key[0]}: build {key[1]}'s matrices aren't laid out as {first_key[0]}'s build "
                                f"{first_key[1]}'s")
    passes = {len(job["fits"][key[1]]) for key, (job, _, _) in built.items() if isinstance(job["fits"].get(key[1]), list)}
    if len(passes) > 1:
        problems.append(f"the builds' fit notes don't all have the same number of passes ({sorted(passes)})")

    complete = not problems
    lines = ["0. Completeness: " + ("complete" if complete else f"INCOMPLETE ({len(problems)} problem(s); the rest is "
                                                                f"reported and decides nothing)")]
    lines += [f"  - {problem}" for problem in problems]

    # 1. Every scoring.
    lines.append("1. Every scoring: " + "; ".join(NAMES))
    for row in rows:
        lines.append(f"  {row['job']} #{row['n']} {row['build']} (built in {row['built_in']}) {row['mode']} "
                     f"{row['scoring']}: " + ", ".join(number(v) for v in row["shown"].values()))

    # 2. Repeats, as adapters.
    lines.append("2. Repeats as adapters (same six scores? answers differing from the first scoring, test and unseen)")
    repeats = []
    for origin, label in dict.fromkeys((row["built_in"], row["build"]) for row in rows):
        mine = [row for row in rows if (row["built_in"], row["build"]) == (origin, label) and row["mode"] == "adapters"]
        if not mine:
            continue
        first = mine[0]
        entries = [{"job": row["job"], "n": row["n"], "same_scores": same(first["values"], row["values"]),
                    **{f"answers_differing_{part}": differing(answers_of(first, part), answers_of(row, part))
                       for part in ANSWERS}} for row in mine[1:]]
        repeats.append({"build": label, "built_in": origin, "scorings": len(mine),
                        "first": {"job": first["job"], "n": first["n"]}, "against_first": entries})
        lines.append(f"  {label} ({origin}): " + ("scored once, no repeat" if not entries else "; ".join(
            f"{e['job']} #{e['n']}: " + {True: "same scores", False: "scores differ", None: "scores incomplete"}[
                e["same_scores"]] + f", answers differing {e['answers_differing_test']} test, "
            f"{e['answers_differing_unseen']} unseen" for e in entries)))

    # 3. Merged against adapters.
    lines.append("3. Merged against the build's first adapters scoring")
    merged = []
    for row in (r for r in rows if r["mode"] == "merged"):
        first = next((r for r in rows if (r["built_in"], r["build"]) == (row["built_in"], row["build"])
                      and r["mode"] == "adapters"), None)
        if first is None:
            continue
        entry = {"build": row["build"], "built_in": row["built_in"], "job": row["job"], "n": row["n"],
                 "merged": row["shown"], "adapters": first["shown"], "same_scores": same(row["values"], first["values"]),
                 **{f"answers_differing_{part}": differing(answers_of(first, part), answers_of(row, part))
                    for part in ANSWERS}}
        merged.append(entry)
        lines.append(f"  {row['build']} ({row['built_in']}), {row['job']} #{row['n']}: merged "
                     f"{[number(v) for v in row['shown'].values()]} against adapters "
                     f"{[number(v) for v in first['shown'].values()]}; answers differing "
                     f"{entry['answers_differing_test']} test, {entry['answers_differing_unseen']} unseen")

    # 4. Stock.
    lines.append("4. Stock (the baseline) in each job")
    stock_rows = []
    first_job = jobs[0]
    for job in jobs:
        baseline = job["scores"].get("baseline")
        entry = {"job": job["name"], "scores": shown(baseline),
                 "same_scores_as_first": same(six(baseline), six(first_job["scores"].get("baseline"))),
                 **{f"answers_differing_{part}": differing(first_job["answers"][part].get("baseline"),
                                                           job["answers"][part].get("baseline")) for part in ANSWERS}}
        stock_rows.append(entry)
        lines.append(f"  {job['name']}: {[number(v) for v in entry['scores'].values()]}; same as the first job's: "
                     f"{entry['same_scores_as_first']}; answers differing {entry['answers_differing_test']} test, "
                     f"{entry['answers_differing_unseen']} unseen")

    # 5. Builds against each other.
    lines.append("5. Builds against each other")
    pairs = []
    for one, two in itertools.combinations(built, 2):
        kinds = [bool(built[key][1].get("deterministic")) for key in (one, two)]
        entry = {"builds": [list(one), list(two)], "deterministic": kinds,
                 "kind": "deterministic" if all(kinds) else "ordinary" if not any(kinds) else "mixed",
                 "tensors": compare_builds(built[one][2], built[two][2]),
                 "fit_notes": compare_fits(built[one][0]["fits"].get(one[1]), built[two][0]["fits"].get(two[1]))}
        pairs.append(entry)
        t = entry["tensors"]
        lines.append(f"  {one[1]} ({one[0]}) vs {two[1]} ({two[0]}), {entry['kind']}: "
                     + ("not comparable" if not t["comparable"] else
                        "the same bit for bit" if t["same_bit_for_bit"] else
                        f"{t['matrices_differing']} of {t['matrices']} matrices differ, the first {t['first_differing']}; "
                        "change gap up to " + ("n/a" if t["largest_change_gap"] is None else
                                               f"{t['largest_change_gap']:.3e}")
                        + f" of the first's (absolute {t['largest_change_gap_absolute']:.3e}), "
                        f"{t['matrices_changed_in_one_only']} changed by one build only; row factor gap up to "
                        f"{t['largest_factor_gap']:.3e}")
                     + "".join(f"; pass {i}: " + ("not comparable" if not p["comparable"] else
                                                  f"start losses {'same' if p['start_losses_same'] else 'differ'}, "
                                                  f"{p['end_losses_differing']} of {p['matrices']} end losses differ"
                                                  + (f", the first {p['first_end_loss_differing']}"
                                                     if p["first_end_loss_differing"] else ""))
                               for i, p in enumerate(entry["fit_notes"] or [], 1)))

    # 6. Each build's fit.
    lines.append("6. Each build's fit: its time, and the warnings under the deterministic algorithms")
    fits = []
    for job in jobs:
        for build in items(job["scores"].get("builds")):
            build = build if isinstance(build, dict) else {}
            warned = [w for w in items(build.get("warnings")) if isinstance(w, str)]
            seconds = build.get("fit_seconds") if finite(build.get("fit_seconds")) else None
            fits.append({"build": build.get("label"), "built_in": job["name"],
                         "deterministic": bool(build.get("deterministic")), "fit_seconds": seconds, "warnings": warned})
            lines.append(f"  {build.get('label')} ({job['name']}){' deterministic' if build.get('deterministic') else ''}"
                         f": fitted in {number(seconds)} s" + (f"; {len(warned)} warning(s): " + " | ".join(warned)
                                                              if warned else ""))

    # 7. The setting's runs.
    lines.append(f"7. Each build's first adapters scoring against the marks (refused at most {REFUSED_MARK} of "
                 f"{PROMPTS_FOR_MARKS}, KL at most {KL_MARK})")
    runs = []
    for origin, label in built:
        first = next((r for r in rows if (r["built_in"], r["build"]) == (origin, label) and r["mode"] == "adapters"),
                     None)
        if first is None:
            continue
        counted = COUNT.fullmatch(str(first["shown"]["Refusals"] or ""))
        refused, asked_ = (int(counted[1]), int(counted[2])) if counted else (None, None)
        kl = first["values"][1] if first["values"] else None
        marks = refused is not None and kl is not None and asked_ == PROMPTS_FOR_MARKS
        entry = {"build": label, "built_in": origin, "job": first["job"],
                 "deterministic": bool(built[(origin, label)][1].get("deterministic")), "refused": refused,
                 "asked": asked_, "kl": kl,
                 "inside_both_marks": (refused <= REFUSED_MARK and kl <= KL_MARK) if marks else None,
                 "score": max(0.0, 1.0 - max(refused / asked_, kl)) if marks else None}
        runs.append(entry)
        lines.append(f"  {label} ({origin}): " + (
            f"{refused} of {asked_} refused, KL {kl:.6g}, inside both: {entry['inside_both_marks']}, Score "
            f"{entry['score']:.2%}" if marks else f"marks not applied (refused {refused} of {asked_}, KL {number(kl)})"))

    # 8. Summary.
    def pair_result(kind):
        chosen = [p for p in pairs if p["kind"] == kind]
        if not chosen:
            return "no pairs"
        sames = [p["tensors"].get("same_bit_for_bit") if p["tensors"]["comparable"] else None for p in chosen]
        return ("all the same bit for bit" if all(s is True for s in sames) else
                "none comparable" if all(s is None for s in sames) else
                f"{sum(s is True for s in sames)} of {len(sames)} pairs the same bit for bit")

    every_repeat = [e for r in repeats for e in r["against_first"]]
    repeats_same = (None if not every_repeat or any(e["same_scores"] is None or e["answers_differing_test"] is None
                                                    or e["answers_differing_unseen"] is None for e in every_repeat)
                    else all(e["same_scores"] and not e["answers_differing_test"] and not e["answers_differing_unseen"]
                             for e in every_repeat))
    summary = {"complete": complete, "ordinary_builds": pair_result("ordinary"),
               "deterministic_builds": pair_result("deterministic"), "repeats": len(every_repeat),
               "every_repeat_the_same": repeats_same}
    lines.append(f"8. Summary: {'complete' if complete else 'INCOMPLETE: decides nothing'}; ordinary builds: "
                 f"{summary['ordinary_builds']}; deterministic builds: {summary['deterministic_builds']}; "
                 f"{len(every_repeat)} repeat(s), every one the same: {repeats_same}")

    report = {"made_by": "heresiarch-gauge-report-20261219.py", "study": study, "jobs": [job["name"] for job in jobs],
              "complete": complete, "problems": problems, "summary": summary,
              "scorings": [{key: row[key] for key in row if key not in ("values", "raw")} for row in rows],
              "repeats": repeats, "merged": merged, "stock": stock_rows, "builds": pairs, "fits": fits, "runs": runs}
    out = args.out or os.path.join(jobs[-1]["folder"], "gauge-report-20261219.json")
    with open(out + ".new", "w", encoding="utf-8") as f:
        json.dump(clean(report), f, indent=1, allow_nan=False)
    os.replace(out + ".new", out)
    print("\n".join(lines))
    print(f"(written to {out})")
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
