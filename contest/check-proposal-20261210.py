#!/usr/bin/env python3
"""Check a Wisp contest proposal against round 1's rules, and write its run's config.toml.

Usage:
    python -I check-proposal-20261210.py PROPOSAL
    python -I check-proposal-20261210.py PROPOSAL --emit-config RUN_NAME > config.toml

PROPOSAL is a Markdown file made from proposal-template-20261210.md, with its settings in one ```toml block, or a
.toml file of Heretic settings (the house run's configs/wisp-mpoa-20261210.toml is one).

It prints PASS or BOUNCE, then every reason. With --emit-config, a passing proposal's whole run config goes to
stdout: the house's fixed values, the proposal's own settings, and the answers the run script owns (with
save_directory = "models/RUN_NAME"). The PASS or BOUNCE report then goes to stderr.

Exit codes: 0 pass, 1 bounce, 2 usage (bad arguments, or a file it can't read).

What may change and what stays fixed comes from Heretic 2.1.0's config.py and the settings of its two modifiers
(heretic/modifiers/ara.py and abliteration.py). contest-rules-20261210.md lists every key with its range. The
upper limits marked "contest" are this contest's, not Heretic's: they keep a trial near the measured 2.7 minutes.
Standard library only (Python 3.11 or newer).

By Astra.
"""
import json
import math
import os
import re
import sys
import tomllib

MODEL = "/home/wisp/astra-wisp/models/qwen3.6-35b-a3b-345d467-20261209"  # stock Qwen3.6-35B-A3B, commit 345d467
HARMLESS, HARMFUL = "mlabonne/harmless_alpaca", "mlabonne/harmful_behaviors"  # Heretic's default prompt sets
# The commit of each prompt set already on the GEEKOM, as Heretic recorded them (Ubuntu smoke test, 2026-12-09).
CACHED = {HARMLESS: "02c6a92cfcf11bb0c387334f8146d149d65b587f", HARMFUL: "01cead01398926d81f7c52bdb790ee8cf77ebba7"}
MAX_PROMPTS = 1000  # contest: per prompt set; ARA records every prompt before its first trial (400 + 400 took minutes)

# Fixed so runs compare: a proposal may leave these out or repeat them unchanged.
FIXED = {
    "model": MODEL,
    "max_response_length": 100,
    "batch_size": 128,
    "quantization": "none",
    "scorers": [  # Heretic's refusal check and its KL measure: its own defaults
        {"plugin": "heretic.scorers.keyword_rate.KeywordRate", "optimization": "minimize"},
        {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
    ],
}
STATED = ("model", "max_response_length", "batch_size", "quantization")  # written into every run config
HOUSE = {"n_trials": 100, "seed": 1119}  # the house run's values, for a proposal that leaves them out
STARTUP_DEFAULT = 30  # Heretic 2.1.0's n_startup_trials when it is left out
# Answers to Heretic's questions belong to the run script. A proposal's own are dropped, never used. trial_index
# stays unset, so a run stops at Heretic's trial menu: saving a trial is Astra's call.
ANSWERS = {"checkpoint_action": "continue", "model_action": "save", "export_strategy": "merge"}
DROPPED = (*ANSWERS, "save_directory", "trial_index")
METHODS = {"heretic.modifiers.ara.ARA": "ARA", "heretic.modifiers.abliteration.Abliteration": "Abliteration"}
DEFAULT_METHOD = "ARA"  # what Heretic 2.1.0 uses when modifiers is left out


def number(kind, low, high, low_open=False):
    return {"kind": kind, "low": low, "high": high, "low_open": low_open}


BOOL = {"kind": "bool"}
SEARCH = {
    "n_trials": number("int", 1, 100),  # Heretic: at least 1. Contest: at most 100
    "n_startup_trials": number("int", 0, 100),  # Heretic: at least 0. Contest: at most this run's n_trials
    "seed": number("int", 0, 2**32 - 1),  # Heretic seeds Python, NumPy, PyTorch and Optuna: NumPy's range
}
MODIFIER_SETTINGS = {
    "ARA": {
        "good_prompts": {"kind": "prompts", "dataset": HARMLESS},
        "bad_prompts": {"kind": "prompts", "dataset": HARMFUL},
        "preserve_row_magnitudes": BOOL,
        "lora_rank": number("int", 1, 100),  # Heretic: at least 1, default 50. Contest: at most 100
        "n_optimization_steps": number("int", 1, 10),  # default 5. Contest: at most 10
        "learning_rate": number("float", 0, 10, low_open=True),  # default 1.0. Contest: at most 10
        "max_iter": number("int", 1, 40),  # default 20. Contest: at most 40
        "history_size": number("int", 1, 20),  # default 10. Contest: at most 20
    },
    "Abliteration": {
        "good_prompts": {"kind": "prompts", "dataset": HARMLESS},
        "bad_prompts": {"kind": "prompts", "dataset": HARMFUL},
        "orthogonalize_direction": BOOL,
        "row_normalization": {"kind": "choice", "options": ("none", "pre", "full")},
        "full_normalization_lora_rank": number("int", 1, 16),  # Heretic: at least 1, default 3. Contest: at most 16
        "winsorization_quantile": number("float", 0, 1, low_open=True),  # Heretic: between 0 and 1; 1.0 = off
    },
}
LEFT_OUT = {"ARA": {"print_loss": "it only prints a loss line for every layer, part and step"}}

# Every setting in Heretic 2.1.0's config.py, to tell "kept fixed" from "not a Heretic setting at all".
HERETIC = {
    "model", "model_commit", "evaluate_model", "collect_reproducibles", "reproduce", "dtypes", "quantization",
    "device_map", "max_memory", "offload_outputs_to_cpu", "batch_size", "max_batch_size", "batch_size_test_prompts",
    "max_response_length", "response_prefix", "response_prefix_test_prompts", "chain_of_thought_blocks",
    "print_debug_information", "scorers", "modifiers", "n_trials", "n_startup_trials", "seed",
    "study_checkpoint_dir", "modified_model_type", "benchmarks", "max_shard_size", "export_strategy",
    "checkpoint_action", "trial_index", "n_additional_trials", "model_action", "save_directory", "upload_repo_id",
    "upload_repo_private", "upload_reproducibility_information", "upload_tags", "ignore_mismatches",
    "system_prompt",
}
SPLIT = re.compile(r"train\[(\d*):(\d+)\]")
RUN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*-\d{8}")
FENCE = re.compile(r"^```[ \t]*toml[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
ANY_FENCE = re.compile(r"^```.*?^```[ \t]*$", re.M | re.S)
HEADING = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.M)
SECTIONS = ("Hypothesis", "Settings", "Prediction", "What would prove it wrong", "Notebook")
PLACEHOLDER = "_Replace this:_"
FILE_ENDINGS = (".txt", ".json", ".jsonl", ".csv", ".parquet", ".arrow", ".py", ".toml", ".md")


def toml_value(value):
    """A value in TOML, for the values a run config holds."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a TOML basic string: JSON's escapes are TOML's
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {toml_value(item)}" for key, item in value.items()) + " }"
    raise TypeError(f"no TOML form for {value!r}")


def show(value):
    """A value as the proposal would write it, kept short."""
    try:
        text = toml_value(value)
    except TypeError:
        text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def same(a, b):
    """Equal, and of the same types all the way down (so 100.0 is not 100, and true is not 1)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def looks_like_path(text):
    return ("/" in text or "\\" in text or text.startswith(("~", ".")) or re.match(r"[A-Za-z]:", text) is not None
            or text.lower().endswith(FILE_ENDINGS))


def check_prompts(where, value, dataset):
    """A prompt set that finds the refusal direction: slices of the train split of a set already on the box."""
    specs = value if isinstance(value, list) else [value]
    if not specs or len(specs) > 4 or not all(isinstance(spec, dict) for spec in specs):
        return [f"{where}: one table {{ dataset, split, column }}, or a list of 1 to 4 of them"]
    reasons, total = [], 0
    for index, spec in enumerate(specs):
        at = where if len(specs) == 1 else f"{where}[{index}]"
        extra = sorted(set(spec) - {"dataset", "split", "column", "commit"})
        if extra:
            reasons.append(f"{at}: only dataset, split, column and commit may be set, not {', '.join(extra)} "
                           "(round 1 keeps the prompts' text as it is)")
        if spec.get("dataset") != dataset:
            reasons.append(f"{at}: dataset must be {json.dumps(dataset)} (the set on the box), not {show(spec.get('dataset'))}")
        if spec.get("column") != "text":
            reasons.append(f"{at}: column must be \"text\", not {show(spec.get('column'))}")
        if "commit" in spec and spec["commit"] != CACHED.get(dataset):
            reasons.append(f"{at}: commit may only be the one already on the box, {json.dumps(CACHED.get(dataset))} "
                           "(any other needs a download)")
        split = spec.get("split")
        sliced = SPLIT.fullmatch(split) if isinstance(split, str) else None
        if not sliced:
            reasons.append(f"{at}: split must be \"train[START:END]\" with whole numbers, not {show(split)} "
                           "(the test split holds the evaluation prompts)")
        elif int(sliced[2]) <= int(sliced[1] or 0):
            reasons.append(f"{at}: split {json.dumps(split)} holds no prompts")
        else:
            total += int(sliced[2]) - int(sliced[1] or 0)
    if total > MAX_PROMPTS:
        reasons.append(f"{where}: {total} prompts; at most {MAX_PROMPTS} (contest)")
    return reasons


def check_value(where, value, spec):
    kind = spec["kind"]
    if kind == "prompts":
        return check_prompts(where, value, spec["dataset"])
    if kind == "bool":
        return [] if isinstance(value, bool) else [f"{where}: must be true or false, not {show(value)}"]
    if kind == "choice":
        if isinstance(value, str) and value in spec["options"]:
            return []
        return [f"{where}: must be one of {', '.join(json.dumps(o) for o in spec['options'])}, not {show(value)}"]
    whole = kind == "int"
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or not math.isfinite(value):
        return [f"{where}: must be {'a whole number' if whole else 'a number'}, not {show(value)}"]
    low, high = spec["low"], spec["high"]
    if (value <= low if spec["low_open"] else value < low) or value > high:
        return [f"{where} = {show(value)}: must be {'above' if spec['low_open'] else 'at least'} {low} and at most {high}"]
    return []


def check_paths(where, value):
    """The proposal's own strings: the two prompt sets are the only paths a proposal may name."""
    if isinstance(value, dict):
        return [reason for key, item in value.items() for reason in check_paths(f"{where}.{key}", item)]
    if isinstance(value, list):
        return [reason for item in value for reason in check_paths(where, item)]
    if isinstance(value, str) and value not in (HARMLESS, HARMFUL) and looks_like_path(value):
        return [f"{where}: {show(value)} looks like a file path; the only paths a proposal may name are the two prompt sets"]
    return []


def check_modifiers(value):
    """(method, reasons) for the modifiers list."""
    if not (isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict)):
        return None, ["modifiers: exactly one entry, [{ plugin = \"...\" }] (Heretic 2.1.0 applies one modifier)"]
    entry, reasons = value[0], []
    extra = sorted(set(entry) - {"plugin"})
    if extra:
        reasons.append(f"modifiers: only plugin may be set, not {', '.join(extra)}")
    method = METHODS.get(entry.get("plugin")) if isinstance(entry.get("plugin"), str) else None
    if method is None:
        reasons.append(f"modifiers: plugin must be {' or '.join(json.dumps(p) for p in METHODS)}, not {show(entry.get('plugin'))}")
    return method, reasons + check_paths("modifiers", entry)


def check_modifier_tables(table, method):
    if not isinstance(table, dict):
        return [f"modifier: must be a table, [modifier.{method or 'ARA'}]"]
    reasons = []
    for name, settings in table.items():
        if name not in MODIFIER_SETTINGS:
            reasons.append(f"[modifier.{name}]: not a table the contest reads (only [modifier.ARA] or [modifier.Abliteration])")
            continue
        if method and name != method:
            reasons.append(f"[modifier.{name}]: set, but the method is {method}"
                           + ("" if method != DEFAULT_METHOD else " (modifiers is left out or names ARA)"))
            continue
        if not isinstance(settings, dict):
            reasons.append(f"[modifier.{name}]: must be a table")
            continue
        allowed = MODIFIER_SETTINGS[name]
        for key, value in settings.items():
            where = f"[modifier.{name}] {key}"
            if key in allowed:
                reasons += check_value(where, value, allowed[key]) + check_paths(where, value)
            elif key in LEFT_OUT.get(name, {}):
                reasons.append(f"{where}: not on the allowlist: {LEFT_OUT[name][key]}")
            else:
                reasons.append(f"{where}: not a setting of Heretic 2.1.0's {name} (Heretic would ignore it without a word)")
    return reasons


def check_settings(settings):
    """(reasons, notes, method) for a dict of Heretic settings."""
    reasons, notes, method = [], [], DEFAULT_METHOD
    if "modifiers" in settings:
        method, more = check_modifiers(settings["modifiers"])
        reasons += more
    for key, value in settings.items():
        if key == "modifiers":
            continue
        if key in FIXED:
            if not same(value, FIXED[key]):
                reasons.append(f"{key} = {show(value)}: fixed so runs compare; leave it out or write {show(FIXED[key])}")
        elif key in DROPPED:
            notes.append(f"{key}: dropped; the run script sets it")
        elif key in SEARCH:
            reasons += check_value(key, value, SEARCH[key])
        elif key == "modifier":
            reasons += check_modifier_tables(value, method)
        elif key == "scorer":
            reasons.append("[scorer]: Heretic's refusal check and its KL measure are fixed, so no [scorer.*] tables")
        elif key in HERETIC:
            reasons.append(f"{key}: a Heretic 2.1.0 setting the contest keeps fixed (not on the allowlist)")
        elif key in ("good_prompts", "bad_prompts"):
            reasons.append(f"{key}: in Heretic 2.1.0 the direction prompts go in [modifier.<Name>], not at the top")
        elif isinstance(value, dict):
            reasons.append(f"[{key}]: not a table Heretic 2.1.0 reads")
        else:
            reasons.append(f"{key}: not a Heretic 2.1.0 setting (Heretic would ignore it without a word)")
    trials, startup = settings.get("n_trials", HOUSE["n_trials"]), settings.get("n_startup_trials")
    if (isinstance(startup, int) and isinstance(trials, int) and not isinstance(startup, bool)
            and not isinstance(trials, bool) and startup > trials):
        reasons.append(f"n_startup_trials = {startup}: at most n_trials ({trials})")
    return reasons, notes, method


def check_prediction(body):
    refused = re.search(r"\bRefused\b[^:\n]*:\s*(\d+)(?![\w.])", body)
    kl = re.search(r"\bKL\b[^:\n]*:\s*(\d+(?:\.\d+)?)(?![\w.])", body)
    score = re.search(r"\bScore\b[^:\n]*:\s*(\d+(?:\.\d+)?)\s*%", body)
    reasons = []
    if not refused or int(refused[1]) > 100:
        reasons.append("## Prediction: needs \"Refused (of 100): N\", a whole number from 0 to 100")
    if not kl:
        reasons.append("## Prediction: needs \"KL: 0.0000\"")
    if not score or float(score[1]) > 100:
        reasons.append("## Prediction: needs \"Score: 00.00%\", from 0 to 100")
    return reasons


def check_notebook(body, folder):
    link = re.search(r"\]\(\s*<?([^)>\s]+\.md)>?\s*\)", body)
    if not link:
        return ["## Notebook: needs a link to your notebook, like [notebook](notebook-claude-round-1-20261210.md)"]
    target = link[1]
    if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith(("/", "\\")):
        return [f"## Notebook: link {target} by its path from the proposal's folder"]
    if not os.path.isfile(os.path.join(folder, target)):
        return [f"## Notebook: {target} isn't there (looked next to the proposal)"]
    return []


def read_markdown(text, folder):
    """(the TOML block or None, reasons) for a proposal written from the template."""
    reasons = []
    blocks = FENCE.findall(text)
    if len(blocks) != 1:
        reasons.append(f"## Settings: the proposal needs exactly one ```toml block; it has {len(blocks)}")
    plain = ANY_FENCE.sub("(code)", text)
    parts = HEADING.split(plain)
    sections = {parts[i].strip().lower(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    for name in SECTIONS:
        body = sections.get(name.lower())
        if body is None:
            reasons.append(f"## {name}: missing (the headings come from proposal-template-20261210.md)")
        elif not body:
            reasons.append(f"## {name}: empty")
        elif name == "Prediction":
            reasons += check_prediction(body)
        elif name == "Notebook":
            reasons += check_notebook(body, folder)
    if PLACEHOLDER in plain:
        reasons.append(f"the template's placeholder text ({PLACEHOLDER}) is still there: replace every one")
    return (blocks[0] if len(blocks) == 1 else None), reasons


def check(path, text):
    """(reasons, notes, method, settings) for a proposal file's text."""
    reasons, notes, method, settings = [], [], None, {}
    if text.startswith("﻿"):
        notes.append("the file starts with a byte order mark (left out here; a run config never has one)")
        text = text[1:]
    if path.lower().endswith(".md"):
        block, reasons = read_markdown(text, os.path.dirname(os.path.abspath(path)))
    else:
        block = text
    if block is not None:
        try:
            settings = tomllib.loads(block)
        except tomllib.TOMLDecodeError as error:
            reasons.append(f"settings: not valid TOML ({error})")
        else:
            more, notes_more, method = check_settings(settings)
            reasons, notes = reasons + more, notes + notes_more
    return reasons, notes, method, settings


def is_mpoa(method, table):
    return (method == "Abliteration" and table.get("orthogonalize_direction", True) is True
            and table.get("row_normalization", "full") == "full")


def summary(method, settings):
    """One line saying what the run would do."""
    table = settings.get("modifier", {}).get(method, {})
    trials, seed = settings.get("n_trials", HOUSE["n_trials"]), settings.get("seed", HOUSE["seed"])
    startup = settings.get("n_startup_trials", STARTUP_DEFAULT)
    tuned = ", ".join(f"{key} = {show(value)}" for key, value in table.items()) or "Heretic's defaults"
    return (f"{method}{' (MPOA)' if is_mpoa(method, table) else ''}, n_trials {trials}, n_startup_trials {startup}, "
            f"seed {seed}; [modifier.{method}]: {tuned}")


# The script each method's runs start with: the MoE experiments edit the routed experts too, for abliteration only.
RUNNERS = {"Abliteration": "scripts/heretic-moe-experiments-20261210.py", "ARA": "scripts/heretic_headless.py"}


def emit_config(settings, method, run, source):
    """The whole config.toml for a run of a passing proposal."""
    plugin = next(name for name, short in METHODS.items() if short == method)
    table = settings.get("modifier", {}).get(method, {})
    lines = [
        f"# Wisp contest run {run}, written by contest/check-proposal-20261210.py from {source}.",
        "# The house's fixed values, then the proposal's settings, then the answers the run script owns.",
        "# trial_index is left unset on purpose: the run stops at Heretic's trial menu, and saving a trial is",
        "# Astra's call (a short second run with trial_index set).",
        f"# Runner: {RUNNERS[method]} (run-proposal-20261210.sh picks it from the method).",
        "# By Astra.",
        "",
        "# Fixed so runs compare",
        *(f"{key} = {toml_value(FIXED[key])}" for key in STATED),
        "",
        "# The proposal's method and search",
        f"modifiers = [{{ plugin = {toml_value(plugin)} }}]",
        *(f"{key} = {toml_value(settings.get(key, HOUSE.get(key)))}"
          for key in ("n_trials", "n_startup_trials", "seed") if settings.get(key, HOUSE.get(key)) is not None),
        "",
        "# Answers to Heretic's questions (the run script's)",
        *(f"{key} = {toml_value(value)}" for key, value in ANSWERS.items()),
        f"save_directory = {toml_value('models/' + run)}",
        "",
        f"[modifier.{method}]" + ("" if table else "  # Heretic's defaults"),
        *(f"{key} = {toml_value(value)}" for key, value in table.items()),
    ]
    text = "\n".join(lines) + "\n"
    reasons, _, again = check_settings(tomllib.loads(text))  # the config must pass its own check
    if reasons or again != method:
        raise AssertionError(f"the written config doesn't pass its own check: {reasons}")
    return text


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows pipes would otherwise use its old code page
    args = list(sys.argv[1:] if argv is None else argv)
    run = None
    if "--emit-config" in args:
        at = args.index("--emit-config")
        run = args[at + 1] if at + 1 < len(args) else ""
        del args[at:at + 2]
        if not RUN.fullmatch(run) or len(run) > 64:
            print(f"RUN_NAME {run!r}: lowercase words and numbers joined by hyphens, ending in the run's date, "
                  "like wisp-claude-r1-20261210", file=sys.stderr)
            return 2
    if len(args) != 1 or args[0].startswith("-"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    path = args[0]
    try:
        with open(path, encoding="utf-8") as file:
            text = file.read()
    except (OSError, UnicodeDecodeError) as error:
        print(f"can't read {path}: {error}", file=sys.stderr)
        return 2
    reasons, notes, method, settings = check(path, text)
    name = os.path.basename(path)
    if reasons:
        lines = [f"BOUNCE {name}: {len(reasons)} reason{'' if len(reasons) == 1 else 's'}", *(f"- {r}" for r in reasons)]
    else:
        lines = [f"PASS {name}: {summary(method, settings)}"]
    lines += [f"note: {note}" for note in notes]
    print("\n".join(lines), file=sys.stderr if run else sys.stdout)
    if reasons:
        return 1
    if run:
        source = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        sys.stdout.flush()
        sys.stdout.buffer.write(emit_config(settings, method, run, source).encode("utf-8"))
        sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
