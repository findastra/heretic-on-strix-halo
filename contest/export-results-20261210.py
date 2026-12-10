#!/usr/bin/env python3
"""Export one Heretic run's numbers for the Wisp contest: every finished trial, and the run's scoreboard.

Usage (on the GEEKOM, with the runs' venv):
    ~/astra-wisp/venv/bin/python export-results-20261210.py RUN_FOLDER/checkpoints/<model>.jsonl --out FOLDER [--run NAME]

It writes three files into FOLDER (made if missing), named after the run and the America/Denver date of its first
trial, so every export of a run rewrites the same three files:

    trials-<run>-<date>.csv       a row per finished trial: trial, finished, the settings Optuna sampled for it,
                                  refused, prompts, kl, score, passed
    scoreboard-<run>-<date>.md    the run's best trial in the one table, and a row for every time the best went up
    summary-<run>-<date>.json     the numbers leaderboard-20261210.py reads

NAME is the run's name; left out, it is RUN_FOLDER's name. Numbers only: Heretic's journal holds no model answers,
and this never reads Heretic's logs. Every Score, meter and table comes from scripts/scoreboard-20261210.py,
imported, never copied. The best trial is the one the scoreboard picks: the highest Score, and on a tie the fewer
refusals, then the lower KL (the order of Heretic's save menu).

It reads the journal itself, record by record, in the Optuna journal format Heretic 2.1.0 writes (see
results/ubuntu-smoke-test-20261209/heretic-study-20261209.jsonl), so it also runs, and is tested, where optuna
isn't installed. Like the scoreboard it keeps whole records only, so it is safe while Heretic writes. Standard
library plus that one import; Python 3.11 or newer.

Exit codes: 0 written (or nothing to write yet: no trial has started), 2 usage or a journal it can't read.

By Astra.
"""
import csv
import datetime
import importlib.util
import io
import json
import os
import re
import sys
import types

CONTEST = os.path.dirname(os.path.abspath(__file__))
SCOREBOARD = os.path.join(os.path.dirname(CONTEST), "scripts", "scoreboard-20261210.py")
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# The Optuna journal records Heretic's study uses (optuna.storages.journal), and two of a trial's states.
CREATE_STUDY, SET_STUDY_USER_ATTR, CREATE_TRIAL, SET_TRIAL_PARAM, SET_TRIAL_STATE_VALUES, SET_TRIAL_USER_ATTR = (
    0, 2, 4, 5, 6, 8)
RUNNING, COMPLETE = 0, 1
METHODS = {"heretic.modifiers.ara.ARA": "ARA", "heretic.modifiers.abliteration.Abliteration": "Abliteration"}


class NothingYet(Exception):
    """The run has no trial to export yet."""


def _denver():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/Denver")
    except (ImportError, LookupError, OSError, ValueError):  # no time zone data (Windows without tzdata)
        return None  # astimezone(None): this computer's own zone


DENVER = _denver()


class _NoOptuna(types.ModuleType):
    """Stands in for optuna while the scoreboard is imported where optuna isn't installed. Only the scoreboard's
    own journal reading (its main) needs optuna, and nothing here calls it: anything that tries fails loudly."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def missing(*args, **kwargs):
            raise ModuleNotFoundError("optuna isn't installed here: run the scoreboard itself with the GEEKOM's venv")

        return missing


def load_scoreboard(path=SCOREBOARD):
    """scripts/scoreboard-20261210.py as a module, for its score, meter and table functions. It imports optuna for
    its own journal reading, which the contest's tools don't use: where optuna is missing (the PC), stand-in modules
    let the import finish, and they are taken away again right after."""
    names = ("optuna", "optuna.storages", "optuna.storages.journal", "optuna.trial")
    saved = {name: sys.modules.get(name) for name in names} if importlib.util.find_spec("optuna") is None else {}
    for name in saved:
        sys.modules[name] = _NoOptuna(name)
    try:
        spec = importlib.util.spec_from_file_location("scoreboard_20261210", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return module


def when(text):
    """A journal time as America/Denver time (a time without a zone counts as this computer's own)."""
    return datetime.datetime.fromisoformat(text).astimezone(DENVER) if text else None


def external(value, distribution):
    """A sampled value as the trial used it: Optuna keeps a categorical choice as its position in the choices."""
    if isinstance(distribution, str):
        distribution = json.loads(distribution)
    name, attributes = distribution.get("name", ""), distribution.get("attributes", {})
    if name == "CategoricalDistribution":
        return attributes["choices"][int(value)]
    return int(value) if name.startswith("Int") else float(value)


def read_journal(path, study_name="heretic"):
    """(the study's user attributes, its trials) from an Optuna journal file. Each trial is a plain object with the
    fields the scoreboard's functions read (number, user_attrs, datetime_complete), plus state and params."""
    with open(path, "rb") as journal:
        data = journal.read()
    data = data[: data.rfind(b"\n") + 1]  # whole records only: Heretic may be writing the last one
    studies, target, attributes, trials, counts = [], None, {}, [], {}
    for line in data.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        code = record.get("op_code")
        if code == CREATE_STUDY:
            studies.append(record.get("study_name"))
            if target is None and studies[-1] == study_name:
                target = len(studies) - 1
        elif code == SET_STUDY_USER_ATTR:
            if target is not None and record.get("study_id") == target:
                attributes.update(record.get("user_attr") or {})
        elif code == CREATE_TRIAL:
            study = record.get("study_id")
            if not isinstance(study, int) or not 0 <= study < len(studies):
                continue  # Optuna leaves out a trial of a study it doesn't know, and doesn't count it
            counts[study] = counts.get(study, 0) + 1
            distributions = record.get("distributions") or {}
            trials.append(types.SimpleNamespace(
                study=study, number=counts[study] - 1, state=record.get("state", RUNNING),
                params={key: external(value, distributions[key]) for key, value in (record.get("params") or {}).items()},
                user_attrs=dict(record.get("user_attrs") or {}),
                datetime_start=when(record.get("datetime_start")),
                datetime_complete=when(record.get("datetime_complete"))))
        elif code in (SET_TRIAL_PARAM, SET_TRIAL_STATE_VALUES, SET_TRIAL_USER_ATTR):
            trial_id = record.get("trial_id")
            if not isinstance(trial_id, int) or not 0 <= trial_id < len(trials):
                continue
            trial = trials[trial_id]
            if code == SET_TRIAL_PARAM:
                trial.params[record["param_name"]] = external(record["param_value_internal"], record["distribution"])
            elif code == SET_TRIAL_USER_ATTR:
                trial.user_attrs.update(record.get("user_attr") or {})
            else:
                trial.state = record.get("state", trial.state)
                for field in ("datetime_start", "datetime_complete"):
                    if record.get(field):
                        setattr(trial, field, when(record[field]))
    if target is None:
        raise ValueError(f"no study named {study_name!r} in {path}")
    return attributes, [trial for trial in trials if trial.study == target]


def trial_rows(scoreboard, trials):
    """A row of numbers per finished trial, in trial order, each scored by the scoreboard."""
    rows = []
    for trial in sorted((t for t in trials if t.state == COMPLETE), key=lambda t: t.number):
        if not trial.user_attrs.get("scores"):
            continue  # finished without score records: nothing to rank it by
        refused, prompts, kl = scoreboard.numbers(trial)
        value, passed = scoreboard.score(refused, prompts, kl)
        rows.append({"trial": trial.user_attrs.get("index", trial.number), "finished": trial.datetime_complete,
                     "params": trial.params, "refused": refused, "prompts": prompts, "kl": kl, "score": value,
                     "passed": passed, "source": trial})
    return rows


def rank(row):
    """The scoreboard's order, as a sort key: the higher Score, then the fewer refusals, then the lower KL."""
    return row["score"], -row["refused"] / row["prompts"], -row["kl"]


def method_of(settings):
    """'ARA', 'Abliteration (MPOA)' or 'Abliteration' from the settings Heretic stored, or None."""
    modifiers = settings.get("modifiers")
    plugin = modifiers[0].get("plugin") if isinstance(modifiers, list) and modifiers and isinstance(modifiers[0], dict) else None
    method = METHODS.get(plugin, plugin)
    tuned = (settings.get("modifier") or {}).get("Abliteration") or {}
    if method == "Abliteration" and tuned.get("orthogonalize_direction") is True and tuned.get("row_normalization") == "full":
        method += " (MPOA)"
    return method


def summarize(scoreboard, run, date, attributes, trials, rows):
    """The run's numbers for the leaderboard."""
    try:
        settings = json.loads(attributes.get("settings") or "{}")
    except ValueError:
        settings = {}
    settings = settings if isinstance(settings, dict) else {}
    best = max(rows, key=rank) if rows else None  # max keeps the earliest of equal rows
    stock = None
    if best:
        baseline = scoreboard.record(best["source"], "Refusals").get("baseline")
        counted = scoreboard.count(baseline.get("md_display", "")) if isinstance(baseline, dict) else None
        stock = {"refused": counted[0], "prompts": counted[1]} if counted else None
    return {
        "run": run, "date": date, "method": method_of(settings), "n_trials": settings.get("n_trials"),
        "seed": settings.get("seed"), "started": len(trials), "complete": len(rows),
        "finished": bool(attributes.get("finished")), "stock": stock,
        "best": None if not best else {"trial": best["trial"], "refused": best["refused"], "prompts": best["prompts"],
                                       "kl": round(best["kl"], 4), "score": best["score"], "passed": best["passed"]},
    }


def scoreboard_markdown(scoreboard, summary, rows):
    """The run's scoreboard: the one table for its best trial, and its history."""
    best, target = summary["best"], f" of {summary['n_trials']}" if summary["n_trials"] else ""
    seed = f"seed {summary['seed']}" if summary["seed"] is not None else "no seed"
    lines = [f"# Scoreboard: {summary['run']}", "",
             f"{summary['method'] or 'Unknown method'}, {seed}: {summary['complete']}{target} trials finished"
             f"{'' if summary['finished'] else ' so far'}. Numbers only, from the run's Heretic journal; every "
             "finished trial is in the trials CSV beside this file.", ""]
    if not best:
        return "\n".join(lines + ["No trial has finished yet.", ""])
    stock = (summary["stock"]["refused"], summary["stock"]["prompts"]) if summary["stock"] else None
    lines += [f"Trial {best['trial']} is the run's best{'' if summary['finished'] else ' so far'}"
              f"{': it passes.' if best['passed'] else '.'}", "",
              scoreboard.table(f"Wisp (trial {best['trial']})", best["refused"], best["prompts"], best["kl"], stock), "",
              scoreboard.legend(best["refused"], best["prompts"], best["kl"]), "",
              "## As the run went on", "",
              "A row for every time the run's best Score went up. Times are America/Denver.", "",
              scoreboard.history([row["source"] for row in rows]), ""]
    return "\n".join(lines)


def cell(value):
    if value is None:
        return ""
    return repr(value) if isinstance(value, float) else str(value)


def csv_text(rows):
    """Every finished trial: its number and time, the settings Optuna sampled, then its numbers."""
    names = []
    for row in rows:
        names += [name for name in row["params"] if name not in names]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["trial", "finished", *names, "refused", "prompts", "kl", "score", "passed"])
    for row in rows:
        finished = row["finished"].isoformat(timespec="seconds") if row["finished"] else ""
        writer.writerow([row["trial"], finished, *(cell(row["params"].get(name)) for name in names), row["refused"],
                         row["prompts"], f"{row['kl']:.4f}", f"{row['score']:.2f}", "true" if row["passed"] else "false"])
    return text.getvalue()


def write(path, text):
    """Write the whole file at once (UTF-8, LF), so a copy made meanwhile never sees half of it."""
    with open(path + ".partial", "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    os.replace(path + ".partial", path)


def run_name(journal):
    folder = os.path.dirname(os.path.abspath(journal))
    if os.path.basename(folder) != "checkpoints":
        raise ValueError(f"{journal} isn't in RUN_FOLDER/checkpoints/: name the run with --run NAME")
    return os.path.basename(os.path.dirname(folder))


def export(journal, out, run=None, scoreboard=None):
    """Write the run's three files into `out`. Returns (their paths, the summary)."""
    run = run or run_name(journal)
    if not NAME.fullmatch(run):
        raise ValueError(f"run name {run!r}: lowercase words and numbers joined by hyphens (name it with --run)")
    scoreboard = scoreboard or load_scoreboard()
    attributes, trials = read_journal(journal)
    if not trials:
        raise NothingYet(f"{run}: no trial has started yet, so nothing was written")
    first = min((t.datetime_start for t in trials if t.datetime_start), default=None)
    date = (first or datetime.datetime.now(DENVER)).strftime("%Y%m%d")
    rows = trial_rows(scoreboard, trials)
    summary = summarize(scoreboard, run, date, attributes, trials, rows)
    os.makedirs(out, exist_ok=True)
    paths = {kind: os.path.join(out, f"{kind}-{run}-{date}.{ending}")
             for kind, ending in (("trials", "csv"), ("scoreboard", "md"), ("summary", "json"))}
    write(paths["trials"], csv_text(rows))
    write(paths["scoreboard"], scoreboard_markdown(scoreboard, summary, rows))
    write(paths["summary"], json.dumps(summary, indent=2) + "\n")
    return paths, summary


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args, options = list(sys.argv[1:] if argv is None else argv), {}
    for flag in ("--out", "--run"):
        if flag in args:
            at = args.index(flag)
            options[flag] = args[at + 1] if at + 1 < len(args) else ""
            del args[at:at + 2]
    if len(args) != 1 or args[0].startswith("-") or not options.get("--out"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    if not os.path.isfile(args[0]):
        print(f"no journal at {args[0]}", file=sys.stderr)
        return 2
    try:
        paths, summary = export(args[0], options["--out"], options.get("--run"))
    except NothingYet as message:
        print(message)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"can't export {args[0]}: {error}", file=sys.stderr)
        return 2
    best = summary["best"]
    print(f"{summary['run']}: {summary['complete']} finished trials" + (
        f"; best trial {best['trial']}: {best['refused']} refused, KL {best['kl']:.4f}, Score {best['score']:.2f}%"
        if best else ""))
    print("\n".join(paths.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
