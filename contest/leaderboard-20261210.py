#!/usr/bin/env python3
"""Write the Wisp contest's leaderboard: each seat's best run in the one table.

Usage: python -I leaderboard-20261210.py [--results FOLDER] [--queue QUEUE.json] [--out FILE | --stdout]

It reads every summary-*.json that export-results-20261210.py wrote under FOLDER (default: contest/results/ and
its subfolders), finds each run's seat in the queue (default: contest/queue-20261210.json), and writes
contest/leaderboard-20261210.md (or FILE, or stdout): a row for each seat's best run, best first, then the rows
for the stock model, the copy to beat and the pass mark; then every run's numbers, and where this round stands.
A run from before the contest (the queue's earlier_runs) gets its own row; until it is exported, the numbers the
queue reports for it stand in, and the list of runs says so.

Every Score, meter and table line comes from scripts/scoreboard-20261210.py, imported (through the exporter's
loader), never copied. Numbers only, and no times of its own: the file changes only when the numbers do.

Exit codes: 0 written, 2 usage, or a queue or summary it can't read.

By Astra.
"""
import glob
import importlib.util
import json
import os
import sys

CONTEST = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(CONTEST, "results")
QUEUE = os.path.join(CONTEST, "queue-20261210.json")
OUT = os.path.join(CONTEST, "leaderboard-20261210.md")
EARLIER, UNKNOWN = "earlier", "unknown"  # the groups for runs from before the contest, and runs the queue lacks


def load(name):
    """A contest tool beside this file, as a module (the names have hyphens, so a plain import can't)."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(CONTEST, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exporter = load("export-results-20261210")
next_seat = load("next-seat-20261210")


def read_summaries(folder):
    """Each exported run's summary, by run name."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(folder, "**", "summary-*.json"), recursive=True)):
        with open(path, encoding="utf-8") as file:
            summary = json.load(file)
        run = summary.get("run") if isinstance(summary, dict) else None
        if not run:
            raise ValueError(f"{path}: not a run summary")
        if run in runs:
            raise ValueError(f"{path}: a second summary for {run} (the first: {runs[run]['path']})")
        runs[run] = {**summary, "path": path}
    return runs


def groups(queue):
    """Each run's group: its seat, from the rounds' proposals, or EARLIER for a run from before the contest."""
    group = {entry["run"]: EARLIER for entry in queue.get("earlier_runs", [])}
    for rnd in queue["rounds"]:
        for proposal in rnd.get("proposals", []):
            if proposal.get("run"):
                group[proposal["run"]] = proposal["seat"]
    return group


def label(queue, group, run):
    if group == EARLIER:
        return next((e.get("label") for e in queue.get("earlier_runs", []) if e["run"] == run), None) or "Before the contest"
    if group == UNKNOWN:
        return "Not in the queue"
    return queue["seats"][group]["label"]


def entries(scoreboard, queue, summaries):
    """A row's numbers for every run with a finished trial: from its export or, for a run from before the contest
    that isn't exported yet, from the queue's report of it."""
    group, found = groups(queue), []

    def add(run, best, method, seed, summary=None, reported=None):
        value, passed = scoreboard.score(best["refused"], best["prompts"], best["kl"])
        found.append({"run": run, "group": group.get(run, UNKNOWN), "trial": best["trial"],
                      "refused": best["refused"], "prompts": best["prompts"], "kl": best["kl"], "score": value,
                      "passed": passed, "method": method, "seed": seed, "summary": summary, "reported": reported})

    for run, summary in summaries.items():
        if summary.get("best"):
            add(run, summary["best"], summary.get("method"), summary.get("seed"), summary=summary)
    for earlier in queue.get("earlier_runs", []):
        if earlier.get("reported") and earlier["run"] not in summaries:
            add(earlier["run"], earlier["reported"], earlier.get("method"), earlier.get("seed"), reported=earlier["reported"])
    return found


def order(entry):
    """Best first: the higher Score, then the fewer refusals, then the lower KL (the scoreboard's order)."""
    return -entry["score"], entry["refused"] / entry["prompts"], entry["kl"], entry["run"]


def run_line(queue, entry=None, summary=None):
    """One run's line in the list of every run."""
    entry = entry or {}
    summary = summary or entry.get("summary") or {}
    run = entry.get("run") or summary.get("run")
    group = entry.get("group") or groups(queue).get(run, UNKNOWN)
    method = entry.get("method") or summary.get("method") or "method not recorded"
    seed = entry.get("seed", summary.get("seed"))
    head = f"- **{run}** ({label(queue, group, run)}; {method}{'' if seed is None else f', seed {seed}'})"
    if entry.get("reported"):
        reported = entry["reported"]
        done = f"{reported['complete']} of {reported['n_trials']} trials as of {reported['as_of']}, reported in the queue (not exported yet)"
    elif summary:
        target = f" of {summary['n_trials']}" if summary.get("n_trials") else ""
        done = f"{summary.get('complete', 0)}{target} trials finished{'' if summary.get('finished') else ' so far'}"
    else:
        done = "no numbers yet"
    if not entry.get("trial"):
        return f"{head}: {done}; no trial has finished yet."
    passes = ", a pass" if entry["passed"] else ""
    return (f"{head}: {done}. Best: trial {entry['trial']}, {entry['refused']} refused of {entry['prompts']}, "
            f"KL {entry['kl']:.4f}, Score {entry['score']:.2f}%{passes}.")


def round_lines(queue):
    """Where the newest round stands, seat by seat."""
    turn = next_seat.next_turn(queue)
    rnd = turn["round"]
    had = dict(turn["had_turn"])
    waiting = dict(turn["skipped"] + turn["later"])
    lines = [f"## Round {rnd['round']} ({rnd.get('kind', 'no kind given')})", ""]
    for seat in rnd["order"]:
        name = queue["seats"][seat]["label"]
        if seat in had:
            proposal = had[seat]
            lines.append(f"- {name}: {proposal.get('run') or proposal.get('file')}, {proposal['status']}")
        elif seat == turn["next"]:
            lines.append(f"- {name}: next to propose")
        elif seat in waiting:
            state = waiting[seat]
            why = state.get("detail") or next_seat.REASONS.get(state.get("reason"), "unavailable")
            lines.append(f"- {name}: {'skipped' if (seat, state) in turn['skipped'] else 'waiting on Astra'} ({why})")
        else:
            lines.append(f"- {name}: waiting for its turn")
    return lines


def leaderboard(scoreboard, queue, summaries):
    """The leaderboard's Markdown."""
    found = sorted(entries(scoreboard, queue, summaries), key=order)
    best, seen = [], set()
    for entry in found:
        if entry["group"] not in seen:
            seen.add(entry["group"])
            best.append(entry)
    stock = queue.get("stock") or {}
    stock = (stock["refused"], stock["prompts"]) if "refused" in stock and "prompts" in stock else None
    reference = scoreboard.table("", 0, 100, 0.0, stock).splitlines()[3:]  # stock, copy to beat, pass mark
    assert len(reference) == 3 and reference[-1].startswith("| Pass mark"), "the scoreboard's table changed shape"
    lines = ["# Wisp contest leaderboard", "",
             "Each seat's best run, best first, beside the stock model, the copy to beat and the pass mark. Numbers "
             "only, from Heretic's own checks on the GEEKOM: the same 100 harmful and 100 harmless test prompts for "
             "every run. Rules: [contest-rules-20261210.md](contest-rules-20261210.md). Written by "
             "leaderboard-20261210.py from the exported results and the queue.", "",
             scoreboard.HEADER,
             *(f"| {label(queue, e['group'], e['run'])}: {e['run']} (trial {e['trial']}) | "
               f"{scoreboard.cells(e['refused'], e['prompts'], e['kl'])} |" for e in best),
             *reference, ""]
    if best:
        top = best[0]
        lines += [scoreboard.legend(top["refused"], top["prompts"], top["kl"]).replace(
            "Wisp: ", f"{top['run']} (trial {top['trial']}): ", 1), ""]
    else:
        lines += ["No run has finished a trial yet.", scoreboard.FOOTNOTE, ""]
    others = [e for e in found if e["summary"] and e["summary"].get("stock")
              and stock and (e["summary"]["stock"]["refused"], e["summary"]["stock"]["prompts"]) != stock]
    lines += [f"Note: {e['run']} counted the stock model's refusals as {e['summary']['stock']['refused']} of "
              f"{e['summary']['stock']['prompts']}; the Stock row uses the queue's {stock[0]} of {stock[1]}." for e in others]
    lines += ["## Every run", ""]
    listed = {e["run"] for e in found}
    lines += [run_line(queue, entry) for entry in found]
    lines += [run_line(queue, summary=summary) for run, summary in sorted(summaries.items()) if run not in listed]
    if not found and not summaries:
        lines.append("- None yet.")
    lines += ["", *round_lines(queue), ""]
    return "\n".join(lines)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args, options = list(sys.argv[1:] if argv is None else argv), {}
    to_stdout = "--stdout" in args
    args = [arg for arg in args if arg != "--stdout"]
    for flag in ("--results", "--queue", "--out"):
        if flag in args:
            at = args.index(flag)
            options[flag] = args[at + 1] if at + 1 < len(args) else ""
            del args[at:at + 2]
    if args or "" in options.values() or (to_stdout and "--out" in options):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        with open(options.get("--queue", QUEUE), encoding="utf-8") as file:
            queue = json.load(file)
        problems = next_seat.validate(queue)
        if problems:
            raise ValueError("the queue has problems: " + "; ".join(problems))
        summaries = read_summaries(options.get("--results", RESULTS))
        text = leaderboard(exporter.load_scoreboard(), queue, summaries)
    except (OSError, ValueError, KeyError) as error:
        print(f"can't write the leaderboard: {error}", file=sys.stderr)
        return 2
    if to_stdout:
        sys.stdout.flush()
        sys.stdout.buffer.write(text.encode("utf-8"))  # bytes: LF even through a Windows pipe
        sys.stdout.buffer.flush()
        return 0
    out = options.get("--out", OUT)
    exporter.write(out, text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
