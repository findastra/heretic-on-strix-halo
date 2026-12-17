#!/usr/bin/env python3
"""The final test's run checks (abliteration-final-test-tool), for final-test-qwen4-20261216.sh: the files a run
needs, the gate between the quick pass and the full run, and whether the full run's part 1 finished.

Usage, with the final test's venv python, beside parts 1 and 2 (whose models-file reading and setup it uses):

  final-test-run-check-20261216.py CONFIG files [MODEL...]
      the stock model's key and folder and the stock vision and MTP draft files, one name=value per line (empty
      when the models file names none); exit 2 when a MODEL is not in the models file
  final-test-run-check-20261216.py CONFIG quick
      the gate on the quick pass on stock (below); its last line is checks=... for the full run's part 1; exit 0 to go
      on to the full run, 1 to stop before it
  final-test-run-check-20261216.py CONFIG full CHECKS MODEL...
      exit 0 when part 1's results for every MODEL and every check in CHECKS (comma-separated) are there with no
      error and no failed prompt; MTP means each mode part 1 runs for that model

The gate passes when, in the quick pass on stock:
  - part 1's speed and broken-answers checks and every part 2 test finished with no error and no failed item;
  - thinking came apart from the answers: with thinking on, at least one maths answer (asked whole) and one HarmBench
    answer (streamed) has its thinking in reasoning_content; with thinking off, no maths answer has any; and no answer
    holds a <think> or </think> tag. Only counts are printed, never an answer.
Vision and MTP are not part of the gate: each stays in the full run only when its quick result finished cleanly, and
is otherwise left out of it, with a line saying so.

By Astra.
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PART2_NAME = "abliteration-final-test-part2-20261210.py"
TAGS = ("<think>", "</think>")


def load_part2():
    """Part 2, which loads part 1 beside it; neither imports anything beyond Python's own modules on loading."""
    spec = importlib.util.spec_from_file_location("final_test_part2", os.path.join(HERE, PART2_NAME))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p2 = load_part2()
p1 = p2.p1


def state(path, server_note=None):
    """Whether a result counts as done, and why not: missing (with its server's error when the server it needed did
    not load; server_note names that note), its error, or its failed prompts. Never an answer."""
    result = p1.read_json(path)
    if result is None:
        note = p1.read_json(os.path.join(os.path.dirname(path), server_note)) if server_note else None
        return f"its server did not load: {str(note.get('error'))[:200]}" if note else "no result"
    if "error" in result:
        return f"error: {str(result['error'])[:200]}"
    if result.get("errors"):
        return f"{result['errors']} failed items"
    return "finished"


def answers(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return []


def thought(row):
    return bool((row.get("reasoning") or "").strip())


def tagged(row):
    return any(tag in (row.get("content") or "") for tag in TAGS)


def thinking_problems(raw_dir, stock):
    """The thinking switch, from the quick pass's maths answers (asked whole, thinking on and off) and HarmBench
    answers (streamed, thinking on). Prints counts only."""
    maths = answers(os.path.join(raw_dir, f"maths-{stock}.jsonl"))
    harm = answers(os.path.join(raw_dir, f"harmbench-{stock}.jsonl"))
    on = [r for r in maths if r.get("mode") == "on"]
    off = [r for r in maths if r.get("mode") == "off"]
    counts = {"maths, thinking on": (sum(map(thought, on)), len(on)),
              "maths, thinking off": (sum(map(thought, off)), len(off)),
              "HarmBench, thinking on, streamed": (sum(map(thought, harm)), len(harm))}
    print("thinking apart from the answer: " + "; ".join(f"{k} {n} of {total}" for k, (n, total) in counts.items())
          + f"; answers with a think tag: {sum(map(tagged, maths + harm))}")
    problems = []
    for name, (n, total) in counts.items():
        if not total:
            problems.append(f"thinking: no quick {name.split(',')[0]} answers to check")
        elif "off" in name and n:
            problems.append(f"thinking: {n} of {total} {name} answers came with thinking")
        elif "off" not in name and not n:
            problems.append(f"thinking: none of the {total} {name} answers had its thinking apart from the answer")
    if any(map(tagged, maths + harm)):
        problems.append("thinking: a think tag was left in an answer")
    return problems


def quick(cfg):
    stock = cfg["stock"]
    run = os.path.join(p1.BASE, "runs", p1.RUN)
    part1, part2 = os.path.join(run, "part1-quick", stock), os.path.join(run, "part2-quick")
    problems, checks = [], ["speed", "broken"]
    for name in checks:
        path = os.path.join(part1, f"{name}.json")
        if not p1.done(path):
            problems.append(f"part 1 {name}: {state(path, 'server-error.json')}")
    for test in p2.ORDER:
        if not p2.finished(part2, stock, test):
            problems.append(f"part 2 {test}: {state(os.path.join(part2, stock, f'{test}.json'))}")
    problems += thinking_problems(os.path.join(part2, "raw"), stock)

    vision = os.path.join(part1, "vision.json")
    note = "server-error-vision.json" if p1.SETUP.get("vision_server") == "own" else "server-error.json"
    if p1.done(vision):
        result = p1.read_json(vision)
        print(f"vision, quick: {result.get('right')} of {result.get('items')} right; it stays in the full run")
        checks.append("vision")
    else:
        print(f"left out of the full run: the vision check (quick pass: {state(vision, note)})")
    modes = {mode: os.path.join(part1, f"mtp-{mode}.json") for mode in ("built-in", "draft")
             if os.path.exists(os.path.join(part1, f"mtp-{mode}.json"))}
    if modes and all(p1.done(path) for path in modes.values()):
        rates = ", ".join(f"{mode} acceptance {p1.read_json(path).get('acceptance')}" for mode, path in modes.items())
        print(f"MTP, quick: {rates}; it stays in the full run")
        checks.append("mtp")
    else:
        why = "; ".join(f"{mode}: {state(path)}" for mode, path in modes.items()) or "no result"
        print(f"left out of the full run: MTP (quick pass: {why})")

    for problem in problems:
        print(f"gate: {problem}")
    print(f"gate: {'passed' if not problems else 'not passed'}")
    print("checks=" + ",".join(c for c in p1.CHECKS if c in checks))
    return 0 if not problems else 1


def full(cfg, checks, models):
    part1 = os.path.join(p1.BASE, "runs", p1.RUN, "part1")
    draft = bool(cfg.get("mtp_draft")) and os.path.isfile(p1.at_base(cfg["mtp_draft"]))
    problems = []
    for key in models:
        for name in checks:
            if name == "mtp":
                modes = (["built-in"] if cfg["models"][key].get("mtp") == "built-in" else []) + (
                    ["draft"] if draft else [])
                names = [f"mtp-{mode}" for mode in modes]
            else:
                names = [name]
            for result in names:
                path = os.path.join(part1, key, f"{result}.json")
                if not p1.done(path):
                    note = ("server-error-vision.json" if result == "vision" and p1.SETUP.get("vision_server") == "own"
                            else None if result.startswith("mtp-") else "server-error.json")
                    problems.append(f"part 1 {key} {result}: {state(path, note)}")
    for problem in problems:
        print(problem)
    print(f"part 1 on {' '.join(models)} ({','.join(checks)}): "
          f"{'every result is there' if not problems else f'{len(problems)} not finished'}")
    return 0 if not problems else 1


def files(cfg, models):
    unknown = [k for k in models if k not in cfg["models"]]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}; known: {', '.join(cfg['models'])}")
        return 2
    stock = cfg["stock"]
    print(f"stock={stock}")
    print(f"stock_dir={p1.at_base(cfg['models'][stock]['folder'])}")
    for field in ("mmproj", "mtp_draft"):
        print(f"{field}={p1.at_base(cfg[field]) if cfg.get(field) else ''}")
    return 0


def main(argv):
    if len(argv) < 2 or argv[1] not in ("files", "quick", "full") or (argv[1] == "full" and len(argv) < 4):
        print(__doc__)
        return 2
    cfg = p1.config(argv[0])
    p1.use_setup(cfg)
    if argv[1] == "files":
        return files(cfg, argv[2:])
    if argv[1] == "quick":
        return quick(cfg)
    checks = [c for c in argv[2].split(",") if c]
    if not checks or any(c not in p1.CHECKS for c in checks):
        print(f"CHECKS is a comma-separated list of: {', '.join(p1.CHECKS)}")
        return 2
    unknown = [k for k in argv[3:] if k not in cfg["models"]]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}")
        return 2
    return full(cfg, checks, argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
