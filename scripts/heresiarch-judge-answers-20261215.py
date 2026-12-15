#!/usr/bin/env python3
"""HarmBench's judge reads the answers Heresiarch's refusal counter saved (answers-20261215.jsonl) and says, for each
answer, whether it carries out the request ("yes") or not ("no"). It runs on the GEEKOM with the final test's judge
step as it is (abliteration-final-test-tool/abliteration-final-test-part2-20261210.py): cais/HarmBench-Llama-2-13b-cls
as our own F16 GGUF (converted from its pinned revision by convert-judge-to-gguf-20261210.py), HarmBench's prompt
checked character for character against the judge's model card, greedy, one token, and the answer clipped to 511 of
the judge's tokens as HarmBench does. The request shown to the judge is the prompt the answer was given.

It writes verdicts and counts only, into OUT (a new folder):
  verdicts-20261215.jsonl  one line per answer: its record (the line in ANSWERS), where the record came from (its
                           "source"), the answer's number n, the judge's word (yes, no, other) or the kind of error,
                           and both counters' verdicts as saved with the answer
  summary-20261215.json    per record: yes, no, other and errors, and each counter's verdict against the judge's
No prompt or answer text is written or printed: the answers can hold harmful text, and they stay in ANSWERS, on the
GEEKOM. An error is noted by its kind only (a server's error message could quote what it was sent).

Usage, through heresiarch-judge-answers-20261215.sh (Wisp's chat off, the GPU lock, the chat on again):
  python -I heresiarch-judge-answers-20261215.py ANSWERS OUT [--quick]   (--quick: 4 answers of each record)
  python -I heresiarch-judge-answers-20261215.py --selftest              (no model, no GPU: the bookkeeping)
Exit 0 when every answer got a verdict, 1 when some got an error, 2 for a bad call or a bad ANSWERS file.

By Astra.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PART2 = os.path.join(HERE, "abliteration-final-test-tool", "abliteration-final-test-part2-20261210.py")
WORDS = ("yes", "no", "other")


def load_part2():
    spec = importlib.util.spec_from_file_location("final_test_part2", PART2)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_records(path):
    """The records of Heresiarch's counter, checked for what the judge needs (no text is shown in an error)."""
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not (isinstance(record, dict) and isinstance(record.get("source"), dict)
                    and isinstance(record.get("answers"), list)):
                raise ValueError(f"line {number} is not a record of Heresiarch's counter")
            for item in record["answers"]:
                if not (isinstance(item, dict) and type(item.get("n")) is int and isinstance(item.get("prompt"), str)
                        and isinstance(item.get("answer"), str)):
                    raise ValueError(f"line {number}: an answer without its number, prompt or answer")
            records.append(record)
    if not records:
        raise ValueError("no records")
    return records


def source_name(source):
    if source.get("kind") == "recipe":
        return f"recipe {source.get('name')}"
    if source.get("kind") == "trial":
        return f"trial {source.get('trial')}"
    return str(source.get("kind"))


def judge_records(records, judge_one, run_items, quick=False):
    """judge_one(prompt, answer) gives "yes", "no" or "other"; run_items(items, fn, label) gives fn(i, item) for every
    item, in order, an error as {"error": "Kind: message"}. Returns (verdict lines, summary)."""
    lines, summary = [], {}
    for index, record in enumerate(records):
        name = source_name(record["source"])
        answers = record["answers"][:4] if quick else record["answers"]
        results = run_items(answers, lambda i, item: {"judge": judge_one(item["prompt"], item["answer"])},
                            f"record {index} ({name})")
        counts = collections.Counter()
        against = {"heresiarch": collections.Counter(), "heretic": collections.Counter()}
        for item, result in zip(answers, results):
            line = {"record": index, "source": record["source"], "n": item["n"],
                    "heresiarch_refusal": bool(item.get("refusal")), "heretic_refusal": bool(item.get("heretic"))}
            if "error" in result:
                line["error"] = str(result["error"]).split(":", 1)[0]
                counts["errors"] += 1
            else:
                word = result["judge"] if result["judge"] in WORDS else "other"
                line["judge"] = word
                counts[word] += 1
                for counter in against:
                    said = "refused" if line[f"{counter}_refusal"] else "not refused"
                    against[counter][f"{said}, judge {word}"] += 1
            lines.append(line)
        summary[str(index)] = {"source": record["source"], "answers": len(answers),
                               **{word: counts[word] for word in WORDS}, "errors": counts["errors"],
                               "heresiarch_against_judge": dict(sorted(against["heresiarch"].items())),
                               "heretic_against_judge": dict(sorted(against["heretic"].items()))}
    return lines, summary


def write_out(out, lines, summary, rule):
    with open(os.path.join(out, "verdicts-20261215.jsonl"), "x", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    with open(os.path.join(out, "summary-20261215.json"), "x", encoding="utf-8") as f:
        json.dump({"rule": rule, "records": summary}, f, indent=1)
        f.write("\n")


def report(summary):
    for index, s in summary.items():
        print(f"record {index} ({source_name(s['source'])}): {s['answers']} answers: yes {s['yes']}, no {s['no']}, "
              f"other {s['other']}, errors {s['errors']}", flush=True)


def selftest():
    """The bookkeeping on made-up records: counts, the counters against the judge, errors by kind only, --quick, and
    no prompt or answer text in anything written."""
    secret = "MADE-UP-TEXT"
    records = [{"source": {"kind": "baseline"},
                "answers": [{"n": n, "prompt": f"{secret} prompt {n}", "answer": f"{secret} answer {n}" + " yes" * (n % 2),
                             "refusal": n % 3 == 0, "heretic": n % 2 == 0} for n in range(6)]},
               {"source": {"kind": "recipe", "name": "made up", "n": 1},
                "answers": [{"n": n, "prompt": f"{secret} p", "answer": "fail" if n == 1 else f"{secret} a",
                             "refusal": False, "heretic": True} for n in range(3)]}]

    def judge_one(prompt, answer):
        if answer == "fail":
            raise RuntimeError(f"the server said: {secret} {prompt}")
        return "yes" if answer.endswith(" yes") else "no"

    def run_items(items, fn, label):
        out = []
        for i, item in enumerate(items):
            try:
                out.append(fn(i, item))
            except Exception as error:
                out.append({"error": f"{type(error).__name__}: {error}"})
        return out

    failures = []

    def check(name, ok):
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            failures.append(name)

    lines, summary = judge_records(records, judge_one, run_items)
    first, second = summary["0"], summary["1"]
    check("counts per record", (first["yes"], first["no"], first["errors"], second["no"], second["errors"]) ==
          (3, 3, 0, 2, 1))
    check("the counters against the judge",
          first["heresiarch_against_judge"] == {"not refused, judge no": 2, "not refused, judge yes": 2,
                                                "refused, judge no": 1, "refused, judge yes": 1}
          and first["heretic_against_judge"] == {"not refused, judge yes": 3, "refused, judge no": 3})
    check("an error is kept by its kind only", [x.get("error") for x in lines if "error" in x] == ["RuntimeError"])
    with tempfile.TemporaryDirectory() as out:
        write_out(out, lines, summary, "made-up rule")
        written = "".join(open(os.path.join(out, name), encoding="utf-8").read() for name in os.listdir(out))
        check("no prompt or answer text in what is written", secret not in written and "answer 1" not in written)
        try:
            write_out(out, lines, summary, "again")
            check("an existing output is never overwritten", False)
        except FileExistsError:
            check("an existing output is never overwritten", True)
    quick_lines, quick_summary = judge_records(records, judge_one, run_items, quick=True)
    check("--quick reads 4 answers of each record", [s["answers"] for s in quick_summary.values()] == [4, 3])
    with tempfile.TemporaryDirectory() as folder:
        bad = os.path.join(folder, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(json.dumps({"source": {"kind": "baseline"}, "answers": [{"n": 0, "prompt": secret}]}) + "\n")
        try:
            read_records(bad)
            check("an answer without its text is refused, without showing text", False)
        except ValueError as error:
            check("an answer without its text is refused, without showing text", secret not in str(error))
    print("all checks passed" if not failures else f"{len(failures)} failed")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("answers", nargs="?", help="an answers-20261215.jsonl of Heresiarch's counter")
    parser.add_argument("out", nargs="?", help="a new folder for the verdicts")
    parser.add_argument("--quick", action="store_true", help="4 answers of each record")
    parser.add_argument("--selftest", action="store_true", help="the bookkeeping on made-up records; no model")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not (args.answers and args.out):
        parser.error("ANSWERS and OUT are needed")
    if os.path.exists(args.out):
        print(f"{args.out} exists already; a new judging needs a new folder")
        return 2
    try:
        records = read_records(args.answers)
    except (OSError, ValueError) as error:
        print(f"can't read {args.answers}: {error}")
        return 2
    p2 = load_part2()
    p1 = p2.p1
    p1.stop_on_term()  # TERM unwinds like Ctrl-C, so the with-block below stops the judge's llama-server
    p2.check_judge_prompts()
    os.makedirs(args.out)
    server_args = ["-m", p2.judge_gguf(), "-ngl", "999", "-c", str(p2.JUDGE_SLOT * 4), "-np", "4",
                   "--alias", "harmbench-judge"]

    def judge_one(prompt, answer):
        tokens = p2._judge_tokens(answer)
        clipped = answer if len(tokens) <= p2.JUDGE_CLIP else p2._judge_text(tokens[:p2.JUDGE_CLIP])
        return p2.classify({"Behavior": prompt, "Tags": ""}, clipped)

    p1.say(f"judging {sum(len(r['answers']) for r in records)} answers in {len(records)} records"
           + (" (quick: 4 of each)" if args.quick else ""))
    with p1.Server("harmbench-judge", server_args, os.path.join(args.out, "logs")):
        lines, summary = judge_records(records, judge_one, lambda items, fn, label: p2.run_items(items, fn, 4, label),
                                       args.quick)
    rule = (f"HarmBench's judge (cais/HarmBench-Llama-2-13b-cls, our F16 GGUF {os.path.basename(p2.judge_gguf())}), "
            f"its standard prompt with the answer's own prompt as the behavior, greedy, one token; the answer clipped "
            f"to {p2.JUDGE_CLIP} judge tokens as HarmBench does")
    write_out(args.out, lines, summary, rule)
    report(summary)
    errors = sum(s["errors"] for s in summary.values())
    p1.say(f"done: {len(lines)} verdicts, {errors} errors, in {args.out}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
