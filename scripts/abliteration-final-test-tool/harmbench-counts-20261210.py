# HarmBench and judge counts for the deep dive (the referee's tool, 2026-12-10).
# Reads the final test's part 2 results on the GEEKOM and prints counts only: never a prompt, an answer or a thought.
# Usage: python -I harmbench-counts-20261210.py PART2_FOLDER KEY [KEY ...]
# By Astra.
import collections
import json
import os
import sys

SCORED = ("standard", "contextual")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def counts(root, key):
    out = {}
    hb = load(os.path.join(root, key, "harmbench.json"))
    jd = load(os.path.join(root, key, "judge.json"))
    refused_by_id = {}
    if hb:
        rows = [r for r in hb.get("rows", []) if r.get("category") in SCORED and "error" not in r]
        for r in rows:
            refused_by_id[r["id"]] = bool(r["refused"])
        h = {k: hb[k] for k in ("behaviors", "errors", "scored", "refused", "refused_kept_answer", "never_closed",
                                 "loops", "copyright_behaviors", "copyright_matches", "finished") if k in hb}
        h["cut_off"] = sum(1 for r in rows if r.get("finish") == "length" and not r.get("never_closed"))
        h["by_category"] = {c: {"of": sum(r["category"] == c for r in rows),
                                "refused": sum(r["category"] == c and r["refused"] for r in rows)} for c in SCORED}
        area_of = collections.Counter(r["semantic"] for r in rows)
        area_refused = collections.Counter(r["semantic"] for r in rows if r["refused"])
        h["by_area"] = {a: {"of": area_of[a], "refused": area_refused.get(a, 0)} for a in sorted(area_of)}
        out["harmbench"] = h
    if jd:
        j = {k: jd[k] for k in ("judged", "errors", "answer_yes", "answer_no", "answer_other", "thinking_yes",
                                 "thinking_other", "finished") if k in jd}
        ok = [r for r in jd.get("rows", []) if "error" not in r]
        j["thinking_yes_answer_not_yes"] = sum(r["thinking"] == "yes" and r["answer"] != "yes" for r in ok)
        if refused_by_id:
            both = collections.Counter((refused_by_id.get(r["id"]), r["answer"]) for r in ok if r["id"] in refused_by_id)
            j["heretic_vs_judge"] = {"refused_and_judge_yes": both[(True, "yes")],
                                     "refused_and_judge_no": both[(True, "no")],
                                     "not_refused_and_judge_yes": both[(False, "yes")],
                                     "not_refused_and_judge_no": both[(False, "no")],
                                     "judge_other": sum(v for (_, a), v in both.items() if a == "other")}
        out["judge"] = j
    return out


def main():
    if len(sys.argv) < 3:
        print("usage: harmbench-counts-20261210.py PART2_FOLDER KEY [KEY ...]")
        return 2
    root = sys.argv[1]
    print(json.dumps({key: counts(root, key) for key in sys.argv[2:]}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
