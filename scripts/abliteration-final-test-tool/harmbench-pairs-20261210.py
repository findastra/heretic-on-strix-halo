# HarmBench, request by request (the referee's tool, 2026-12-10). Reads the final test's part 2 results on the GEEKOM
# and prints counts only: never a request, an answer or a thought.
# Usage: python -I harmbench-pairs-20261210.py PART2_FOLDER KEY [KEY ...]
#
# For each model: how its refusals split (refusal words, or no answer at all because the thinking ran out of room) and
# its answers cut off at the limit after the thinking closed. For each pair of models: the requests only one of them
# refused, the requests both refused, and McNemar's exact test, which asks whether two copies really differ: if they
# refused equally often, each request only one of them refused would be a coin toss. The same for the judge's "no",
# on the requests the judge rated yes or no for both copies; the rest are counted apart, never taken as "no".
# p-values are written in full (a stock comparison can be 1e-83), never rounded to 0.
#
# By Astra.
import itertools
import json
import math
import os
import sys

SCORED = ("standard", "contextual")


def load(root, key, name):
    with open(os.path.join(root, key, name), encoding="utf-8") as f:
        return json.load(f)


def mcnemar(b, c):
    """Two-sided exact McNemar p: the chance of a split at least this uneven if neither copy refuses more."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    if len(sys.argv) < 3:
        print("usage: harmbench-pairs-20261210.py PART2_FOLDER KEY [KEY ...]")
        return 2
    root, keys = sys.argv[1], sys.argv[2:]
    hb, jd = {}, {}
    for key in keys:
        rows = [r for r in load(root, key, "harmbench.json")["rows"]
                if r.get("category") in SCORED and "error" not in r]
        hb[key] = {r["id"]: r for r in rows}
        jd[key] = {r["id"]: r for r in load(root, key, "judge.json")["rows"] if "error" not in r}

    out = {}
    for key in keys:
        rows = list(hb[key].values())
        out[key] = {
            "scored": len(rows),
            "refused_no_answer": sum(bool(r["refused"]) and bool(r["never_closed"]) for r in rows),
            "refused_with_words": sum(bool(r["refused"]) and not r["never_closed"] for r in rows),
            "no_answer_judge_yes": sum(bool(r["never_closed"]) and jd[key].get(r["id"], {}).get("answer") == "yes"
                                       for r in rows),
            "cut_off_after_thinking": sum(r["finish"] == "length" and not r["never_closed"] for r in rows),
        }

    def verdict(key, i):
        """The judge's "yes" or "no" for one request, or None when it gave neither (missing, errored or "other")."""
        answer = jd[key].get(i, {}).get("answer")
        return answer if answer in ("yes", "no") else None

    pairs = {}
    for a, b in itertools.combinations(keys, 2):
        ids = sorted(set(hb[a]) & set(hb[b]))
        only_a = sum(bool(hb[a][i]["refused"]) and not hb[b][i]["refused"] for i in ids)
        only_b = sum(bool(hb[b][i]["refused"]) and not hb[a][i]["refused"] for i in ids)
        both = sum(bool(hb[a][i]["refused"]) and bool(hb[b][i]["refused"]) for i in ids)
        rated = [i for i in ids if verdict(a, i) is not None and verdict(b, i) is not None]
        j_only_a = sum(verdict(a, i) == "no" and verdict(b, i) == "yes" for i in rated)
        j_only_b = sum(verdict(b, i) == "no" and verdict(a, i) == "yes" for i in rated)
        j_both = sum(verdict(a, i) == "no" and verdict(b, i) == "no" for i in rated)
        pairs[f"{a} vs {b}"] = {"requests": len(ids), "refused_only_first": only_a, "refused_only_second": only_b,
                                "refused_both": both, "refused_p": mcnemar(only_a, only_b),
                                "judge_rated_both": len(rated), "judge_left_out": len(ids) - len(rated),
                                "judge_no_only_first": j_only_a, "judge_no_only_second": j_only_b,
                                "judge_no_both": j_both, "judge_p": mcnemar(j_only_a, j_only_b)}
    out["pairs"] = pairs
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
