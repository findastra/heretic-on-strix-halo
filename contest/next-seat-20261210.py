#!/usr/bin/env python3
"""Whose turn is next in the Wisp contest.

Usage: python -I next-seat-20261210.py [--check-keys] [--queue QUEUE.json]

It reads queue-20261210.json (beside this file, unless --queue names another) and prints the newest round, the
seats that have had their turn, the seats it skips and why (with what Astra must do), and the next seat. Turns go
round-robin in the round's order. A seat that is unavailable (no key, no credits, refused) is skipped and the next
available seat goes. A seat whose proposal bounced is still on its turn; one whose run failed or was refused at night
(failed) has had it, and whether that run goes again is Astra's call. It only reads: the referee keeps the queue.

--check-keys also looks, for each seat that needs an API key, whether a variable of that NAME exists in the
Windows user environment, and whether the seat's CLI is installed. Windows is asked only whether the name exists:
no key's value is ever read, printed or stored. A seat whose key or CLI is missing counts as unavailable; a seat
the queue lists as waiting for its key or CLI counts as available once both are there (the referee then updates
the queue).

Exit codes: 0 done (a seat is next, or the round is over), 2 usage or a queue it can't read.

By Astra.
"""
import json
import os
import sys

CONTEST = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(CONTEST, "queue-20261210.json")
HAD_TURN = ("submitted", "queued", "running", "done", "failed")  # a proposal in one of these has used its seat's turn
PROPOSAL_STATUSES = (*HAD_TURN, "bounced")
REASONS = {"no-key": "no API key", "no-credits": "out of credits", "refused": "its provider refused",
           "not-installed": "its CLI isn't installed", "other": "unavailable"}
MISSING = ("no-key", "not-installed")  # the reasons --check-keys can see change


def key_name_exists(name):
    """Whether a variable called `name` exists in the Windows user environment (elsewhere: in this process's
    environment). On Windows the registry is only asked whether the value exists: given no buffers to fill, it
    hands back no data, so a key's value never enters this program."""
    if os.name != "nt":
        return name in os.environ
    import ctypes
    import winreg
    from ctypes import wintypes

    query = ctypes.WinDLL("advapi32").RegQueryValueExW
    query.argtypes = [wintypes.HKEY, wintypes.LPCWSTR, wintypes.LPDWORD, wintypes.LPDWORD, ctypes.c_void_p,
                      wintypes.LPDWORD]
    query.restype = wintypes.LONG
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return query(key.handle, name, None, None, None, None) == 0  # 0 = it exists, 2 = no such name
    except OSError:
        return False


def validate(queue):
    """What is wrong with the queue's shape, as a list of problems (empty when it's fine)."""
    seats, rounds = queue.get("seats"), queue.get("rounds")
    if not isinstance(seats, dict) or not seats:
        return ["seats: missing"]
    if not isinstance(rounds, list) or not rounds:
        return ["rounds: missing"]
    problems = []
    for rnd in rounds:
        name = f"round {rnd.get('round')}"
        if not rnd.get("order"):
            problems.append(f"{name}: no order")
        problems += [f"{name}: {seat} is in the order but not in seats" for seat in rnd.get("order", []) if seat not in seats]
        for seat, state in rnd.get("seats", {}).items():
            if state.get("status") not in ("available", "unavailable"):
                problems.append(f"{name}: {seat}'s status must be available or unavailable")
            elif state["status"] == "unavailable" and state.get("reason") not in REASONS:
                problems.append(f"{name}: {seat}'s reason must be one of {', '.join(REASONS)}")
        for proposal in rnd.get("proposals", []):
            if proposal.get("seat") not in seats:
                problems.append(f"{name}: a proposal names seat {proposal.get('seat')!r}, which isn't in seats")
            if proposal.get("status") not in PROPOSAL_STATUSES:
                problems.append(f"{name}: a proposal's status must be one of {', '.join(PROPOSAL_STATUSES)}")
    return problems


def key_check(has_key=key_name_exists, has_file=os.path.isfile):
    """A check for next_turn that looks at each seat's key NAME and CLI. Returns (check, lines it found)."""
    found = []

    def check(seat, info, state):
        key, cli = info.get("key_name"), info.get("cli")
        if not key and not cli:
            return state, None
        key_there = not key or has_key(key)
        cli_there = not cli or has_file(os.path.expandvars(cli))
        found.append(f"{seat}: " + "; ".join(
            ([f"key {key} {'exists' if key_there else 'missing'}"] if key else [])
            + ([f"CLI {'installed' if cli_there else 'missing'}"] if cli else [])))
        missing = []
        if not key_there:
            missing.append(("no-key", f"{key} doesn't exist in the Windows user environment",
                            f"give API Fairy the {info['label']} key"))
        if not cli_there:
            missing.append(("not-installed", f"its CLI isn't at {cli}", f"OK installing the {info['label']} CLI again"))
        if missing:
            if state.get("status") == "available" or state.get("reason") in MISSING:
                reason, detail, must = missing[0]
                return {"status": "unavailable", "reason": reason, "detail": detail,
                        "astra_must": state.get("astra_must") if state.get("reason") == reason else must}, None
            return state, None  # unavailable for another reason (credits, a refusal): the queue's reason stands
        if state.get("status") != "available" and state.get("reason") in MISSING:
            return {"status": "available"}, f"{seat}: its key and CLI are there now, so it counts as available; update the queue"
        return state, None

    return check, found


def next_turn(queue, check=None):
    """The newest round: who had a turn, who is skipped, who is next, and who waits on Astra later in the round."""
    rnd = queue["rounds"][-1]
    turn = {"round": rnd, "had_turn": [], "skipped": [], "next": None, "later": [], "notes": []}
    for seat in rnd["order"]:
        mine = [p for p in rnd.get("proposals", []) if p["seat"] == seat]
        taken = [p for p in mine if p["status"] in HAD_TURN]
        if taken:
            turn["had_turn"].append((seat, taken[-1]))
            continue
        state = rnd.get("seats", {}).get(seat, {"status": "unavailable", "reason": "other",
                                                "detail": "not listed in this round's seats"})
        if check:
            state, note = check(seat, queue["seats"][seat], state)
            if note:
                turn["notes"].append(note)
        available = state.get("status") == "available"
        if turn["next"] is None and not available:
            turn["skipped"].append((seat, state))
        elif turn["next"] is None:
            turn["next"] = seat
            if any(p["status"] == "bounced" for p in mine):
                turn["notes"].append(f"{seat}'s proposal bounced: on its turn it fixes it and hands it in again")
        elif not available:
            turn["later"].append((seat, state))
    return turn


def describe(queue, seat, state):
    why = state.get("detail") or REASONS.get(state.get("reason"), "unavailable")
    return f"{seat} ({queue['seats'][seat]['label']}): {why}"


def report(queue, turn, found=None):
    rnd = turn["round"]
    lines = [f"Round {rnd['round']} ({rnd.get('kind', 'no kind given')}), in this order: {', '.join(rnd['order'])}"]
    if found is not None:
        lines += ["Keys (names only, never values) and CLIs:", *(f"  {line}" for line in found)]
    for seat, proposal in turn["had_turn"]:
        lines.append(f"Had its turn: {seat}, {proposal.get('run') or proposal.get('file')} ({proposal['status']})")
    lines += [f"Skipped: {describe(queue, seat, state)}" for seat, state in turn["skipped"]]
    if turn["next"]:
        seat = turn["next"]
        lines.append(f"Next: {seat}, {queue['seats'][seat]['runs_as']}. Its turn: contest/seat-turn-trick-20261210.md")
    else:
        later = [seat for seat in rnd["order"] if seat != "house"]
        lines.append(f"Round {rnd['round']} is over: every seat has had its turn or is skipped. To go on, add round "
                     f"{rnd['round'] + 1} to the queue (order: {', '.join(later)}).")
    lines += [f"Later this round, waiting on Astra: {describe(queue, seat, state)}" for seat, state in turn["later"]]
    going = [p for r in queue["rounds"] for p in r.get("proposals", []) if p["status"] in ("queued", "running")]
    if going:
        lines.append("Runs queued or going (one at a time): "
                     + ", ".join(f"{p.get('run')} ({p['seat']}, {p['status']})" for p in going))
    lines += [f"Note: {note}" for note in turn["notes"]]
    asks = [(seat, state) for seat, state in turn["skipped"] + turn["later"] if state.get("astra_must")]
    if asks:
        lines.append("Tell Astra:")
        lines += [f"  {seat}: {state['astra_must']}"
                  + (" (out of money: pay or top up)" if state.get("reason") == "no-credits" else "")
                  for seat, state in asks]
    return "\n".join(lines)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    path, keys = QUEUE, "--check-keys" in args
    args = [arg for arg in args if arg != "--check-keys"]
    if args[:1] == ["--queue"] and len(args) == 2:
        path, args = args[1], []
    if args:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        with open(path, encoding="utf-8") as file:
            queue = json.load(file)
    except (OSError, ValueError) as error:
        print(f"can't read the queue {path}: {error}", file=sys.stderr)
        return 2
    problems = validate(queue)
    if problems:
        print("The queue has problems:\n" + "\n".join(f"- {problem}" for problem in problems), file=sys.stderr)
        return 2
    check, found = key_check() if keys else (None, None)
    print(report(queue, next_turn(queue, check), found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
