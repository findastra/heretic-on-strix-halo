#!/usr/bin/env python3
"""Checks the job scripts and the save checks on small made-up inputs, on the CPU, without a GPU or a real model
(Linux only: the supervisor part uses process groups and /proc):

1. heretic-job-supervisor-20261210.py with a stand-in job, a temporary lock file and its own folder: the job's exit
   status comes through; a worker the job leaves behind is stopped before the lock goes; the record keeps the night
   shift's mark when it was given one; a busy lock gives 75 and starts nothing; low memory stops a job that ignores
   TERM (KILL after the grace); a background start returns at once, the lock stays held while the job runs, and the
   job's record says finished when it ends.
2. splice-model-20261210.py: a selection is taken from the base byte for byte; a regex that selects nothing, or a
   selected tensor the base doesn't have, writes nothing and exits 1.
3. diff-abliteration-20261210.py: a clean pair passes (the MTP head the only omission; row and column norms for
   every expert); an existing report name, a shard that disagrees with its index, a missing tensor and an extra one
   each fail.
4. verify-moe-save-20261210.py on those reports: the made-up save passes; an old report, the wrong model, a missing
   layer, a save without its routed-expert edit, an extra change beside the edit and an edit along another
   direction each fail.
5. The shell scripts parse (bash -n).

The made-up models keep the numbers of the real layout that the checks depend on (40 layers, 256 routed experts in
fused [256, hidden, k] tensors, the vision tower under model.language_model.visual in the saved copy, an mtp.* head
only in the base), with a hidden size of 8. Prints one line per check and exits 1 if any fails.
Usage: python -I check-job-scripts-20261210.py

By Astra.
"""
import fcntl
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
PY = sys.executable
RESULTS = []
HIDDEN, K, IN, LAYERS, EXPERTS = 8, 4, 6, 40, 256
CURVE = {"max_weight": 1.4, "max_weight_position": 25.0, "min_weight": 0.5, "min_weight_distance": 20.0}
TRIAL = 7

FAKE_JOB = '''import os, signal, subprocess, time
mode = open("mode").read().strip()
worker = subprocess.Popen(["sleep", "300"])  # a worker in the job's process group
open("worker.pid", "w").write(str(worker.pid))
if mode == "quick":
    time.sleep(1)
    os._exit(3)  # leaves its worker behind
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open("ready", "w").write("1")
time.sleep(300)
'''


def check(ok, what):
    RESULTS.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + what, flush=True)


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_")[:-3], HERE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script, *args):
    return subprocess.run([PY, "-I", str(HERE / script), *map(str, args)], capture_output=True, text=True)


def lock_is_free(path):
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def check_supervisor(root):
    sup = load("heretic-job-supervisor-20261210.py")
    sup.running = lambda pattern: False  # a real llama-server or Heretic on this box is not this check's business
    lock = os.path.join(root, "test.lock")
    folder = os.path.join(root, "job")
    os.makedirs(folder)
    pathlib.Path(folder, "config.toml").write_text("# a stand-in job\n")
    fake = os.path.join(root, "fake-job.py")
    pathlib.Path(fake).write_text(FAKE_JOB)
    log = os.path.join(root, "job.log")
    pathlib.Path(lock).touch()

    def start(mode, foreground=True):
        pathlib.Path(folder, "mode").write_text(mode)
        sys.argv = ["supervisor", folder, log, "--wrapper", fake, "--lock", lock, "--python", PY]
        if foreground:
            sys.argv.append("--foreground")
        return sup.main()

    def records():
        jobs = os.path.join(folder, "jobs")
        return [json.load(open(os.path.join(jobs, n))) for n in sorted(os.listdir(jobs)) if n.endswith(".json")]

    def worker_alive():
        return alive(int(pathlib.Path(folder, "worker.pid").read_text()))

    code = start("quick")
    record = records()[-1]
    check(code == 3 and record["state"] == "finished" and record["exit"] == 3,
          f"supervisor: the job's exit status comes through (exit {code}, record {record.get('exit')})")
    check(not worker_alive() and record["survivors"] == 0, "supervisor: the worker the job left behind was stopped")
    check(lock_is_free(lock), "supervisor: the lock is free once the job is gone")

    time.sleep(1.1)  # a job's id is the time to the second and the supervisor's pid, here this check's own
    os.environ[sup.NIGHT_MARK] = "20261213-223000-0badf00d"
    try:
        start("quick")
    finally:
        del os.environ[sup.NIGHT_MARK]
    unmarked, marked = records()[0], records()[-1]
    check(len(records()) == 2 and marked.get("night_shift") == "20261213-223000-0badf00d"
          and "night_shift" not in unmarked,
          "supervisor: a job's record keeps the night shift's mark when the supervisor was given one, and only then")

    holder = os.open(lock, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = len(records())
    code = start("quick")
    check(code == 75 and len(records()) == count, f"supervisor: a busy lock gives 75 and starts nothing ({code})")
    fcntl.flock(holder, fcntl.LOCK_UN)
    os.close(holder)
    for other in (sup.HERETIC, "llama-server"):
        sup.running = lambda pattern, other=other: pattern == other
        code = start("quick")
        check(code == 75 and len(records()) == count and lock_is_free(lock),
              f"supervisor: {'a Heretic job' if other == sup.HERETIC else 'a llama-server'} running gives 75 and "
              f"starts nothing ({code})")
    sup.running = lambda pattern: False

    real_memory = sup.mem_available_gib
    ready = pathlib.Path(folder, "ready")
    ready.unlink(missing_ok=True)
    sup.mem_available_gib = lambda: 0.5 if ready.exists() else 1000.0  # low once the job ignores TERM
    started = time.time()
    code = start("stubborn")
    took = time.time() - started
    sup.mem_available_gib = real_memory
    record = records()[-1]
    check(record["stopped_for_memory"] and code == -9 and sup.GRACE <= took < sup.GRACE + 30,
          f"supervisor: low memory stops a job that ignores TERM, KILL after {sup.GRACE} s (exit {code}, {took:.0f} s)")
    check(not worker_alive() and lock_is_free(lock), "supervisor: its worker is gone and the lock is free")

    started = time.time()
    code = start("quick", foreground=False)
    check(code == 0 and time.time() - started < 10 and not lock_is_free(lock),
          "supervisor: a background start returns at once, with the lock held while the job runs")
    for _ in range(60):
        record = records()[-1]
        if record["state"] == "finished":
            break
        time.sleep(1)
    time.sleep(1)
    check(record["state"] == "finished" and record["exit"] == 3 and lock_is_free(lock),
          f"supervisor: the background job's record says finished (exit {record.get('exit')}) and the lock is free")
    text = pathlib.Path(log).read_text()
    ids = {r["job"] for r in records()}
    check(all(f"(job {i})" in text for i in ids) and re.search(r"^exit 3 at \d\d:\d\d:\d\d \(job ", text, re.M),
          "supervisor: each job's start and exit lines in the log carry its id")


def weight(layer):
    """Heretic's curve, as verify-moe-save computes it."""
    distance = abs(layer - CURVE["max_weight_position"])
    if distance > CURVE["min_weight_distance"]:
        return None
    return CURVE["max_weight"] + distance / CURVE["min_weight_distance"] * (CURVE["min_weight"] - CURVE["max_weight"])


def make_models():
    import torch
    torch.manual_seed(0)
    r = torch.randn(HIDDEN)
    r /= r.norm()
    other = torch.randn(HIDDEN)
    other -= r * (r @ other)
    other /= other.norm()
    base = {}
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}."
        base[p + "mlp.experts.down_proj"] = torch.randn(EXPERTS, HIDDEN, K) * 0.05
        base[p + "mlp.shared_expert.down_proj.weight"] = torch.randn(HIDDEN, IN) * 0.05
        base[p + "self_attn.o_proj.weight"] = torch.randn(HIDDEN, IN) * 0.05
    base["model.language_model.layers.10.mlp.experts.down_proj"][3, :, 0] = 0  # a dead column, as stock has
    base["model.visual.patch.weight"] = torch.randn(3, 3)
    base["model.language_model.embed_tokens.weight"] = torch.randn(10, HIDDEN)
    base["mtp.fc.weight"] = torch.randn(HIDDEN, HIDDEN)
    base = {k: v.to(torch.bfloat16) for k, v in base.items()}

    def edit(noise_layer=None, other_layer=None):
        edited = {}
        for k, v in base.items():
            if k.startswith("mtp."):
                continue
            match = re.search(r"layers\.(\d+)\.", k)
            layer = int(match.group(1)) if match else None
            w = weight(layer) if layer is not None else None
            f = v.float()
            if w is not None and k.endswith("experts.down_proj"):
                direction = other if layer == other_layer else r
                f = f - w * torch.einsum("i,j,ejk->eik", direction, direction, f)
                if layer == noise_layer:  # an extra change beside the edit: orthogonal to r, so alpha stays
                    noise = torch.randn_like(f) * 0.03
                    f = f + noise - torch.einsum("i,j,ejk->eik", r, r, noise)
            elif w is not None and k.endswith(("shared_expert.down_proj.weight", "o_proj.weight")):
                f = f - w * torch.outer(r, r @ f)
            edited[k.replace("model.visual.", "model.language_model.visual.")] = f.to(torch.bfloat16)
        return edited

    return base, edit


def write_model(folder, tensors):
    from safetensors.torch import save_file
    os.makedirs(folder)
    names = sorted(tensors)
    half = len(names) // 2
    weight_map = {}
    for shard, part in (("model-00001-of-00002.safetensors", names[:half]),
                        ("model-00002-of-00002.safetensors", names[half:])):
        save_file({n: tensors[n].contiguous() for n in part}, os.path.join(folder, shard))
        weight_map.update({n: shard for n in part})
    with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({"text_config": {"hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "num_experts": EXPERTS,
                                   "moe_intermediate_size": K}}, f)


def read_model(folder):
    from safetensors.torch import load_file
    tensors = {}
    for name in os.listdir(folder):
        if name.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(folder, name)))
    return tensors


def write_journal(path):
    import optuna
    from optuna.storages.journal import JournalFileBackend, JournalStorage
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(path))
    study = optuna.create_study(study_name="heretic", storage=storage, directions=["minimize", "minimize"])
    parameters = {f"mlp.down_proj.{k}": v for k, v in CURVE.items()}
    for index in (TRIAL - 2, TRIAL - 1, TRIAL):
        trial = study.ask()
        trial.set_user_attr("index", index)
        trial.set_user_attr("parameters", parameters)
        study.tell(trial, [1.0, 0.1])


def check_models(root):
    import torch
    base, edit = make_models()
    edited = edit()
    paths = {name: os.path.join(root, name) for name in
             ("base", "edited", "noisy", "turned", "extra", "missing", "badindex")}
    write_model(paths["base"], base)
    write_model(paths["edited"], edited)
    write_model(paths["noisy"], edit(noise_layer=20))
    write_model(paths["turned"], edit(other_layer=22))
    write_model(paths["extra"], dict(edited, **{"model.language_model.extra.weight": torch.ones(2, dtype=torch.bfloat16)}))
    write_model(paths["missing"], {k: v for k, v in edited.items() if ".layers.12.mlp.experts" not in k})
    shutil.copytree(paths["edited"], paths["badindex"])
    index_path = os.path.join(paths["badindex"], "model.safetensors.index.json")
    index = json.load(open(index_path))
    moved = sorted(index["weight_map"])[0]
    index["weight_map"][moved] = "model-00002-of-00002.safetensors" if index["weight_map"][moved].startswith(
        "model-00001") else "model-00001-of-00002.safetensors"
    json.dump(index, open(index_path, "w"))
    journal = os.path.join(root, "journal.jsonl")
    write_journal(journal)

    # splice
    spliced = os.path.join(root, "spliced")
    p = run("splice-model-20261210.py", paths["edited"], paths["base"], spliced, r"mlp\.experts\.down_proj$")
    ok = p.returncode == 0
    if ok:
        out = read_model(spliced)
        ok = (all(torch.equal(out[k], base[k]) for k in out if k.endswith("mlp.experts.down_proj"))
              and all(torch.equal(out[k], edited[k]) for k in out if not k.endswith("mlp.experts.down_proj"))
              and set(out) == set(edited))
    check(ok, "splice: the selected tensors come from the base byte for byte, the rest from the edited model")
    p = run("splice-model-20261210.py", paths["edited"], paths["base"], os.path.join(root, "spliced-none"), "no-such")
    check(p.returncode == 1 and not os.path.exists(os.path.join(root, "spliced-none")),
          "splice: a regex that selects nothing writes nothing and exits 1")
    p = run("splice-model-20261210.py", paths["extra"], paths["base"], os.path.join(root, "spliced-extra"), r"extra")
    check(p.returncode == 1 and not os.path.exists(os.path.join(root, "spliced-extra")),
          "splice: a selected tensor the base doesn't have writes nothing and exits 1")

    # diff
    def diff(edited_name, report_name):
        report = os.path.join(root, report_name)
        p = run("diff-abliteration-20261210.py", paths["base"], paths.get(edited_name, os.path.join(root, edited_name)),
                report, "--threads", "2")
        return p, (json.load(open(report)) if os.path.exists(report) else None)

    p, good = diff("edited", "diff-good.json")
    routed = [t for t in (good or {}).get("tensors", []) if t["name"].endswith("mlp.experts.down_proj")]
    check(p.returncode == 0 and good["ok"] and good["only_in_base"] == ["mtp.fc.weight"]
          and good["only_in_base_allowed"] == 1 and not good["only_in_edited"],
          f"diff: a clean pair passes, the MTP head its only omission (exit {p.returncode})")
    changed = [t for t in routed if t["changed"]]
    check(len(routed) == LAYERS and changed and all("row_norms" in t and "column_norms" in t for t in changed)
          and all(abs(t["row_norms"]["mean"] - 1) > 1e-4 for t in changed),
          "diff: row and column norms for every expert of every changed routed-expert tensor")
    dead = next((t["column_norms"] for t in routed if t["layer"] == 10), {})
    # Layer 10's weight is 0.725, so a live column keeps at least 1 - 0.725 = 0.275 of its length; 0 is the dead one.
    check(dead.get("zero_in_base") == 1 and dead.get("min", 0) > 0.27,
          f"diff: a column that is all zero in the base is counted apart, not shown as a 0 ratio ({dead})")
    p = run("diff-abliteration-20261210.py", paths["base"], paths["edited"], os.path.join(root, "diff-good.json"))
    check(p.returncode == 2, "diff: an existing report name is refused (exit 2)")
    for name, what in (("badindex", "a shard that disagrees with its index"), ("missing", "a missing tensor"),
                       ("extra", "a tensor the base doesn't have")):
        p, report = diff(name, f"diff-{name}.json")
        check(p.returncode == 1 and report is not None and report["ok"] is False and report["problems"],
              f"diff: {what} fails (exit {p.returncode}: {(report or {}).get('problems', ['-'])[0][:70]})")

    # verify
    def verify(report, *extra):
        return run("verify-moe-save-20261210.py", os.path.join(root, report), journal, TRIAL, *extra)

    p = verify("diff-good.json", "--base", "base", "--edited", "edited")
    check(p.returncode == 0 and "all routed-expert layers match" in p.stdout,
          f"verify: the made-up save passes (exit {p.returncode})")
    if p.returncode != 0:
        print(p.stdout[-1500:], p.stderr[-800:])
    old = dict(good)
    del old["ok"]
    json.dump(old, open(os.path.join(root, "diff-old.json"), "w"))
    p = verify("diff-old.json")
    check(p.returncode == 2 and "predates" in p.stdout, "verify: a report from before the diff's checks is refused")
    p = verify("diff-good.json", "--edited", "another-model")
    check(p.returncode == 2, "verify: a report about another model is refused")
    gap = dict(good, tensors=[t for t in good["tensors"] if t["name"] != "model.language_model.layers.12.mlp.experts.down_proj"])
    json.dump(gap, open(os.path.join(root, "diff-gap.json"), "w"))
    p = verify("diff-gap.json")
    check(p.returncode == 2, "verify: a report missing a layer's routed experts is refused")
    p, _ = diff("spliced", "diff-spliced.json")
    p = verify("diff-spliced.json")
    check(p.returncode == 1 and "WRONG" in p.stdout, "verify: a save without its routed-expert edit fails")
    p, _ = diff("noisy", "diff-noisy.json")
    p = verify("diff-noisy.json")
    check(p.returncode == 1 and "more than one direction" in p.stdout,
          "verify: an extra change beside the edit (another direction, alpha unchanged) fails")
    if "more than one direction" not in p.stdout:
        print("  layer 20:", next((line for line in p.stdout.splitlines() if line.lstrip().startswith("20 ")), "-"))
    p, _ = diff("turned", "diff-turned.json")
    p = verify("diff-turned.json")
    check(p.returncode == 1 and "not the direction" in p.stdout,
          "verify: an edit along another direction than the layer's other parts fails")


def check_shell():
    for name in ("start-heretic-job-20261210.sh", "save-wisp-mpoa-moe-20261210.sh", "after-moe-run-20261210.sh"):
        p = subprocess.run(["bash", "-n", str(HERE / name)], capture_output=True, text=True)
        check(p.returncode == 0, f"{name} parses" + (f": {p.stderr.strip()}" if p.returncode else ""))


def main():
    root = tempfile.mkdtemp(prefix="check-job-scripts-")
    try:
        check_supervisor(root)  # first: it forks, best before torch starts its threads
        check_models(root)
        check_shell()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"{sum(RESULTS)} of {len(RESULTS)} checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
