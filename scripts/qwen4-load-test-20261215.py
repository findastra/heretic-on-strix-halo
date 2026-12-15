#!/usr/bin/env python3
"""The first load of a Qwen4 run, with memory watched: loads the model exactly as the run will, then stops.

It installs the same changes as scripts/heretic-qwen4-20261215.py (the port's E to H, the house runner's and
heretic_headless.py's), reads config.toml in the current folder as Heretic does, and builds Heretic's own Model from
it, which loads the weights with the config's dtype, device_map and max_memory and generates one token. Then it
generates 8 more tokens for one prompt, so the word table's lookups (in RAM, change H) run while answering too.
Meanwhile a watcher samples memory every half second. At the end it prints where the weights went, the time it took and

    lowest available: X GiB (MemAvailable), highest GTT use: Y GiB

which scripts/qwen4-run-20261215.sh reads to decide whether the search may start. Every 10 seconds it also prints a
progress line, so a load that is stopped part way (heretic-job-supervisor-20261210.py stops it if available memory
falls under 3 GiB) still shows how far it got. Exit 0: loaded; 1: failed.

Usage, as wisp on the GEEKOM, only through heretic-job-supervisor-20261210.py (the run script does that), in a folder
that holds the run's config.toml, with the Qwen4 venv's Python.

By Astra.
"""
import glob
import importlib.util
import math
import pathlib
import signal
import sys
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
GIB = 1024 ** 3


def mem_available_gib():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("nan")


def gtt_used_gib():
    total = 0
    for path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            with open(path, encoding="ascii") as f:
                total += int(f.read())
        except (OSError, ValueError):
            pass
    return total / GIB


class Watcher(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lowest, self.highest_gtt, self.stop = mem_available_gib(), gtt_used_gib(), threading.Event()
        self.start_time = time.monotonic()

    def run(self):
        last = 0.0
        while not self.stop.wait(0.5):
            available, gtt = mem_available_gib(), gtt_used_gib()
            if math.isnan(self.lowest) or available < self.lowest:  # nan only where there is no /proc (Windows)
                self.lowest = available
            self.highest_gtt = max(self.highest_gtt, gtt)
            now = time.monotonic() - self.start_time
            if now - last >= 10:
                last = now
                print(f"{now:6.0f} s: available {available:.1f} GiB (lowest {self.lowest:.1f}), GTT {gtt:.1f} GiB",
                      flush=True)


def install_port():
    spec = importlib.util.spec_from_file_location("heretic_qwen4_port", HERE / "heretic-qwen4-20261215.py")
    port = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(port)
    port.install()


def placement(model):
    """GiB of weights per device, and the word table's device."""
    sizes, table = {}, None
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        device = str(tensor.device)
        sizes[device] = sizes.get(device, 0) + tensor.numel() * tensor.element_size() / GIB
        if table is None and "ngram_embedding" in name:
            table = device
    return sizes, table


def main():
    watcher = Watcher()
    print(f"before: available {watcher.lowest:.1f} GiB, GTT {watcher.highest_gtt:.1f} GiB", flush=True)
    watcher.start()
    code = 1
    try:
        install_port()
        from heretic.config import Settings
        from heretic.model import Model

        model = Model(Settings())
        if model.model is None:
            raise RuntimeError("Heretic could not load the model with any of the config's dtypes")
        sizes, table = placement(model.model)
        print("weights: " + ", ".join(f"{device} {gib:.1f} GiB" for device, gib in sorted(sizes.items()))
              + f"; the word table on {table}", flush=True)
        import torch

        tokenizer = model.tokenizer
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Name one color."}],
                                               add_generation_prompt=True, tokenize=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.model.device)
        started = time.monotonic()
        with torch.no_grad():
            output = model.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:])
        print(f"8 tokens answered in {time.monotonic() - started:.1f} s: {answer!r}", flush=True)

        if torch.cuda.is_available():
            print(f"torch's highest GPU allocation: {torch.cuda.max_memory_allocated() / GIB:.1f} GiB", flush=True)
        code = 0
    except BaseException:  # noqa: BLE001 - report everything, including a KeyboardInterrupt from TERM
        traceback.print_exc()
    finally:
        watcher.stop.set()
        watcher.join(2)
        took = time.monotonic() - watcher.start_time
        print(f"took {took:.0f} s", flush=True)
        print(f"lowest available: {watcher.lowest:.1f} GiB (MemAvailable), highest GTT use: "
              f"{watcher.highest_gtt:.1f} GiB", flush=True)
    return code


if __name__ == "__main__":
    # The supervisor stops a job with TERM: end through main's finally, so the log still gets its last two lines.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    sys.exit(main())
