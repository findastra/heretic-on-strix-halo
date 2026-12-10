#!/usr/bin/env python3
"""Converts a Hugging Face model folder into one GGUF file with llama.cpp's converter, at low priority.

Usage: python3 convert-to-gguf-20261210.py MODEL_FOLDER OUTFILE [--outtype q8_0|bf16|f16]

The converter is llama.cpp's convert_hf_to_gguf.py at tag b12600, the build that serves the chat, run with
the Heretic venv's Python (it needs that venv's torch). It writes OUTFILE.partial first and gives the file its
real name only after a clean finish, so a stopped conversion never leaves a file that looks finished. Then it
prints the file's SHA-256.

Beside a Heretic run this is best effort, not a guarantee. Free memory (MemAvailable) is read before the start
and every second after; if it falls under 20 GiB, or can't be read, the conversion (and only the conversion)
is stopped: TERM, then KILL after 5 seconds. Heretic's own watchdog stops the run itself below 3 GiB. The
converter reads the weights through the page cache, so it holds little memory of its own: converting the stock
model beside the ARA run moved free memory by under 2 GiB.

By Astra.
"""
import argparse
import hashlib
import os
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
PYTHON = os.path.join(HOME, "astra-wisp", "venv", "bin", "python")
CONVERTER = os.path.join(HOME, "astra-wisp", "llama.cpp", "b12600-src", "convert_hf_to_gguf.py")
MIN_FREE_GIB = 20
OUTTYPES = ("q8_0", "bf16", "f16")


class Interrupted(Exception):
    """A stop signal arrived while the converter was running."""


def mem_available_gib():
    """MemAvailable in GiB, or None when it can't be read (callers treat None as too little)."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
    except (OSError, ValueError, IndexError):
        pass
    return None


def now():
    return time.strftime("%H:%M:%S")


def stop(proc, why):
    print(f"stopping the conversion at {now()}: {why}", flush=True)
    # Popen signals only a child it hasn't reaped yet, so these can't reach a reused process ID.
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def on_signal(signum, frame):
    raise Interrupted(signal.Signals(signum).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="Hugging Face model folder (config.json and safetensors)")
    parser.add_argument("outfile", help="GGUF file to write; must not exist yet")
    parser.add_argument("--outtype", default="q8_0", choices=OUTTYPES)
    args = parser.parse_args()
    model, out = os.path.abspath(args.model), os.path.abspath(args.outfile)
    partial = out + ".partial"

    for path, what in ((PYTHON, "the venv's Python"), (CONVERTER, "llama.cpp's converter")):
        if not os.path.isfile(path):
            sys.exit(f"{what} is missing: {path}")
    if not os.path.isfile(os.path.join(model, "config.json")):
        sys.exit(f"no Hugging Face model (config.json) in {model}")
    if "{" in out or "}" in out:
        sys.exit("the output name may not contain { or }: the converter reads them as a name template")
    for path in (out, partial):
        if os.path.lexists(path):
            sys.exit(f"{path} already exists")
    free = mem_available_gib()
    if free is None or free < MIN_FREE_GIB:
        shown = "unreadable" if free is None else f"{free:.1f} GiB"
        sys.exit(f"free memory is {shown}, under the {MIN_FREE_GIB} GiB this needs; not starting")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print(f"start {now()}: {model} -> {out} ({args.outtype})", flush=True)
    command = ["nice", "-n", "19", "ionice", "-c2", "-n7", PYTHON, CONVERTER, model,
               "--outtype", args.outtype, "--outfile", partial]
    handled = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    for signum in handled:
        signal.signal(signum, on_signal)
    proc, stopped = None, None
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        while proc.poll() is None:
            free = mem_available_gib()
            if free is None or free < MIN_FREE_GIB:
                stopped = "free memory is unreadable" if free is None else f"free memory fell to {free:.1f} GiB"
                stop(proc, stopped)
                break
            time.sleep(1)
    except Interrupted as received:
        stopped = f"{received} received"
        if proc is not None and proc.poll() is None:
            stop(proc, stopped)
    finally:
        for signum in handled:
            signal.signal(signum, signal.SIG_DFL)

    code = None if proc is None else proc.returncode
    if stopped or code != 0:
        if os.path.lexists(partial):
            os.remove(partial)
        print(f"failed ({stopped or f'exit {code}'}) at {now()}; the partial file is removed", flush=True)
        return 1
    os.link(partial, out)  # fails, rather than replacing it, if a file of that name appeared meanwhile
    os.remove(partial)
    print(f"done at {now()}: {os.path.getsize(out)} bytes", flush=True)
    print(f"{sha256(out)}  {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
