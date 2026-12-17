#!/usr/bin/env python3
"""Converts a Hugging Face model folder into one GGUF file with llama.cpp's converter, at low priority.

Usage: python3 convert-to-gguf-20261210.py MODEL_FOLDER OUTFILE [--outtype q8_0|bf16|f16]
                                           [--converter CONVERT_HF_TO_GGUF] [--python PYTHON]
                                           [--export model|mmproj|mtp]

The converter is llama.cpp's convert_hf_to_gguf.py at tag b12600, the build that serves the chat, run with
the Heretic venv's Python (it needs that venv's torch). --converter and --python pick others: Qwen4 needs a
converter from b12977 on (the GEEKOM has b13304's, ~/astra-wisp/llama.cpp/b13304-src/convert_hf_to_gguf.py)
and the Qwen4 venv's Python (~/astra-wisp/venv-qwen4-20261215/bin/python).

It writes OUTFILE.partial first and gives the file its real name only after a clean finish, so a stopped
conversion never leaves a file that looks finished. Then it prints the file's SHA-256.

Qwen3.5 and 3.6 checkpoints carry a multi-token prediction (MTP) head under mtp.*, which transformers leaves
out of the model it loads, so a model saved by Heretic declares MTP layers in config.json but holds no MTP
tensors. Converted as it is, its GGUF would declare a layer it doesn't contain. When the config declares MTP
layers and the files hold no mtp.* tensors, the converter gets --no-mtp and the GGUF has the main layers only.

--export picks what the file holds: the model (the default), only its vision projector (mmproj, the converter's
--mmproj), or only its MTP head (mtp, the converter's --mtp), the file llama-server takes as an MTP draft for a saved
copy that has no head of its own. mtp needs a model whose files hold the head.

OUTFILE.partial is claimed with an exclusive create before the converter starts, so a second conversion to
the same file stops at once instead of sharing it. A conversion removes only the partial file it created, and
publishing never replaces an existing OUTFILE.

INT, TERM and HUP only mark the conversion as stopped: the script then stops the converter (TERM, then KILL
after 5 seconds), waits for it and removes the partial file, and further signals can't cut that short.

Beside a Heretic run this is best effort, not a guarantee. Free memory (MemAvailable) is read before the start
and every second after; if it falls under 20 GiB, or can't be read, the conversion (and only the conversion)
is stopped the same way. Heretic's own watchdog stops the run itself below 3 GiB. The converter reads the
weights through the page cache, so it holds little memory of its own: converting the stock model beside the
ARA run moved free memory by under 2 GiB.

By Astra.
"""
import argparse
import glob
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
PYTHON = os.path.join(HOME, "astra-wisp", "venv", "bin", "python")
CONVERTER = os.path.join(HOME, "astra-wisp", "llama.cpp", "b12600-src", "convert_hf_to_gguf.py")
MIN_FREE_GIB = 20
OUTTYPES = ("q8_0", "bf16", "f16")
HANDLED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
RECEIVED = []  # the stop signals that arrived, by name; the handler only records them


def on_signal(signum, frame):
    RECEIVED.append(signal.Signals(signum).name)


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


def say(message):
    """Prints a line, best effort: a closed or broken output must never cut the cleanup short."""
    try:
        print(message, flush=True)
    except (OSError, ValueError):
        pass


def mtp_layers_declared(model):
    """The MTP layer count config.json declares (text_config's, else the top level's); ValueError if malformed."""
    with open(os.path.join(model, "config.json")) as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("config.json is not a JSON object")
    text = config.get("text_config", {})
    if not isinstance(text, dict):
        raise ValueError("config.json's text_config is not a JSON object")
    value = text.get("mtp_num_hidden_layers", config.get("mtp_num_hidden_layers", 0))
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"config.json's mtp_num_hidden_layers is {value!r}, not a count")
    return value


def tensor_names(model):
    """The tensor names in the model's safetensors files: from the index when there is one, otherwise from each
    file's header (an 8-byte little-endian length, then that many bytes of JSON). ValueError if malformed."""
    index = os.path.join(model, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            data = json.load(f)
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index} has no weight_map object")
        return set(weight_map)  # JSON object keys are always strings
    names = set()
    for path in glob.glob(os.path.join(model, "*.safetensors")):
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > 100 << 20:
                raise ValueError(f"{path}: a {length}-byte header is not a safetensors header")
            header = json.loads(f.read(length))
        if not isinstance(header, dict):
            raise ValueError(f"{path}: its header is not a JSON object")
        names |= set(header) - {"__metadata__"}
    return names


def stop(proc, why):
    """Stops the converter and waits for it. Signals arriving meanwhile are only recorded and say() can't raise,
    so this runs to the end. Popen signals only a child it hasn't reaped yet, so these can't reach a reused
    process ID."""
    say(f"stopping the conversion at {now()}: {why}")
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def is_ours(path, claimed):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return (st.st_dev, st.st_ino) == claimed


def sha256(path):
    """The file's SHA-256, or None if a stop signal arrives first."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            if RECEIVED:
                return None
            digest.update(block)
    return digest.hexdigest()


def convert(model, out, partial, outtype, extra, python=PYTHON, converter=CONVERTER):
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
    except FileExistsError:
        say(f"{partial} already exists: another conversion may be writing it")
        return 1
    command = ["nice", "-n", "19", "ionice", "-c2", "-n7", python, converter, model,
               "--outtype", outtype, "--outfile", partial, *extra]
    claimed, proc, stopped, published = None, None, None, False
    try:  # from the claim on, every way out goes through the cleanup below
        try:
            st = os.fstat(fd)
            claimed = (st.st_dev, st.st_ino)
        finally:
            os.close(fd)
        say(f"start {now()}: {model} -> {out} ({outtype})")
        try:
            if not RECEIVED:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
            while proc is not None and proc.poll() is None and not RECEIVED:
                free = mem_available_gib()
                if free is None or free < MIN_FREE_GIB:
                    stopped = "free memory is unreadable" if free is None else f"free memory fell to {free:.1f} GiB"
                    break
                time.sleep(1)
        finally:
            if RECEIVED and not stopped:
                stopped = f"{RECEIVED[0]} received"
            if proc is not None and proc.poll() is None:
                stop(proc, stopped or "the script is ending")
        code = None if proc is None else proc.returncode
        if stopped or code != 0:
            say(f"failed ({stopped or f'exit {code}'}) at {now()}; the partial file is removed")
            return 1
        if not is_ours(partial, claimed):
            say(f"failed at {now()}: {partial} is no longer the file this conversion wrote")
            return 1
        try:
            os.link(partial, out)  # fails, rather than replacing it, if a file of that name appeared meanwhile
        except FileExistsError:
            say(f"failed at {now()}: {out} appeared meanwhile and was left as it is")
            return 1
        published = True
        os.remove(partial)
    finally:
        if not published and claimed is not None and is_ours(partial, claimed):
            os.remove(partial)
    say(f"done at {now()}: {os.path.getsize(out)} bytes")
    digest = sha256(out)
    if digest is None:
        say(f"{RECEIVED[0]} received: the GGUF is complete, its SHA-256 was skipped")
        return 1
    say(f"{digest}  {out}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="Hugging Face model folder (config.json and safetensors)")
    parser.add_argument("outfile", help="GGUF file to write; must not exist yet")
    parser.add_argument("--outtype", default="q8_0", choices=OUTTYPES)
    parser.add_argument("--converter", default=CONVERTER, help="llama.cpp's convert_hf_to_gguf.py (default: b12600's)")
    parser.add_argument("--python", default=PYTHON, help="the Python that runs it (default: Wisp's venv)")
    parser.add_argument("--export", default="model", choices=("model", "mmproj", "mtp"),
                        help="the model (default), only its vision projector, or only its MTP head")
    args = parser.parse_args()
    model, out = os.path.abspath(args.model), os.path.abspath(args.outfile)
    partial = out + ".partial"

    for path, what in ((args.python, "the venv's Python"), (args.converter, "llama.cpp's converter")):
        if not os.path.isfile(path):
            sys.exit(f"{what} is missing: {path}")
    if not os.path.isfile(os.path.join(model, "config.json")):
        sys.exit(f"no Hugging Face model (config.json) in {model}")
    if "{" in out or "}" in out:
        sys.exit("the output name may not contain { or }: the converter reads them as a name template")
    if os.path.lexists(out):
        sys.exit(f"{out} already exists")
    try:
        mtp_layers, names = mtp_layers_declared(model), tensor_names(model)
    except (OSError, ValueError, struct.error) as error:  # json's errors are ValueErrors
        sys.exit(f"can't read the model's config or tensor names: {error}")
    if not names:
        sys.exit(f"no safetensors files in {model}")
    extra = []
    has_mtp = any(name.startswith(("mtp.", "model.mtp.")) for name in names)
    if args.export == "mmproj":
        extra.append("--mmproj")
    elif args.export == "mtp":
        if not mtp_layers or not has_mtp:
            sys.exit(f"{model} has no MTP head to write: its config declares {mtp_layers} MTP layer(s), and its files "
                     f"hold {'some' if has_mtp else 'no'} mtp.* tensors")
        extra.append("--mtp")
    elif mtp_layers and not has_mtp:
        extra.append("--no-mtp")
        say(f"config.json declares {mtp_layers} MTP layer(s), but the files hold no mtp.* tensors "
            "(transformers leaves them out when it saves): converting with --no-mtp")
    free = mem_available_gib()
    if free is None or free < MIN_FREE_GIB:
        shown = "unreadable" if free is None else f"{free:.1f} GiB"
        sys.exit(f"free memory is {shown}, under the {MIN_FREE_GIB} GiB this needs; not starting")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    for signum in HANDLED:
        signal.signal(signum, on_signal)
    try:
        return convert(model, out, partial, args.outtype, extra, args.python, args.converter)
    finally:
        for signum in HANDLED:
            signal.signal(signum, signal.SIG_DFL)


if __name__ == "__main__":
    sys.exit(main())
