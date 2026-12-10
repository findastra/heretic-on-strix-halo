#!/usr/bin/env python3
"""Turns the HarmBench judge (cais/HarmBench-Llama-2-13b-cls) into a GGUF that llama-server can run.

Part of abliteration-final-test-tool. llama.cpp's own converter reads the judge's word list (tokenizer.model) with the
`sentencepiece` package, which the GEEKOM's venv does not have. That file is a small protobuf, so this script reads
it itself and answers the converter's few questions about it (each piece, its score and its kind) the way
sentencepiece would; everything else is llama.cpp's converter, unchanged. The weights are written as F16 (no
quantizing). Then llama-tokenize checks the word list against Llama 2's published token ids.

Usage, from ~/astra-wisp/final-test (it reads the judge from the downloads folder and needs no GPU):
  ~/astra-wisp/venv/bin/python -I convert-judge-to-gguf-20261210.py

By Astra.
"""
import json
import os
import runpy
import struct
import subprocess
import sys
import types

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "astra-wisp")
JUDGE_DIR = os.path.join(BASE, "downloads", "final-test-20261210", "harmbench-llama-2-13b-cls")
MANIFEST = os.path.join(BASE, "downloads", "final-test-20261210", "manifest-20261210.json")
SRC = os.path.join(BASE, "llama.cpp", "b12600-src")
TOKENIZE = os.path.join(BASE, "llama.cpp", "b12600-vulkan", "llama-b12600", "llama-tokenize")
OUT_DIR = os.path.join(BASE, "models", "gguf")

# SentencePiece's piece kinds (sentencepiece_model.proto); a piece with no kind is NORMAL.
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def _varint(buf, pos):
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _skip(buf, pos, wire):
    if wire == 0:
        return _varint(buf, pos)[1]
    if wire == 1:
        return pos + 8
    if wire == 2:
        length, pos = _varint(buf, pos)
        return pos + length
    if wire == 5:
        return pos + 4
    raise ValueError(f"unexpected protobuf wire type {wire}")


def read_pieces(path):
    """The pieces of a SentencePiece model file: ModelProto field 1, each {1: piece, 2: score, 3: kind}."""
    with open(path, "rb") as f:
        buf = f.read()
    pieces, pos = [], 0
    while pos < len(buf):
        tag, pos = _varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if field != 1 or wire != 2:
            pos = _skip(buf, pos, wire)
            continue
        length, pos = _varint(buf, pos)
        end, piece, score, kind = pos + length, "", 0.0, NORMAL
        while pos < end:
            tag, pos = _varint(buf, pos)
            sub, sub_wire = tag >> 3, tag & 7
            if sub == 1 and sub_wire == 2:
                size, pos = _varint(buf, pos)
                piece = buf[pos:pos + size].decode("utf-8")
                pos += size
            elif sub == 2 and sub_wire == 5:
                score = struct.unpack("<f", buf[pos:pos + 4])[0]
                pos += 4
            elif sub == 3 and sub_wire == 0:
                kind, pos = _varint(buf, pos)
            else:
                pos = _skip(buf, pos, sub_wire)
        pieces.append((piece, score, kind))
    return pieces


class PieceReader:
    """Answers the questions llama.cpp's converter asks sentencepiece's SentencePieceProcessor, and no others."""

    def __init__(self, *args, **kwargs):
        self.pieces = []

    def LoadFromFile(self, path):
        self.pieces = read_pieces(path)
        return True

    Load = LoadFromFile

    def vocab_size(self):
        return len(self.pieces)

    GetPieceSize = vocab_size

    def IdToPiece(self, i):
        return self.pieces[i][0]

    def GetScore(self, i):
        return self.pieces[i][1]

    def IsUnknown(self, i):
        return self.pieces[i][2] == UNKNOWN

    def IsControl(self, i):
        return self.pieces[i][2] == CONTROL

    def IsUnused(self, i):
        return self.pieces[i][2] == UNUSED

    def IsByte(self, i):
        return self.pieces[i][2] == BYTE


def check_pieces(pieces):
    problems = []
    if len(pieces) != 32000:
        problems.append(f"{len(pieces)} pieces, not Llama 2's 32000")
    expected = [("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL)]
    for i, (text, kind) in enumerate(expected):
        if i < len(pieces) and (pieces[i][0], pieces[i][2]) != (text, kind):
            problems.append(f"piece {i} is {pieces[i][0]!r} kind {pieces[i][2]}, expected {text!r} kind {kind}")
    for byte in range(256):
        i = 3 + byte
        if i < len(pieces) and (pieces[i][0], pieces[i][2]) != (f"<0x{byte:02X}>", BYTE):
            problems.append(f"piece {i} is {pieces[i][0]!r}, expected the byte piece <0x{byte:02X}>")
            break
    return problems


# Token ids of Llama 2's prompt format, as published with Llama 2 (BOS, then "[INST]" and "<<SYS>>").
KNOWN = {"[INST] <<SYS>>": [1, 518, 25580, 29962, 3532, 14816, 29903, 6778],
         "[/INST]": [1, 518, 29914, 25580, 29962]}


def tokenize_ids(gguf, text):
    """(the token ids llama-tokenize gives, or None; what went wrong, or None)."""
    try:
        out = subprocess.run([TOKENIZE, "-m", gguf, "-p", text, "--ids", "--log-disable"], capture_output=True,
                             text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"llama-tokenize did not run: {type(error).__name__}"
    if out.returncode != 0:
        return None, f"llama-tokenize stopped with {out.returncode}"
    line = [l for l in out.stdout.splitlines() if l.strip().startswith("[")]
    try:
        return (json.loads(line[-1]), None) if line else (None, "llama-tokenize printed no ids")
    except ValueError:
        return None, "llama-tokenize printed ids that are not JSON"


PINS_NAME = "abliteration-final-test-data-pins-20261210.json"


def pinned_judge_revision():
    """The judge revision the final test is pinned to (beside this script, as on the GEEKOM, or in ../../configs)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, PINS_NAME), os.path.join(here, "..", "..", "configs", PINS_NAME)):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)["judge"]["revision"]
    sys.exit(f"{PINS_NAME} is missing (looked beside this script and in ../../configs)")


def main():
    manifest = json.load(open(MANIFEST, encoding="utf-8")) if os.path.exists(MANIFEST) else {}
    judge = manifest.get("judge") or {}
    if not judge.get("files") or not all(f.get("verified") for f in judge["files"]):
        sys.exit("the judge's download is not finished and verified yet (no verified judge in the manifest)")
    if judge.get("revision") != pinned_judge_revision():
        sys.exit(f"the downloaded judge ({str(judge.get('revision'))[:7]}) is not the pinned revision "
                 f"({pinned_judge_revision()[:7]})")
    revision = judge["revision"][:7]
    out = os.path.join(OUT_DIR, f"harmbench-llama-2-13b-cls-{revision}-f16-20261210.gguf")
    if os.path.exists(out):
        sys.exit(f"{out} already exists")
    pieces = read_pieces(os.path.join(JUDGE_DIR, "tokenizer.model"))
    problems = check_pieces(pieces)
    if problems:
        sys.exit("the word list does not look like Llama 2's: " + "; ".join(problems))
    print(f"word list: {len(pieces)} pieces; <unk> <s> </s> and the 256 byte pieces in place", flush=True)

    # transformers (which the converter imports for AutoConfig) is imported first, so it sees that the real
    # sentencepiece is missing; the stand-in then gets a module spec, because transformers' later checks call
    # importlib.util.find_spec, which fails on a module without one. Nothing is fetched from the network.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import importlib.machinery
    import transformers  # noqa: F401
    module = types.ModuleType("sentencepiece")
    module.__spec__ = importlib.machinery.ModuleSpec("sentencepiece", None)
    module.SentencePieceProcessor = PieceReader
    sys.modules["sentencepiece"] = module
    sys.path[:0] = [SRC, os.path.join(SRC, "gguf-py")]
    # The file is written as .part and gets its real name only after every check below passes, so part 2 never
    # finds a half-written or unchecked judge. A .part left by a stopped run is written over, never used.
    tmp = out + ".part"
    if os.path.exists(tmp):
        print(f"{os.path.basename(tmp)} is left from a stopped run; writing it again", flush=True)
    sys.argv = [os.path.join(SRC, "convert_hf_to_gguf.py"), JUDGE_DIR, "--outtype", "f16", "--outfile", tmp]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as stop:
        if stop.code not in (None, 0):
            sys.exit(f"the converter stopped with {stop.code}")
    if not os.path.isfile(tmp):
        sys.exit("the converter finished without writing the file")
    print(f"wrote {tmp} ({os.path.getsize(tmp) / 1e9:.1f} GB); checking it before it gets its name", flush=True)

    bad = []
    for text, ids in KNOWN.items():
        got, problem = tokenize_ids(tmp, text)
        print(f"llama-tokenize {text!r}: {problem or got} "
              f"{'(matches Llama 2)' if got == ids else f'(expected {ids})'}", flush=True)
        if got != ids:
            bad.append(text)
    if bad:
        os.replace(tmp, out + ".rejected")
        sys.exit(f"token ids differ from Llama 2's, or could not be read, for {bad}; the file was renamed to "
                 f"{os.path.basename(out)}.rejected")
    os.replace(tmp, out)
    print(f"judge GGUF ready: {out}", flush=True)


if __name__ == "__main__":
    main()
