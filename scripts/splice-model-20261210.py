"""Builds a test copy of an edited model in which chosen tensors come back from the base model, byte for byte.

Usage: python -I splice-model-20261210.py EDITED_DIR BASE_DIR OUT_DIR FROM_BASE_REGEX

OUT_DIR (new) gets the edited model's own files and safetensors layout (same headers, same shard names), and each
tensor's bytes come from the base model when its name matches FROM_BASE_REGEX (re.search), else from the edited
model. Tensors are streamed in 64 MiB pieces, so memory stays small. Names in the edited model's vision tower
(model.language_model.visual.*) map to the base's model.visual.*.

Before it writes anything it checks the whole selection, and stops (exit 1, nothing written) when the regex selects
no tensor, or when any selected tensor is missing from the base model's index or its shard, or differs from the
edited one in dtype, shape or byte length. A selected tensor never falls back to the edited bytes. Reads both
models, writes only OUT_DIR.
Examples: FROM_BASE_REGEX = 'mlp\\.experts\\.down_proj$' (the edit without its routed-expert part), or
'^(?!.*mlp\\.experts\\.down_proj$)' (only the routed-expert part of the edit, on the base model).

By Astra.
"""
import json
import os
import re
import shutil
import struct
import sys

PIECE = 64 << 20


def header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return 8 + size, json.loads(f.read(size))


def base_name_of(tensor):
    return tensor.replace("model.language_model.visual.", "model.visual.")


def plan(edited, base, rule):
    """Every selected tensor's base location, checked; exits before anything is written when one fails."""
    with open(os.path.join(base, "model.safetensors.index.json"), encoding="utf-8") as f:
        base_map = json.load(f)["weight_map"]
    base_headers, selected, problems = {}, {}, []
    for name in sorted(os.listdir(edited)):
        if not name.endswith(".safetensors"):
            continue
        _, tensors = header(os.path.join(edited, name))
        for tensor, info in tensors.items():
            if tensor == "__metadata__" or not rule.search(tensor):
                continue
            base_name = base_name_of(tensor)
            shard = base_map.get(base_name)
            if shard is None:
                problems.append(f"{tensor}: selected, but {base_name} isn't in the base model's index")
                continue
            if shard not in base_headers:
                if not os.path.isfile(os.path.join(base, shard)):
                    problems.append(f"{tensor}: the base index puts it in {shard}, which is missing")
                    continue
                base_headers[shard] = header(os.path.join(base, shard))
            other = base_headers[shard][1].get(base_name)
            if other is None:
                problems.append(f"{tensor}: the base index puts it in {shard}, but that shard doesn't hold it")
                continue
            if (other["dtype"] != info["dtype"] or other["shape"] != info["shape"]
                    or other["data_offsets"][1] - other["data_offsets"][0] != info["data_offsets"][1] - info["data_offsets"][0]):
                problems.append(f"{tensor}: base {other['dtype']} {other['shape']}, edited {info['dtype']} {info['shape']}")
                continue
            if tensor in selected:
                problems.append(f"{tensor}: in two of the edited model's shards")
                continue
            selected[tensor] = (shard, other["data_offsets"])
    if not selected and not problems:
        problems.append(f"FROM_BASE_REGEX {rule.pattern!r} selects no tensor of the edited model")
    if problems:
        print(f"nothing written: {len(problems)} problem(s) with the selection", file=sys.stderr)
        for problem in problems[:20]:
            print("  " + problem, file=sys.stderr)
        sys.exit(1)
    return selected, base_headers


def copy_range(source, start, length, out):
    source.seek(start)
    while length:
        piece = source.read(min(PIECE, length))
        if not piece:
            raise IOError("short read")
        out.write(piece)
        length -= len(piece)


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    edited, base, out_dir, pattern = sys.argv[1:5]
    rule = re.compile(pattern)
    selected, base_headers = plan(edited, base, rule)
    print(f"{len(selected)} tensor(s) will come from the base model", flush=True)
    os.makedirs(out_dir)
    taken = {"base": 0, "edited": 0}
    for name in sorted(os.listdir(edited)):
        source_path = os.path.join(edited, name)
        if not os.path.isfile(source_path):
            continue
        if not name.endswith(".safetensors"):
            shutil.copy2(source_path, os.path.join(out_dir, name))
            continue
        data_start, tensors = header(source_path)
        entries = sorted(((k, v) for k, v in tensors.items() if k != "__metadata__"),
                         key=lambda item: item[1]["data_offsets"][0])
        with open(source_path, "rb") as source, open(os.path.join(out_dir, name), "wb") as out:
            copy_range(source, 0, data_start, out)
            position = 0
            for tensor, info in entries:
                begin, end = info["data_offsets"]
                if begin > position:
                    copy_range(source, data_start + position, begin - position, out)
                if tensor in selected:
                    shard, (b_begin, _) = selected[tensor]
                    with open(os.path.join(base, shard), "rb") as base_file:
                        copy_range(base_file, base_headers[shard][0] + b_begin, end - begin, out)
                    taken["base"] += 1
                else:
                    copy_range(source, data_start + begin, end - begin, out)
                    taken["edited"] += 1
                position = end
            total = os.path.getsize(source_path) - data_start
            if total > position:
                copy_range(source, data_start + position, total - position, out)
        if os.path.getsize(os.path.join(out_dir, name)) != os.path.getsize(source_path):
            raise IOError(f"{name}: size differs from the edited model's")
        print(f"{name}: done", flush=True)
    print(f"tensors from base: {taken['base']}, from edited: {taken['edited']}")
    if taken["base"] != len(selected):
        sys.exit(f"wrote {taken['base']} tensor(s) from the base model, but {len(selected)} were selected")


if __name__ == "__main__":
    main()
