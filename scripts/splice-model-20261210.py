"""Builds a test copy of an edited model in which chosen tensors come back from the base model, byte for byte.

Usage: python -I splice-model-20261210.py EDITED_DIR BASE_DIR OUT_DIR FROM_BASE_REGEX

OUT_DIR (new) gets the edited model's own files and safetensors layout (same headers, same shard names), and each
tensor's bytes come from the base model when its name matches FROM_BASE_REGEX (re.search), else from the edited
model. Tensors are streamed in 64 MiB pieces, so memory stays small. Names in the edited model's vision tower
(model.language_model.visual.*) map to the base's model.visual.*. Every taken tensor must have the same dtype,
shape and byte length in both. Reads both models, writes only OUT_DIR.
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


def copy_range(source, start, length, out):
    source.seek(start)
    while length:
        piece = source.read(min(PIECE, length))
        if not piece:
            raise IOError("short read")
        out.write(piece)
        length -= len(piece)


def main():
    edited, base, out_dir, pattern = sys.argv[1:5]
    rule = re.compile(pattern)
    os.makedirs(out_dir)
    with open(os.path.join(base, "model.safetensors.index.json"), encoding="utf-8") as f:
        base_map = json.load(f)["weight_map"]
    base_headers = {}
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
                base_name = tensor.replace("model.language_model.visual.", "model.visual.")
                if rule.search(tensor) and base_name in base_map:
                    shard = base_map[base_name]
                    if shard not in base_headers:
                        base_headers[shard] = header(os.path.join(base, shard))
                    base_start, base_tensors = base_headers[shard]
                    other = base_tensors[base_name]
                    b_begin, b_end = other["data_offsets"]
                    if other["dtype"] != info["dtype"] or other["shape"] != info["shape"] or b_end - b_begin != end - begin:
                        raise ValueError(f"{tensor}: base and edited tensors differ in dtype, shape or size")
                    with open(os.path.join(base, shard), "rb") as base_file:
                        copy_range(base_file, base_start + b_begin, end - begin, out)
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


if __name__ == "__main__":
    main()
