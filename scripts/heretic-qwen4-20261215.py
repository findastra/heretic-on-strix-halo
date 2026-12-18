#!/usr/bin/env python3
"""Run Heretic 2.1.0 with the house add-ons on Qwen4 (Qwen/Qwen4-35B-A3B), with the changes that Qwen4, and the newer
transformers it needs, call for. The house scripts stay exactly as they are: this file adjusts them only while it runs
them, and only where they no longer fit.

Qwen4 needs transformers 5.26 or newer. This port uses 5.27.1, which also fixes offloading Qwen4 to the CPU
(transformers #51715). Those versions need huggingface-hub 2.4 or newer, while Heretic 2.1.0 asks for ~=1.33, so
Heretic is installed with --no-deps and its other requirements unchanged (configs/qwen4-port-requirements-20261215.txt).
Heretic uses huggingface-hub only for model and dataset information, model cards and uploads.

E. The experts code on gfx1151 (heretic_headless.py's fix 3, redone). transformers 5.24 switched MoE models from
   grouped_mm to batched_mm while generating (GenerationMixin._optimize_model_for_decode), and fix 3 skipped that
   switch on gfx1151, where batched_mm made each generated token 2.6 to 5.5 times slower. transformers 5.27.1 has no
   such switch: its "auto" experts code picks batched_mm or grouped_mm on every call from a latency estimate
   (transformers.integrations.moe.get_best_experts_implementation). So on a gfx1151 GPU that choice is always
   grouped_mm here, as fix 3 made it; on other devices the estimate decides. Where transformers still has
   _optimize_model_for_decode, fix 3 runs as written.

F. Qwen4's tokenizer. Qwen4's top-level tokenizer_config.json names Qwen's own Python tokenizer (tokenization_qwen4.py,
   through tiktoken) in its auto_map, which transformers runs only with trust_remote_code. The repo also ships
   tokenizer-compat/, a plain Hugging Face tokenizer with a Jinja chat template, the one llama.cpp uses, so a run that
   reads its prompts through it sees the tokens Wisp's chat would see. Where a model's tokenizer needs custom code and
   a tokenizer-compat/ folder is there, Heretic gets that one, and Qwen's code is never run. Qwen's notes
   (README-tokenizer.md) say the rendered text matches its own tokenizer's, and show the token IDs differing where a
   control token such as <think> is written inside a message's own text.

G. Qwen4's processor. Its processor configs name Qwen's own Python processor (processing_qwen4.py) as well. Heretic
   loads the processor of a model with a vision tower only to save it next to a merged model, so it is skipped: a
   saved folder gets the weights (vision tower included) and the tokenizer, but no processor configs. Copy those from
   the source folder before making the vision part (mmproj) of a GGUF.

H. Qwen4's word table (the n-gram embedding of layer 1's PLE, 38 GiB in BF16) stays in RAM, and is joined part by part.
   Its checkpoint holds it in 128 parts, and transformers joins them on the CPU with torch.cat, which holds every part
   and the whole table at once (twice 38 GiB). Here the table is made empty first, and each part is copied into it and
   let go, so the join needs the table plus one part: Linux gives a new table its memory only as it is written, and a
   part's memory back as soon as it is let go. Other joins run as transformers wrote them.
   Heretic's "auto" device map can't place the model: transformers' planner keeps room for the biggest layer, layer 1
   holds the table, and what doesn't fit is offloaded, which Heretic refuses. So the device map lists every module,
   buffer and weight on one device except the word table: transformers leaves an unlisted weight in RAM, and with one
   device in the map nothing is offloaded. Qwen4's code looks words up on the table's own device and moves the result
   to the GPU (modeling_qwen4_moe.py says the table "may be skipped from device_map completely"). The device is the
   one Heretic's map names: one device, or the GPU for "auto", "balanced" and "sequential" on a machine with one GPU
   (the CPU with none). A map naming several devices, a planned map on a machine with several GPUs, an explicit
   max_memory, or a quantized model is left to transformers. QWEN4_PORT_TABLE=auto turns change H off.

What carries over unchanged:
  - Qwen4's four residual streams. Its hidden states hold the four streams side by side (4 x 2048 features), and
    Heretic 2.1.0 already averages such flattened streams (model.py, _collapse_flattened_residual_streams, written
    for Qwen4-Exp, which has the same layout).
  - Its MoE layers, laid out like Qwen3.5's and 3.6's (fused routed experts, one shared expert), so
    heretic-moe-experiments-20261210.py's routed-expert edit and split attention apply as they are.
  - Its thinking block. Qwen4's template ends a prompt with "<think>", with no newline after it. Heretic finds it and
    uses "</think>" as the response prefix, and heretic-thinking-block-20261210.py's change C then reads the
    direction at the "<think>" token itself: the last token before the thinking starts, as the "\n" after "<think>"
    was on Qwen3.6.

Which house runner it starts: QWEN4_PORT_RUNNER=moe (the default, heretic-moe-experiments-20261210.py), thinking
(heretic-thinking-block-20261210.py, which also needs its fixed-trials file) or plain (heretic-plain-20261215.py:
heretic_headless.py's fixes only, for ARA and Heresiarch's ARA). Without the variable, the key qwen4_port_runner in the
folder's config.toml chooses (Heretic itself ignores the key), and without either, moe.

Usage: python heretic-qwen4-20261215.py [heretic arguments...]   (from the folder holding config.toml)

By Astra.
"""
import functools
import importlib.util
import itertools
import json
import os
import pathlib
import sys

RUNNERS = {"moe": "heretic-moe-experiments-20261210.py", "thinking": "heretic-thinking-block-20261210.py",
           "plain": "heretic-plain-20261215.py"}
COMPAT_FOLDER = "tokenizer-compat"
TABLE_SUFFIX = "ple_embedding.ngram_embedding.weight"  # Qwen4's word table (change H)
TABLE_PARTS = "split_ngram_parts"  # the config field naming its parts, as transformers' join reads it
PLANNED_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")
PROBE = "qwen4-port-probe"  # a stand-in device for checking a device map

_HERE = pathlib.Path(__file__).resolve().parent
_INSTALLED = False
_RUNNER = None


def config_runner(folder="."):
    """The runner the folder's config.toml names (its key qwen4_port_runner), or None."""
    import tomllib

    try:
        with open(os.path.join(folder, "config.toml"), "rb") as f:
            return tomllib.load(f).get("qwen4_port_runner")
    except FileNotFoundError:
        return None


def load_runner(choice=None):
    """The house runner named by choice, else QWEN4_PORT_RUNNER, else config.toml's qwen4_port_runner, else moe;
    loaded but not installed yet."""
    choice = choice or os.environ.get("QWEN4_PORT_RUNNER") or config_runner() or "moe"
    if choice not in RUNNERS:
        raise SystemExit(f"QWEN4_PORT_RUNNER must be one of {', '.join(RUNNERS)}, not {choice!r}")
    spec = importlib.util.spec_from_file_location(f"qwen4_port_runner_{choice}", _HERE / RUNNERS[choice])
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return choice, runner


def keep_grouped_mm_on_gfx1151(headless):
    """Change E: fix 3 for transformers without GenerationMixin._optimize_model_for_decode. Returns True if applied."""
    import torch
    from transformers.generation.utils import GenerationMixin

    if hasattr(GenerationMixin, "_optimize_model_for_decode"):
        return False  # fix 3 runs as written
    import transformers.integrations.moe as moe_code

    original = moe_code.get_best_experts_implementation

    @functools.wraps(original)  # transformers' own choice stays reachable as __wrapped__
    def get_best_experts_implementation(experts, hidden_states, top_k_index):
        device = experts.down_proj.device
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            if headless._is_gfx1151(index):
                headless._note_once("experts run with grouped_mm on gfx1151 (transformers' per-call choice skipped)")
                return "grouped_mm"
        return original(experts, hidden_states, top_k_index)

    moe_code.get_best_experts_implementation = get_best_experts_implementation
    headless._keep_grouped_mm_while_generating = lambda: headless._note_once(
        "fix 3 replaced by the Qwen4 port's change E (this transformers has no decode-time experts switch)"
    )
    return True


def _config_file(name, filename, revision=None, subfolder=""):
    from transformers.utils import cached_file

    return cached_file(
        name,
        filename,
        revision=revision,
        subfolder=subfolder,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
    )


def needs_custom_code(name, filenames, auto_class, revision=None):
    """The first of filenames whose auto_map names a class for auto_class (Python code shipped with the model)."""
    for filename in filenames:
        path = _config_file(name, filename, revision)
        if path and auto_class in (json.loads(pathlib.Path(path).read_text(encoding="utf-8")).get("auto_map") or {}):
            return filename
    return None


def use_compat_tokenizer_and_skip_custom_processor(headless):
    """Changes F and G: heretic.model gets its tokenizer from tokenizer-compat/ and no processor where both would need
    the model's own Python code."""
    import heretic.model as heretic_model
    from transformers import AutoProcessor, AutoTokenizer

    class CompatTokenizer:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            revision = kwargs.get("revision")
            custom = needs_custom_code(name, ["tokenizer_config.json"], "AutoTokenizer", revision)
            if custom is None:
                return AutoTokenizer.from_pretrained(name, *args, **kwargs)
            if not _config_file(name, "tokenizer_config.json", revision, subfolder=COMPAT_FOLDER):
                raise RuntimeError(f"{name}: {custom} needs the model's own code and there is no {COMPAT_FOLDER}/")
            kwargs.pop("trust_remote_code", None)
            headless._note_once(f"tokenizer from {COMPAT_FOLDER}/ ({custom} names the model's own code, never run here)")
            return AutoTokenizer.from_pretrained(name, *args, subfolder=COMPAT_FOLDER, trust_remote_code=False, **kwargs)

    class NoCustomProcessor:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            custom = needs_custom_code(
                name, ["processor_config.json", "preprocessor_config.json"], "AutoProcessor", kwargs.get("revision")
            )
            if custom is None:
                return AutoProcessor.from_pretrained(name, *args, **kwargs)
            headless._note_once(f"processor skipped ({custom} names the model's own code); a saved folder gets none")
            return None

    heretic_model.AutoTokenizer = CompatTokenizer
    heretic_model.AutoProcessor = NoCustomProcessor


def join_word_table_part_by_part(headless):
    """Change H, the join: Qwen4's word table is made empty, then each part is copied in and let go. Other joins run
    as transformers wrote them. Returns True if applied."""
    import torch
    from transformers import core_model_loading

    original = core_model_loading.Concatenate.convert
    if getattr(original, "qwen4_port", False):
        return False

    @functools.wraps(original)
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if self.num_shards_attribute != TABLE_PARTS:
            return original(self, input_dict, source_patterns, target_patterns, **kwargs)
        target = self.get_target_pattern(target_patterns)
        parts = []
        for source_pattern in source_patterns:  # in transformers' own order
            tensors = input_dict.pop(source_pattern, None)
            if isinstance(tensors, list):
                parts.extend(tensors)
                tensors.clear()  # so the parts list holds the only reference to each part
            elif tensors is not None:
                parts.append(tensors)
            del tensors
        first = parts[0] if parts else None
        dim = self.dim % first.dim() if first is not None and first.dim() else 0
        if first is None or first.dim() == 0 or not all(
            part.dtype == first.dtype and part.device == first.device and part.dim() == first.dim()
            and part.shape[:dim] == first.shape[:dim] and part.shape[dim + 1:] == first.shape[dim + 1:]
            for part in parts
        ):
            return {target: torch.cat(parts, dim=self.dim)}  # as transformers does it, errors included
        shape = list(first.shape)
        shape[dim] = sum(part.shape[dim] for part in parts)
        dtype, device, count = first.dtype, first.device, len(parts)
        del first
        with torch.no_grad():
            table = torch.empty(shape, dtype=dtype, device=device)
            parts.reverse()
            offset = 0
            while parts:
                part = parts.pop()
                table.narrow(dim, offset, part.shape[dim]).copy_(part)
                offset += part.shape[dim]
                del part
        headless._note_once(f"Qwen4's word table joined part by part ({count} parts, "
                            f"{table.numel() * table.element_size() / 2**30:.1f} GiB, change H)")
        return {target: table}

    convert.qwen4_port = True
    core_model_loading.Concatenate.convert = convert
    return True


def word_table_device_map(model, device):
    """Change H, the device map: every module, buffer and weight of model on device, except Qwen4's word tables, which
    are left out. Returns (device map, the tables' names), or None if model has no word table."""
    tables = sorted(name for name, _ in model.named_parameters() if name.endswith(TABLE_SUFFIX))
    if not tables:
        return None
    on_path = {""}  # the modules from the model down to each table
    for name in tables:
        modules = name.split(".")[:-1]
        on_path.update(".".join(modules[:depth]) for depth in range(1, len(modules) + 1))
    device_map = {}
    for prefix in sorted(on_path):
        module = model.get_submodule(prefix)
        dot = f"{prefix}." if prefix else ""
        for name, _ in itertools.chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False)):
            if dot + name not in tables:
                device_map[dot + name] = device
        for name, _ in module.named_children():
            if dot + name not in on_path:
                device_map[dot + name] = device
    return device_map, tables


def check_word_table_map(model, device_map, tables):
    """Raises unless transformers' own reading of device_map puts every weight and buffer of model on its device,
    except the tables, which it leaves in RAM."""
    from transformers.integrations.accelerate import expand_device_map

    names = sorted(set(model.state_dict()) | {name for name, _ in model.named_buffers()}
                   | {name for name, _ in model.named_parameters()})
    placed = expand_device_map(dict.fromkeys(device_map, PROBE), names)
    in_ram = sorted(name for name in names if placed[name] != PROBE)
    if in_ram != sorted(tables):
        raise RuntimeError(f"Qwen4 port: the device map leaves {in_ram[:5]} ({len(in_ram)}) in RAM, not just {tables}")


def single_device(device_map):
    """The one device a device map names: the GPU (or the CPU, with no GPU) for a planned map such as "auto" on a
    machine with at most one GPU, the device of a map with one device; None for a planned map on a machine with several
    GPUs, or a map naming several devices or the disk."""
    import torch

    if isinstance(device_map, str) and device_map in PLANNED_MAPS:
        if torch.cuda.device_count() > 1:
            return None
        return 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device_map, dict) and device_map:
        devices = set(device_map.values())
        if len(devices) == 1 and "disk" not in devices:
            return devices.pop()
    return None


def keep_word_table_in_ram(headless):
    """Change H, the placement: for a model with Qwen4's word table, transformers gets word_table_device_map instead of
    the device map it would work out, unless max_memory is set, the model is quantized, or single_device finds no one
    device. Returns True if applied."""
    import transformers.modeling_utils as modeling_utils

    original = modeling_utils._get_device_map
    if getattr(original, "qwen4_port", False):
        return False

    @functools.wraps(original)
    def _get_device_map(model, device_map, max_memory, hf_quantizer):
        device = None if max_memory or hf_quantizer is not None else single_device(device_map)
        made = word_table_device_map(model, device) if device is not None else None
        if made is None:
            return original(model, device_map, max_memory, hf_quantizer)
        table_map, tables = made
        check_word_table_map(model, table_map, tables)
        headless._note_once(f"Qwen4's word table stays in RAM ({', '.join(tables)}), everything else on {device} "
                            f"({len(table_map)} device map entries, change H)")
        return table_map

    _get_device_map.qwen4_port = True
    modeling_utils._get_device_map = _get_device_map
    return True


def install():
    """Changes E to H, then the chosen house runner's own changes. Safe to call more than once. Returns the runner."""
    global _INSTALLED, _RUNNER
    if _INSTALLED:
        return _RUNNER
    table = os.environ.get("QWEN4_PORT_TABLE", "ram")
    if table not in ("ram", "auto"):
        raise SystemExit(f"QWEN4_PORT_TABLE must be ram or auto, not {table!r}")
    choice, runner = load_runner()
    headless = runner.headless
    keep_grouped_mm_on_gfx1151(headless)  # before the runner's install calls fix 3
    use_compat_tokenizer_and_skip_custom_processor(headless)
    if table == "ram":
        join_word_table_part_by_part(headless)
        keep_word_table_in_ram(headless)
    runner.install()
    headless._note_once(f"Qwen4 port on (runner: {RUNNERS[choice]}, word table: {table})")
    _INSTALLED, _RUNNER = True, runner
    return runner


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
