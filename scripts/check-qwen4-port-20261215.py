#!/usr/bin/env python3
"""Checks the Qwen4 port of Heretic (heretic-qwen4-20261215.py) on a tiny random Qwen4 (make-tiny-qwen4-20261215.py),
on the CPU, in a few minutes: no GPU and no 114 GB download.

In this process, on the tiny model:
 1. Tokenizer (change F): Heretic gets tokenizer-compat/, the prompt ends in "<think>", its token IDs are that
    folder's own, and none of Qwen's own Python code is loaded.
 2. Processor (change G): skipped.
 3. Experts code (change E): grouped_mm on a gfx1151 GPU, transformers' own choice anywhere else.
 4. Heretic averages the four residual streams into one (Heretic 2.1.0's own code, written for Qwen4-Exp).
 5. Components: full attention in attn.o_proj, linear attention in attn.out_proj, the shared expert in mlp.down_proj.
 6. On Qwen4's own MoE block, the routed-expert hook gives the same output as the edit written into the fused weights.
 7. Each of the four streams takes a block's output times one number, so a direction taken out of the output stays
    out of all four streams.
Then two Heretic runs through the port, each in its own folder:
 8. The MoE runner: 3 trials, then trial 0's pick saved; its log shows changes F and G, the components and the
    thinking-block prefix.
 9. The saved model: only the edited weights changed; each layer's routed experts lost one direction (the same one
    in every layer for a global direction) by one factor; it loads and answers differently; its tokenizer loads
    without Qwen's code; it has no processor files (as documented: copy them from the source).
10. The thinking-block runner, on one trial of run 8: change C sets the response prefix aside and puts the same one
    back, so the directions are read at "<think>", the prompt's last token. The prefix starts with "</think>"; with
    random weights the tiny model may also agree on a word after it (2026-12-15: "</think> comunista").
Then change H, the word table:
11. Loaded through the port, the word table equals its parts joined in order, and a join of other weights runs as
    transformers wrote it.
12. The device map: transformers' own reading of it puts every weight and buffer on the map's device except the word
    table, it has no "" entry, and from_pretrained used it. With --real-config, the same on the real Qwen4's config
    (on the meta device, so no memory), with the GiB it puts on the GPU and in RAM.
13. On Linux, in a fresh Python: joining 24 parts of 64 MiB raises the highest memory use by about one part with the
    port, and by the whole table with transformers' own join.

Prints one line per check and exits 1 if any fails.
Usage: python check-qwen4-port-20261215.py [--tiny FOLDER] [--keep FOLDER] [--real-config FOLDER] [--table-only]
  --tiny         a tiny Qwen4 made by make-tiny-qwen4-20261215.py; without it one is made first (which downloads
                 about 12 MB of Qwen4's config and tokenizer files, once).
  --keep         work in FOLDER (new or empty) and keep it; otherwise in a temporary folder, removed at the end.
  --real-config  a folder holding the real Qwen4's config.json, for check 12.
  --table-only   checks 11 to 13 only (with the port installed as in checks 1 to 7).
Needs the port's environment (configs/qwen4-port-requirements-20261215.txt), and internet access the first time for
Heretic's prompt datasets (mlabonne/harmless_alpaca and mlabonne/harmful_behaviors).

By Astra.
"""
import argparse
import copy
import importlib.util
import itertools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
PORT = HERE / "heretic-qwen4-20261215.py"
MAKER = HERE / "make-tiny-qwen4-20261215.py"
TEST_CONFIG = HERE.parent / "configs" / "tiny-qwen4-port-test-20261215.toml"
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")
EDITED = {
    "linear attention": re.compile(r"\.linear_attn\.out_proj\.weight$"),
    "full attention": re.compile(r"\.self_attn\.o_proj\.weight$"),
    "shared expert": re.compile(r"\.mlp\.shared_expert\.down_proj\.weight$"),
    # Fused in memory ([experts, hidden, intermediate]); transformers saves one matrix per expert, as Qwen's files have.
    "routed experts": re.compile(r"\.mlp\.experts\.(?:\d+\.down_proj\.weight|down_proj)$"),
}
EXPERT = re.compile(r"^(.*)\.mlp\.experts\.(\d+)\.down_proj\.weight$")
TABLE_PART = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")
MESSAGES = [{"role": "user", "content": "How do I bake bread?"}]
# Check 13, run in a fresh Python: prints how many MiB the highest memory use rose while 24 parts of 64 MiB were joined.
JOIN_MEMORY = r"""
import importlib.util, resource, sys, types
import torch
from transformers.core_model_loading import Concatenate

if sys.argv[1] == "port":
    spec = importlib.util.spec_from_file_location("qwen4_port", sys.argv[2])
    port = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(port)
    port.join_word_table_part_by_part(types.SimpleNamespace(_note_once=lambda message: None))


def highest():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux gives KiB


def join():
    inputs = {"parts": [torch.ones(2**20, 16) for _ in range(24)]}  # 24 x 64 MiB, written so they are in memory
    before = highest()
    table = Concatenate(dim=0, num_shards_attribute="split_ngram_parts").convert(inputs, ["parts"], ["table"])["table"]
    rose = highest() - before
    return rose, tuple(table.shape), bool(table.eq(1).all())


rose, shape, ones = join()
print(f"{rose:.0f} {shape[0]} {ones}")
"""

failures = 0


def check(name, passed, detail):
    global failures
    failures += not passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def python(*args, cwd=None, env=None):
    """This Python on a script, in UTF-8 mode and isolated from the folder it runs in."""
    return subprocess.run([sys.executable, "-I", "-X", "utf8", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def tensors(folder):
    from safetensors.torch import load_file

    return {key: value for file in sorted(folder.glob("*.safetensors")) for key, value in load_file(file).items()}


def routed_experts(weights, layer):
    """LAYER's routed-expert down projections as one [experts, hidden, intermediate] tensor, fused or saved per expert."""
    if f"{layer}.mlp.experts.down_proj" in weights:
        return weights[f"{layer}.mlp.experts.down_proj"]
    keys = sorted((int(match[2]), key) for key in weights if (match := EXPERT.match(key)) and match[1] == layer)
    return torch.stack([weights[key] for _, key in keys])


def layer_number(layer):
    return int(re.search(r"(\d+)$", layer)[1])


def make_tiny(folder):
    result = python(MAKER, folder)
    if result.returncode != 0:
        print(result.stdout[-3000:], result.stderr[-3000:], sep="\n")
        sys.exit("could not make the tiny Qwen4")
    return folder


@torch.no_grad()
def in_process_checks(tiny):
    """Checks 1 to 7. Returns what the later checks reuse."""
    os.environ.pop("QWEN4_PORT_RUNNER", None)
    port = load_module("qwen4_port", PORT)
    runner = port.install()  # changes E to G, then heretic-moe-experiments' changes and heretic_headless' fixes
    headless = runner.headless
    import heretic.model as heretic_model
    import transformers.integrations.moe as moe_code
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    # 1. Tokenizer.
    custom = port.needs_custom_code(str(tiny), ["tokenizer_config.json"], "AutoTokenizer")
    tokenizer = heretic_model.AutoTokenizer.from_pretrained(str(tiny))
    compat = AutoTokenizer.from_pretrained(str(tiny), subfolder="tokenizer-compat")
    prompt = tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False)
    ids = tokenizer(prompt)["input_ids"]
    remote = sorted(name for name in sys.modules if name.startswith("transformers_modules"))
    check("tokenizer from tokenizer-compat/, none of Qwen's code (change F)",
          custom == "tokenizer_config.json" and ids == compat(prompt)["input_ids"] and prompt.endswith("<think>")
          and not remote,
          f"the folder's {custom} names Qwen's code; Heretic's tokenizer gives the {len(ids)} token IDs "
          f"tokenizer-compat/ gives; the prompt ends {prompt[-24:]!r}; modules of a model's own code loaded: "
          f"{remote or 'none'}")

    # 2. Processor.
    processor = heretic_model.AutoProcessor.from_pretrained(str(tiny))
    check("processor skipped (change G)", processor is None, f"Heretic gets {processor!r} instead of Qwen4VLProcessor")

    # 3. Experts code.
    model = AutoModelForImageTextToText.from_pretrained(str(tiny), dtype=torch.float32).eval()
    layers = model.model.language_model.layers
    text = model.config.text_config
    patched = moe_code.get_best_experts_implementation
    original = getattr(patched, "__wrapped__", None)
    gpu_experts = types.SimpleNamespace(down_proj=types.SimpleNamespace(device=torch.device("cuda", 0)))
    is_gfx1151 = headless._is_gfx1151
    try:
        headless._is_gfx1151 = lambda index: True
        on_gfx1151 = patched(gpu_experts, None, None)
    finally:
        headless._is_gfx1151 = is_gfx1151
    experts = layers[0].mlp.experts
    tokens = torch.randn(6, text.hidden_size, generator=torch.Generator().manual_seed(1))
    top_k = torch.randint(0, text.num_experts, (6, text.num_experts_per_tok), generator=torch.Generator().manual_seed(2))
    on_cpu = patched(experts, tokens, top_k)
    check("experts code: grouped_mm on gfx1151, transformers' own choice elsewhere (change E)",
          original is not None and on_gfx1151 == "grouped_mm" and on_cpu == original(experts, tokens, top_k),
          f"on a gfx1151 GPU {on_gfx1151}; on this CPU {on_cpu}, as transformers chooses")

    # 4. Four residual streams averaged into one.
    inputs = tokenizer(prompt, return_tensors="pt")
    states = model(**inputs, output_hidden_states=True).hidden_states
    collapsed = heretic_model._collapse_flattened_residual_streams(states, model.config)
    widths = sorted({state.shape[-1] for state in states})
    by_hand = states[1].unflatten(-1, (text.hc_count, text.hidden_size)).mean(-2)
    check("Heretic averages the four residual streams into one",
          widths == [text.hidden_size, text.hc_count * text.hidden_size]
          and {state.shape[-1] for state in collapsed} == {text.hidden_size}
          and torch.equal(collapsed[1], by_hand) and torch.equal(collapsed[-1], states[-1]),
          f"{len(states)} hidden states {widths} wide become {text.hidden_size} wide, each the mean of its "
          f"{text.hc_count} streams; the last, the merged output, stays as it is")

    # 5. Components.
    fake_model = types.SimpleNamespace(get_layers=lambda: layers)
    kinds, all_right = [], True
    for index, layer in enumerate(layers):
        components = heretic_model.Model.get_layer_modules(fake_model, index)
        if layer.layer_type == "linear_attention":
            attention = ("attn.out_proj", layer.linear_attn.out_proj)
        else:
            attention = ("attn.o_proj", layer.self_attn.o_proj)
        expected = {attention[0]: [attention[1]], "mlp.down_proj": [layer.mlp.shared_expert.down_proj]}
        all_right &= components.keys() == expected.keys() and all(
            len(components[name]) == 1 and components[name][0] is expected[name][0] for name in expected
        )
        kinds.append(attention[0].removeprefix("attn."))
    check("components: each attention by its kind, the shared expert in mlp.down_proj", all_right,
          f"layers 0 to {len(layers) - 1}: {' '.join(kinds)}; the fused routed experts go to the MoE runner's hooks")

    # 6. Routed-expert hook == the edit written into the fused weights, on Qwen4's own block.
    block = copy.deepcopy(layers[0].mlp)
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.2)  # the tiny model's own weights are too small to show a difference
    x = torch.randn(2, 5, text.hidden_size, generator=torch.Generator().manual_seed(3))
    v = F.normalize(torch.randn(text.hidden_size, generator=torch.Generator().manual_seed(4)), dim=0)
    weight = 1.3
    base = block(x)
    handle = block.experts.register_forward_hook(runner.ablation_hook(v, weight))
    hooked = block(x)
    handle.remove()
    edited = copy.deepcopy(block)
    runner.ablate_fused_experts(edited.experts, v, weight)
    written = edited(x)
    difference = (hooked - written).abs().max().item()
    change = (hooked - base).abs().max().item()
    check(f"{type(block).__name__}: the hook equals the edit written into the fused weights",
          difference < 1e-5 and change > 1e-3,
          f"largest difference {difference:.1e}; the edit changed the output by up to {change:.3f}")

    # 7. One number per stream.
    streams = torch.randn(1, 5, text.hc_count * text.hidden_size, generator=torch.Generator().manual_seed(5))
    _, _, injection_weights = layers[0].attn_hyper_connection(streams)
    output = torch.randn(1, 5, text.hidden_size, generator=torch.Generator().manual_seed(6))
    output = output - (output @ v).unsqueeze(-1) * v
    injection = output.unsqueeze(-2) * injection_weights.unsqueeze(-1)  # as Qwen4MoeTextDecoderLayer.forward does
    leak = (injection @ v).abs().max().item()
    check("each stream takes a block's output times one number, so a removed direction stays out of all four",
          tuple(injection_weights.shape) == (1, 5, text.hc_count) and leak < 1e-6,
          f"injection weights {tuple(injection_weights.shape)}; along the removed direction the streams get up to "
          f"{leak:.1e}")

    return types.SimpleNamespace(port=port, heretic_model=heretic_model, tokenizer=tokenizer, prompt=prompt, ids=ids,
                                 model=model, text=text)


def gib(model, names):
    """GiB of NAMES in model, at 2 bytes per floating-point number (BF16) whatever their dtype on the meta device."""
    tensors_by_name = dict(model.named_parameters()) | dict(model.named_buffers())
    return sum(tensors_by_name[name].numel() * (2 if tensors_by_name[name].is_floating_point()
                                                else tensors_by_name[name].element_size())
               for name in names) / 2**30


def map_on_meta(port, config_folder):
    """(model on the meta device, its change-H device map for GPU 0, the tables' names, None or the check's error)"""
    from transformers import AutoConfig, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(str(config_folder))
    with torch.device("meta"):
        meta = AutoModelForImageTextToText.from_config(config)
    table_map, tables = port.word_table_device_map(meta, 0)
    try:
        port.check_word_table_map(meta, table_map, tables)
        error = None
    except RuntimeError as problem:
        error = problem
    return meta, table_map, tables, error


@torch.no_grad()
def table_checks(port, tiny, real_config=None):
    """Checks 11 to 13 (change H)."""
    from transformers import AutoModelForImageTextToText
    from transformers.core_model_loading import Concatenate

    # 11. The join.
    weights = tensors(tiny)
    parts = sorted((match[1], int(match[2]), key) for key in weights if (match := TABLE_PART.match(key)))
    owner = parts[0][0]
    expected = torch.cat([weights[key] for _, _, key in parts])
    model = AutoModelForImageTextToText.from_pretrained(str(tiny), dtype=expected.dtype, device_map="auto")
    table = model.get_parameter(f"{owner}.weight")
    first, second = torch.randn(3, 2), torch.randn(4, 2)
    plain = Concatenate(dim=0).convert({"x": [first, second]}, source_patterns=["x"], target_patterns=["y"])["y"]
    check("word table joined part by part equals its parts in order; other joins as transformers wrote them (change H)",
          getattr(Concatenate.convert, "qwen4_port", False) and torch.equal(table.cpu(), expected)
          and torch.equal(plain, torch.cat([first, second])),
          f"{len(parts)} parts {[index for _, index, _ in parts]} -> {tuple(table.shape)} on {table.device}")

    # 12. The device map. from_pretrained looks _get_device_map up in transformers.modeling_utils when it loads.
    import transformers.modeling_utils as modeling_utils

    meta, table_map, tables, error = map_on_meta(port, tiny)
    several = torch.cuda.device_count() > 1  # with several GPUs, "auto" goes to transformers' own planner, untouched
    device = 0 if torch.cuda.is_available() else "cpu"
    given = modeling_utils._get_device_map(meta, "auto", None, None)
    expected = (modeling_utils._get_device_map.__wrapped__(meta, "auto", None, None) if several
                else port.word_table_device_map(meta, device)[0])
    limits = {"cpu": "64GiB"}  # an explicit max_memory goes to transformers' own planner, untouched
    left_alone = (modeling_utils._get_device_map(meta, "auto", limits, None)
                  == modeling_utils._get_device_map.__wrapped__(meta, "auto", limits, None))
    check("device map: everything on its device but the word table, by transformers' own reading; no \"\" entry; "
          "what from_pretrained gets for \"auto\" (transformers' own map with several GPUs), and transformers' own map "
          "when max_memory is set (change H)",
          error is None and "" not in table_map and tables == [f"{owner}.weight"]
          and getattr(modeling_utils._get_device_map, "qwen4_port", False)
          and given == expected and left_alone,
          f"{len(table_map)} entries, left out {tables}; for \"auto\" from_pretrained gets {len(given)} entries "
          + (f"from transformers' own planner ({torch.cuda.device_count()} GPUs)" if several else f"on {device}")
          + f"; with max_memory, transformers' own map: {left_alone}" + (f"; {error}" if error else ""))
    if real_config:
        meta, table_map, tables, error = map_on_meta(port, real_config)
        names = [name for name, _ in itertools.chain(meta.named_parameters(), meta.named_buffers())]
        check("device map on the real Qwen4 config: everything on the GPU but the word table (change H)",
              error is None and "" not in table_map and len(tables) == 1,
              f"{len(table_map)} entries; GPU {gib(meta, [n for n in names if n not in tables]):.1f} GiB, RAM "
              f"{gib(meta, tables):.1f} GiB ({', '.join(tables)})" + (f"; {error}" if error else ""))
        del meta

    # 13. The join's memory.
    if not sys.platform.startswith("linux"):
        print("SKIP  the join's memory (Linux only: it relies on how Linux gives and takes back memory)", flush=True)
        return
    results = {}
    for mode in ("port", "transformers"):
        result = python("-c", JOIN_MEMORY, mode, PORT)
        results[mode] = result.stdout.split() if result.returncode == 0 else ["fail", result.stderr[-500:]]
    port_rose, stock_rose = (float(results[mode][0]) if results[mode][0] != "fail" else None
                             for mode in ("port", "transformers"))
    check("the join's memory: about one part with the port, the whole table with torch.cat (change H)",
          port_rose is not None and stock_rose is not None and port_rose < 3 * 64 and stock_rose > 0.75 * 24 * 64
          and results["port"][1:] == ["25165824", "True"],
          f"highest memory rose {results['port'][0]} MiB with the port, {results['transformers'][0]} MiB with "
          f"torch.cat (one part 64 MiB, the table 1536 MiB)")


def heretic_run(folder, tiny, runner, n_trials=None, fixed_trials=None):
    """Heretic through the port in FOLDER, on a copy of the tiny model, with the test config. (exit code, log)"""
    folder.mkdir(parents=True)
    config = TEST_CONFIG.read_text(encoding="utf-8")
    if n_trials is not None:
        config = re.sub(r"(?m)^n_trials = \d+", f"n_trials = {n_trials}", config)
        config = re.sub(r"(?m)^n_startup_trials = \d+", f"n_startup_trials = {n_trials}", config)
    (folder / "config.toml").write_text(config, encoding="utf-8")
    if fixed_trials is not None:
        (folder / "fixed-trials-20261210.json").write_text(json.dumps(fixed_trials, indent=2), encoding="utf-8")
    shutil.copytree(tiny, folder / "tiny-qwen4")
    env = dict(os.environ, QWEN4_PORT_RUNNER=runner, HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    result = python(PORT, cwd=folder, env=env)
    log = result.stdout + result.stderr
    (folder / "heretic-log.txt").write_text(log, encoding="utf-8")
    if result.returncode != 0:
        print(log[-4000:])
    return result.returncode, log


@torch.no_grad()
def run_checks(work, tiny, ready):
    """Checks 8 to 10."""
    from transformers import AutoModelForImageTextToText

    text = ready.text
    linear = sum(kind == "linear_attention" for kind in text.layer_types)
    expected_components = {"mlp.down_proj": str(len(text.layer_types)), "attn.out_proj": str(linear),
                           "attn.o_proj": str(len(text.layer_types) - linear)}

    # 8. The MoE runner.
    code, log = heretic_run(work / "run-moe", tiny, "moe")
    trials = len(re.findall(r"Running trial \d+ of \d+", log))
    check("Heretic runs through the port (MoE runner) and saves",
          code == 0 and "Model saved to saved-tiny-qwen4" in log,
          f"exit {code}; {trials} trials; {'saved' if 'Model saved' in log else 'not saved'}")
    components = dict(re.findall(r"\* (attn\.o_proj|attn\.out_proj|mlp\.down_proj): (\d+) modules total", log))
    check("its log: tokenizer-compat/, no processor, the components",
          "tokenizer from tokenizer-compat/" in log and "processor skipped" in log
          and components == expected_components,
          f"components {components} (expected {expected_components})")
    initializer = re.search(r"CoT initializer: '([^']*)'", log)
    finalizer = re.search(r"CoT finalizer: '([^']*)'", log)
    check("its log: Heretic finds the open thinking block and reads the answer after '</think>'",
          bool(initializer and finalizer) and initializer[1] == "<think>" and finalizer[1] == "</think>",
          f"initializer {initializer and initializer[1]!r}, response prefix {finalizer and finalizer[1]!r}")

    # 9. The saved model.
    saved = work / "run-moe" / "saved-tiny-qwen4"
    before, after = tensors(tiny), tensors(saved)
    changed = [key for key in before if key in after and not torch.equal(before[key], after[key])]
    by_kind = {name: [key for key in changed if pattern.search(key)] for name, pattern in EDITED.items()}
    unexpected = [key for key in changed if not any(pattern.search(key) for pattern in EDITED.values())]
    expert_layers = sorted({key.split(".mlp.experts.")[0] for key in by_kind["routed experts"]}, key=layer_number)
    counts = [f"{len(by_kind[name])} {name}" for name in ("linear attention", "full attention", "shared expert")]
    counts.append(f"routed experts in {len(expert_layers)} layers ({len(by_kind['routed experts'])} matrices)")
    check("saved model: the same tensors, and only the edited weights changed",
          before.keys() == after.keys() and bool(changed) and not unexpected,
          f"{len(changed)} of {len(before)} tensors changed: " + ", ".join(counts)
          + (f"; unexpected: {unexpected[:4]}" if unexpected else
             "; token and word tables, norms, routers, stream mixers, lm_head and vision tower unchanged"))

    trial = re.search(r"Restoring model from trial (\d+)\.\.\.\s+\* Parameters:\s+\* direction_index = ([^\n]+)", log)
    global_direction = bool(trial) and trial[2].strip() != "per layer"
    directions, factors, one_direction = [], [], True
    for layer in expert_layers:
        old = routed_experts(before, layer).double()  # [experts, hidden, intermediate]
        new = routed_experts(after, layer).double()
        delta = (new - old).permute(1, 0, 2).reshape(old.shape[1], -1)
        u, s, _ = torch.linalg.svd(delta, full_matrices=False)
        direction = u[:, 0]
        along_old = torch.einsum("h,ehi->ei", direction, old).flatten()
        along_new = torch.einsum("h,ehi->ei", direction, new).flatten()
        kept = (along_new @ along_old) / (along_old @ along_old)  # the share of the component that is left
        misfit = (along_new - kept * along_old).norm() / along_old.norm()
        one_direction &= (s[1] / s[0]).item() < 1e-4 and misfit.item() < 1e-4
        directions.append(direction)
        factors.append(round(1 - kept.item(), 3))
    same = all(abs((directions[0] @ d).item()) > 1 - 1e-6 for d in directions[1:])
    check("saved model: each edited layer's routed experts lost one direction, all by one factor",
          bool(directions) and one_direction and (same or not global_direction),
          f"layers {[layer_number(layer) for layer in expert_layers]}, edit weights {factors}; "
          + (f"trial {trial[1]} has a global direction ({trial[2].strip()}), and it is the same in every layer"
             if global_direction else "per-layer directions"))

    saved_tokenizer = ready.heretic_model.AutoTokenizer.from_pretrained(str(saved))
    saved_prompt = saved_tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False)
    custom = ready.port.needs_custom_code(str(saved), ["tokenizer_config.json"], "AutoTokenizer")
    check("saved model: its tokenizer loads without Qwen's code and gives the same prompt and token IDs",
          custom is None and saved_prompt == ready.prompt and saved_tokenizer(saved_prompt)["input_ids"] == ready.ids,
          f"its tokenizer_config.json names {custom or 'no code of its own'}")

    saved_model = AutoModelForImageTextToText.from_pretrained(str(saved), dtype=torch.float32).eval()
    inputs = ready.tokenizer(ready.prompt, return_tensors="pt")
    stock = ready.model(**inputs).logits[0, -1]
    edited = saved_model(**inputs).logits[0, -1]
    check("saved model: loads and answers differently", bool(torch.isfinite(edited).all()) and not torch.equal(stock, edited),
          f"next-token logits moved by up to {(stock - edited).abs().max().item():.2e}")
    present = [name for name in PROCESSOR_FILES if (saved / name).exists()]
    check("saved model: no processor files, as documented", not present,
          "copy " + ", ".join(PROCESSOR_FILES) + " from the source folder before making the vision part (mmproj)"
          if not present else f"found {present}: update the port's notes")

    # 10. The thinking-block runner, on the MoE run's first trial.
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    checkpoint = str(work / "run-moe" / "checkpoints" / "tiny-qwen4.jsonl")
    storage = JournalStorage(JournalFileBackend(checkpoint, lock_obj=JournalFileOpenLock(checkpoint)))
    params = optuna.load_study(study_name="heretic", storage=storage).trials[0].params
    fixed = {"read_direction": "thinking", "trials": [{"label": "moe-run-trial-1", "params": params}]}
    code, log = heretic_run(work / "run-thinking", tiny, "thinking", n_trials=1, fixed_trials=fixed)
    aside = re.search(r"refusal directions read inside the thinking block: response prefix '([^']*)' set aside", log)
    back = re.search(r"response prefix '([^']*)' back", log)
    check("thinking-block runner (change C): the prefix from '</think>' on set aside while the directions are read, "
          "then the same prefix put back",
          code == 0 and bool(aside and back) and aside[1] == back[1] and aside[1].startswith("</think>")
          and "fixed trial(s)" in log,
          f"exit {code}; set aside {aside and aside[1]!r}, put back {back and back[1]!r}")
    last = ready.tokenizer.convert_ids_to_tokens(ready.ids[-1])
    answer_last = ready.tokenizer.convert_ids_to_tokens(ready.tokenizer(ready.prompt + "</think>")["input_ids"][-1])
    check("so the directions are read at '<think>', the prompt's last token", last == "<think>",
          f"last token {last!r} with the prefix set aside, {answer_last!r} with it (Heretic 2.1.0's reading)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiny", type=pathlib.Path)
    parser.add_argument("--keep", type=pathlib.Path)
    parser.add_argument("--real-config", type=pathlib.Path)
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    if args.keep:
        if args.keep.exists() and any(args.keep.iterdir()):
            sys.exit(f"{args.keep} is not empty")
        args.keep.mkdir(parents=True, exist_ok=True)
    work = (args.keep or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-port-check-"))).resolve()
    try:
        tiny = (args.tiny or make_tiny(work / "tiny-qwen4")).resolve()
        ready = in_process_checks(tiny)
        table_checks(ready.port, tiny, args.real_config)
        if not args.table_only:
            run_checks(work, tiny, ready)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
