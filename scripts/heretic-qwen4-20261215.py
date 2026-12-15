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

Which house runner it starts: QWEN4_PORT_RUNNER=moe (the default, heretic-moe-experiments-20261210.py) or thinking
(heretic-thinking-block-20261210.py, which also needs its fixed-trials file).

Usage: python heretic-qwen4-20261215.py [heretic arguments...]   (from the folder holding config.toml)

By Astra.
"""
import functools
import importlib.util
import json
import os
import pathlib
import sys

RUNNERS = {"moe": "heretic-moe-experiments-20261210.py", "thinking": "heretic-thinking-block-20261210.py"}
COMPAT_FOLDER = "tokenizer-compat"

_HERE = pathlib.Path(__file__).resolve().parent
_INSTALLED = False
_RUNNER = None


def load_runner(choice=None):
    """The house runner named by QWEN4_PORT_RUNNER (or choice), loaded but not installed yet."""
    choice = choice or os.environ.get("QWEN4_PORT_RUNNER", "moe")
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


def install():
    """Changes E to G, then the chosen house runner's own changes. Safe to call more than once. Returns the runner."""
    global _INSTALLED, _RUNNER
    if _INSTALLED:
        return _RUNNER
    choice, runner = load_runner()
    headless = runner.headless
    keep_grouped_mm_on_gfx1151(headless)  # before the runner's install calls fix 3
    use_compat_tokenizer_and_skip_custom_processor(headless)
    runner.install()
    headless._note_once(f"Qwen4 port on (runner: {RUNNERS[choice]})")
    _INSTALLED, _RUNNER = True, runner
    return runner


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
