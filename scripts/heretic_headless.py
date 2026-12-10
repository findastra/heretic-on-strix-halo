"""Run Heretic headless (from a script, or over SSH with output to a log), with six fixes.

1. No console needed. Heretic 2.1.0 builds its questionary menus even when config.toml presets the
   answer, and prompt_toolkit then raises NoConsoleScreenBufferError on Windows when stdout is not a
   console. This wrapper swaps the menu builders for stubs: preset answers pass straight through
   (Heretic never calls .ask() for them), and any question that is NOT preset fails with a clear
   message instead of hanging or crashing deep inside prompt_toolkit.

2. No second copy of the model in RAM (Linux). transformers 5.24.1 opens every checkpoint file with
   safetensors' "mmap" backend and keeps them all open for the whole load. With safetensors 0.8.0,
   each tensor read that way stays in RAM until its file closes, even after it has moved to the GPU.
   On Strix Halo the GPU's memory is that same RAM, so a 65 GiB model needs 130 GiB and the load runs
   out of memory (GEEKOM, 2026-12-09). The "pread" backend, which transformers already uses on Windows
   and Macs, frees each tensor once it is on the GPU. Measured on the GEEKOM with the expert tensors of
   10 layers of Qwen3.6-35B-A3B (10 GiB): mmap kept 10.4 GiB of RAM, pread 0.4 GiB.

3. Mixture-of-experts layers keep "grouped_mm" while generating (gfx1151). transformers runs the
   experts of a MoE model with "grouped_mm" (torch._grouped_mm), but while generating it switches to
   "batched_mm" (GenerationMixin._optimize_model_for_decode), which copies the chosen experts'
   weights once per token. On gfx1151 that switch makes each generated token 2.6 to 5.5 times
   slower. Qwen3.6-35B-A3B decode steps on the GEEKOM, batched_mm -> grouped_mm: batch 16
   583 -> 223 ms, batch 32 1062 -> 302 ms, batch 64 2006 -> 450 ms, batch 128 4080 -> 745 ms, with
   the same generated tokens. The wrapper skips the switch when the model is on a gfx1151 GPU and
   leaves it in place everywhere else.

4. Depthwise convolutions without MIOpen (ROCm). The linear-attention layers of Qwen3.5 and 3.6 run a
   4-tap depthwise convolution in every layer for every token, and causal-conv1d (the kernel
   transformers would rather use) is not installed. On gfx1151 MIOpen's fastest solver for it takes
   8.1 ms at batch 128 per decode step, PyTorch's own kernel 0.18 ms; over 30 layers that is about
   0.25 s per generated token. So on ROCm builds of PyTorch the wrapper turns MIOpen off
   (torch.backends.cudnn.enabled = False); PyTorch then uses its own kernels for convolutions.

5. A continued run takes the answers about what happens after the optimization from this
   invocation. When Heretic continues a run from its checkpoint, it replaces every setting with the
   one stored when the run began, including the answers to its own questions. So a finished run
   could not be reopened headless to save a chosen trial: trial_index came back unset and the trial
   menu asked again. On a continued run (not in reproduction mode), the wrapper puts back each answer
   in _RESUME_ANSWERS that this invocation sets (in config.toml, a HERETIC_ environment variable or
   on the command line): trial_index picks the trial to use (its position in the sorted Pareto
   front), model_action what is done with it, export_strategy how it is exported (merged weights or
   an adapter), and the two upload answers how it is uploaded. n_additional_trials is left out on
   purpose: it would run more optimization. Everything else still comes from the checkpoint, and the
   checkpoint keeps its own values for those answers, so they apply to this invocation only.

6. ARA can record the shared expert of Qwen3.5 and 3.6 MoE layers. Before its first trial, ARA
   records what goes into and comes out of every module it may change, at the last position of
   each prompt, from tensors shaped (prompt, position, feature). Qwen3.5 and 3.6 MoE layers hand
   their shared expert the tokens flattened to (token, feature), so ARA stopped with "IndexError:
   too many indices for tensor of dimension 2" (Qwen3.6-35B-A3B, GEEKOM, 2026-12-09). While Heretic
   records (and only then), the wrapper hands such a shared expert its tokens as (prompt, position,
   feature) and flattens what comes out again. The expert works token by token, so the maths is the
   same; on Qwen3.6-35B-A3B the recorded values were also bitwise equal to the flattened path's in
   all 40 layers (other kernels could round differently).

Importing this file changes nothing: install() applies the fixes, and running the file as a script
does that and then starts Heretic.

Usage: python heretic_headless.py [heretic arguments...]   (run from the folder holding config.toml)
"""
import contextlib
import functools
import importlib
import sys

import questionary
import torch
from safetensors import safe_open as _safe_open


class _NoConsoleQuestion:
    def __init__(self, message: str = "", *args, **kwargs):
        self.message = message

    def ask(self, *args, **kwargs):
        raise RuntimeError(
            f"Heretic asked {self.message!r}, but no console is attached. "
            "Preset the answer in config.toml and run again."
        )

    unsafe_ask = ask


def _stub(message: str = "", *args, **kwargs):
    return _NoConsoleQuestion(message)


def _safe_open_pread(filename, framework, device="cpu", *args, **kwargs):
    """safetensors.safe_open, with CPU reads through pread(2) instead of mmap (fix 2 above).
    A CPU call with the "mmap" backend (which transformers 5.24.1 passes explicitly on Linux) or with no
    backend reads through pread; any other backend or device, or extra positional arguments, pass through."""
    if not args and kwargs.get("backend", "mmap") == "mmap" and str(device) == "cpu":
        kwargs["backend"] = "pread"
    return _safe_open(filename, framework, device, *args, **kwargs)


@functools.cache
def _is_gfx1151(device_index: int) -> bool:
    return torch.version.hip is not None and torch.cuda.get_device_properties(device_index).gcnArchName.startswith("gfx1151")


_INSTALLED = False
_NOTED = set()


def _note_once(message: str):
    if message not in _NOTED:
        _NOTED.add(message)
        print(f"* heretic_headless: {message}", flush=True)


def _keep_grouped_mm_while_generating():
    """Fix 3: skip transformers' grouped_mm -> batched_mm switch for models on a gfx1151 GPU."""
    from transformers.generation.utils import GenerationMixin

    original = GenerationMixin._optimize_model_for_decode  # AttributeError if transformers renames it

    @contextlib.contextmanager
    def optimize_model_for_decode(self):
        device = self.device
        if device.type == "cuda" and _is_gfx1151(device.index if device.index is not None else torch.cuda.current_device()):
            _note_once("generating with the experts implementation the model was loaded with (no batched_mm switch)")
            yield
        else:
            with original(self):
                yield

    GenerationMixin._optimize_model_for_decode = optimize_model_for_decode


# Fix 5's answers: each only chooses what happens once the optimization is over.
_RESUME_ANSWERS = ("trial_index", "model_action", "export_strategy", "upload_repo_private", "upload_reproducibility_information")


def _keep_answers_on_resume():
    """Fix 5: on a continued run, the _RESUME_ANSWERS this invocation sets win over the stored ones,
    and the checkpoint keeps its own values for them."""
    import json

    import heretic.main
    from heretic.config import Settings
    from optuna.study import Study

    original = Settings.model_validate_init_only  # a classmethod, bound to Settings
    # This run's continued checkpoint: "answers" holds its own values of the answers this invocation
    # replaced; "study" is (storage, study id) of the study they belong to, bound at its first write.
    resumed = {}

    def model_validate_init_only(cls, values, current):
        resumed.clear()  # every validation starts afresh, even one that then fails
        settings = original(values, current)
        if current.reproduce is not None:  # reproduction mode (heretic/main.py), not a continued run
            return settings
        kept = {name: getattr(current, name) for name in _RESUME_ANSWERS if getattr(current, name) is not None}
        for name, value in kept.items():
            setattr(settings, name, value)
        if kept:
            resumed["answers"] = {name: values.get(name) for name in kept}
            _note_once("stored settings restored; answers kept from this invocation: " + ", ".join(sorted(kept)))
        return settings

    Settings.model_validate_init_only = classmethod(model_validate_init_only)

    original_set_user_attr = Study.set_user_attr

    def set_user_attr(self, key, value):
        if key == "settings" and "answers" in resumed:
            # Heretic writes the continued study's settings first, right after loading it.
            storage, study_id = resumed.setdefault("study", (self._storage, self._study_id))
            if storage is self._storage and study_id == self._study_id:
                value = json.dumps(json.loads(value) | resumed["answers"])  # the checkpoint keeps its own answers
        return original_set_user_attr(self, key, value)

    Study.set_user_attr = set_user_attr

    original_run = heretic.main.run  # main() calls run() by this module-level name

    def run(*args, **kwargs):
        resumed.clear()  # each Heretic run starts and ends with no continued checkpoint
        try:
            return original_run(*args, **kwargs)
        finally:
            resumed.clear()

    heretic.main.run = run


def _unflatten_tokens(block, expert, handles):
    """Hooks that hand `expert` its tokens as (prompt, position, feature) when `block` got them that
    way and flattened them to (token, feature) for the expert, and flatten the expert's output again.
    Each hook's handle goes into `handles` as soon as it is registered."""
    state = {}

    def remember_shape(module, args):
        hidden = args[0] if args else None
        state["leading"] = hidden.shape[:-1] if isinstance(hidden, torch.Tensor) and hidden.dim() == 3 else None

    def unflatten(module, args):
        leading, tokens = state.get("leading"), (args[0] if args else None)
        state["unflattened"] = (
            leading is not None
            and isinstance(tokens, torch.Tensor)
            and tokens.dim() == 2
            and tokens.shape[0] == leading.numel()
        )
        if state["unflattened"]:
            _note_once("recording module I/O: shared experts get (prompt, position, feature) tensors")
            return (tokens.reshape(*leading, tokens.shape[-1]), *args[1:])
        return None

    def flatten(module, args, output):
        if state.pop("unflattened", False):
            return output.reshape(-1, output.shape[-1])
        return None

    handles.append(block.register_forward_pre_hook(remember_shape))
    handles.append(expert.register_forward_pre_hook(unflatten))
    handles.append(expert.register_forward_hook(flatten))


def _shared_experts_get_prompts():
    """Fix 6: while Heretic records module I/O, shared experts get (prompt, position, feature) tensors."""
    from heretic.model import Model

    original = Model.get_module_io

    def get_module_io(self, prompts):
        handles = []
        try:
            for layer in self.get_layers():
                block = getattr(layer, "mlp", None)
                for name in ("shared_expert", "shared_experts"):  # the two names Heretic looks for
                    expert = getattr(block, name, None)
                    if isinstance(expert, torch.nn.Module):
                        _unflatten_tokens(block, expert, handles)
            return original(self, prompts)
        finally:
            for handle in handles:
                handle.remove()

    Model.get_module_io = get_module_io


def install():
    """Apply the six fixes. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    for name in ("select", "rawselect", "checkbox", "text", "path", "password", "confirm", "autocomplete"):
        setattr(questionary, name, _stub)
    # transformers' loaders hold safe_open as a module attribute, so it is swapped there.
    for module in ("transformers.modeling_utils", "transformers.modeling_layers"):
        importlib.import_module(module).safe_open = _safe_open_pread
    _keep_grouped_mm_while_generating()
    _keep_answers_on_resume()
    _shared_experts_get_prompts()
    if torch.version.hip is not None:
        torch.backends.cudnn.enabled = False
        _note_once("MIOpen off; convolutions use PyTorch's own kernels")
    _INSTALLED = True


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
