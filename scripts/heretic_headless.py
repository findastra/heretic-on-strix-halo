"""Run Heretic headless (from a script, or over SSH with output to a log), with two fixes.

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

Usage: python heretic_headless.py [heretic arguments...]   (run from the folder holding config.toml)
"""
import importlib
import sys

import questionary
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


for _name in ("select", "rawselect", "checkbox", "text", "path", "password", "confirm", "autocomplete"):
    setattr(questionary, _name, _stub)


def _safe_open_pread(filename, framework, device="cpu", *, backend="mmap"):
    """safetensors.safe_open, with CPU reads through pread(2) instead of mmap (fix 2 above)."""
    if backend == "mmap" and str(device) == "cpu":
        backend = "pread"
    return _safe_open(filename, framework, device=device, backend=backend)


# transformers' loaders hold safe_open as a module attribute, so it is swapped there.
for _module in ("transformers.modeling_utils", "transformers.modeling_layers"):
    importlib.import_module(_module).safe_open = _safe_open_pread

from heretic.main import main  # noqa: E402  (import after patching on purpose)

sys.exit(main())
