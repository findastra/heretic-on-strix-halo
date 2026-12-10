"""Run Heretic headless (from a script, or over SSH with output to a log), with three fixes.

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

3. Faster mixture-of-experts decoding (Strix Halo). transformers' default experts path ("grouped_mm")
   calls torch._grouped_mm, which is slow on gfx1151 for decode-sized batches. For 9 to 256 tokens
   this wrapper instead pads each expert's tokens into one (experts, capacity, hidden) block and runs
   the experts as two batched matrix multiplies; up to 8 tokens it uses transformers' "batched_mm",
   and above 256 (prompt prefills) the original "grouped_mm". The maths is the same; each result
   matched the per-expert loop within bf16 rounding (relative error 4e-3, the same as grouped_mm's).
   Measured on the GEEKOM, Qwen3.6-35B-A3B decode steps: batch 32 1250 -> 848 ms, batch 100
   3511 -> 1382 ms (28.5 -> 72.4 tokens/s). Heretic's own code and the saved weights are unchanged.

Usage: python heretic_headless.py [heretic arguments...]   (run from the folder holding config.toml)
"""
import importlib
import sys

import questionary
import torch
from safetensors import safe_open as _safe_open
from transformers.integrations import moe as _moe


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


_GROUPED_MM_EXPERTS = _moe.grouped_mm_experts_forward
_BATCHED_MM_EXPERTS = _moe.batched_mm_experts_forward
_PATHS_SEEN = set()


def _padded_bmm_experts(self, hidden_states, top_k_index, top_k_weights):
    """All experts as two batched matrix multiplies over a zero-padded (experts, capacity, hidden) block."""
    num_tokens, hidden_dim = hidden_states.shape
    num_experts = self.gate_up_proj.shape[0]
    device = hidden_states.device
    expert_ids = top_k_index.reshape(-1)
    weights = top_k_weights.reshape(-1)
    valid = expert_ids < num_experts  # some routers mark a dropped slot with num_experts
    weights = torch.where(valid, weights, torch.zeros_like(weights))
    expert_ids = expert_ids.clamp(max=num_experts - 1)
    token_ids = torch.arange(num_tokens, device=device).repeat_interleave(top_k_index.size(-1))
    expert_sorted, order = torch.sort(expert_ids, stable=True)
    counts = torch.bincount(expert_ids, minlength=num_experts)
    capacity = int(counts.max())  # the one GPU-to-CPU wait per layer
    slot = torch.arange(expert_ids.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[expert_sorted]
    token_sorted = token_ids[order]
    block = hidden_states.new_zeros(num_experts, capacity, hidden_dim)
    block[expert_sorted, slot] = hidden_states[token_sorted]
    gate_up = torch.bmm(block, self.gate_up_proj.transpose(1, 2))  # (experts, capacity, 2 * intermediate)
    out = torch.bmm(self._apply_gate(gate_up), self.down_proj.transpose(1, 2))  # (experts, capacity, hidden)
    contributions = out[expert_sorted, slot] * weights[order, None].to(out.dtype)
    final = torch.zeros_like(hidden_states)
    final.index_add_(0, token_sorted, contributions.to(final.dtype))
    return final


def _strix_halo_experts(self, hidden_states, top_k_index, top_k_weights):
    """Fix 3: pick the fastest experts path on gfx1151 by the number of tokens."""
    tokens = hidden_states.shape[0]
    plain_layout = (
        getattr(self, "is_concatenated", True)
        and getattr(self, "has_gate", True)
        and not getattr(self, "is_transposed", False)
        and not getattr(self, "has_bias", False)
        and not getattr(self, "has_post_expert_norm", False)
    )
    if not plain_layout or tokens > 256:
        path, forward = "grouped_mm", _GROUPED_MM_EXPERTS
    elif tokens <= 8:
        path, forward = "batched_mm", _BATCHED_MM_EXPERTS
    else:
        path, forward = "padded bmm", _padded_bmm_experts
    if path not in _PATHS_SEEN:
        _PATHS_SEEN.add(path)
        print(f"* heretic_headless: experts via {path} (first used for {tokens} tokens)", flush=True)
    return forward(self, hidden_states, top_k_index, top_k_weights)


# transformers picks "grouped_mm" by default for every experts module, so that entry is the one replaced.
_moe.ALL_EXPERTS_FUNCTIONS["grouped_mm"] = _strix_halo_experts

from heretic.main import main  # noqa: E402  (import after patching on purpose)

if __name__ == "__main__":
    sys.exit(main())
