#!/usr/bin/env python3
"""Run Heretic headless (heretic_headless.py and its six fixes) with two changes for Qwen3.5 and 3.6 MoE models,
which make Heretic 2.1.0 edit these models the way Heretic 1.2 did.

Comparing llmfan46's Heretic 1.2 copy of Qwen3.6-35B-A3B with the stock weights (2026-12-10) showed both: its edit
reaches all 256 routed experts in 30 of the 40 layers, and the out-projections of linear attention (GatedDeltaNet)
and of full attention follow two different weight curves.

A. Routed experts. Heretic 2.1.0 finds MoE experts by iterating layer.mlp.experts. Qwen3.5 and 3.6 store their
   routed experts fused, one [experts, hidden, intermediate] down_proj tensor per layer, which can't be iterated,
   so Heretic 2.1.0 edits only their shared expert. Here the routed experts get the weight of the layer's
   mlp.down_proj component and the same direction v, as plain directional ablation of every expert e:
       W_e' = W_e - weight * v (v^T W_e)
   During a trial this is a forward hook on the layer's experts module,
       out' = out - weight * v (v^T out),
   which is the same edit: every expert gets the same projection, and the layer adds the experts' outputs up after
   weighting them, so the projection can be applied once to the sum. The hook needs no LoRA adapter and no copy of
   the weights. When Heretic merges a trial to save it, the edit goes into the fused tensor itself and the hooks
   come off. Row normalization (MPOA's magnitude preservation) is not applied to the routed experts.

B. Split attention. The GatedDeltaNet layers' linear_attn.out_proj get a component of their own, attn.out_proj,
   with its own weight curve, as in Heretic 1.2; attn.o_proj keeps the full-attention layers' self_attn.o_proj.
   Heretic 2.1.0 puts both in attn.o_proj. The optimizer then has four more parameters: attn.out_proj's
   max_weight, max_weight_position, min_weight and min_weight_distance.

Both apply to the abliteration modifier only. Use this same script for a run and for saving any of its trials:
a trial's parameters need both changes in place (attn.out_proj is one of its components).

Usage: python heretic-moe-experiments-20261210.py [heretic arguments...]   (from the folder holding config.toml)

By Astra.
"""
import importlib.util
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "heretic_headless", pathlib.Path(__file__).resolve().parent / "heretic_headless.py"
)
headless = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(headless)

_INSTALLED = False
# The routed-expert edits of the trial applied now: (experts module, direction, weight, hook handle).
_EDITS = []


def layer_weight(distribution, layer_index):
    """Heretic 2.1.0's weight curve (modifiers/abliteration.py), or None where it leaves the layer alone."""
    distance = abs(layer_index - distribution.max_weight_position)
    if distance > distribution.min_weight_distance:
        return None
    weight = distribution.max_weight + (distance / distribution.min_weight_distance) * (
        distribution.min_weight - distribution.max_weight
    )
    return None if weight == 0 else weight


def fused_experts(layer):
    """The layer's fused routed experts (a module whose down_proj is a 3D parameter), or None."""
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    down = getattr(experts, "down_proj", None)
    if isinstance(experts, torch.nn.Module) and isinstance(down, torch.nn.Parameter) and down.dim() == 3:
        return experts
    return None


def ablation_hook(direction, weight):
    """A forward hook that removes weight * (the output's component along direction) from a module's output."""

    def hook(module, args, output):
        if not isinstance(output, torch.Tensor):
            return None
        out = output.float()
        out = out - weight * (out @ direction).unsqueeze(-1) * direction
        return out.to(output.dtype)

    return hook


@torch.no_grad()
def ablate_fused_experts(experts, direction, weight, chunk=16):
    """W_e' = W_e - weight * v (v^T W_e) for every expert e, in float32, stored back in the tensor's own dtype."""
    down = experts.down_proj
    v = direction.to(device=down.device, dtype=torch.float32)
    for start in range(0, down.shape[0], chunk):
        block = down.data[start : start + chunk].float()
        block -= weight * v.view(1, -1, 1) * torch.einsum("h,ehi->ei", v, block).unsqueeze(1)
        down.data[start : start + chunk] = block.to(down.dtype)


def remove_hooks():
    while _EDITS:
        _EDITS.pop()[3].remove()


def add_expert_hooks(residual_directions, layers, parameters):
    """Hooks the fused routed experts of `layers` for one trial (change A). residual_directions is the
    abliteration modifier's own (the first one belongs to the embeddings), parameters the trial's."""
    remove_hooks()
    distribution = parameters.weight_distributions.get("mlp.down_proj")
    if distribution is None:
        return
    if parameters.direction_index is None:
        global_direction = None
    else:
        # As in Heretic's modify_model: shifted by 1 for the embeddings, then interpolated.
        fraction, index = math.modf(parameters.direction_index + 1)
        global_direction = F.normalize(
            residual_directions[int(index)].lerp(residual_directions[int(index) + 1], fraction), p=2, dim=0
        )
    for layer_index, layer in enumerate(layers):
        experts = fused_experts(layer)
        weight = None if experts is None else layer_weight(distribution, layer_index)
        if weight is None:
            continue
        direction = residual_directions[layer_index + 1] if global_direction is None else global_direction
        direction = direction.to(device=experts.down_proj.device, dtype=torch.float32)
        handle = experts.register_forward_hook(ablation_hook(direction, weight))
        _EDITS.append((experts, direction, weight, handle))


def split_attention(modules, layer):
    """Moves the layer's linear_attn.out_proj from attn.o_proj to its own component, attn.out_proj (change B)."""
    out_proj = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
    shared = modules.get("attn.o_proj", [])
    if out_proj is None or not any(module is out_proj for module in shared):
        return modules
    rest = [module for module in shared if module is not out_proj]
    if rest:
        modules["attn.o_proj"] = rest
    else:
        del modules["attn.o_proj"]
    modules.setdefault("attn.out_proj", []).append(out_proj)
    return modules


def install():
    """Apply heretic_headless.py's fixes, then changes A and B. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    headless.install()
    from heretic.model import Model
    from heretic.modifiers.abliteration import Abliteration

    original_get_layer_modules = Model.get_layer_modules

    def get_layer_modules(self, layer_index):
        return split_attention(original_get_layer_modules(self, layer_index), self.get_layers()[layer_index])

    Model.get_layer_modules = get_layer_modules

    original_modify_model = Abliteration.modify_model

    def modify_model(self, ctx, parameters):
        remove_hooks()
        original_modify_model(self, ctx, parameters)
        add_expert_hooks(self.residual_directions, ctx.get_model().get_layers(), parameters)
        if _EDITS:
            headless._note_once(f"routed experts edited in {len(_EDITS)} layers (forward hooks until merged)")

    Abliteration.modify_model = modify_model

    original_reset_model = Abliteration.reset_model

    def reset_model(self, ctx):
        remove_hooks()
        return original_reset_model(self, ctx)

    Abliteration.reset_model = reset_model

    original_get_merged_model = Model.get_merged_model

    def get_merged_model(self):
        quantization = self.settings.quantization
        if _EDITS and str(getattr(quantization, "value", quantization)).lower() != "none":
            # The quantized path merges into a fresh copy of the model, which these edits would miss.
            raise RuntimeError("the routed-expert edits need quantization = \"none\" to be saved")
        merged = original_get_merged_model(self)
        for experts, direction, weight, _ in _EDITS:
            ablate_fused_experts(experts, direction, weight)
        if _EDITS:
            headless._note_once(f"routed-expert edits written into the weights of {len(_EDITS)} layers")
        remove_hooks()
        return merged

    Model.get_merged_model = get_merged_model
    headless._note_once("MoE experiments on: routed experts edited, linear attention split out as attn.out_proj")
    _INSTALLED = True


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
