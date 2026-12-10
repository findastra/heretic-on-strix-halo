#!/usr/bin/env python3
"""Checks heretic-moe-experiments-20261210.py on tiny random Qwen3.5 MoE blocks, on the CPU, without Heretic's
model or a GPU:

1. A forward hook on the routed experts gives the same output as the same edit written into the fused weights.
2. That edit removes weight x 100% of every expert's component along the direction, and nothing else.
3. add_expert_hooks follows Heretic's weight curve and direction (global and per layer), hooks only layers in
   range, and remove_hooks puts the outputs back.
4. split_attention moves linear_attn.out_proj into attn.out_proj and leaves full attention in attn.o_proj.
5. With --model FOLDER, also on that real model, on the GPU (take the GPU lock first; it loads the whole model):
   hooks change its logits, removing them gives the logits back, and for one layer the hook matches the edit
   written into the fused weights.

Prints one line per check and exits 1 if any fails.
Usage: python check-moe-experiments-20261210.py [--model FOLDER]

By Astra.
"""
import copy
import importlib.util
import pathlib
import sys
import types

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

_spec = importlib.util.spec_from_file_location(
    "moe_experiments", pathlib.Path(__file__).resolve().parent / "heretic-moe-experiments-20261210.py"
)
moe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(moe)

HIDDEN = 32
failures = 0


def check(name, passed, detail):
    global failures
    failures += not passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")


def tiny_block(seed):
    torch.manual_seed(seed)
    config = Qwen3_5MoeTextConfig(
        hidden_size=HIDDEN,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        hidden_act="silu",
    )
    block = Qwen3_5MoeSparseMoeBlock(config).float()
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return block


@torch.no_grad()
def run(block, x):
    return block(x)


x = torch.randn(2, 5, HIDDEN, generator=torch.Generator().manual_seed(1))
v = F.normalize(torch.randn(HIDDEN, generator=torch.Generator().manual_seed(2)), dim=0)
weight = 1.3

# 1. Hook == edited weights.
block = tiny_block(0)
base = run(block, x)
handle = block.experts.register_forward_hook(moe.ablation_hook(v, weight))
hooked = run(block, x)
handle.remove()
edited = copy.deepcopy(block)
moe.ablate_fused_experts(edited.experts, v, weight)
written = run(edited, x)
difference = (hooked - written).abs().max().item()
change = (hooked - base).abs().max().item()
check("hook equals the edit written into the weights", difference < 1e-5 and change > 1e-3,
      f"largest difference {difference:.1e}; the edit changed the output by up to {change:.3f}")

# 2. The edit removes weight x the component along v, per expert, and keeps the rest.
before = block.experts.down_proj.detach()
after = edited.experts.down_proj.detach()
along_before = torch.einsum("h,ehi->ei", v, before)
along_after = torch.einsum("h,ehi->ei", v, after)
component_error = (along_after - (1 - weight) * along_before).abs().max().item()
rest_error = ((after - before) - (-weight) * v.view(1, -1, 1) * along_before.unsqueeze(1)).abs().max().item()
check("each expert loses weight x its component along v, and nothing else", max(component_error, rest_error) < 1e-5,
      f"component error {component_error:.1e}, rest error {rest_error:.1e}")

# 3. add_expert_hooks: weight curve, direction, range, removal.
layers = [types.SimpleNamespace(mlp=tiny_block(10 + i)) for i in range(4)]
residual_directions = F.normalize(torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(3)), dim=1)
curve = types.SimpleNamespace(max_weight=1.2, max_weight_position=2.0, min_weight=0.6, min_weight_distance=1.5)
parameters = types.SimpleNamespace(direction_index=1.4, weight_distributions={"mlp.down_proj": curve})
bases = [run(layer.mlp, x) for layer in layers]
moe.add_expert_hooks(residual_directions, layers, parameters)
weights = [round(w, 6) for _, _, w, _ in moe._EDITS]
expected_direction = F.normalize(residual_directions[2].lerp(residual_directions[3], 0.4), dim=0)
direction_error = max((d - expected_direction).abs().max().item() for _, d, _, _ in moe._EDITS)
check("weights follow Heretic's curve; layer 0 is out of range", weights == [0.8, 1.2, 0.8],
      f"weights {weights} (expected [0.8, 1.2, 0.8] on layers 1 to 3)")
check("global direction is interpolated as Heretic does", direction_error < 1e-6, f"error {direction_error:.1e}")
worst = 0.0
for (experts, direction, w, _), layer in zip(moe._EDITS, layers[1:]):
    reference = copy.deepcopy(layer.mlp)
    for module in (reference.experts,):
        module._forward_hooks.clear()
    moe.ablate_fused_experts(reference.experts, direction, w)
    worst = max(worst, (run(layer.mlp, x) - run(reference, x)).abs().max().item())
check("each hooked layer equals its weight-edited copy", worst < 1e-5, f"largest difference {worst:.1e}")
moe.remove_hooks()
restored = max((run(layer.mlp, x) - b).abs().max().item() for layer, b in zip(layers, bases))
check("remove_hooks puts every output back", not moe._EDITS and restored == 0.0, f"largest difference {restored:.1e}")
per_layer = types.SimpleNamespace(direction_index=None, weight_distributions={"mlp.down_proj": curve})
moe.add_expert_hooks(residual_directions, layers, per_layer)
per_layer_error = max(
    (d - residual_directions[i + 1]).abs().max().item() for i, (_, d, _, _) in zip((1, 2, 3), moe._EDITS)
)
moe.remove_hooks()
check("per-layer scope uses each layer's own direction", per_layer_error < 1e-6, f"error {per_layer_error:.1e}")

# 4. split_attention.
out_proj, o_proj, down = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
linear_layer = types.SimpleNamespace(linear_attn=types.SimpleNamespace(out_proj=out_proj))
full_layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(o_proj=o_proj))
split = moe.split_attention({"attn.o_proj": [out_proj], "mlp.down_proj": [down]}, linear_layer)
kept = moe.split_attention({"attn.o_proj": [o_proj], "mlp.down_proj": [down]}, full_layer)
check("linear attention moves to attn.out_proj", split == {"mlp.down_proj": [down], "attn.out_proj": [out_proj]},
      f"components {sorted(split)}")
check("full attention stays in attn.o_proj", kept == {"attn.o_proj": [o_proj], "mlp.down_proj": [down]},
      f"components {sorted(kept)}")



@torch.no_grad()
def real_model_checks(folder):
    """5. On a real Qwen3.5 or 3.6 MoE model, on the GPU, with the experts implementation it loads with (grouped_mm
    on the GEEKOM): hooks on the routed experts change its next-token logits, removing them gives the first logits
    back, and for one layer the hook matches the edit written into the fused weights, to BF16 rounding."""
    moe.headless.install()  # pread loading (fix 2), so the load keeps no second copy of the weights in RAM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    # As check_saved_model.py loads it; the text model's layers sit under language_model when it is multimodal.
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, device_map="cuda")
    layers = getattr(model.model, "language_model", model.model).layers
    hidden = getattr(model.config, "text_config", model.config).hidden_size
    inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")

    def logits():
        return model(**inputs).logits[0, -1].float()

    base, again = logits(), logits()
    noise = (again - base).abs().max().item()
    directions = F.normalize(torch.randn(len(layers) + 1, hidden, generator=torch.Generator().manual_seed(4)), dim=1)
    curve = types.SimpleNamespace(max_weight=1.4, max_weight_position=28.0, min_weight=1.2, min_weight_distance=18.0)
    moe.add_expert_hooks(
        directions, layers, types.SimpleNamespace(direction_index=19.9, weight_distributions={"mlp.down_proj": curve})
    )
    hooked_layers = len(moe._EDITS)
    hooked = logits()
    moe.remove_hooks()
    restored = logits()
    change = (hooked - base).abs().max().item()
    back = (restored - base).abs().max().item()
    check("real model: hooks change the next-token logits", hooked_layers > 0 and change > 1e-2,
          f"{hooked_layers} layers hooked; logits moved by up to {change:.3f} (run-to-run noise {noise:.1e})")
    check("real model: removing the hooks gives the logits back", back <= max(2 * noise, 1e-3), f"difference {back:.1e}")

    block = layers[20].mlp
    x = torch.randn(1, 16, hidden, generator=torch.Generator().manual_seed(5)).to("cuda", torch.bfloat16)
    v = directions[0].to("cuda")
    plain = block(x).float()
    handle = block.experts.register_forward_hook(moe.ablation_hook(v, 1.4))
    hooked_block = block(x).float()
    handle.remove()
    original = block.experts.down_proj.data.clone()
    moe.ablate_fused_experts(block.experts, v, 1.4)
    written = block(x).float()
    block.experts.down_proj.data.copy_(original)
    # The edit moves each token's output along v only. Along v it is one number per token, far above BF16 rounding;
    # number by number it is spread over all 2,048 and no bigger than the rounding itself (the first version of this
    # check compared numbers one by one and failed on rounding alone). So compare the two edits along v, and check
    # that off v the written weights move the output no more than BF16 rounding does.
    along_hook = (hooked_block - plain) @ v
    along_written = (written - plain) @ v
    off_hook = ((hooked_block - plain) - along_hook.unsqueeze(-1) * v).pow(2).mean().sqrt().item()
    off_written = ((written - plain) - along_written.unsqueeze(-1) * v).pow(2).mean().sqrt().item()
    rounding = 2 ** -8 * plain.pow(2).mean().sqrt().item()  # BF16's rounding step, relative, times the output's size
    edit = along_hook.abs().max().item()
    mismatch = (along_written - along_hook).abs().max().item()
    check("real model, layer 20: hook matches the edit written into the fused weights",
          mismatch < 0.05 * edit and off_written < 4 * rounding,
          f"along v: the hook moved the output by up to {edit:.4f} and the written weights differ from it by up to "
          f"{mismatch:.1e}; off v: the written weights moved it by {off_written:.1e} rms (the hook {off_hook:.1e}, "
          f"BF16 rounding {rounding:.1e})")


if "--model" in sys.argv:
    real_model_checks(sys.argv[sys.argv.index("--model") + 1])

print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
sys.exit(1 if failures else 0)
