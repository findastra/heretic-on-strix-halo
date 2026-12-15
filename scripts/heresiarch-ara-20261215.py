"""Heresiarch's ARA (v0.1): a Heretic 2.1.0 modifier plugin, Heretic's Arbitrary-Rank Ablation with three changes to
how each fit is done and what is built from it.

Heretic's ARA (heretic/modifiers/ara.py, by Philipp Emanuel Weidmann and contributors, AGPL-3.0-or-later) edits each
output matrix in a range of layers with a small learned change, a LoRA (W + B A, rank 50). It fits each matrix on
its own: the matrix's outputs for harmless prompts should stay as they were, and its outputs for harmful prompts should
move toward the harmless ones' (and away from where they were). The search tunes six numbers: the layer range, the
weights of those two aims, how far to overshoot, and how many neighbours to pull toward. Heresiarch keeps that idea,
the six numbers and their ranges, and changes three things:

1. The model it builds is the model it fitted. ARA's fit puts each output row back to its original length
   (preserve_row_magnitudes, the norm preservation of MPOA), but only inside its objective: the adapter it leaves in
   the model is the plain W + B A, so the model Heretic then scores is not the one the fit chose. (Heretic's MPOA does
   apply its row lengths, through a low-rank fit of the whole change.) Here each edited matrix's output is multiplied
   by those same row factors: a forward hook during a trial, folded into the weights when a trial is merged to be
   saved. The model scored is exactly the one fitted. The factors are noted per trial.
2. A stop rule that works at any scale. ARA's L-BFGS keeps PyTorch's default tolerances, which are absolute: it takes
   no step at all when the largest gradient is at most 1e-7 or the gradient's squared length is below 1e-9, and it
   stops early once the loss changes by less than 1e-9, however big the loss is. With a small steer weight (the search
   goes down to 1e-4) the loss and its gradient start that small, so the matrix stays unedited or barely moves
   (darrellbest's Qwen4 card, 2026-12, reports about half the matrices left unedited). Here each fit divides its loss
   by the loss it starts from, so the same tolerances become relative ones. The objective's minimum doesn't move; the
   optimizer's path changes a little too: its first trial step is sized from the divided gradient, and its absolute
   threshold for keeping curvature information (1e-10) applies to the divided loss. Each trial notes how many matrices
   Heretic's own rule would have left unedited.
3. A second fitting pass on the edited model's inputs (experimental). ARA fits every matrix on the inputs it gets in
   the stock model, recorded once before the search. Once the earlier layers are edited, a later matrix gets other
   inputs, so its fit no longer holds exactly. Here, after the first pass, the inputs to every edited matrix are
   recorded again in the edited model (one more pass of the same prompts), and every matrix is fitted again from where
   it is, on those inputs, against the same targets (the stock model's outputs). This is one correction step, not a
   converged fit: the inputs are recorded once, at the start of the pass, so as the earlier matrices change during it
   the later matrices' inputs go stale again (each pass is one sweep of a Jacobi iteration). Whether it helps is
   measured on the finished model, on prompts the fit never saw, not on the inputs it was fitted on: on the tiny test
   model one pass lowered the KL divergence on such prompts at the smallest steer weight tried and raised it at the two
   larger ones, and further passes raised it at all three (reports/heresiarch-v01-20261215.md). refit_passes sets how
   many passes run (1 by default); each trial notes how the harmless prompts' error moved on the inputs each pass
   recorded.
Everything else is ARA's: the prompts (400 harmless, 400 harmful), rank 50, 5 L-BFGS steps of up to 20 iterations,
the seeded start of A, and the objective (ara.ara_loss).

In config.toml (the plugin path is from the job's folder; the run wrappers put a "kit" link to the repo copy there):
  modifiers = [{ plugin = "kit/scripts/heresiarch-ara-20261215.py:HeresiarchARA" }]
  [modifier.HeresiarchARA]   # ARA's settings, plus the ones below
Saving a trial needs export_strategy = "merge" and an unquantized model (the row factors go into the merged
weights; an adapter alone would lose them). With fits_file set, each fit's notes are added to that file as a JSON
line, with its source: a trial of the search, or a chosen trial restored after it.

By Astra.
"""
import datetime
import json
import math
import os
import sys
from typing import cast

import torch
import torch.linalg as LA
from pydantic import Field, NonNegativeInt
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import ExportStrategy, QuantizationMethod
from heretic.modifier import Context
from heretic.modifiers import ara
from heretic.utils import print

VERSION = "heresiarch-ara v0.1"
# torch.optim.LBFGS's defaults, which Heretic's ARA keeps. Its first step is skipped when the largest gradient is at
# most TOLERANCE_GRAD, or when the gradient's squared length is below TOLERANCE_CHANGE (its first direction is minus
# the gradient, and it stops when the slope along it is above -TOLERANCE_CHANGE).
TOLERANCE_GRAD, TOLERANCE_CHANGE = 1e-7, 1e-9


class Settings(ara.Settings):
    apply_row_magnitudes: bool = Field(
        default=True,
        description="Multiply each edited matrix's output rows by the factors its fit used (change 1). Off: as ARA.")
    relative_stop: bool = Field(
        default=True, description="Divide each fit's loss by its starting value (change 2). Off: as ARA.")
    refit_passes: NonNegativeInt = Field(
        default=1, description="Fitting passes after the first, each on the edited model's own inputs (change 3).")
    fits_file: str | None = Field(
        default=None, description="A JSON-lines file to which each trial's fit notes are added.")


def fit_source():
    """What the fit is for, read from the callers' frames: a trial of the search (heretic.main's objective holds it),
    a chosen trial being restored after the search (its reset_trial_model sees it), or something else."""
    frame = sys._getframe(1)
    while frame is not None:
        kind = {"objective": "trial", "reset_trial_model": "restore"}.get(frame.f_code.co_name)
        trial = frame.f_locals.get("trial") if kind else None
        if trial is not None:
            index = trial.user_attrs.get("index") if hasattr(trial, "user_attrs") else None
            return {"kind": kind, "trial": index}
        frame = frame.f_back
    return {"kind": "other"}


def float_weight(module):
    """The base weight of a LoRA-wrapped module in float32 (dequantized as ARA does for 4-bit)."""
    import bitsandbytes.functional as BNB_F

    weight = cast(Tensor, module.base_layer.weight)
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is None:
        return weight.to(torch.float32)
    return BNB_F.dequantize_4bit(weight.data, quant_state).to(torch.float32)


class RowFactors:
    """Multiplies a module's output rows by fixed factors (change 1): out' = (out - bias) x s + bias."""

    def __init__(self, module, factors, bias):
        self.module, self.bias = module, bias
        self.set(factors)
        self.handle = module.register_forward_hook(self.hook)

    def set(self, factors):
        self.factors, self._cast = factors, {}

    def hook(self, module, args, output):
        cast_ = self._cast.get(output.dtype)
        if cast_ is None:
            cast_ = self._cast[output.dtype] = (self.factors.to(output.dtype),
                                                None if self.bias is None else self.bias.to(output.dtype))
        factors, bias = cast_
        if bias is None:
            return output * factors
        return (output - bias) * factors + bias

    def remove(self):
        self.handle.remove()


class HeresiarchARA(ara.ARA):
    """Heretic's ARA with the three changes in the module's description."""

    settings: Settings

    @property
    def parameters_class(self):
        # Heretic reads it from the class's generic base (Modifier[Parameters]); a subclass of ARA has none of its own.
        return ara.Parameters

    @property
    def modifier_name(self) -> str:
        return "Heresiarch ARA v0.1"

    def init(self, ctx: Context) -> None:
        settings, heretic = self.settings, self.heretic_settings
        if settings.apply_row_magnitudes and settings.preserve_row_magnitudes:
            if heretic.export_strategy == ExportStrategy.ADAPTER:
                raise ValueError("Heresiarch's row factors need export_strategy = \"merge\": an adapter would lose them")
            if heretic.quantization != QuantizationMethod.NONE:
                raise ValueError("Heresiarch's row factors need quantization = \"none\": the quantized merge reloads "
                                 "the model and would miss them")
        super().init(ctx)  # ARA's: the prompts, the stock model's module I/O, then the LoRA adapters
        self.good_prompts = ctx.load_prompts(settings.good_prompts)
        self.bad_prompts = ctx.load_prompts(settings.bad_prompts)
        self.row_factors = {}  # id(LoRA-wrapped module) -> RowFactors
        model = ctx.get_model()
        get_merged_model = model.get_merged_model

        def merged_with_row_factors():
            factors = [(entry.module.base_layer, entry.factors) for entry in self.row_factors.values()]
            self._remove_row_factors()
            merged = get_merged_model()  # unquantized: merges in place, so each base layer now holds W + B A
            with torch.no_grad():
                for base, rows in factors:
                    weight = base.weight
                    weight.copy_((weight.to(torch.float32) * rows.to(weight.device)[:, None]).to(weight.dtype))
            if factors:
                print(f"* Heresiarch: row factors written into the merged weights of {len(factors)} matrices")
            return merged

        model.get_merged_model = merged_with_row_factors

    def _remove_row_factors(self):
        for entry in self.row_factors.values():
            entry.remove()
        self.row_factors = {}

    def reset_model(self, ctx: Context) -> None:
        self._remove_row_factors()
        super().reset_model(ctx)

    def _places(self, model, parameters):
        """(layer, component, index, module) of every matrix the trial edits, in ARA's order."""
        return [(layer, component, index, module)
                for layer in range(parameters.start_layer_index, parameters.end_layer_index)
                for component, modules in model.get_layer_modules(layer).items()
                for index, module in enumerate(modules)]

    def _fit(self, module, good, bad, targets, parameters, start_A):
        """Fits one module's LoRA (A, B) to ARA's objective on the given inputs, from start_A (None: from where it is).
        good and bad are the inputs (prompt, feature); targets the stock model's (good outputs, bad outputs).
        Returns the fit's notes and the row factors of the fitted matrix."""
        settings = self.settings
        lora_A = cast(Tensor, module.lora_A["default"].weight)
        lora_B = cast(Tensor, module.lora_B["default"].weight)
        device = lora_A.device
        W_base = float_weight(module)
        W_row_norms = LA.vector_norm(W_base, dim=1).detach()
        if start_A is not None:
            with torch.no_grad():
                lora_A.copy_(start_A)
        good_input, bad_input = good.float().to(device), bad.float().to(device)
        good_output, bad_output = targets[0].float().to(device), targets[1].float().to(device)
        good_product, bad_product = good_input @ W_base.T, bad_input @ W_base.T
        bias = module.base_layer.bias
        bias = None if bias is None else bias.detach().float().to(device)

        def outputs(A, B):
            new_good = good_product + (good_input @ A.T) @ B.T
            new_bad = bad_product + (bad_input @ A.T) @ B.T
            if settings.preserve_row_magnitudes:
                scale = W_row_norms / LA.vector_norm(W_base + B @ A, dim=1)
                new_good, new_bad = new_good * scale, new_bad * scale
            if bias is not None:
                new_good, new_bad = new_good + bias, new_bad + bias
            return new_good, new_bad

        def objective(A, B):
            return ara.ara_loss(good_output, bad_output, *outputs(A, B), parameters)

        def harmless_error(A, B):
            return ((outputs(A, B)[0] - good_output) ** 2).mean().item()

        # Heretic's own stop rule at the start (TOLERANCE_GRAD, TOLERANCE_CHANGE). Heretic runs modifiers without
        # gradients; L-BFGS turns them on for its own evaluations, and so does this one.
        lora_A.grad = lora_B.grad = None
        with torch.enable_grad():
            start_loss = objective(lora_A, lora_B)
            start_loss.backward()
        gradient = torch.cat([lora_A.grad.flatten(), lora_B.grad.flatten()])
        start_gradient = gradient.abs().max().item()
        heretic_would_stop = start_gradient <= TOLERANCE_GRAD or gradient.dot(gradient).item() < TOLERANCE_CHANGE
        start_loss = start_loss.item()
        lora_A.grad = lora_B.grad = None
        del gradient
        divide = start_loss if settings.relative_stop and math.isfinite(start_loss) and start_loss > 0 else 1.0
        with torch.no_grad():
            start_error = harmless_error(lora_A, lora_B)
            start_B = lora_B.detach().clone()

        optimizer = LBFGS([lora_A, lora_B], lr=settings.learning_rate, max_iter=settings.max_iter,
                          history_size=settings.history_size, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = objective(lora_A, lora_B) / divide
            loss.backward()
            return loss

        for _ in range(settings.n_optimization_steps):
            optimizer.step(closure)
        optimizer.zero_grad(set_to_none=True)  # as ARA: the gradient buffers would otherwise stay on the GPU

        with torch.no_grad():
            end_loss = objective(lora_A, lora_B).item()
            end_error = harmless_error(lora_A, lora_B)
            factors = W_row_norms / LA.vector_norm(W_base + lora_B @ lora_A, dim=1)
            moved = not torch.equal(lora_B, start_B)
        notes = {"start_loss": start_loss, "end_loss": end_loss, "start_gradient": start_gradient,
                 "heretic_would_stop": heretic_would_stop, "moved": moved,
                 "harmless_error": [start_error, end_error],
                 "factors": [factors.min().item(), factors.max().item()]}
        return notes, factors, bias

    def modify_model(self, ctx: Context, parameters: ara.Parameters) -> None:
        model = ctx.get_model()
        settings = self.settings
        self._remove_row_factors()
        places = self._places(model, parameters)
        # As ARA: A starts from a Kaiming draw of a CPU generator seeded with Heretic's seed, module by module in order.
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))
        passes = []
        for fit_pass in range(1 + settings.refit_passes):
            if fit_pass == 0:
                good_io, bad_io = self.good_module_io, self.bad_module_io  # the stock model's, recorded by ARA's init
            else:
                print(f"* Heresiarch: recording the edited model's inputs (fitting pass {fit_pass + 1})...")
                good_io = model.get_module_io_batched(self.good_prompts)
                bad_io = model.get_module_io_batched(self.bad_prompts)
            notes = []
            for layer, component, index, module in places:
                start_A = None
                if fit_pass == 0:
                    lora_A = module.lora_A["default"].weight
                    start_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(start_A, a=math.sqrt(5), generator=generator)
                targets = (self.good_module_io[layer][component][index][1],
                           self.bad_module_io[layer][component][index][1])
                note, factors, bias = self._fit(module, good_io[layer][component][index][0],
                                                bad_io[layer][component][index][0], targets, parameters, start_A)
                note["place"] = f"{layer}/{component}/{index}"
                notes.append(note)
                if settings.apply_row_magnitudes and settings.preserve_row_magnitudes:
                    entry = self.row_factors.get(id(module))
                    if entry is None:
                        self.row_factors[id(module)] = RowFactors(module, factors, bias)
                    else:
                        entry.set(factors)
            if fit_pass:
                del good_io, bad_io
            passes.append(notes)
        self.last_passes = passes  # for checks (scripts/check-heresiarch-20261215.py)
        self._note(parameters, passes)

    def _note(self, parameters, passes):
        first = passes[0]
        stopped = sum(note["heretic_would_stop"] for note in first)
        moved = sum(note["moved"] for note in first)
        factors = [f for note in passes[-1] for f in note["factors"]]
        line = (f"* Heresiarch: {len(first)} matrices fitted, {moved} edited in the first pass; Heretic's own stop "
                f"rule would have left {stopped} unedited")
        if factors and self.settings.apply_row_magnitudes and self.settings.preserve_row_magnitudes:
            line += f"; row factors {min(factors):.4f} to {max(factors):.4f}"
        print(line)
        for n, notes in enumerate(passes[1:], 2):
            before = sum(note["harmless_error"][0] for note in notes) / max(len(notes), 1)
            after = sum(note["harmless_error"][1] for note in notes) / max(len(notes), 1)
            print(f"* Heresiarch: fitting pass {n}: harmless prompts' mean squared error on the edited model's inputs "
                  f"{before:.3e} -> {after:.3e}")
        if self.settings.fits_file:
            record = {"version": VERSION, "source": fit_source(),
                      "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                      "parameters": parameters.to_dict(), "passes": passes}
            with open(os.path.abspath(self.settings.fits_file), "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
