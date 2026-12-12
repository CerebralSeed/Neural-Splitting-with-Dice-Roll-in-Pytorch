# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Split feed-forward neurons inside a transformer without changing its output.

A transformer block adds the feed-forward result back onto the residual stream:

    y = x + W_down f(W_up x + b_up)

``W_up`` is ``(d_ff, d_model)`` and ``W_down`` is ``(d_model, d_ff)``. One
column of that product is one hidden neuron. Cloning its row of ``W_up`` and
its bias, and dividing its column of ``W_down`` by the number of copies, leaves
``y`` unchanged for any elementwise ``f``. The residual width ``d_model`` does
not change, so attention, layer-norm, and the token embeddings stay as they are.

That is the per-neuron form of the loss-preserving growth in Shen, Walsh,
Keutzer, Dodge, Peters, and Beltagy, "Staged Training for Transformer Language
Models", arXiv:2203.06211, https://arxiv.org/abs/2203.06211. Their width
operator doubles the residual stream of a whole GPT-2 (embeddings, attention,
layer-norm, and the feed-forward block together) and divides the logit
projection by two. This function grows only the feed-forward hidden size, one
selected neuron at a time, which is the split this library already uses on a
plain MLP.

Do not run :func:`splitnn.split_neurons` on a transformer. That pairs every
linear layer with the next one and would change ``d_model``, which no longer
matches the residual add.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from splitnn.split import (
    DEFAULT_BIAS_NUDGE,
    _bias_offsets,
    _decide_repeats,
    _expand_affine,
    _removal_fraction,
    _remove_dead_before_split,
    _validate_removal,
    _expand_outgoing,
    _module_touched,
    _neuron_scores,
    _rebuild_linear,
    _replace_module,
    _retarget_optimizer,
)
from splitnn.util import count_parameters

# Attribute names used by PyTorch, a plain MLP block, LLaMA-style modules, and GPT-2.
_DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("linear1", "linear2"),
    ("fc1", "fc2"),
    ("up_proj", "down_proj"),
    ("c_fc", "c_proj"),
    ("wi", "wo"),
)


def _ffn_pairs(
    model: nn.Module,
    pair_names: tuple[tuple[str, str], ...],
) -> list[tuple[str, nn.Linear, str, nn.Linear]]:
    found: list[tuple[str, nn.Linear, str, nn.Linear]] = []
    seen: set[tuple[str, str]] = set()
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for up_attr, down_attr in pair_names:
            up = getattr(module, up_attr, None)
            down = getattr(module, down_attr, None)
            if not isinstance(up, nn.Linear) or not isinstance(down, nn.Linear):
                continue
            up_name = f"{prefix}{up_attr}"
            down_name = f"{prefix}{down_attr}"
            key = (up_name, down_name)
            if key in seen:
                continue
            seen.add(key)
            if up.out_features != down.in_features or up.in_features != down.out_features:
                raise ValueError(
                    f"{up_name} maps {up.in_features} -> {up.out_features}, but {down_name} "
                    f"maps {down.in_features} -> {down.out_features}. An FFN hidden split "
                    "needs the second linear to map the hidden size back to the first "
                    "linear's input size, so the residual width stays put."
                )
            found.append((up_name, up, down_name, down))
    return found


def split_ffn_neurons(
    model: nn.Module,
    accumulated_grad: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer | None = None,
    splits: int = 1,
    cutoffadd: float = 1.5,
    cutoffrem: float = 1.0,
    max_params: int = 12_000_000,
    bias_nudge: float = DEFAULT_BIAS_NUDGE,
    pair_names: tuple[tuple[str, str], ...] | None = None,
    verbose: int = 0,
    tracker=None,
    min_width: int = 1,
) -> torch.optim.Optimizer | None:
    """Split hidden units inside transformer feed-forward blocks.

    Recognized pairs are ``linear1``/``linear2`` (``nn.TransformerEncoderLayer``),
    ``fc1``/``fc2``, ``up_proj``/``down_proj``, ``c_fc``/``c_proj``, and
    ``wi``/``wo``. Pass ``pair_names`` to add more ``(up, down)`` attribute
    names. Both modules must be ``nn.Linear``. GPT-2's fused ``Conv1D`` (weight
    stored transposed) is not a ``Linear`` and is not handled here.

    Scores, the split cutoff, the ``+eps``/``-eps`` bias nudge, and optimizer-state
    remapping are the same as :func:`splitnn.split_neurons`. ``cutoffrem`` is
    off unless it is strictly between 0 and 1. Then the deadest fraction of
    each feed-forward hidden layer is deleted before those hidden units are
    split, and ``d_model`` stays put. The down projection keeps its output
    width, so layer-norm, attention, and embeddings are left on their original
    parameter objects.

    Paper: Shen et al., "Staged Training for Transformer Language Models",
    https://arxiv.org/abs/2203.06211
    """
    if not isinstance(accumulated_grad, dict):
        raise TypeError(
            "accumulated_grad must be a dict of parameter name -> tensor "
            "from accumulate_gradients(), not a list."
        )
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer or None")
    if splits < 1:
        raise ValueError(f"splits must be >= 1, got {splits}")
    fraction = _removal_fraction(cutoffrem)
    if fraction > 0.0:
        _validate_removal(model, tracker, min_width)

    names = _DEFAULT_PAIRS if pair_names is None else _DEFAULT_PAIRS + tuple(pair_names)
    pairs = _ffn_pairs(model, names)
    if not pairs:
        raise ValueError(
            "No feed-forward pair found. Looked for linear1/linear2 "
            "(nn.TransformerEncoderLayer), fc1/fc2, up_proj/down_proj, "
            "c_fc/c_proj, and wi/wo. Pass pair_names=(('up', 'down'),) to add "
            "another attribute pair. This grows the FFN hidden size only; it "
            "does not double the residual width (that is the operator in "
            "Shen et al., arXiv:2203.06211)."
        )

    params_before = count_parameters(model)
    if params_before > max_params:
        if verbose:
            print(f"Max network size reached: {params_before} > {max_params}")
        return optimizer

    if fraction > 0.0:
        optimizer = _remove_dead_before_split(
            model,
            accumulated_grad,
            optimizer,
            tracker,
            fraction,
            min_width,
            verbose,
            ffn_pairs=pairs,
        )
        pairs = _ffn_pairs(model, names)

    tensors = {name: param.detach().clone() for name, param in model.named_parameters()}
    expansions: dict[str, list] = {name: [] for name in tensors}
    touched: set[str] = set()
    added_total = 0
    removed_total = 0

    for up_name, up, down_name, down in pairs:
        weight = tensors[f"{up_name}.weight"]
        scores = _neuron_scores(up_name, up, accumulated_grad, weight)
        if scores is None:
            if verbose:
                print(f"{up_name}: no accumulated gradient; skipping")
            continue
        repeats, added, removed = _decide_repeats(scores, splits, float(cutoffadd))
        if added == 0 and removed == 0:
            continue
        old_channels = int(repeats.numel())
        index = torch.repeat_interleave(
            torch.arange(old_channels, device=repeats.device), repeats
        )
        divisors = repeats[index].to(dtype=weight.dtype)
        if bias_nudge:
            offsets = _bias_offsets(repeats, float(bias_nudge))
        else:
            offsets = torch.zeros(int(index.numel()), device=repeats.device)
        _expand_affine(tensors, expansions, touched, up_name, up, index, offsets)
        _expand_outgoing(
            tensors,
            expansions,
            touched,
            up,
            up_name,
            down,
            down_name,
            index,
            divisors,
            old_channels,
        )
        added_total += added
        removed_total += removed
        if verbose:
            print(
                f"{up_name}: +{added} / -{removed} hidden neurons "
                f"({old_channels} -> {int(index.numel())}), "
                f"{down_name} still outputs {down.out_features}"
            )

    if not touched:
        if verbose:
            print("No feed-forward neurons split or removed. Lower cutoffadd to grow the FFN.")
        return optimizer

    old_params = {name: param for name, param in model.named_parameters()}
    modules = {name: module for name, module in model.named_modules() if name}
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in modules.items():
        if not isinstance(module, nn.Linear) or not _module_touched(name, module, touched):
            continue
        replacements.append((name, _rebuild_linear(module, name, tensors)))
    for name, rebuilt in replacements:
        _replace_module(model, name, rebuilt)
    if optimizer is not None:
        _retarget_optimizer(optimizer, model, old_params, expansions)
    if fraction > 0.0 and tracker is not None and tracker.active:
        tracker.close()
    if verbose:
        print(
            f"Parameters: {params_before} -> {count_parameters(model)} "
            f"(+{added_total} / -{removed_total} FFN neurons)"
        )
    return optimizer
