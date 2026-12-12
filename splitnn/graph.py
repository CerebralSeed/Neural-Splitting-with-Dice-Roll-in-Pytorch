# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Split neurons by following the forward graph, including skip connections.

Registration order is the wrong notion of "next layer" once a tensor is added
back to an earlier one. A residual add locks the width of both operands: grow
one side and the add no longer lines up. The legal neurons are the ones whose
activation is consumed only by later convolutions and linears (and by
channel-wise ops such as batch-norm and ReLU) and is projected back to the
original width before any skip.

``torch.fx`` traces that graph. For each convolution or linear layer the trace
walks every user of its output. Pointwise ops and pooling are transparent.
Batch-norm is cloned per channel. Each convolution or linear that reads the
channel is an outgoing weight and is divided by the number of copies. An add,
a concatenation, or the model output makes that layer illegal to split, so the
residual branch is left alone.

The score is still the accumulated absolute bias gradient. The graph only
decides where a split is legal.
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp

from splitnn.split import (
    DEFAULT_BIAS_NUDGE,
    _CONV,
    _BATCHNORM,
    _bias_offsets,
    _decide_repeats,
    _expand_affine,
    _removal_fraction,
    _remove_dead_before_split,
    _validate_removal,
    _expand_batchnorm,
    _expand_outgoing,
    _is_batchnorm,
    _module_touched,
    _neuron_scores,
    _rebuild_batchnorm,
    _rebuild_conv,
    _rebuild_linear,
    _replace_module,
    _retarget_optimizer,
)
from splitnn.util import count_parameters

_PASS_NAMES = {
    "relu",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "dropout",
    "leaky_relu",
    "elu",
    "identity",
    "hardtanh",
    "softplus",
}
_POOL = (
    nn.MaxPool1d,
    nn.MaxPool2d,
    nn.MaxPool3d,
    nn.AvgPool1d,
    nn.AvgPool2d,
    nn.AvgPool3d,
    nn.AdaptiveAvgPool1d,
    nn.AdaptiveAvgPool2d,
    nn.AdaptiveAvgPool3d,
    nn.Identity,
    nn.ReLU,
    nn.GELU,
    nn.SiLU,
    nn.Dropout,
    nn.LeakyReLU,
)


def _target_name(target) -> str:
    return getattr(target, "__name__", "")


def _is_passthrough_function(target) -> bool:
    return _target_name(target) in _PASS_NAMES


def _is_flatten(target) -> bool:
    return _target_name(target) == "flatten"


class _Uses:
    def __init__(self) -> None:
        self.consumers: list[str] = []
        self.batchnorms: list[str] = []


def _follow(node: fx.Node, module_of) -> _Uses | None:
    """Consumers of ``node``. None means this activation is not a legal split."""
    found = _Uses()
    if not node.users:
        return None
    for user in node.users:
        if user.op == "call_function" and _is_passthrough_function(user.target):
            child = _follow(user, module_of)
        elif user.op == "call_method" and user.target in _PASS_NAMES:
            child = _follow(user, module_of)
        elif user.op == "call_function" and _is_flatten(user.target):
            child = _follow_flatten(node, user, module_of)
        elif user.op == "call_method" and user.target == "flatten":
            child = _follow_flatten(node, user, module_of)
        elif user.op == "call_module":
            module = module_of(user.target)
            if isinstance(module, _POOL):
                child = _follow(user, module_of)
            elif isinstance(module, _BATCHNORM):
                found.batchnorms.append(user.target)
                child = _follow(user, module_of)
            elif isinstance(module, (nn.Linear, *_CONV)):
                if isinstance(module, _CONV) and module.groups != 1:
                    return None
                found.consumers.append(user.target)
                continue
            else:
                return None
        else:
            # add, cat, the graph output, or an op that mixes channels
            return None
        if child is None:
            return None
        found.consumers.extend(child.consumers)
        found.batchnorms.extend(child.batchnorms)
    if not found.consumers:
        return None
    return found


def _follow_flatten(producer: fx.Node, flatten_node: fx.Node, module_of) -> _Uses | None:
    """A channel-major flatten is legal when every user is a linear layer.

    ``torch.flatten(x, 1)`` on ``(N, C, *spatial)`` lays the channels out as
    contiguous blocks. The linear weight can then be divided block by block.
    """
    start = 1
    if len(flatten_node.args) >= 2:
        start = flatten_node.args[1]
    start = flatten_node.kwargs.get("start_dim", start)
    if start != 1:
        return None
    meta = producer.meta.get("tensor_meta")
    if meta is None or len(tuple(meta.shape)) < 3:
        return None
    found = _Uses()
    for user in flatten_node.users:
        if user.op != "call_module":
            return None
        module = module_of(user.target)
        if not isinstance(module, nn.Linear):
            return None
        found.consumers.append(user.target)
    if not found.consumers:
        return None
    return found


def _trace(model: nn.Module, example_inputs):
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        traced = fx.symbolic_trace(model)
        if isinstance(example_inputs, (tuple, list)):
            args = tuple(
                value.to(device) if torch.is_tensor(value) else value for value in example_inputs
            )
            ShapeProp(traced).propagate(*args)
        else:
            tensor = example_inputs.to(device) if torch.is_tensor(example_inputs) else example_inputs
            ShapeProp(traced).propagate(tensor)
    except Exception as exc:
        raise RuntimeError(
            "split_graph could not trace this forward pass. "
            "The graph walk needs a straight-line module: no data-dependent "
            f"Python control flow. Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        model.train(was_training)
    return traced


def _legal_sites(model: nn.Module, traced: fx.GraphModule) -> list[tuple[str, nn.Module, _Uses]]:
    modules = dict(model.named_modules())

    def module_of(name: str) -> nn.Module:
        return traced.get_submodule(name)

    sites = []
    for node in traced.graph.nodes:
        if node.op != "call_module":
            continue
        module = modules.get(node.target)
        if module is None or not isinstance(module, (nn.Linear, *_CONV)):
            continue
        if isinstance(module, _CONV) and module.groups != 1:
            continue
        uses = _follow(node, module_of)
        if uses is None:
            continue
        sites.append((node.target, module, uses))
    return sites


def split_graph(
    model: nn.Module,
    example_inputs,
    accumulated_grad: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer | None = None,
    splits: int = 1,
    cutoffadd: float = 1.5,
    cutoffrem: float = 1.0,
    max_params: int = 12_000_000,
    bias_nudge: float = DEFAULT_BIAS_NUDGE,
    verbose: int = 0,
    tracker=None,
    min_width: int = 1,
) -> torch.optim.Optimizer | None:
    """Split legal neurons found by tracing ``model`` on ``example_inputs``.

    ``example_inputs`` is the tensor, or the tuple of tensors, that ``forward``
    accepts. It is used only to recover shapes. A layer is skipped when its
    output reaches an add, a concatenation, or the model output before another
    convolution or linear contracts it. Those are the skip-connection edges.

    Scores, the split cutoff, the bias nudge, and optimizer-state handling match
    :func:`splitnn.split_neurons`. ``cutoffrem`` is off unless it is strictly
    between 0 and 1, in which case the deadest fraction is deleted from the
    legal sites before the trace used for the split. Every consumer of a split
    neuron is updated, so a hidden unit that fans out to two linears divides
    both of them.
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
            example_inputs=example_inputs,
        )

    traced = _trace(model, example_inputs)
    sites = _legal_sites(model, traced)
    if verbose:
        legal = ", ".join(name for name, _, _ in sites) or "(none)"
        print(f"legal split sites: {legal}")

    tensors = {name: param.detach().clone() for name, param in model.named_parameters()}
    buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    expansions: dict[str, list] = {name: [] for name in tensors}
    touched: set[str] = set()
    added_total = 0
    removed_total = 0
    modules = dict(model.named_modules())

    for name, module, uses in sites:
        weight = tensors[f"{name}.weight"]
        scores = _neuron_scores(name, module, accumulated_grad, weight)
        if scores is None:
            if verbose:
                print(f"{name}: no accumulated gradient; skipping")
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
        _expand_affine(tensors, expansions, touched, name, module, index, offsets)
        for bn_name in uses.batchnorms:
            _expand_batchnorm(
                tensors,
                buffers,
                expansions,
                touched,
                bn_name,
                modules[bn_name],
                index,
                old_channels,
            )
        for consumer_name in uses.consumers:
            _expand_outgoing(
                tensors,
                expansions,
                touched,
                module,
                name,
                modules[consumer_name],
                consumer_name,
                index,
                divisors,
                old_channels,
            )
        added_total += added
        removed_total += removed
        if verbose:
            print(
                f"{name}: +{added} / -{removed} neurons "
                f"({old_channels} -> {int(index.numel())}) "
                f"into {', '.join(uses.consumers)}"
            )

    if not touched:
        if verbose:
            print("No legal neuron split. Skips and output layers are left at their original width.")
        return optimizer

    old_params = {param_name: param for param_name, param in model.named_parameters()}
    replacements: list[tuple[str, nn.Module]] = []
    for module_name, module in modules.items():
        if not module_name or not _module_touched(module_name, module, touched):
            continue
        if isinstance(module, nn.Linear):
            rebuilt = _rebuild_linear(module, module_name, tensors)
        elif isinstance(module, _CONV):
            rebuilt = _rebuild_conv(module, module_name, tensors)
        elif _is_batchnorm(module):
            rebuilt = _rebuild_batchnorm(module, module_name, tensors, buffers)
        else:
            raise RuntimeError(f"No rebuild rule for touched module {module_name}")
        replacements.append((module_name, rebuilt))
    for module_name, rebuilt in replacements:
        _replace_module(model, module_name, rebuilt)
    if optimizer is not None:
        _retarget_optimizer(optimizer, model, old_params, expansions)
    if fraction > 0.0 and tracker is not None and tracker.active:
        tracker.close()
    if verbose:
        print(
            f"Parameters: {params_before} -> {count_parameters(model)} "
            f"(+{added_total} / -{removed_total} neurons)"
        )
    return optimizer
