# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Split neurons so the network function stays the same, then keep training.

One neuron with incoming weights ``w``, bias ``b``, activation ``f`` and
outgoing weights ``w_out`` contributes ``w_out * f(w · x + b)``. Replacing it
by ``n`` copies that share ``w`` and ``b``, and giving each copy the outgoing
weights ``w_out / n``, contributes

    sum_j (w_out / n) * f(w · x + b) = w_out * f(w · x + b).

The identity holds for every elementwise ``f``. ``splits`` is the number of
*extra* copies, so ``n = splits + 1``. By default the two copies of a split
neuron do not keep the same bias: one is shifted by ``+eps`` and the other by
``-eps`` (``eps`` is :data:`DEFAULT_BIAS_NUDGE`). The shifts sum to zero, so a
linear unit is unchanged and a nonlinearity stays nearly the same, but the
copies are no longer interchangeable and later steps can pull them apart.
Pass ``bias_nudge=0`` to clone the bias exactly.

Which neurons split is decided per layer from the accumulated absolute bias
gradient. With mean score ``mu``, a neuron splits when its score is above
``mu * (1 + cutoffadd)``.

Removal is optional and off by default. ``cutoffrem`` of ``0`` or at least
``1`` (the default) deletes nothing. A value strictly between those is the
fraction of the deadest neurons to delete, scored from activations, and that
deletion finishes before the split looks at the survivors. The old gradient
cutoff and the negative-bias rule are gone. Pass the
:class:`splitnn.ActivationTracker` that watched the forwards.

Removing a neuron drops its contribution and does change the function.
The output layer is never split or deleted. Layers are paired in registration
order, which has to be the order data flows through ``forward``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from splitnn.util import count_parameters

# Small enough that a ReLU split stays near the unsplit function, large enough
# that the two copies are not the same parameter. Matches the old ``splits/1000``
# scale, but the shift is equal and opposite instead of a one-sided multiply.
DEFAULT_BIAS_NUDGE = 1e-3

_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_BATCHNORM = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


@dataclass(frozen=True)
class _Select:
    """Index one dimension, repeating entries where a neuron was cloned."""

    dim: int
    index: torch.Tensor

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        index = self.index.to(device=tensor.device)
        return tensor.index_select(self.dim, index)


@dataclass(frozen=True)
class _ChannelBlocks:
    """Repeat channel-sized blocks inside a flattened conv -> linear matrix.

    A conv output laid out ``(N, C, *spatial)`` and then ``flatten``-ed is
    indexed ``c * spatial + offset``. The following linear weight stores those
    columns as ``(out, C * spatial)``. Splitting channel ``c`` duplicates that
    contiguous block; it does not depend on the convolution kernel size.
    """

    index: torch.Tensor
    spatial: int

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 2:
            raise ValueError(
                f"Channel-block expansion expects a linear weight, got ndim {tensor.ndim}"
            )
        if self.spatial < 1 or tensor.shape[1] % self.spatial != 0:
            raise ValueError(
                f"Linear fan-in {tensor.shape[1]} is not divisible by spatial size {self.spatial}"
            )
        out, fan = tensor.shape
        channels = fan // self.spatial
        index = self.index.to(device=tensor.device)
        return tensor.view(out, channels, self.spatial).index_select(1, index).reshape(out, -1)


def _bias_offsets(repeats: torch.Tensor, nudge: float) -> torch.Tensor:
    """Paired ``+nudge, -nudge`` offsets for an already-expanded bias vector.

    Each split neuron occupies ``repeats[i]`` contiguous copies. Every copy but
    the last gets an alternating offset. The last copy (the original neuron)
    receives the residual, so the offsets in the group sum to zero. Unsplit
    neurons get zero. A linear unit is therefore unchanged, because the outgoing
    weights are equal shares of ``w_out`` and the biases still average to ``b``.
    """
    count = int(repeats.sum().item())
    offsets = torch.zeros(count, device=repeats.device, dtype=torch.float32)
    if nudge == 0.0 or count == 0 or not bool((repeats > 1).any()):
        return offsets
    group = torch.repeat_interleave(torch.arange(repeats.numel(), device=repeats.device), repeats)
    starts = torch.cumsum(repeats, 0) - repeats
    local = torch.arange(count, device=repeats.device) - starts[group]
    width = repeats[group]
    pos = torch.tensor(nudge, device=repeats.device, dtype=torch.float32)
    sign = torch.where((local % 2) == 0, pos, -pos)
    body = (width > 1) & (local + 1 < width)
    offsets = torch.where(body, sign, offsets)
    group_sum = torch.zeros(repeats.numel(), device=repeats.device, dtype=torch.float32)
    group_sum.scatter_add_(0, group, offsets)
    last = (width > 1) & (local + 1 == width)
    return torch.where(last, -group_sum[group], offsets)


def _decide_repeats(
    scores: torch.Tensor,
    splits: int,
    cutoff_add: float,
) -> tuple[torch.Tensor, int, int]:
    """How many copies of each neuron to keep. ``splits + 1`` clones it.

    Removal is not decided here. Dead neurons are deleted in an earlier pass,
    and these scores already belong to the neurons that survived it.
    """
    count = scores.numel()
    mean = scores.mean()
    split_mask = scores > mean * (1.0 + cutoff_add)
    repeats = torch.ones(count, dtype=torch.long, device=scores.device)
    repeats = repeats.masked_fill(split_mask, splits + 1)
    added = int((repeats - 1).clamp(min=0).sum().item())
    return repeats, added, 0


def _divide_along(weight: torch.Tensor, dim: int, divisors: torch.Tensor) -> torch.Tensor:
    if divisors.numel() != weight.shape[dim]:
        raise RuntimeError(
            f"Internal error: {divisors.numel()} divisors for dim {dim} of size {weight.shape[dim]}"
        )
    shape = [1] * weight.ndim
    shape[dim] = -1
    scale = divisors.to(device=weight.device, dtype=weight.dtype).reshape(shape)
    return weight / scale


def _divide_blocks(weight: torch.Tensor, divisors: torch.Tensor, spatial: int) -> torch.Tensor:
    out, fan = weight.shape
    channels = fan // spatial
    if channels != divisors.numel():
        raise RuntimeError(
            f"Internal error: {divisors.numel()} divisors for {channels} channel blocks"
        )
    shaped = weight.view(out, channels, spatial)
    scale = divisors.to(device=weight.device, dtype=weight.dtype).reshape(1, -1, 1)
    return (shaped / scale).reshape(out, fan)


def _leaves(model: nn.Module) -> list[tuple[str, nn.Module]]:
    leaves: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if name == "" or next(module.children(), None) is not None:
            continue
        leaves.append((name, module))
    return leaves


def _is_batchnorm(module: nn.Module) -> bool:
    return isinstance(module, _BATCHNORM)


def _neuron_scores(
    name: str,
    module: nn.Module,
    accumulated: dict[str, torch.Tensor],
    weight: torch.Tensor,
) -> torch.Tensor | None:
    """One magnitude per output neuron. Bias gradient when the layer has a bias."""
    out = weight.shape[0]
    if module.bias is not None:
        score = accumulated.get(f"{name}.bias")
        if score is None:
            return None
    else:
        gradient = accumulated.get(f"{name}.weight")
        if gradient is None:
            return None
        # One score per output neuron: mean magnitude over the remaining axes.
        score = gradient.detach().reshape(gradient.shape[0], -1).mean(dim=1)
    score = score.detach().to(device=weight.device, dtype=torch.float32).reshape(-1).abs()
    if score.numel() != out:
        raise ValueError(
            f"{name}: neuron scores have length {score.numel()} but the layer has {out} outputs"
        )
    return score


def _assign(
    store: dict[str, torch.Tensor],
    key: str,
    value: torch.Tensor,
    touched: set[str],
) -> None:
    store[key] = value
    touched.add(key)


def _expand_affine(
    tensors: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    name: str,
    module: nn.Module,
    index: torch.Tensor,
    offsets: torch.Tensor,
) -> None:
    """Clone this layer's outgoing neurons (weight rows and bias). Do not rescale them."""
    select = _Select(0, index)
    weight_key = f"{name}.weight"
    _assign(tensors, weight_key, select.apply(tensors[weight_key]), touched)
    expansions[weight_key].append(select)
    if module.bias is None:
        return
    bias_key = f"{name}.bias"
    bias = select.apply(tensors[bias_key])
    if offsets is not None and float(offsets.abs().sum()) != 0.0:
        bias = bias + offsets.to(device=bias.device, dtype=bias.dtype)
    _assign(tensors, bias_key, bias, touched)
    # Moments follow the cloned neuron. The nudge is a weight edit, not a moment.
    expansions[bias_key].append(select)


def _expand_batchnorm(
    tensors: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    name: str,
    module: nn.Module,
    index: torch.Tensor,
    old_channels: int,
) -> None:
    """Clone the per-channel state of a BatchNorm that sits on this layer's output.

    Identical activations with identical scale, shift, and running stats produce
    identical normalized channels, so the following divide-by-n still cancels.
    """
    select = _Select(0, index)
    if module.affine:
        width = tensors[f"{name}.weight"].shape[0]
        if width != old_channels:
            raise ValueError(
                f"{name} has {width} features but the split layer has {old_channels} outputs"
            )
        for suffix in ("weight", "bias"):
            key = f"{name}.{suffix}"
            _assign(tensors, key, select.apply(tensors[key]), touched)
            expansions[key].append(select)
    if module.track_running_stats:
        width = buffers[f"{name}.running_mean"].shape[0]
        if width != old_channels:
            raise ValueError(
                f"{name} tracks {width} features but the split layer has {old_channels} outputs"
            )
        for suffix in ("running_mean", "running_var"):
            key = f"{name}.{suffix}"
            _assign(buffers, key, select.apply(buffers[key]), touched)


def _expand_prelu(
    tensors: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    name: str,
    module: nn.PReLU,
    index: torch.Tensor,
    old_channels: int,
) -> None:
    """Keep a shared slope, or index-select a per-channel slope with its neuron."""
    key = f"{name}.weight"
    weight = tensors[key]
    if weight.numel() == 1:
        return
    if weight.numel() != old_channels:
        raise ValueError(
            f"{name} has {weight.numel()} PReLU slopes but the layer has {old_channels} outputs"
        )
    select = _Select(0, index)
    _assign(tensors, key, select.apply(weight), touched)
    expansions[key].append(select)


def _expand_between(
    between: list[tuple[str, nn.Module]],
    tensors: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    index: torch.Tensor,
    old_channels: int,
) -> None:
    for name, module in between:
        if _is_batchnorm(module):
            _expand_batchnorm(
                tensors, buffers, expansions, touched, name, module, index, old_channels
            )
            continue
        if isinstance(module, nn.PReLU):
            _expand_prelu(tensors, expansions, touched, name, module, index, old_channels)
            continue
        has_parameters = next(module.parameters(recurse=False), None) is not None
        has_buffers = next(module.buffers(recurse=False), None) is not None
        has_state = has_parameters or has_buffers
        if has_state:
            raise NotImplementedError(
                f"Cannot split through {name} ({type(module).__name__}). "
                "Supported layers between neurons are parameter-free "
                "(ReLU, Dropout, Pool, Flatten), BatchNorm, and PReLU."
            )


def _expand_outgoing(
    tensors: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    src: nn.Module,
    src_name: str,
    dst: nn.Module,
    dst_name: str,
    index: torch.Tensor,
    divisors: torch.Tensor,
    old_channels: int,
) -> None:
    """Clone the consumer's incoming weights and divide each copy by its multiplicity.

    After this, the copies of one neuron add up to that neuron's original
    outgoing vector, which is what keeps the next layer's pre-activation fixed.
    """
    key = f"{dst_name}.weight"
    weight = tensors[key]
    if isinstance(dst, _CONV) and dst.groups != 1:
        raise ValueError(
            f"Cannot split into grouped convolution {dst_name} (groups={dst.groups}). "
            "groups must be 1 so each input channel is one upstream neuron."
        )

    if isinstance(src, nn.Linear) and isinstance(dst, nn.Linear):
        if weight.shape[1] != old_channels:
            raise ValueError(
                f"{dst_name} has in_features={weight.shape[1]} but {src_name} has "
                f"{old_channels} outputs. Register layers in forward order, with no "
                "parameterized layer hidden between them."
            )
        expansion = _Select(1, index)
        updated = _divide_along(expansion.apply(weight), 1, divisors)
    elif isinstance(src, _CONV) and isinstance(dst, _CONV):
        if weight.shape[1] != old_channels:
            raise ValueError(
                f"{dst_name} has {weight.shape[1]} input channels but {src_name} has "
                f"{old_channels} output channels."
            )
        expansion = _Select(1, index)
        updated = _divide_along(expansion.apply(weight), 1, divisors)
    elif isinstance(src, _CONV) and isinstance(dst, nn.Linear):
        if weight.shape[1] % old_channels != 0:
            raise ValueError(
                f"{dst_name} in_features={weight.shape[1]} is not divisible by "
                f"{src_name} out_channels={old_channels}. Flatten the conv output with "
                "torch.flatten so each channel owns a contiguous block of columns."
            )
        spatial = weight.shape[1] // old_channels
        expansion = _ChannelBlocks(index, spatial)
        updated = _divide_blocks(expansion.apply(weight), divisors, spatial)
    else:
        raise ValueError(
            f"Don't know how to carry a split from {src_name} ({type(src).__name__}) "
            f"into {dst_name} ({type(dst).__name__})."
        )
    _assign(tensors, key, updated, touched)
    expansions[key].append(expansion)


def _module_touched(name: str, module: nn.Module, touched: set[str]) -> bool:
    for param_name, _ in module.named_parameters(recurse=False):
        if f"{name}.{param_name}" in touched:
            return True
    for buf_name, _ in module.named_buffers(recurse=False):
        if f"{name}.{buf_name}" in touched:
            return True
    return False


def _rebuild_linear(module: nn.Linear, name: str, tensors: dict[str, torch.Tensor]) -> nn.Linear:
    weight = tensors[f"{name}.weight"]
    has_bias = module.bias is not None
    new = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=has_bias,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        new.weight.copy_(weight)
        new.weight.requires_grad_(module.weight.requires_grad)
        if has_bias:
            new.bias.copy_(tensors[f"{name}.bias"])
            new.bias.requires_grad_(module.bias.requires_grad)
    new.train(module.training)
    return new


def _rebuild_conv(module: nn.Module, name: str, tensors: dict[str, torch.Tensor]) -> nn.Module:
    weight = tensors[f"{name}.weight"]
    has_bias = module.bias is not None
    new = type(module)(
        in_channels=weight.shape[1] * module.groups,
        out_channels=weight.shape[0],
        kernel_size=module.kernel_size,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
        bias=has_bias,
        padding_mode=module.padding_mode,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        new.weight.copy_(weight)
        new.weight.requires_grad_(module.weight.requires_grad)
        if has_bias:
            new.bias.copy_(tensors[f"{name}.bias"])
            new.bias.requires_grad_(module.bias.requires_grad)
    new.train(module.training)
    return new


def _rebuild_prelu(module: nn.PReLU, name: str, tensors: dict[str, torch.Tensor]) -> nn.PReLU:
    weight = tensors[f"{name}.weight"]
    new = nn.PReLU(num_parameters=int(weight.numel())).to(device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        new.weight.copy_(weight)
        new.weight.requires_grad_(module.weight.requires_grad)
    new.train(module.training)
    return new


def _rebuild_batchnorm(module: nn.Module, name: str, tensors: dict[str, torch.Tensor], buffers: dict[str, torch.Tensor]) -> nn.Module:
    if module.affine:
        num_features = tensors[f"{name}.weight"].shape[0]
        device = tensors[f"{name}.weight"].device
        dtype = tensors[f"{name}.weight"].dtype
    else:
        num_features = buffers[f"{name}.running_mean"].shape[0]
        device = buffers[f"{name}.running_mean"].device
        dtype = buffers[f"{name}.running_mean"].dtype
    new = type(module)(
        num_features,
        eps=module.eps,
        momentum=module.momentum,
        affine=module.affine,
        track_running_stats=module.track_running_stats,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        if module.affine:
            new.weight.copy_(tensors[f"{name}.weight"])
            new.bias.copy_(tensors[f"{name}.bias"])
            new.weight.requires_grad_(module.weight.requires_grad)
            new.bias.requires_grad_(module.bias.requires_grad)
        if module.track_running_stats:
            new.running_mean.copy_(buffers[f"{name}.running_mean"])
            new.running_var.copy_(buffers[f"{name}.running_var"])
            new.num_batches_tracked.copy_(buffers[f"{name}.num_batches_tracked"])
    new.train(module.training)
    return new


def _replace_module(root: nn.Module, qualified: str, new_module: nn.Module) -> None:
    parent: nn.Module = root
    parts = qualified.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _remap_state_value(value, old_shape: tuple[int, ...], expansions: list):
    """Apply the same neuron index map to optimizer moments as to the parameter.

    Moments are not divided when outgoing weights are divided. They track
    gradients, and the next ``step`` consumes them at the new shape. Scalar
    state such as Adam's ``step`` counter is copied unchanged.
    """
    if torch.is_tensor(value):
        if tuple(value.shape) == tuple(old_shape):
            out = value.detach()
            for expansion in expansions:
                out = expansion.apply(out)
            return out
        return value
    if isinstance(value, dict):
        return {
            key: _remap_state_value(item, old_shape, expansions) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_remap_state_value(item, old_shape, expansions) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap_state_value(item, old_shape, expansions) for item in value)
    return value


def _retarget_optimizer(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    old_params: dict[str, nn.Parameter],
    expansions: dict[str, list],
) -> None:
    """Point ``optimizer`` at the rebuilt parameters and reshape its state.

    Rebuilding an ``nn.Linear`` or ``nn.Conv`` replaces the ``Parameter``
    objects. An optimizer that still holds the old ones will either update
    tensors that are no longer in the graph or reject the new shapes. State is
    index-mapped with the same expansion that produced the new parameter, then
    the parameter groups are rewritten in place so learning-rate and other
    group settings survive. The 2021 code constructed a fresh optimizer and
    dropped Adam moments (it tried to keep Adagrad's step, but the loop that
    wrote the step shadowed its own variable).
    """
    new_params = dict(model.named_parameters())
    missing = [name for name in old_params if name not in new_params]
    if missing:
        raise RuntimeError(f"Split removed parameters that the optimizer still tracks: {missing}")
    identity: dict[int, nn.Parameter] = {}
    for name, old in old_params.items():
        new = new_params[name]
        if old is new:
            continue
        identity[id(old)] = new
        state = optimizer.state.pop(old, None)
        if not state:
            continue
        optimizer.state[new] = {
            key: _remap_state_value(val, tuple(old.shape), expansions.get(name, []))
            for key, val in state.items()
        }
    for group in optimizer.param_groups:
        group["params"] = [identity.get(id(param), param) for param in group["params"]]


def _removal_fraction(cutoffrem: float) -> float:
    """Fraction of dead neurons to delete. ``0`` means removal is off.

    ``0`` and every value ``>= 1`` are off, which is the historical switch
    (the default is ``1``). A value in ``(0, 1)`` is the fraction of the
    deadest neurons. Negative values used to compare against the bias; that
    rule is gone.
    """
    if isinstance(cutoffrem, bool) or not isinstance(cutoffrem, (int, float)):
        raise TypeError(f"cutoffrem must be a real number, got {cutoffrem!r}")
    value = float(cutoffrem)
    if value < 0.0:
        raise ValueError(
            "cutoffrem no longer removes neurons by comparing their bias with a "
            "negative threshold. Pass a fraction between 0 and 1 to delete that "
            "portion of the deadest neurons by activation before the split, or "
            "pass 0 or a value >= 1 to leave removal off."
        )
    if value == 0.0 or value >= 1.0:
        return 0.0
    return value


def _validate_removal(model: nn.Module, tracker, min_width: int) -> None:
    from splitnn.dead import ActivationTracker, _check_min_width

    _check_min_width(min_width)
    if not isinstance(tracker, ActivationTracker):
        raise TypeError(
            "cutoffrem deletes the deadest neurons before the split. Pass "
            "tracker=ActivationTracker(model) after the forwards that should "
            "score them. cutoffrem of 0 or >= 1 leaves removal off and does "
            "not need a tracker."
        )
    if id(model) != tracker._model_id:
        raise ValueError("tracker was built for a different model")


def _remove_dead_before_split(
    model: nn.Module,
    accumulated_grad: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer | None,
    tracker,
    fraction: float,
    min_width: int,
    verbose: int,
    example_inputs=None,
    ffn_pairs=None,
) -> torch.optim.Optimizer | None:
    """Delete dead neurons, then remap ``accumulated_grad`` onto the survivors.

    The split that follows reads those remapped scores, so a neuron removed
    here is not a candidate for splitting.
    """
    from splitnn.dead import remove_before_split

    return remove_before_split(
        model,
        tracker,
        optimizer,
        accumulated_grad,
        fraction=fraction,
        min_width=min_width,
        example_inputs=example_inputs,
        ffn_pairs=ffn_pairs,
        verbose=verbose,
    )


def split_neurons(
    model: nn.Module,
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
    """Split high-scoring neurons and, when given, retarget ``optimizer``.

    Parameters
    ----------
    model:
        Network whose ``Linear`` / ``Conv1d`` / ``Conv2d`` leaves are registered
        in forward order. The last of those leaves is the output head and is
        not split. ``BatchNorm`` directly on a split layer's output is cloned
        per new channel.
    accumulated_grad:
        Name -> tensor map from :func:`splitnn.accumulate_gradients`, usually
        passed through :func:`splitnn.gradients_average` first. A neuron's score
        is its bias entry. Layers with no bias use the mean absolute weight
        gradient of that output neuron.
    optimizer:
        Optimizer currently holding ``model``'s parameters. State is remapped
        onto the new parameter objects. Pass ``None`` to only edit the module
        (used to check that a split preserves outputs).
    splits:
        Extra copies of each selected neuron. Total copies ``n = splits + 1``,
        and outgoing weights are divided by ``n``.
    cutoffadd:
        Split neurons whose score exceeds ``mean * (1 + cutoffadd)``. Higher
        values split fewer neurons. If nothing grows, lower it.
    cutoffrem:
        Optional removal, off by default. ``0`` or ``>= 1`` (the default is
        ``1``) deletes nothing, then the split runs as usual. A value strictly
        between ``0`` and ``1`` is the fraction of the deadest neurons to
        delete, using the activation rule from ``tracker``. That deletion
        finishes, and the accumulated gradients are index-mapped onto the
        survivors, before any neuron is split. Negative values are rejected.
    tracker:
        :class:`splitnn.ActivationTracker` for this ``model``. Required when
        ``cutoffrem`` asks for a deletion. Ignored when removal is off.
    min_width:
        Smallest width a layer may have after the deletion that runs before
        the split. Used only when removal is on. Must be at least ``1``.
    max_params:
        If the model already has more parameters than this, do nothing. One
        call can still overshoot: the check happens once, then every neuron
        that qualifies in this call is split.
    bias_nudge:
        Added to one copy of each split bias and subtracted from the other.
        The default is :data:`DEFAULT_BIAS_NUDGE`. The pair still averages to
        the original bias, so a linear network is unchanged and a nonlinear
        one stays close. ``0`` clones the bias and preserves every activation
        exactly (float error aside). With more than one extra copy the shifts
        alternate ``+eps, -eps`` and the last copy absorbs whatever is left
        so the group still sums to zero.
    verbose:
        ``0`` silent, otherwise print per-layer counts and the parameter total.

    Returns
    -------
    The same optimizer instance, or ``None`` when ``optimizer`` was ``None``.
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
        )

    leaves = _leaves(model)
    splittable = [
        index
        for index, (_, module) in enumerate(leaves)
        if isinstance(module, (nn.Linear, *_CONV))
    ]
    if len(splittable) < 2:
        if verbose:
            print("No hidden layer to split (need at least one layer before the output).")
        return optimizer

    tensors = {name: param.detach().clone() for name, param in model.named_parameters()}
    buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    expansions: dict[str, list] = {name: [] for name in tensors}
    touched: set[str] = set()
    added_total = 0
    removed_total = 0

    for position, leaf_index in enumerate(splittable[:-1]):
        name, module = leaves[leaf_index]
        weight = tensors[f"{name}.weight"]
        scores = _neuron_scores(name, module, accumulated_grad, weight)
        if scores is None:
            if verbose:
                print(f"{name}: no accumulated gradient; skipping")
            continue
        repeats, added, removed = _decide_repeats(scores, splits, float(cutoffadd))
        if added == 0 and removed == 0:
            continue

        next_index = splittable[position + 1]
        next_name, next_module = leaves[next_index]
        old_channels = int(repeats.numel())
        index = torch.repeat_interleave(
            torch.arange(old_channels, device=repeats.device), repeats
        )
        divisors = repeats[index].to(dtype=weight.dtype)
        offsets = _bias_offsets(repeats, float(bias_nudge)) if bias_nudge else None
        if offsets is None:
            offsets = torch.zeros(int(index.numel()), device=repeats.device)

        _expand_affine(tensors, expansions, touched, name, module, index, offsets)
        _expand_between(
            leaves[leaf_index + 1 : next_index],
            tensors,
            buffers,
            expansions,
            touched,
            index,
            old_channels,
        )
        _expand_outgoing(
            tensors,
            expansions,
            touched,
            module,
            name,
            next_module,
            next_name,
            index,
            divisors,
            old_channels,
        )
        added_total += added
        removed_total += removed
        if verbose:
            print(
                f"{name}: +{added} / -{removed} neurons "
                f"({old_channels} -> {int(index.numel())})"
            )

    if not touched:
        if verbose:
            print(
                "No neurons split or removed. Lower cutoffadd if the network should grow."
            )
        return optimizer

    old_params = {param_name: param for param_name, param in model.named_parameters()}
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in leaves:
        if not _module_touched(name, module, touched):
            continue
        if isinstance(module, nn.Linear):
            rebuilt = _rebuild_linear(module, name, tensors)
        elif isinstance(module, _CONV):
            rebuilt = _rebuild_conv(module, name, tensors)
        elif _is_batchnorm(module):
            rebuilt = _rebuild_batchnorm(module, name, tensors, buffers)
        elif isinstance(module, nn.PReLU):
            rebuilt = _rebuild_prelu(module, name, tensors)
        else:
            raise RuntimeError(f"No rebuild rule for touched module {name}")
        replacements.append((name, rebuilt))
    for name, rebuilt in replacements:
        _replace_module(model, name, rebuilt)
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
