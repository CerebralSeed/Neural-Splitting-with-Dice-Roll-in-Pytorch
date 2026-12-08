# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Best-of-n random initialization.

A narrow network is cheap to score, so several fresh draws from the layer
initializers can be compared before training starts. Every candidate sees the
same cached minibatches, in eval mode, with no optimizer step. The draw with
the lowest loss is written back into the model.

Candidates are scored together with ``torch.func.vmap`` when the forward pass
allows it. If it does not, scoring falls back to one candidate at a time.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.func import functional_call, vmap


def _reset_parameters(module: nn.Module) -> None:
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def _cache_batches(
    loader: Iterable,
    batches: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise TypeError(
                "trainloader must yield (inputs, targets) batches; "
                f"got {type(batch).__name__}"
            )
        inputs_list.append(batch[0])
        targets_list.append(batch[1])
        if len(inputs_list) >= batches:
            break
    if not inputs_list:
        raise ValueError("trainloader did not yield any batches")
    if len(inputs_list) < batches:
        warnings.warn(
            f"Requested {batches} dice-roll batches but the loader only "
            f"yielded {len(inputs_list)}.",
            RuntimeWarning,
            stacklevel=3,
        )
    non_blocking = device.type == "cuda"
    inputs = torch.cat(inputs_list, 0).to(device, non_blocking=non_blocking)
    targets = torch.cat(targets_list, 0).to(device, non_blocking=non_blocking)
    return inputs, targets


def _sample_initializations(
    model: nn.Module,
    rolls: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Stack ``rolls`` fresh ``reset_parameters`` draws along a new leading axis."""
    param_names = [name for name, _ in model.named_parameters()]
    buffer_names = [name for name, _ in model.named_buffers()]
    if not param_names:
        raise ValueError("roll_dice requires a model with parameters")
    params: dict[str, list[torch.Tensor]] = {name: [] for name in param_names}
    buffers: dict[str, list[torch.Tensor]] = {name: [] for name in buffer_names}
    for _ in range(rolls):
        model.apply(_reset_parameters)
        for name, param in model.named_parameters():
            params[name].append(param.detach().clone())
        for name, buf in model.named_buffers():
            buffers[name].append(buf.detach().clone())
    stacked_params = {name: torch.stack(values, 0) for name, values in params.items()}
    stacked_buffers = {name: torch.stack(values, 0) for name, values in buffers.items()}
    return stacked_params, stacked_buffers


def _score_initializations(
    model: nn.Module,
    params: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    """Return one scalar loss per candidate. Candidates are axis 0 of each tensor."""

    def one(param_tensors: dict[str, torch.Tensor], buffer_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        prediction = functional_call(model, (param_tensors, buffer_tensors), (inputs,))
        loss = criterion(prediction, targets)
        if loss.ndim > 0:
            loss = loss.mean()
        return loss

    try:
        return vmap(one, in_dims=(0, 0))(params, buffers)
    except (RuntimeError, NotImplementedError) as exc:
        warnings.warn(
            "Batched dice-roll scoring is unavailable for this model "
            f"({type(exc).__name__}: {exc}). Scoring candidates one at a time.",
            RuntimeWarning,
            stacklevel=3,
        )
        rolls = next(iter(params.values())).shape[0]
        losses = []
        for index in range(rolls):
            param_i = {name: value[index] for name, value in params.items()}
            buffer_i = {name: value[index] for name, value in buffers.items()}
            losses.append(one(param_i, buffer_i))
        return torch.stack(losses)


def roll_dice(
    model: nn.Module,
    criterion: nn.Module,
    trainloader: Iterable,
    batches: int = 10,
    rolls: int = 10,
    device: torch.device | str | None = None,
    seed: int | None = None,
    verbose: bool = False,
) -> nn.Module:
    """Load the random initialization with the lowest loss on a fixed data slice.

    Parameters
    ----------
    model:
        Module to reinitialize. Every submodule that implements
        ``reset_parameters`` is redrawn (Linear, Conv, BatchNorm, Embedding, ...).
        The 2021 code only redrew ``Conv2d`` and ``Linear``.
    criterion:
        Loss module. It should return a scalar, the way ``CrossEntropyLoss`` and
        ``MSELoss`` do with their default reduction.
    trainloader:
        Iterable of ``(inputs, targets)`` batches. The first ``batches`` batches
        are cached and reused for every roll, so shuffling cannot crown a
        different winner just because it saw easier data.
    batches:
        How many minibatches to cache. This is a batch count, not a batch size.
    rolls:
        How many initializations to draw and score.
    device:
        Device for the cached batch and the model. Defaults to the model's
        current parameter device.
    seed:
        When set, reseed PyTorch immediately before drawing initializations so
        the search can be repeated. Data are cached before this reseed.
    verbose:
        Print each roll's loss and mark the one that was kept.

    Returns
    -------
    The same ``model``, with the winning initialization loaded.

    Notes
    -----
    The 2021 assignment ``layer2 = layer`` rebound a loop variable and never
    copied the winning tensors, so the model was left holding the last roll.
    Scoring is a no-grad forward in eval mode. Dropout and batch-norm batch
    statistics therefore do not decide the winner. An older experimental
    variant took a few optimizer steps inside each roll; this matches the
    later forward-only version and the written description of the method.
    """
    if rolls < 1:
        raise ValueError(f"rolls must be >= 1, got {rolls}")
    if batches < 1:
        raise ValueError(f"batches must be >= 1, got {batches}")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    was_training = model.training
    try:
        model.to(device)
        inputs, targets = _cache_batches(trainloader, batches, device)
        # Reseed after the loader is consumed so shuffle (if any) cannot burn
        # the stream that reset_parameters is about to use.
        if seed is not None:
            torch.manual_seed(seed)
        params, buffers = _sample_initializations(model, rolls)
        model.eval()
        with torch.no_grad():
            losses = _score_initializations(
                model, params, buffers, inputs, targets, criterion
            )
        finite = torch.isfinite(losses)
        if not bool(finite.any()):
            raise RuntimeError("Every dice roll returned a non-finite loss.")
        losses = torch.where(finite, losses, torch.full_like(losses, float("inf")))
        best = int(torch.argmin(losses).item())
        chosen = {name: value[best].detach().clone() for name, value in params.items()}
        chosen.update(
            {name: value[best].detach().clone() for name, value in buffers.items()}
        )
        model.load_state_dict(chosen)
        if verbose:
            for index, loss in enumerate(losses.tolist()):
                mark = "  kept" if index == best else ""
                print(f"roll {index}: loss {loss:.6f}{mark}")
        return model
    finally:
        model.train(was_training)
