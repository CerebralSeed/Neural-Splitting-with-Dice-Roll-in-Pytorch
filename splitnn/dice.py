# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Best-of-n random initialization.

A narrow network is cheap to score, so several fresh draws from the layer
initializers can be compared before training starts. Every candidate sees the
same cached minibatches, in eval mode, with no optimizer step. The draw with
the lowest loss is written back into the model.

Rolls are scored one at a time. The live module is one copy of the weights.
The best initialization so far is the only other copy. A roll that does not
win is discarded when the next ``reset_parameters`` overwrites the module.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable

import torch
import torch.nn as nn


def _reset_parameters(module: nn.Module) -> None:
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def _cache_batches(
    loader: Iterable,
    batches: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Keep the first ``batches`` minibatches. They are not concatenated."""
    cached: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise TypeError(
                "trainloader must yield (inputs, targets) batches; "
                f"got {type(batch).__name__}"
            )
        cached.append((batch[0], batch[1]))
        if len(cached) >= batches:
            break
    if not cached:
        raise ValueError("trainloader did not yield any batches")
    if len(cached) < batches:
        warnings.warn(
            f"Requested {batches} dice-roll batches but the loader only "
            f"yielded {len(cached)}.",
            RuntimeWarning,
            stacklevel=3,
        )
    non_blocking = device.type == "cuda"
    return [
        (
            inputs.to(device, non_blocking=non_blocking),
            targets.to(device, non_blocking=non_blocking),
        )
        for inputs, targets in cached
    ]


def _batch_loss(criterion: nn.Module, prediction: torch.Tensor, targets: torch.Tensor) -> float:
    loss = criterion(prediction, targets)
    if loss.ndim > 0:
        loss = loss.mean()
    return float(loss.detach())


def _score_roll(
    model: nn.Module,
    cached: list[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
) -> float:
    """Mean of the per-batch losses. A non-finite batch rejects the roll."""
    total = 0.0
    for inputs, targets in cached:
        value = _batch_loss(criterion, model(inputs), targets)
        if not math.isfinite(value):
            return float("inf")
        total += value
    return total / len(cached)


def _store_best(model: nn.Module, best: dict[str, torch.Tensor] | None) -> dict[str, torch.Tensor]:
    """Keep one extra parameter copy. Later winners overwrite that same storage."""
    if best is None:
        return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    for name, tensor in model.state_dict().items():
        best[name].copy_(tensor.detach())
    return best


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
        Device for the cached batches and the model. Defaults to the model's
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
    Each roll resets the module in place, scores the cached batches one at a
    time, and keeps a ``state_dict`` clone only when the mean loss is the best
    so far. That is two copies of the weights: the module, and the winner.
    A losing draw is discarded. The 2021 assignment ``layer2 = layer`` rebound
    a loop variable and never copied the winning tensors, so training started
    from the last roll. Scoring is a no-grad forward in eval mode. Dropout and
    batch-norm batch statistics therefore do not decide the winner. An older
    experimental variant took a few optimizer steps inside each roll; this
    matches the later forward-only version and the written description of the
    method.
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

    if not any(True for _ in model.parameters()):
        raise ValueError("roll_dice requires a model with parameters")

    was_training = model.training
    try:
        model.to(device)
        cached = _cache_batches(trainloader, batches, device)
        # Reseed after the loader is consumed so shuffle (if any) cannot burn
        # the stream that reset_parameters is about to use.
        if seed is not None:
            torch.manual_seed(seed)
        model.eval()
        losses: list[float] = []
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        with torch.no_grad():
            for _ in range(rolls):
                model.apply(_reset_parameters)
                roll_loss = _score_roll(model, cached, criterion)
                losses.append(roll_loss)
                if roll_loss < best_loss:
                    best_loss = roll_loss
                    best_state = _store_best(model, best_state)
        if best_state is None or not math.isfinite(best_loss):
            raise RuntimeError("Every dice roll returned a non-finite loss.")
        model.load_state_dict(best_state)
        if verbose:
            winning = min(range(len(losses)), key=losses.__getitem__)
            for index, loss in enumerate(losses):
                shown = "non-finite" if not math.isfinite(loss) else f"{loss:.6f}"
                mark = "  kept" if index == winning else ""
                print(f"roll {index}: loss {shown}{mark}")
        return model
    finally:
        model.train(was_training)
