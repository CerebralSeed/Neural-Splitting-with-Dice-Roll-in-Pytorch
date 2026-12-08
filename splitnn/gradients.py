# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Accumulate absolute gradients so split_neurons can rank neurons.

Signed gradients cancel across a batch: a neuron that is pushed up and then
down looks idle. Magnitudes do not cancel, and for a trained layer they fall
in a rough log-normal whose mean is a useful cutoff.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def accumulate_gradients(
    model: nn.Module,
    accumulated: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Add ``|parameter.grad|`` into ``accumulated``, keyed by parameter name.

    Call this once each optimizer step, after ``backward`` and before
    ``zero_grad``. Parameters that did not receive a gradient are left out of
    the dict so a frozen tensor cannot shift later indexes. The first call
    clones the gradient; later calls add into that clone.

    The returned object is the same dict that was passed in (or a new dict
    when ``accumulated`` is omitted).
    """
    if accumulated is None:
        accumulated = {}
    elif not isinstance(accumulated, dict):
        raise TypeError(
            "accumulated gradients must be a dict of parameter name -> tensor. "
            "Call accumulate_gradients(model) and reuse the dict it returns."
        )

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach().abs()
        slot = accumulated.get(name)
        if slot is None:
            accumulated[name] = grad.clone()
            continue
        if slot.shape != grad.shape:
            raise ValueError(
                f"Gradient for {name} has shape {tuple(grad.shape)}, "
                f"but the accumulator already holds {tuple(slot.shape)}. "
                "Start a new accumulator after a split changes parameter shapes."
            )
        slot.add_(grad)
    return accumulated


def gradients_average(
    accumulated: dict[str, torch.Tensor],
    num_samples: float,
) -> dict[str, torch.Tensor]:
    """Divide every accumulated tensor by ``num_samples``, in place.

    ``split_neurons`` compares each neuron with the mean score of its layer,
    so a uniform scale does not change which neurons split. Dividing still
    matters if the stored scores are inspected or reused. Pass the number of
    samples the accumulator actually saw (the original experiments used the
    training-set length after a full epoch).

    The 2021 implementation rebound a loop variable (``tensor = tensor * scale``)
    and returned the unscaled tensors. This version writes the scaled values.
    """
    if not isinstance(accumulated, dict):
        raise TypeError("accumulated gradients must be a dict of name -> tensor")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    scale = 1.0 / float(num_samples)
    for tensor in accumulated.values():
        tensor.mul_(scale)
    return accumulated
