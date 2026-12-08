# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Small helpers shared by the training examples."""

from __future__ import annotations

import os

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """Return the number of parameter elements in ``model`` (buffers excluded)."""
    return sum(param.numel() for param in model.parameters())


def layer_sizes(model: nn.Module) -> dict[str, tuple[int, int]]:
    """Map each Linear and Conv layer to ``(fan_in, fan_out)``.

    Fan-in is ``in_features`` or ``in_channels``. Fan-out is ``out_features``
    or ``out_channels``. A split changes these; a ``state_dict`` saved after a
    split will not load into a module that was built at the old width.
    """
    sizes: dict[str, tuple[int, int]] = {}
    for name, module in model.named_modules():
        key = name or type(module).__name__
        if isinstance(module, nn.Linear):
            sizes[key] = (module.in_features, module.out_features)
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            sizes[key] = (module.in_channels, module.out_channels)
    return sizes


def loader_kwargs(
    device: torch.device | str,
    num_workers: int | None = None,
) -> dict[str, int | bool]:
    """DataLoader arguments for the device: workers, pin memory, persistent workers.

    CUDA turns on ``pin_memory`` so transfers can use ``non_blocking=True``.
    The default worker count is 4 on CUDA and 0 on CPU (worker processes cost
    more than they save for a tiny in-memory set). Pass ``num_workers`` to override.
    """
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    if num_workers is None:
        if cuda:
            num_workers = min(4, os.cpu_count() or 1)
        else:
            num_workers = 0
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    kwargs: dict[str, int | bool] = {
        "num_workers": num_workers,
        # Pinned host memory lets .to(device, non_blocking=True) overlap the copy.
        "pin_memory": cuda,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return kwargs
