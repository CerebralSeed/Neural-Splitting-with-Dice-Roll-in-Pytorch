# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Gradient accumulation is name-aligned and the average is actually stored."""

import torch
from torch import nn

from splitnn import accumulate_gradients, gradients_average


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 4)
        self.fc2 = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def test_accumulate_sums_and_average_is_written() -> None:
    torch.manual_seed(0)
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    inputs = torch.randn(4, 8)
    targets = torch.randint(0, 3, (4,))

    model.zero_grad()
    criterion(model(inputs), targets).backward()
    accumulated = accumulate_gradients(model)
    once = accumulated["fc1.bias"].clone()

    model.zero_grad()
    criterion(model(inputs), targets).backward()
    accumulate_gradients(model, accumulated)
    assert torch.allclose(accumulated["fc1.bias"], once * 2)

    gradients_average(accumulated, num_samples=4)
    assert torch.allclose(accumulated["fc1.bias"], once * 2 / 4)


def test_missing_grad_does_not_shift_other_names() -> None:
    torch.manual_seed(0)
    model = MLP()
    model.fc2.requires_grad_(False)
    criterion = nn.CrossEntropyLoss()
    criterion(model(torch.randn(4, 8)), torch.randint(0, 3, (4,))).backward()
    accumulated = accumulate_gradients(model)
    assert "fc1.bias" in accumulated
    assert "fc1.weight" in accumulated
    assert "fc2.bias" not in accumulated
    assert "fc2.weight" not in accumulated
