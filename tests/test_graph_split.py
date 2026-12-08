# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Graph-level splits leave skip connections at their original width."""

import torch
import torch.nn.functional as F
from torch import nn

from splitnn import split_graph


def _close(before: torch.Tensor, after: torch.Tensor) -> None:
    assert before.shape == after.shape
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)


def _hot(bias: torch.Tensor) -> torch.Tensor:
    scores = torch.full_like(bias.detach(), 0.01)
    scores.view(-1)[0] = 100.0
    return scores


class ResidualMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.relu(self.up(x)))


class SquareSkip(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.relu(self.fc(x))


class FanOut(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 4)
        self.left = nn.Linear(4, 3)
        self.right = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.fc1(x))
        return self.left(hidden) + self.right(hidden)


class Bottleneck(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(8, 12, 1)
        self.bn1 = nn.BatchNorm2d(12)
        self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(12)
        self.conv3 = nn.Conv2d(12, 8, 1)
        self.bn3 = nn.BatchNorm2d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.bn1(self.conv1(x)))
        hidden = F.relu(self.bn2(self.conv2(hidden)))
        return x + self.bn3(self.conv3(hidden))


def test_residual_mlp_splits_the_hidden_layer_only() -> None:
    torch.manual_seed(0)
    model = ResidualMLP()
    inputs = torch.randn(4, 16)
    with torch.no_grad():
        before = model(inputs).clone()
    split_graph(
        model,
        inputs,
        {"up.bias": _hot(model.up.bias), "down.bias": _hot(model.down.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.up.out_features == 33
    assert model.down.out_features == 16
    assert model.down.in_features == 33
    _close(before, model(inputs))


def test_square_skip_is_not_split() -> None:
    torch.manual_seed(0)
    model = SquareSkip()
    weight = model.fc.weight
    inputs = torch.randn(3, 16)
    with torch.no_grad():
        before = model(inputs).clone()
    split_graph(
        model,
        inputs,
        {"fc.bias": _hot(model.fc.bias)},
        optimizer=None,
        cutoffadd=0.0,
        cutoffrem=1.0,
    )
    assert model.fc.weight is weight
    assert torch.equal(before, model(inputs))


def test_fanout_divides_every_consumer() -> None:
    torch.manual_seed(0)
    model = FanOut()
    inputs = torch.randn(5, 8)
    with torch.no_grad():
        before = model(inputs).clone()
    left = model.left.weight.detach().clone()
    right = model.right.weight.detach().clone()
    split_graph(
        model,
        inputs,
        {"fc1.bias": _hot(model.fc1.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.fc1.out_features == 5
    assert torch.allclose(model.left.weight[:, 0] + model.left.weight[:, 1], left[:, 0])
    assert torch.allclose(model.right.weight[:, 0] + model.right.weight[:, 1], right[:, 0])
    _close(before, model(inputs))


def test_conv_bottleneck_leaves_the_skip_width_alone() -> None:
    torch.manual_seed(0)
    model = Bottleneck()
    inputs = torch.randn(2, 8, 8, 8)
    model.train()
    model(inputs)
    model.eval()
    with torch.no_grad():
        before = model(inputs).clone()
    scores = {
        "conv1.bias": _hot(model.conv1.bias),
        "conv2.bias": _hot(model.conv2.bias),
        "conv3.bias": _hot(model.conv3.bias),
    }
    split_graph(
        model,
        inputs,
        scores,
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.conv1.out_channels == 13
    assert model.bn1.num_features == 13
    assert model.conv2.in_channels == 13
    assert model.conv2.out_channels == 13
    assert model.conv3.out_channels == 8
    assert model.bn3.num_features == 8
    model.eval()
    with torch.no_grad():
        _close(before, model(inputs))


def test_training_continues_through_a_residual_split() -> None:
    torch.manual_seed(0)
    model = ResidualMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    inputs = torch.randn(8, 16)
    target = torch.randn(8, 16)
    loss_fn = nn.MSELoss()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs), target)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        before = model(inputs).clone()
    split_graph(
        model,
        inputs,
        {"up.bias": _hot(model.up.bias)},
        optimizer,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    _close(before, model(inputs))
    weight = model.up.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), target)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(weight, model.up.weight.detach())
    assert optimizer.state[model.up.weight]["exp_avg"].shape == model.up.weight.shape
