# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Dice roll must keep the lowest-loss initialization, not the last draw."""

import warnings

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from splitnn import roll_dice
from splitnn.dice import _reset_parameters


def test_roll_dice_keeps_best_initialization_not_the_last() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    probe = nn.Linear(4, 2)
    inputs = torch.randn(20, 4)
    targets = torch.randint(0, 2, (20,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=10, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        roll_dice(
            model,
            criterion,
            loader,
            batches=2,
            rolls=6,
            seed=123,
            verbose=False,
        )

    # Replay the same seeded resets and score them eagerly. The loaded weights
    # have to be the argmin, which is the bug the old ``layer2 = layer`` loop missed.
    torch.manual_seed(123)
    best_loss = None
    best_state = None
    last_state = None
    with torch.no_grad():
        for _ in range(6):
            probe.apply(_reset_parameters)
            loss = float(criterion(probe(inputs), targets))
            state = {key: value.clone() for key, value in probe.state_dict().items()}
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_state = state
            last_state = state
    assert best_state is not None and last_state is not None
    for key, value in best_state.items():
        assert torch.allclose(model.state_dict()[key], value)
    # The winner is not "whatever was drawn last", unless that draw really won.
    with torch.no_grad():
        probe.load_state_dict(last_state)
        last_loss = float(criterion(probe(inputs), targets))
    if last_loss != best_loss:
        assert not torch.allclose(model.weight, last_state["weight"])


def test_roll_dice_matches_sequential_per_batch_scoring() -> None:
    """The kept weights are the lowest per-batch mean, and rolls are not stacked."""
    import inspect

    import splitnn.dice as dice

    source = inspect.getsource(dice)
    assert "vmap" not in source
    assert "torch.stack" not in source

    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    probe = nn.Linear(4, 2)
    inputs = torch.randn(20, 4)
    targets = torch.randint(0, 2, (20,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=10, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    cached = [(inputs[:10], targets[:10]), (inputs[10:], targets[10:])]

    roll_dice(model, criterion, loader, batches=2, rolls=6, seed=123)

    torch.manual_seed(123)
    best_loss = float("inf")
    best_state = None
    with torch.no_grad():
        for _ in range(6):
            probe.apply(_reset_parameters)
            total = 0.0
            for batch_inputs, batch_targets in cached:
                total += float(criterion(probe(batch_inputs), batch_targets))
            loss = total / len(cached)
            if loss < best_loss:
                best_loss = loss
                best_state = {key: value.clone() for key, value in probe.state_dict().items()}
    assert best_state is not None
    for key, value in best_state.items():
        assert torch.allclose(model.state_dict()[key], value)
        assert value.shape == model.state_dict()[key].shape
        assert value.shape[0] != 6


def test_roll_dice_batchnorm_and_then_one_step() -> None:
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.bn = nn.BatchNorm1d(4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.relu(self.bn(self.fc1(x))))

    model = Net()
    inputs = torch.randn(16, 4)
    targets = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        roll_dice(model, nn.CrossEntropyLoss(), loader, batches=2, rolls=3, seed=7)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    optimizer.zero_grad()
    loss = nn.CrossEntropyLoss()(model(inputs), targets)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
