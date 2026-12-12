# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""A split keeps the function; the optimizer still steps afterwards."""

import pytest
import torch
from torch import nn

from splitnn import ActivationTracker, split_neurons
from splitnn.split import _bias_offsets


def _hot_scores(bias: torch.Tensor, index: int = 0, hot: float = 100.0, cold: float = 0.01) -> torch.Tensor:
    scores = torch.full_like(bias, cold)
    scores[index] = hot
    return scores


class MLP(nn.Module):
    def __init__(self, activation: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 4)
        self.fc2 = nn.Linear(4, 3)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        if self.activation:
            hidden = torch.relu(hidden)
        return self.fc2(hidden)


class MLP3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 4)
        self.fc2 = nn.Linear(4, 5)
        self.fc3 = nn.Linear(5, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ConvNet(nn.Module):
    """Feature map (4x4) is not the 3x3 kernel, with BatchNorm on conv1."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(4, 5, 3, padding=1)
        self.fc1 = nn.Linear(5 * 4 * 4, 6)
        self.fc2 = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = torch.relu(self.conv2(x))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


class Conv1Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(torch.relu(self.conv1(x)), 1))


class SeqNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 5),
            nn.ReLU(),
            nn.Linear(5, 4),
            nn.ReLU(),
            nn.Linear(4, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _assert_close(before: torch.Tensor, after: torch.Tensor) -> None:
    assert before.shape == after.shape
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)


def test_bias_offsets_sum_to_zero_inside_each_group() -> None:
    repeats = torch.tensor([1, 2, 3, 4])
    offsets = _bias_offsets(repeats, nudge=0.1)
    cursor = 0
    for width in repeats.tolist():
        group = offsets[cursor : cursor + width]
        assert torch.allclose(group.sum(), torch.zeros(()), atol=1e-6)
        cursor += width
    assert cursor == offsets.numel()


def test_no_split_keeps_the_same_parameters() -> None:
    torch.manual_seed(0)
    model = MLP()
    weight = model.fc1.weight
    inputs = torch.randn(5, 8)
    before = model(inputs).detach()
    split_neurons(
        model,
        {"fc1.bias": torch.ones_like(model.fc1.bias)},
        optimizer=None,
        cutoffadd=1e9,
        cutoffrem=1.0,
    )
    assert model.fc1.weight is weight
    assert torch.equal(model(inputs), before)


def test_linear_split_preserves_output_and_weight_identity() -> None:
    torch.manual_seed(0)
    model = MLP()
    inputs = torch.randn(7, 8)
    with torch.no_grad():
        before = model(inputs).clone()
    original_row = model.fc1.weight.detach().clone()
    original_bias = model.fc1.bias.detach().clone()
    original_out = model.fc2.weight.detach().clone()
    split_neurons(
        model,
        {"fc1.bias": _hot_scores(model.fc1.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.fc1.out_features == 5
    # Neuron 0 was cloned into rows 0 and 1. Outgoing columns sum to the original.
    assert torch.allclose(model.fc1.weight[0], original_row[0])
    assert torch.allclose(model.fc1.weight[1], original_row[0])
    assert torch.allclose(model.fc1.weight[2], original_row[1])
    assert torch.allclose(model.fc1.bias[0], original_bias[0])
    assert torch.allclose(model.fc1.bias[1], original_bias[0])
    assert torch.allclose(model.fc2.weight[:, 0] + model.fc2.weight[:, 1], original_out[:, 0])
    assert torch.allclose(model.fc2.weight[:, 2], original_out[:, 1])
    _assert_close(before, model(inputs))


def test_three_layer_split_preserves_output() -> None:
    torch.manual_seed(0)
    model = MLP3()
    inputs = torch.randn(6, 8)
    with torch.no_grad():
        before = model(inputs).clone()
    split_neurons(
        model,
        {
            "fc1.bias": _hot_scores(model.fc1.bias),
            "fc2.bias": _hot_scores(model.fc2.bias),
        },
        optimizer=None,
        splits=2,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.fc1.out_features == 6  # 4 + 2 extra copies of one neuron
    assert model.fc2.out_features == 7
    _assert_close(before, model(inputs))


def test_default_nudge_is_opposite_and_keeps_relu_output_close() -> None:
    """+eps on one copy and -eps on the other, not a one-sided bump."""
    from splitnn import DEFAULT_BIAS_NUDGE

    for seed in range(5):
        torch.manual_seed(seed)
        model = MLP()
        inputs = torch.randn(32, 8)
        with torch.no_grad():
            before = model(inputs).clone()
            original = model.fc1.bias[0].clone()
        split_neurons(
            model,
            {"fc1.bias": _hot_scores(model.fc1.bias)},
            optimizer=None,
            splits=1,
            cutoffadd=0.5,
            cutoffrem=1.0,
        )
        pair = model.fc1.bias[:2]
        assert torch.allclose(pair[0], original + DEFAULT_BIAS_NUDGE)
        assert torch.allclose(pair[1], original - DEFAULT_BIAS_NUDGE)
        assert torch.allclose(pair.mean(), original)
        delta = (before - model(inputs)).abs().max()
        assert delta < 1e-3, f"seed {seed} moved outputs by {float(delta)}"

    torch.manual_seed(0)
    linear = MLP(activation=False)
    inputs = torch.randn(16, 8)
    with torch.no_grad():
        before = linear(inputs).clone()
    split_neurons(
        linear,
        {"fc1.bias": _hot_scores(linear.fc1.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
    )
    _assert_close(before, linear(inputs))


def test_bias_nudge_preserves_linear_network() -> None:
    torch.manual_seed(0)
    model = MLP(activation=False)
    inputs = torch.randn(9, 8)
    with torch.no_grad():
        before = model(inputs).clone()
        original_bias = model.fc1.bias.detach().clone()
    nudge = 0.2
    split_neurons(
        model,
        {"fc1.bias": _hot_scores(model.fc1.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=nudge,
    )
    _assert_close(before, model(inputs))
    pair = model.fc1.bias[:2]
    assert torch.allclose(pair.mean(), original_bias[0])
    assert torch.allclose(pair[0] - pair[1], torch.tensor(2 * nudge))


def test_conv_split_preserves_output_in_eval_and_train() -> None:
    torch.manual_seed(0)
    model = ConvNet()
    inputs = torch.randn(3, 1, 8, 8)
    # One train forward moves BatchNorm off its initial running stats.
    model.train()
    model(inputs)
    scores = {
        "conv1.bias": _hot_scores(model.conv1.bias),
        "conv2.bias": _hot_scores(model.conv2.bias),
        "fc1.bias": _hot_scores(model.fc1.bias),
    }
    model.eval()
    with torch.no_grad():
        before_eval = model(inputs).clone()
    saved = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.train()
    before_train = model(inputs).detach()
    # The train forward above only changed running stats. Put the weights and
    # stats back so the split is applied to the same function we just measured.
    model.load_state_dict(saved)
    split_neurons(
        model, scores, optimizer=None, splits=1, cutoffadd=0.5, cutoffrem=1.0, bias_nudge=0.0
    )
    # Spatial size is 4 and the kernel is 3; the linear fan-in must follow the map.
    assert model.fc1.in_features == model.conv2.out_channels * 4 * 4
    assert model.bn1.num_features == model.conv1.out_channels
    model.eval()
    with torch.no_grad():
        _assert_close(before_eval, model(inputs))
    model.train()
    _assert_close(before_train, model(inputs).detach())


def test_conv1d_split_preserves_output() -> None:
    torch.manual_seed(0)
    model = Conv1Net()
    inputs = torch.randn(3, 1, 8)
    with torch.no_grad():
        before = model(inputs).clone()
    split_neurons(
        model,
        {"conv1.bias": _hot_scores(model.conv1.bias)},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.fc.in_features == model.conv1.out_channels * 8
    _assert_close(before, model(inputs))


def test_sequential_split_preserves_output() -> None:
    torch.manual_seed(0)
    model = SeqNet()
    inputs = torch.randn(5, 6)
    with torch.no_grad():
        before = model(inputs).clone()
    split_neurons(
        model,
        {
            "net.0.bias": _hot_scores(model.net[0].bias),
            "net.2.bias": _hot_scores(model.net[2].bias),
        },
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    _assert_close(before, model(inputs))


def test_removal_runs_before_the_split() -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.copy_(torch.tensor([-8.0, 3.0, -6.0, 1.0]))
        model[2].weight.copy_(torch.tensor([[10.0, 20.0, 30.0, 40.0]]))
    tracker = ActivationTracker(model)
    model(torch.randn(4, 3))
    # Neuron 0 is dead and has the largest gradient. Deletion removes it
    # before the split, so the copy is made from the surviving hot neuron.
    split_neurons(
        model,
        {"0.bias": torch.tensor([100.0, 80.0, 0.01, 0.01])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=0.5,
        bias_nudge=0.0,
        tracker=tracker,
    )
    assert model[0].out_features == 3
    assert torch.equal(model[0].bias, torch.tensor([3.0, 3.0, 1.0]))
    assert torch.allclose(model[2].weight, torch.tensor([[10.0, 10.0, 40.0]]))
    assert not tracker.active


def test_default_cutoffrem_does_not_delete_dead_neurons() -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.copy_(torch.tensor([-8.0, 3.0, -6.0, 1.0]))
    split_neurons(
        model,
        {"0.bias": torch.tensor([100.0, 0.01, 0.01, 0.01])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        bias_nudge=0.0,
    )
    assert model[0].out_features == 5
    assert torch.equal(model[0].bias[:2], torch.tensor([-8.0, -8.0]))


def test_negative_cutoff_is_rejected() -> None:
    model = MLP()
    with pytest.raises(ValueError, match="bias"):
        split_neurons(
            model,
            {"fc1.bias": torch.ones(4)},
            optimizer=None,
            cutoffrem=-0.1,
        )
    assert model.fc1.out_features == 4
    with pytest.raises(TypeError, match="tracker"):
        split_neurons(
            model,
            {"fc1.bias": torch.ones(4)},
            optimizer=None,
            cutoffrem=0.25,
        )
    assert model.fc1.out_features == 4


def test_grouped_convolution_is_rejected_without_editing_the_model() -> None:
    class Grouped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
            self.conv2 = nn.Conv2d(4, 4, 3, padding=1, groups=4)
            self.fc = nn.Linear(4 * 8 * 8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = torch.relu(self.conv2(torch.relu(self.conv1(x))))
            return self.fc(torch.flatten(x, 1))

    model = Grouped()
    with pytest.raises(ValueError, match="grouped"):
        split_neurons(
            model,
            {"conv1.bias": _hot_scores(model.conv1.bias)},
            optimizer=None,
            cutoffadd=0.5,
            cutoffrem=1.0,
        )
    assert model.conv1.out_channels == 4


def test_layernorm_between_layers_is_rejected() -> None:
    class WithNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.norm = nn.LayerNorm(4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.norm(torch.relu(self.fc1(x))))

    model = WithNorm()
    with pytest.raises(NotImplementedError, match="LayerNorm"):
        split_neurons(
            model,
            {"fc1.bias": _hot_scores(model.fc1.bias)},
            optimizer=None,
            cutoffadd=0.5,
            cutoffrem=1.0,
        )
    assert model.fc1.out_features == 4


def test_frozen_output_layer_stays_frozen() -> None:
    model = MLP()
    model.fc2.requires_grad_(False)
    split_neurons(
        model,
        {"fc1.bias": _hot_scores(model.fc1.bias)},
        optimizer=None,
        cutoffadd=0.5,
        cutoffrem=1.0,
    )
    assert model.fc1.weight.requires_grad
    assert not model.fc2.weight.requires_grad
    assert not model.fc2.bias.requires_grad


@pytest.mark.parametrize("opt_name", ["adam", "sgd"])
def test_training_continues_after_split(opt_name: str) -> None:
    torch.manual_seed(0)
    model = MLP()
    if opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    criterion = nn.MSELoss()
    inputs = torch.randn(16, 8)
    targets = torch.randn(16, 3)

    def step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        return loss.detach()

    for _ in range(3):
        step()

    old_fc1 = optimizer.state[model.fc1.weight]["exp_avg" if opt_name == "adam" else "momentum_buffer"].clone()
    old_fc2_w = optimizer.state[model.fc2.weight]["exp_avg" if opt_name == "adam" else "momentum_buffer"].clone()
    old_fc2_b = optimizer.state[model.fc2.bias]["exp_avg" if opt_name == "adam" else "momentum_buffer"].clone()
    assert old_fc1.abs().sum() > 0

    returned = split_neurons(
        model,
        {"fc1.bias": _hot_scores(model.fc1.bias)},
        optimizer,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
    )
    assert returned is optimizer
    moment = "exp_avg" if opt_name == "adam" else "momentum_buffer"
    new_fc1 = optimizer.state[model.fc1.weight][moment]
    new_fc2_w = optimizer.state[model.fc2.weight][moment]
    assert new_fc1.shape == model.fc1.weight.shape
    assert optimizer.state[model.fc1.bias][moment].shape == model.fc1.bias.shape
    assert new_fc2_w.shape == model.fc2.weight.shape
    # Neuron 0 was cloned: its moment is copied, not zeroed and not rescaled.
    assert torch.allclose(new_fc1[0], old_fc1[0])
    assert torch.allclose(new_fc1[1], old_fc1[0])
    assert torch.allclose(new_fc1[2], old_fc1[1])
    assert torch.allclose(new_fc2_w[:, 0], old_fc2_w[:, 0])
    assert torch.allclose(new_fc2_w[:, 1], old_fc2_w[:, 0])
    assert torch.allclose(new_fc2_w[:, 2], old_fc2_w[:, 1])
    assert torch.allclose(optimizer.state[model.fc2.bias][moment], old_fc2_b)

    for param in model.parameters():
        state = optimizer.state[param]
        for value in state.values():
            if torch.is_tensor(value) and value.ndim == param.ndim:
                assert value.shape == param.shape

    before = model.fc1.weight.detach().clone()
    loss = step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.fc1.weight.detach())


def test_list_accumulator_is_rejected() -> None:
    model = MLP()
    with pytest.raises(TypeError, match="dict"):
        split_neurons(model, [], optimizer=None)  # type: ignore[arg-type]
