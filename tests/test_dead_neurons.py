# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Dead-neuron deletion: per-activation scores, width guards, and optimizer state."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splitnn import (
    ActivationStats,
    ActivationTracker,
    deadness_rule,
    delete_dead_neurons,
    known_activations,
    rank_deadest,
    score_deadness,
    split_ffn_neurons,
    split_graph,
)
from splitnn.dead import Deadness

DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))


def _filled(kind, count, total, **parts) -> ActivationStats:
    width = len(total)
    zeros = [0.0] * width
    absolute = parts.get("total_abs", [abs(value) for value in total])
    return ActivationStats(
        width,
        kind,
        count=float(count),
        total=total,
        total_abs=absolute,
        nonpositive=parts.get("nonpositive", zeros),
        near_zero=parts.get("near_zero", zeros),
        sat_low=parts.get("sat_low", zeros),
        sat_high=parts.get("sat_high", zeros),
        batches=1,
    )


def _order(kind: str, stats: ActivationStats) -> list[int]:
    return rank_deadest(score_deadness(kind, stats)).tolist()


def _fixed(scores):
    captured = torch.tensor(scores, dtype=torch.float64)

    def scorer(_stats):
        return captured

    return scorer


class ActMLP(nn.Module):
    def __init__(self, activation: nn.Module, width: int, inputs: int = 3, outputs: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(inputs, width)
        self.act = activation
        self.fc2 = nn.Linear(width, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 4)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(4, 6)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(6, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act2(self.fc2(self.act1(self.fc1(x)))))


def _constant(module: nn.Linear, biases) -> None:
    with torch.no_grad():
        module.weight.zero_()
        module.bias.copy_(torch.tensor(biases, dtype=module.bias.dtype))


def _probe(model: nn.Module, tracker: ActivationTracker, rows: int = 4) -> None:
    width = model.fc1.in_features
    model(torch.randn(rows, width))
    assert tracker.stats("fc1").count.item() == rows


# --- scoring rules -----------------------------------------------------------


def test_relu_ranks_off_units_then_smaller_mean() -> None:
    stats = _filled("relu", 10, [0.0, 20.0, 30.0], nonpositive=[10.0, 5.0, 0.0])
    assert _order("relu", stats) == [0, 1, 2]
    tied = _filled("relu", 10, [0.0, 0.0], nonpositive=[10.0, 10.0])
    assert _order("relu", tied) == [0, 1]
    weaker = _filled("relu", 10, [0.0, 50.0], nonpositive=[10.0, 10.0])
    assert _order("relu", weaker) == [0, 1]


def test_relu6_prefers_the_zero_clamp_over_the_six_clamp() -> None:
    stats = _filled(
        "relu6",
        10,
        [0.0, 60.0, 10.0],
        sat_low=[10.0, 0.0, 0.0],
        sat_high=[0.0, 10.0, 0.0],
    )
    assert _order("relu6", stats) == [0, 1, 2]


def test_leaky_family_ranks_nonpositive_outputs() -> None:
    stats = _filled("leaky_relu", 10, [-5.0, 20.0, -1.0], nonpositive=[10.0, 0.0, 8.0])
    assert _order("leaky_relu", stats) == [0, 2, 1]
    assert _order("prelu", stats) == [0, 2, 1]
    assert _order("elu", stats) == [0, 2, 1]


def test_smooth_family_ranks_near_zero_then_smaller_magnitude() -> None:
    stats = _filled(
        "gelu",
        10,
        [0.0, 20.0, 0.0],
        total_abs=[0.001, 20.0, 0.5],
        near_zero=[10.0, 0.0, 10.0],
    )
    assert _order("gelu", stats) == [0, 2, 1]
    assert _order("swish", stats) == _order("silu", stats) == [0, 2, 1]
    alive = _filled("mish", 4, [3.0, 0.2, 1.0], total_abs=[3.0, 0.2, 1.0], near_zero=[0.0, 0.0, 0.0])
    assert _order("mish", alive) == [1, 2, 0]


def test_sigmoid_removes_the_off_rail_before_the_on_rail() -> None:
    stats = _filled(
        "sigmoid",
        10,
        [0.1, 9.9, 5.0],
        sat_low=[10.0, 0.0, 0.0],
        sat_high=[0.0, 10.0, 0.0],
    )
    assert _order("sigmoid", stats) == [0, 1, 2]
    assert _order("hardsigmoid", stats) == [0, 1, 2]


def test_tanh_removes_the_negative_rail_before_the_positive_rail() -> None:
    stats = _filled(
        "tanh",
        10,
        [-10.0, 10.0, 0.0],
        sat_low=[10.0, 0.0, 0.0],
        sat_high=[0.0, 10.0, 0.0],
    )
    assert _order("tanh", stats) == [0, 1, 2]
    assert _order("hardtanh", stats) == [0, 1, 2]


def test_linear_fallback_ranks_smallest_magnitude_and_keeps_index_ties() -> None:
    stats = _filled("linear", 1, [1.0, 5.0, 1.0], total_abs=[1.0, 5.0, 1.0])
    assert _order("linear", stats) == [0, 2, 1]
    assert _order("identity", stats) == [0, 2, 1]


@pytest.mark.parametrize(
    ("kind", "needle"),
    [
        ("relu", "zero"),
        ("relu6", "6"),
        ("leaky_relu", "non-positive"),
        ("prelu", "non-positive"),
        ("elu", "non-positive"),
        ("gelu", "absolute"),
        ("silu", "absolute"),
        ("swish", "absolute"),
        ("mish", "absolute"),
        ("sigmoid", "0"),
        ("tanh", "rail"),
        ("linear", "absolute"),
        ("identity", "absolute"),
    ],
)
def test_deadness_rule_names_the_definition(kind: str, needle: str) -> None:
    assert kind in known_activations() or kind == "identity"
    assert needle in deadness_rule(kind).lower()


def test_unknown_activation_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown activation"):
        deadness_rule("softmax")


def test_empty_statistics_are_not_scored() -> None:
    stats = ActivationStats(3, "relu")
    with pytest.raises(ValueError, match="no activations"):
        score_deadness("relu", stats)


def test_custom_deadness_keys_break_ties() -> None:
    dead = Deadness(
        (
            torch.tensor([1.0, 1.0, 0.0]),
            torch.tensor([0.0, 5.0, 9.0]),
        )
    )
    assert rank_deadest(dead).tolist() == [1, 0, 2]


# --- tracking ----------------------------------------------------------------


def test_conv_and_token_axes_reduce_to_one_score_per_neuron() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 4, kernel_size=1)
            self.act_c = nn.ReLU()
            self.fc1 = nn.Linear(4, 3)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(3, 2)

        def forward(self, image, tokens):
            image = self.act_c(self.conv(image))
            return self.fc2(self.act(self.fc1(tokens))), image

    model = Net()
    _constant(model.conv, [-2.0, 3.0, -4.0, 1.0])
    _constant(model.fc1, [1.0, -2.0, 0.5])
    tracker = ActivationTracker(model)
    image = torch.randn(2, 1, 5, 6)
    tokens = torch.randn(2, 7, 4)
    model(image, tokens)
    model(torch.randn(1, 1, 5, 6), torch.randn(3, 4, 4))

    conv = tracker.stats("conv")
    assert conv.total.shape == (4,)
    assert conv.total.numel() == 4
    assert conv.count.item() == 2 * 5 * 6 + 1 * 5 * 6
    assert torch.allclose(conv.mean, torch.tensor([0.0, 3.0, 0.0, 1.0], dtype=torch.float64))
    # Both off channels tie, so the lower index is the deadest.
    assert tracker.ranking("conv").tolist()[:2] == [0, 2]

    linear = tracker.stats("fc1")
    assert linear.total.shape == (3,)
    assert linear.count.item() == 2 * 7 + 3 * 4
    assert linear.batches == 2
    assert torch.allclose(linear.mean, torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64))
    assert tracker.kind("fc1") == "relu"
    assert tracker.kind("fc2") == "linear"


def test_statistics_reset_and_do_not_keep_the_activation() -> None:
    model = ActMLP(nn.ReLU(), width=4)
    _constant(model.fc1, [-1.0, 2.0, -3.0, 4.0])
    tracker = ActivationTracker(model)
    model(torch.randn(8, 3))
    stats = tracker.stats("fc1")
    assert stats.count.item() == 8
    assert stats.total.numel() == 4
    tracker.reset()
    assert stats.count.item() == 0
    assert stats.batches == 0
    model(torch.randn(3, 3))
    assert stats.count.item() == 3
    tracker.close()
    assert not tracker.active
    tracker.close()


def test_inplace_relu_still_backpropagates() -> None:
    class Inplace(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.act = nn.ReLU(inplace=True)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    model = Inplace()
    tracker = ActivationTracker(model)
    loss = model(torch.randn(3, 4)).sum()
    loss.backward()
    assert model.fc1.weight.grad is not None
    assert model.fc1.weight.grad.shape == model.fc1.weight.shape
    assert tracker.stats("fc1").count.item() == 3


def test_context_manager_closes_hooks() -> None:
    model = ActMLP(nn.ReLU(), width=3)
    with ActivationTracker(model) as tracker:
        model(torch.randn(2, 3))
        assert tracker.active
        assert tracker.stats("fc1").count.item() == 2
    assert not tracker.active


def test_functional_leaky_relu_uses_the_slope_from_the_call() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(3, 1)
            self.fc2 = nn.Linear(1, 1)

        def forward(self, x):
            return self.fc2(F.leaky_relu(self.fc1(x), 0.5))

    model = Net()
    _constant(model.fc1, [-2.0])
    tracker = ActivationTracker(model, example_inputs=torch.randn(2, 3))
    assert tracker.kind("fc1") == "leaky_relu"
    model(torch.randn(4, 3))
    assert torch.allclose(tracker.stats("fc1").mean, torch.tensor([-1.0], dtype=torch.float64))


def test_string_kind_and_traced_functional_activation() -> None:
    class SwishNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(3, 4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(F.silu(self.fc1(x)))

    named = SwishNet()
    _constant(named.fc1, [-30.0, 2.0, -20.0, 3.0])
    named_tracker = ActivationTracker(named, activations={"fc1": "swish"})
    assert named_tracker.kind("fc1") == "swish"
    named(torch.randn(3, 3))
    delete_dead_neurons(named, named_tracker, percent=50)
    assert torch.equal(named.fc1.bias, torch.tensor([2.0, 3.0]))

    traced = SwishNet()
    _constant(traced.fc1, [-30.0, 2.0, -20.0, 3.0])
    traced_tracker = ActivationTracker(traced, example_inputs=torch.randn(2, 3))
    assert traced_tracker.kind("fc1") == "silu"
    traced(torch.randn(3, 3))
    delete_dead_neurons(traced, traced_tracker, percent=50)
    assert torch.equal(traced.fc1.bias, torch.tensor([2.0, 3.0]))


def test_softmax_between_layers_uses_the_linear_fallback() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.soft = nn.Softmax(dim=-1)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(self.soft(self.fc1(x)))

    model = Net()
    tracker = ActivationTracker(model)
    assert tracker.kind("fc1") == "linear"


def test_shared_activation_module_is_rejected() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(2, 2)
            self.fc2 = nn.Linear(2, 2)
            self.act = nn.ReLU()

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    model = Net()
    with pytest.raises(ValueError, match="share"):
        ActivationTracker(model, activations={"fc1": model.act, "fc2": model.act})


@pytest.mark.parametrize("device", DEVICES, ids=lambda device: device.type)
def test_tracking_and_deletion_follow_the_parameter_device(device: torch.device) -> None:
    model = ActMLP(nn.ReLU(), width=4).to(device)
    _constant(model.fc1, [-5.0, 1.5, -4.0, 2.0])
    tracker = ActivationTracker(model)
    model(torch.randn(5, 3, device=device))
    stats = tracker.stats("fc1")
    assert stats.total.device.type == device.type
    assert tracker.ranking("fc1").device.type == device.type
    delete_dead_neurons(model, tracker, percent=50)
    assert model.fc1.bias.device.type == device.type
    assert torch.equal(model.fc1.bias.cpu(), torch.tensor([1.5, 2.0]))
    loss = model(torch.randn(4, 3, device=device)).sum()
    loss.backward()
    assert model.fc1.weight.grad is not None


# --- deletion guards ---------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "biases", "kept"),
    [
        (nn.ReLU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.LeakyReLU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.PReLU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.ELU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.CELU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.SELU, [-5.0, 4.0, -3.0, 2.0], [4.0, 2.0]),
        (nn.GELU, [-30.0, 2.0, -20.0, 3.0], [2.0, 3.0]),
        (nn.SiLU, [-30.0, 2.0, -20.0, 3.0], [2.0, 3.0]),
        (nn.Mish, [-30.0, 2.0, -20.0, 3.0], [2.0, 3.0]),
        (nn.Softplus, [-30.0, 2.0, -20.0, 3.0], [2.0, 3.0]),
        (nn.Hardswish, [-30.0, 2.0, -20.0, 3.0], [2.0, 3.0]),
        (nn.ReLU6, [-8.0, 30.0, 1.0], [30.0, 1.0]),
        (nn.Sigmoid, [-20.0, 20.0, 0.0], [20.0, 0.0]),
        (nn.Hardsigmoid, [-20.0, 20.0, 0.0], [20.0, 0.0]),
        (nn.Tanh, [-20.0, 20.0, 0.0], [20.0, 0.0]),
        (nn.Hardtanh, [-20.0, 20.0, 0.0], [20.0, 0.0]),
    ],
)
def test_activation_modules_drop_the_deadest_neurons(factory, biases, kept) -> None:
    model = ActMLP(factory(), width=len(biases))
    _constant(model.fc1, biases)
    outputs = model.fc2.out_features
    tracker = ActivationTracker(model)
    assert tracker.kind("fc1") != "linear"
    model(torch.randn(6, 3))
    delete_dead_neurons(model, tracker, percent=50, min_width=1)
    assert torch.equal(model.fc1.bias, torch.tensor(kept))
    assert model.fc2.in_features == len(kept)
    assert model.fc2.out_features == outputs
    assert torch.isfinite(model(torch.randn(2, 3))).all()
    assert not tracker.active


def test_dead_relu_deletion_preserves_the_function_and_does_not_rescale() -> None:
    torch.manual_seed(0)
    model = ActMLP(nn.ReLU(), width=4, outputs=3)
    _constant(model.fc1, [-5.0, 1.5, -4.0, 2.0])
    old_out = model.fc2.weight.detach().clone()
    inputs = torch.randn(6, 3)
    before = model(inputs).detach()
    tracker = ActivationTracker(model)
    model(inputs)
    delete_dead_neurons(model, tracker, fraction=0.5, percent=50)
    assert torch.equal(model.fc1.bias, torch.tensor([1.5, 2.0]))
    assert torch.equal(model.fc2.weight[:, 0], old_out[:, 1])
    assert torch.equal(model.fc2.weight[:, 1], old_out[:, 3])
    assert torch.allclose(before, model(inputs), rtol=1e-5, atol=1e-6)
    assert tracker.stats("fc1").width == 4


def test_linear_fallback_drops_the_smallest_magnitudes_and_changes_the_output() -> None:
    class Bare(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(3, 4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(self.fc1(x))

    model = Bare()
    _constant(model.fc1, [0.1, 5.0, -0.2, 4.0])
    with torch.no_grad():
        model.fc2.weight.fill_(1.0)
        model.fc2.bias.zero_()
    tracker = ActivationTracker(model)
    assert tracker.kind("fc1") == "linear"
    inputs = torch.randn(4, 3)
    before = model(inputs).detach()
    model(inputs)
    delete_dead_neurons(model, tracker, percent=50)
    assert torch.equal(model.fc1.bias, torch.tensor([5.0, 4.0]))
    assert not torch.allclose(before, model(inputs))


def test_per_channel_prelu_slope_follows_the_kept_neurons() -> None:
    model = ActMLP(nn.PReLU(num_parameters=4), width=4)
    _constant(model.fc1, [-5.0, 4.0, -3.0, 2.0])
    with torch.no_grad():
        model.act.weight.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    tracker = ActivationTracker(model)
    model(torch.randn(4, 3))
    delete_dead_neurons(model, tracker, percent=50)
    assert torch.equal(model.fc1.bias, torch.tensor([4.0, 2.0]))
    assert model.act.num_parameters == 2
    assert torch.allclose(model.act.weight, torch.tensor([0.2, 0.4]))
    assert torch.isfinite(model(torch.randn(2, 3))).all()


def test_partially_active_relu_is_removed_before_a_livelier_one() -> None:
    model = ActMLP(nn.ReLU(), width=2, inputs=1)
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor([[1.0], [0.0]]))
        model.fc1.bias.copy_(torch.tensor([0.0, -1.0]))
    tracker = ActivationTracker(model)
    model(torch.tensor([[-1.0], [-1.0], [1.0], [1.0]]))
    # Neuron 0 is off half the time. Neuron 1 is off the whole time.
    assert tracker.ranking("fc1").tolist() == [1, 0]
    delete_dead_neurons(model, tracker, percent=50)
    assert torch.equal(model.fc1.bias, torch.tensor([0.0]))


def test_percentage_floor_min_width_and_output_protection() -> None:
    model = Stack()
    tracker = ActivationTracker(
        model,
        activations={
            "fc1": _fixed([0.0, 1.0, 2.0, 3.0]),
            "fc2": _fixed([1.0, 0.0, 5.0, 0.0, 4.0, 0.0]),
            "fc3": _fixed([100.0, 100.0]),
        },
    )
    model(torch.randn(2, 4))
    # 20% of 4 is floor(0.8) = 0, so this layer stays. 20% of 6 is 1.
    delete_dead_neurons(model, tracker, percent=20, min_width=1)
    assert model.fc1.out_features == 4
    assert model.fc2.out_features == 5
    assert model.fc3.out_features == 2
    assert model.fc3.in_features == 5

    again = Stack()
    wide = ActivationTracker(
        again,
        activations={
            "fc1": _fixed([0.0, 1.0, 2.0, 3.0]),
            "fc2": _fixed([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        },
    )
    again(torch.randn(2, 4))
    delete_dead_neurons(again, wide, percent=33, min_width=1)
    # floor(0.33 * 4) = 1 and floor(0.33 * 6) = 1.
    assert again.fc1.out_features == 3
    assert again.fc2.out_features == 5
    assert again.fc3.out_features == 2
    # A width-3 layer is the floor-to-zero case.
    narrow = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    narrow_tracker = ActivationTracker(narrow, activations={"0": _fixed([0.0, 1.0, 2.0])})
    narrow(torch.randn(2, 2))
    kept = [id(param) for param in narrow.parameters()]
    delete_dead_neurons(narrow, narrow_tracker, percent=33, min_width=1)
    assert [id(param) for param in narrow.parameters()] == kept
    assert narrow[0].out_features == 3
    assert narrow_tracker.active

    guarded = Stack()
    guard = ActivationTracker(
        guarded,
        activations={"fc1": _fixed([0.0, 1.0, 2.0, 3.0]), "fc2": _fixed([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])},
    )
    with torch.no_grad():
        guarded.fc1.bias.copy_(torch.tensor([10.0, 11.0, 12.0, 13.0]))
        guarded.fc2.bias.copy_(torch.tensor([20.0, 21.0, 22.0, 23.0, 24.0, 25.0]))
    guarded(torch.randn(2, 4))
    delete_dead_neurons(guarded, guard, fraction=1.0, min_width=3)
    # fc1 can lose only 1 of 4. fc2 can lose only 3 of 6. The deadest (highest scores) go.
    assert guarded.fc1.out_features == 3
    assert torch.equal(guarded.fc1.bias, torch.tensor([10.0, 11.0, 12.0]))
    assert guarded.fc2.out_features == 3
    assert torch.equal(guarded.fc2.bias, torch.tensor([20.0, 21.0, 22.0]))
    assert guarded.fc3.out_features == 2

    full = Stack()
    full_tracker = ActivationTracker(
        full,
        activations={"fc1": _fixed([0.0, 5.0, 1.0, 4.0])},
    )
    with torch.no_grad():
        full.fc1.bias.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
    full(torch.randn(2, 4))
    delete_dead_neurons(full, full_tracker, percent=100, min_width=1)
    # Scores [0, 5, 1, 4]: drop 1 and 3 and 2, keep the least dead (index 0).
    assert full.fc1.out_features == 1
    assert torch.equal(full.fc1.bias, torch.tensor([10.0]))
    assert full.fc3.out_features == 2


def test_ties_drop_the_lower_index() -> None:
    model = ActMLP(nn.ReLU(), width=4)
    _constant(model.fc1, [1.0, 2.0, 3.0, 4.0])
    tracker = ActivationTracker(model, activations={"fc1": _fixed([1.0, 1.0, 1.0, 1.0])})
    model(torch.randn(2, 3))
    delete_dead_neurons(model, tracker, percent=25)
    assert torch.equal(model.fc1.bias, torch.tensor([2.0, 3.0, 4.0]))


def test_fraction_and_percent_validation_leaves_the_model_alone() -> None:
    model = ActMLP(nn.ReLU(), width=4)
    tracker = ActivationTracker(model)
    model(torch.randn(2, 3))
    ids = [id(param) for param in model.parameters()]
    with pytest.raises(ValueError, match="Pass fraction"):
        delete_dead_neurons(model, tracker)
    with pytest.raises(ValueError, match="between 0 and 100"):
        delete_dead_neurons(model, tracker, percent=110)
    with pytest.raises(ValueError, match="between 0 and 1"):
        delete_dead_neurons(model, tracker, fraction=-0.1)
    with pytest.raises(ValueError, match="different portions"):
        delete_dead_neurons(model, tracker, fraction=0.5, percent=40)
    with pytest.raises(ValueError, match="min_width"):
        delete_dead_neurons(model, tracker, percent=10, min_width=0)
    with pytest.raises(TypeError, match="ActivationTracker"):
        delete_dead_neurons(model, {}, percent=10)  # type: ignore[arg-type]
    other = ActMLP(nn.ReLU(), width=4)
    with pytest.raises(ValueError, match="different model"):
        delete_dead_neurons(other, tracker, percent=10)
    assert [id(param) for param in model.parameters()] == ids
    assert tracker.active

    delete_dead_neurons(model, tracker, fraction=0)
    assert [id(param) for param in model.parameters()] == ids


def test_only_the_output_layer_is_not_a_prune_site() -> None:
    bare = nn.Linear(4, 3)
    bare_tracker = ActivationTracker(bare)
    assert bare_tracker.layers() == ()
    bare(torch.randn(2, 4))
    delete_dead_neurons(bare, bare_tracker, percent=100, min_width=1)
    assert bare.out_features == 3

    wrapped = nn.Sequential(nn.Linear(4, 3))
    wrapped_tracker = ActivationTracker(wrapped, activations={"0": _fixed([0.0, 1.0, 2.0])})
    wrapped(torch.randn(2, 4))
    delete_dead_neurons(wrapped, wrapped_tracker, percent=100, min_width=1)
    assert wrapped[0].out_features == 3
    assert wrapped[0].in_features == 4


def test_no_bias_layer_still_deletes_and_runs() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4, bias=False)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(4, 2, bias=False)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    model = Net()
    with torch.no_grad():
        model.fc1.weight.copy_(torch.eye(4))
    tracker = ActivationTracker(model, activations={"fc1": _fixed([0.0, 3.0, 1.0, 2.0])})
    model(torch.randn(2, 4))
    delete_dead_neurons(model, tracker, percent=50)
    assert model.fc1.out_features == 2
    assert model.fc1.bias is None
    assert torch.isfinite(model(torch.randn(2, 4))).all()


def test_scorer_width_mismatch_and_a_second_delete_need_a_new_tracker() -> None:
    model = ActMLP(nn.ReLU(), width=4)
    bad = ActivationTracker(model, activations={"fc1": _fixed([0.0, 1.0])})
    model(torch.randn(2, 3))
    with pytest.raises(ValueError, match="scores"):
        delete_dead_neurons(model, bad, percent=50)
    assert model.fc1.out_features == 4

    good = ActivationTracker(model, activations={"fc1": _fixed([0.0, 4.0, 1.0, 3.0])})
    model(torch.randn(2, 3))
    delete_dead_neurons(model, good, percent=50)
    assert model.fc1.out_features == 2
    with pytest.raises(ValueError, match="length"):
        delete_dead_neurons(model, good, percent=50)


def test_conv_batchnorm_channels_follow_the_kept_neurons() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, kernel_size=1)
            self.act = nn.ReLU()
            self.bn = nn.BatchNorm2d(4)
            self.conv2 = nn.Conv2d(4, 2, kernel_size=1)

        def forward(self, x):
            return self.conv2(self.bn(self.act(self.conv1(x))))

    model = Net().eval()
    _constant(model.conv1, [-5.0, -4.0, 1.0, 2.0])
    with torch.no_grad():
        model.bn.running_mean.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
        model.bn.running_var.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        model.bn.weight.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        model.bn.bias.copy_(torch.tensor([5.0, 6.0, 7.0, 8.0]))
        model.bn.num_batches_tracked.fill_(7)
    tracker = ActivationTracker(model)
    model(torch.randn(2, 1, 2, 2))
    delete_dead_neurons(model, tracker, percent=50)
    # Both leading channels are dead ReLUs. Keep channels 2 and 3.
    assert model.conv1.out_channels == 2
    assert model.conv2.in_channels == 2
    assert model.conv2.out_channels == 2
    assert model.bn.num_features == 2
    assert torch.equal(model.bn.running_mean, torch.tensor([30.0, 40.0]))
    assert torch.equal(model.bn.running_var, torch.tensor([3.0, 4.0]))
    assert torch.equal(model.bn.weight, torch.tensor([3.0, 4.0]))
    assert torch.equal(model.bn.bias, torch.tensor([7.0, 8.0]))
    assert int(model.bn.num_batches_tracked) == 7
    assert torch.isfinite(model(torch.randn(2, 1, 2, 2))).all()


def test_conv_to_linear_keeps_channel_blocks_and_optimizer_moments() -> None:
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 4, kernel_size=1)
            self.act = nn.ReLU()
            self.fc = nn.Linear(4 * 2 * 2, 2)

        def forward(self, x):
            return self.fc(torch.flatten(self.act(self.conv(x)), 1))

    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    tracker = ActivationTracker(model, activations={"conv": _fixed([0.0, 5.0, 1.0, 4.0])})
    inputs = torch.randn(8, 1, 2, 2)
    targets = torch.randn(8, 2)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.MSELoss()(model(inputs), targets)
        loss.backward()
        optimizer.step()
    old_conv = optimizer.state[model.conv.weight]["exp_avg"].clone()
    old_sq = optimizer.state[model.conv.weight]["exp_avg_sq"].clone()
    old_fc = optimizer.state[model.fc.weight]["exp_avg"].clone()
    old_weight = model.fc.weight.detach().clone()
    example = inputs[:1]
    returned = delete_dead_neurons(model, tracker, optimizer, percent=50, example_inputs=example)
    assert returned is optimizer
    # Scores [0, 5, 1, 4] drop channels 1 and 3. Keep 0 and 2. Spatial block is 4.
    assert model.conv.out_channels == 2
    assert model.fc.in_features == 8
    assert model.fc.out_features == 2
    assert torch.equal(model.fc.weight[:, 0:4], old_weight[:, 0:4])
    assert torch.equal(model.fc.weight[:, 4:8], old_weight[:, 8:12])
    moment = optimizer.state[model.conv.weight]["exp_avg"]
    assert torch.equal(moment[0], old_conv[0])
    assert torch.equal(moment[1], old_conv[2])
    assert torch.equal(optimizer.state[model.conv.weight]["exp_avg_sq"][0], old_sq[0])
    new_fc = optimizer.state[model.fc.weight]["exp_avg"]
    assert torch.equal(new_fc[:, 0:4], old_fc[:, 0:4])
    assert torch.equal(new_fc[:, 4:8], old_fc[:, 8:12])
    before = model.conv.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = nn.MSELoss()(model(inputs), targets)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.conv.weight.detach())


@pytest.mark.parametrize("opt_name", ["adam", "sgd"])
def test_optimizer_moments_follow_kept_neurons_and_training_continues(opt_name: str) -> None:
    torch.manual_seed(0)
    model = Stack()
    if opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        moment = "exp_avg"
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
        moment = "momentum_buffer"
    tracker = ActivationTracker(
        model,
        activations={
            "fc1": _fixed([0.0, 5.0, 1.0, 4.0]),
            "fc2": _fixed([1.0, 0.0, 5.0, 0.0, 4.0, 0.0]),
        },
    )
    inputs = torch.randn(8, 4)
    targets = torch.randn(8, 2)
    criterion = nn.MSELoss()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

    old_fc1 = optimizer.state[model.fc1.weight][moment].clone()
    old_fc1_b = optimizer.state[model.fc1.bias][moment].clone()
    old_fc2 = optimizer.state[model.fc2.weight][moment].clone()
    old_fc2_b = optimizer.state[model.fc2.bias][moment].clone()
    old_fc3 = optimizer.state[model.fc3.weight][moment].clone()
    old_fc3_b = optimizer.state[model.fc3.bias][moment].clone()
    assert old_fc1.abs().sum() > 0

    delete_dead_neurons(model, tracker, optimizer, percent=50)
    # fc1 scores [0, 5, 1, 4] drop 1 and 3, keep [0, 2].
    # fc2 scores [1, 0, 5, 0, 4, 0] drop 2, 4, 0, keep [1, 3, 5].
    assert model.fc1.out_features == 2
    assert model.fc2.in_features == 2
    assert model.fc2.out_features == 3
    assert model.fc3.in_features == 3
    assert model.fc3.out_features == 2

    new_fc1 = optimizer.state[model.fc1.weight][moment]
    assert torch.equal(new_fc1[0], old_fc1[0])
    assert torch.equal(new_fc1[1], old_fc1[2])
    new_b1 = optimizer.state[model.fc1.bias][moment]
    assert torch.equal(new_b1[0], old_fc1_b[0])
    assert torch.equal(new_b1[1], old_fc1_b[2])

    new_fc2 = optimizer.state[model.fc2.weight][moment]
    keep_rows = [1, 3, 5]
    keep_cols = [0, 2]
    for row, src_row in enumerate(keep_rows):
        for col, src_col in enumerate(keep_cols):
            assert torch.equal(new_fc2[row, col], old_fc2[src_row, src_col])
    new_b2 = optimizer.state[model.fc2.bias][moment]
    assert torch.equal(new_b2, old_fc2_b[keep_rows])

    new_fc3 = optimizer.state[model.fc3.weight][moment]
    assert torch.equal(new_fc3, old_fc3[:, keep_rows])
    assert torch.equal(optimizer.state[model.fc3.bias][moment], old_fc3_b)
    if opt_name == "adam":
        assert optimizer.state[model.fc2.weight]["exp_avg_sq"].shape == model.fc2.weight.shape

    live = {id(param) for param in model.parameters()}
    for group in optimizer.param_groups:
        for param in group["params"]:
            assert id(param) in live
            state = optimizer.state[param]
            for value in state.values():
                if torch.is_tensor(value) and value.ndim == param.ndim and value.numel() == param.numel():
                    assert value.shape == param.shape

    before = model.fc2.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(inputs), targets)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.fc2.weight.detach())


def test_adam_second_moment_is_index_mapped() -> None:
    torch.manual_seed(0)
    model = ActMLP(nn.ReLU(), width=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    tracker = ActivationTracker(model, activations={"fc1": _fixed([0.0, 5.0, 1.0, 4.0])})
    inputs = torch.randn(8, 3)
    targets = torch.randn(8, 2)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        nn.MSELoss()(model(inputs), targets).backward()
        optimizer.step()
    old = optimizer.state[model.fc1.weight]["exp_avg_sq"].clone()
    old_out = optimizer.state[model.fc2.weight]["exp_avg_sq"].clone()
    delete_dead_neurons(model, tracker, optimizer, percent=50)
    new = optimizer.state[model.fc1.weight]["exp_avg_sq"]
    assert torch.equal(new[0], old[0])
    assert torch.equal(new[1], old[2])
    mapped = optimizer.state[model.fc2.weight]["exp_avg_sq"]
    assert torch.equal(mapped[:, 0], old_out[:, 0])
    assert torch.equal(mapped[:, 1], old_out[:, 2])


def test_fan_out_updates_every_consumer() -> None:
    torch.manual_seed(0)

    class Fan(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.act = nn.ReLU()
            self.left = nn.Linear(4, 2)
            self.right = nn.Linear(4, 2)

        def forward(self, x):
            hidden = self.act(self.fc1(x))
            return self.left(hidden) + self.right(hidden)

    model = Fan()
    _constant(model.fc1, [-5.0, 1.0, -4.0, 2.0])
    old_left = model.left.weight.detach().clone()
    old_right = model.right.weight.detach().clone()
    inputs = torch.randn(5, 4)
    before = model(inputs).detach()
    tracker = ActivationTracker(model)
    model(inputs)
    example = inputs[:1]
    delete_dead_neurons(model, tracker, percent=50, example_inputs=example)
    assert model.fc1.out_features == 2
    assert model.left.in_features == 2
    assert model.right.in_features == 2
    assert model.left.out_features == 2
    assert model.right.out_features == 2
    assert torch.equal(model.left.weight[:, 0], old_left[:, 1])
    assert torch.equal(model.left.weight[:, 1], old_left[:, 3])
    assert torch.equal(model.right.weight[:, 0], old_right[:, 1])
    assert torch.equal(model.right.weight[:, 1], old_right[:, 3])
    assert torch.allclose(before, model(inputs), rtol=1e-5, atol=1e-6)


def test_skip_connection_keeps_the_residual_width() -> None:
    torch.manual_seed(0)

    class ResHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(8, 8)
            self.act = nn.ReLU()
            self.down = nn.Linear(8, 8)
            self.head = nn.Linear(8, 2)

        def forward(self, x):
            return self.head(x + self.down(self.act(self.up(x))))

    model = ResHead()
    _constant(model.up, [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    with torch.no_grad():
        model.down.weight.zero_()
        model.down.bias.fill_(-3.0)
    inputs = torch.randn(4, 8)
    before = model(inputs).detach()
    tracker = ActivationTracker(model)
    model(inputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    delete_dead_neurons(model, tracker, optimizer, percent=50, example_inputs=inputs[:1])
    assert model.up.out_features == 4
    assert model.down.in_features == 4
    assert model.down.out_features == 8
    assert model.head.in_features == 8
    assert model.head.out_features == 2
    assert torch.allclose(before, model(inputs), rtol=1e-5, atol=1e-6)
    optimizer.zero_grad(set_to_none=True)
    loss = model(inputs).sum()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_bottleneck_prunes_the_middle_and_leaves_the_skip() -> None:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(8, 4, kernel_size=1)
            self.act1 = nn.ReLU()
            self.bn1 = nn.BatchNorm2d(4)
            self.conv2 = nn.Conv2d(4, 4, kernel_size=1)
            self.act2 = nn.ReLU()
            self.bn2 = nn.BatchNorm2d(4)
            self.conv3 = nn.Conv2d(4, 8, kernel_size=1)
            self.bn3 = nn.BatchNorm2d(8)

        def forward(self, x):
            hidden = self.bn1(self.act1(self.conv1(x)))
            hidden = self.bn2(self.act2(self.conv2(hidden)))
            return x + self.bn3(self.conv3(hidden))

    model = Block().eval()
    _constant(model.conv1, [-5.0, -4.0, 1.0, 2.0])
    _constant(model.conv2, [-3.0, 3.0, -2.0, 4.0])
    with torch.no_grad():
        model.bn1.running_mean.copy_(torch.arange(4, dtype=torch.float32))
        model.bn2.running_mean.copy_(torch.arange(10, 14, dtype=torch.float32))
        model.bn3.running_mean.copy_(torch.arange(8, dtype=torch.float32))
    tracker = ActivationTracker(model)
    inputs = torch.randn(2, 8, 2, 2)
    model(inputs)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    delete_dead_neurons(model, tracker, optimizer, percent=50, example_inputs=inputs[:1])
    assert model.conv1.out_channels == 2
    assert torch.equal(model.conv1.bias, torch.tensor([1.0, 2.0]))
    assert torch.equal(model.bn1.running_mean, torch.tensor([2.0, 3.0]))
    assert model.conv2.in_channels == 2
    assert model.conv2.out_channels == 2
    assert torch.equal(model.conv2.bias, torch.tensor([3.0, 4.0]))
    assert torch.equal(model.bn2.running_mean, torch.tensor([11.0, 13.0]))
    assert model.conv3.in_channels == 2
    assert model.conv3.out_channels == 8
    assert model.bn3.num_features == 8
    assert torch.equal(model.bn3.running_mean, torch.arange(8, dtype=torch.float32))
    assert torch.isfinite(model(inputs)).all()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(inputs).sum()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_grouped_source_is_skipped_and_grouped_destination_is_rejected() -> None:
    class Source(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 4, 1, groups=4)
            self.act = nn.ReLU()
            self.conv2 = nn.Conv2d(4, 2, 1)

        def forward(self, x):
            return self.conv2(self.act(self.conv1(x)))

    source = Source()
    tracker = ActivationTracker(source)
    source(torch.randn(2, 4, 2, 2))
    delete_dead_neurons(source, tracker, percent=100, min_width=1)
    assert source.conv1.out_channels == 4
    assert source.conv2.in_channels == 4

    class Destination(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, 1)
            self.act = nn.ReLU()
            self.conv2 = nn.Conv2d(4, 4, 1, groups=4)
            self.fc = nn.Linear(4 * 2 * 2, 2)

        def forward(self, x):
            x = self.conv2(self.act(self.conv1(x)))
            return self.fc(torch.flatten(x, 1))

    destination = Destination()
    _constant(destination.conv1, [-5.0, 1.0, -4.0, 2.0])
    dest_tracker = ActivationTracker(destination)
    destination(torch.randn(2, 1, 2, 2))
    with pytest.raises(ValueError, match="grouped"):
        delete_dead_neurons(destination, dest_tracker, percent=50)
    assert destination.conv1.out_channels == 4
    assert destination.conv2.in_channels == 4


def test_split_graph_deletes_dead_neurons_before_splitting() -> None:
    class Res(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(4, 4)
            self.act = nn.ReLU()
            self.down = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down(self.act(self.up(x)))

    model = Res()
    with torch.no_grad():
        model.up.weight.zero_()
        model.up.bias.copy_(torch.tensor([-5.0, 2.0, -4.0, 1.0]))
    tracker = ActivationTracker(model)
    inputs = torch.randn(3, 4)
    model(inputs)
    split_graph(
        model,
        inputs[:1],
        {"up.bias": torch.tensor([100.0, 50.0, 0.01, 0.01])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=0.5,
        bias_nudge=0.0,
        tracker=tracker,
    )
    assert torch.equal(model.up.bias, torch.tensor([2.0, 2.0, 1.0]))
    assert model.down.in_features == 3
    assert model.down.out_features == 4
    assert torch.isfinite(model(inputs)).all()


def test_split_ffn_deletes_dead_hidden_units_before_splitting() -> None:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(4, 4)
            self.act = nn.GELU()
            self.down = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down(self.act(self.up(x)))

    model = Block()
    with torch.no_grad():
        model.up.weight.zero_()
        model.up.bias.copy_(torch.tensor([-30.0, 2.0, -20.0, 3.0]))
    tracker = ActivationTracker(model)
    inputs = torch.randn(3, 4)
    model(inputs)
    split_ffn_neurons(
        model,
        {"up.bias": torch.tensor([100.0, 80.0, 0.01, 0.01])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=0.5,
        bias_nudge=0.0,
        pair_names=(("up", "down"),),
        tracker=tracker,
    )
    assert torch.equal(model.up.bias, torch.tensor([2.0, 2.0, 3.0]))
    assert model.down.in_features == 3
    assert model.down.out_features == 4
    assert torch.isfinite(model(inputs)).all()


def test_layernorm_between_neurons_is_rejected_without_editing() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.norm = nn.LayerNorm(4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(self.norm(torch.relu(self.fc1(x))))

    model = Net()
    tracker = ActivationTracker(model, activations={"fc1": "relu"})
    _constant(model.fc1, [-5.0, 1.0, -4.0, 2.0])
    model(torch.randn(2, 4))
    with pytest.raises(NotImplementedError, match="LayerNorm"):
        delete_dead_neurons(model, tracker, percent=50)
    assert model.fc1.out_features == 4
