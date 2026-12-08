# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""A split keeps the tensor that actually enters the next layer.

The final output matching is not enough by itself: these tests read the
activation on the far side of the connection, after the outgoing weights have
been divided and added back together.
"""

import torch
from torch import nn

from splitnn import MultiHeadAttention, split_attention_heads, split_ffn_neurons, split_neurons


def _watch(module: nn.Module) -> tuple[list[torch.Tensor], torch.utils.hooks.RemovableHandle]:
    seen: list[torch.Tensor] = []

    def pre(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        seen.append(args[0].detach().clone())

    return seen, module.register_forward_pre_hook(pre)


def _close(before: torch.Tensor, after: torch.Tensor) -> None:
    assert before.shape == after.shape
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)


class Stack(nn.Module):
    """Attention, then a feed-forward block, then a linear the splits do not own."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(16, 4, head_dim=4)
        self.norm_attn = nn.LayerNorm(16)
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)
        self.norm_ff = nn.LayerNorm(16)
        self.next = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attn(self.norm_attn(x))
        x = x + attended
        hidden = torch.nn.functional.gelu(self.up(self.norm_ff(x)))
        x = x + self.down(hidden)
        return self.next(x)


def test_doubling_a_head_preserves_the_activation_into_the_ffn_and_the_next_layer() -> None:
    torch.manual_seed(0)
    model = Stack()
    inputs = torch.randn(2, 6, 16)
    into_ffn, ffn_hook = _watch(model.up)
    into_next, next_hook = _watch(model.next)
    model.eval()
    with torch.no_grad():
        before = model(inputs).clone()
    into_ffn_before = into_ffn[-1]
    into_next_before = into_next[-1]
    next_weight = model.next.weight
    up_weight = model.up.weight

    split_attention_heads(
        model,
        {"attn": torch.tensor([0.01, 100.0, 0.01, 0.01])},
        optimizer=None,
        cutoffadd=0.5,
        bias_nudge=0.0,
    )
    assert model.attn.num_heads == 5
    assert model.up.weight is up_weight
    assert model.next.weight is next_weight
    with torch.no_grad():
        after = model(inputs)
    _close(into_ffn_before, into_ffn[-1])
    _close(into_next_before, into_next[-1])
    _close(before, after)
    ffn_hook.remove()
    next_hook.remove()


def test_ffn_split_preserves_the_activation_into_the_following_linear() -> None:
    torch.manual_seed(0)
    model = Stack()
    inputs = torch.randn(2, 6, 16)
    into_next, hook = _watch(model.next)
    model.eval()
    with torch.no_grad():
        before = model(inputs).clone()
    into_next_before = into_next[-1]
    next_weight = model.next.weight

    split_ffn_neurons(
        model,
        {"up.bias": torch.tensor([100.0, *([0.01] * 31)])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
        pair_names=(("up", "down"),),
    )
    assert model.up.out_features == 33
    assert model.down.out_features == 16
    assert model.next.weight is next_weight
    with torch.no_grad():
        after = model(inputs)
    _close(into_next_before, into_next[-1])
    _close(before, after)
    hook.remove()


def test_head_then_ffn_split_both_leave_the_next_layer_input_unchanged() -> None:
    torch.manual_seed(1)
    model = Stack()
    inputs = torch.randn(3, 4, 16)
    into_next, hook = _watch(model.next)
    model.eval()
    with torch.no_grad():
        before = model(inputs).clone()
    first = into_next[-1]

    split_attention_heads(
        model,
        {"attn": torch.tensor([8.0, 0.1, 0.1, 0.1])},
        optimizer=None,
        cutoffadd=0.5,
        bias_nudge=1e-3,
    )
    with torch.no_grad():
        model(inputs)
    _close(first, into_next[-1])

    scores = torch.full((model.up.out_features,), 0.01)
    scores[0] = 100.0
    split_ffn_neurons(
        model,
        {"up.bias": scores},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
        pair_names=(("up", "down"),),
    )
    with torch.no_grad():
        after = model(inputs)
    _close(first, into_next[-1])
    _close(before, after)
    assert model.next.weight.shape == (5, 16)
    hook.remove()


def test_linear_split_preserves_the_activation_into_a_layer_past_the_consumer() -> None:
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 4)
            self.fc2 = nn.Linear(4, 6)
            self.tail = nn.Linear(6, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.tail(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    model = Net()
    inputs = torch.randn(5, 8)
    into_tail, hook = _watch(model.tail)
    with torch.no_grad():
        before = model(inputs).clone()
    into_tail_before = into_tail[-1]
    tail_weight = model.tail.weight
    split_neurons(
        model,
        {"fc1.bias": torch.tensor([100.0, 0.01, 0.01, 0.01])},
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.fc2.in_features == 5
    assert model.tail.weight is tail_weight
    with torch.no_grad():
        after = model(inputs)
    _close(into_tail_before, into_tail[-1])
    _close(before, after)
    hook.remove()
