# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""FFN hidden splits keep a transformer's output and its residual width."""

import torch
from torch import nn

from splitnn import DEFAULT_BIAS_NUDGE, split_ffn_neurons


def _encoder(norm_first: bool = True) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=16,
        nhead=4,
        dim_feedforward=32,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=norm_first,
    )
    return nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)


def _hot(bias: torch.Tensor) -> torch.Tensor:
    scores = torch.full_like(bias, 0.01)
    scores[0] = 100.0
    return scores


def _scores(model: nn.Module) -> dict[str, torch.Tensor]:
    accumulated = {}
    for name, module in model.named_modules():
        if name.endswith("linear1") and isinstance(module, nn.Linear) and module.bias is not None:
            accumulated[f"{name}.bias"] = _hot(module.bias)
    return accumulated


def test_exact_ffn_split_preserves_output_and_residual_width() -> None:
    torch.manual_seed(0)
    model = _encoder(norm_first=True)
    tokens = torch.randn(2, 5, 16)
    model.eval()
    with torch.no_grad():
        before = model(tokens).clone()
    attention = model.layers[0].self_attn.out_proj.weight
    norm = model.layers[0].norm1.weight
    split_ffn_neurons(
        model,
        _scores(model),
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
    )
    assert model.layers[0].linear1.out_features == 33
    assert model.layers[0].linear2.in_features == 33
    assert model.layers[0].linear2.out_features == 16
    assert model.layers[0].norm1.normalized_shape == (16,)
    assert model.layers[0].self_attn.out_proj.weight is attention
    assert model.layers[0].norm1.weight is norm
    model.eval()
    with torch.no_grad():
        after = model(tokens)
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)


def test_default_nudge_on_post_norm_stays_close() -> None:
    torch.manual_seed(1)
    model = _encoder(norm_first=False)
    tokens = torch.randn(2, 4, 16)
    model.eval()
    with torch.no_grad():
        before = model(tokens).clone()
        original = model.layers[0].linear1.bias[0].clone()
    split_ffn_neurons(
        model,
        _scores(model),
        optimizer=None,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
    )
    pair = model.layers[0].linear1.bias[:2]
    assert torch.allclose(pair[0], original + DEFAULT_BIAS_NUDGE)
    assert torch.allclose(pair[1], original - DEFAULT_BIAS_NUDGE)
    model.eval()
    with torch.no_grad():
        delta = (before - model(tokens)).abs().max()
    assert delta < 1e-3, float(delta)


def test_custom_ffn_names_and_training_after_split() -> None:
    torch.manual_seed(0)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(16)
            self.up = nn.Linear(16, 24)
            self.down = nn.Linear(24, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            hidden = torch.nn.functional.gelu(self.up(self.norm(x)))
            return x + self.down(hidden)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = Block()
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.block(x))

    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    inputs = torch.randn(8, 3, 16)
    targets = torch.randn(8, 3, 4)
    loss_fn = nn.MSELoss()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()
    up_moment = optimizer.state[model.block.up.weight]["exp_avg"].clone()
    returned = split_ffn_neurons(
        model,
        {"block.up.bias": _hot(model.block.up.bias)},
        optimizer,
        splits=1,
        cutoffadd=0.5,
        cutoffrem=1.0,
        bias_nudge=0.0,
        pair_names=(("up", "down"),),
    )
    assert returned is optimizer
    assert model.block.down.out_features == 16
    moment = optimizer.state[model.block.up.weight]["exp_avg"]
    assert moment.shape == model.block.up.weight.shape
    assert torch.allclose(moment[0], up_moment[0])
    assert torch.allclose(moment[1], up_moment[0])
    before = model.block.up.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.block.up.weight.detach())


def test_missing_ffn_raises() -> None:
    model = nn.Linear(4, 4)
    try:
        split_ffn_neurons(model, {}, optimizer=None)
    except ValueError as exc:
        assert "2203.06211" in str(exc)
    else:
        raise AssertionError("expected ValueError")
