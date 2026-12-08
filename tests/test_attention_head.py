# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Doubling one attention head keeps the block output and the residual width."""

import torch
from torch import nn

from splitnn import (
    MultiHeadAttention,
    accumulate_head_losses,
    adopt_multihead_attention,
    split_attention_heads,
)


def _encoder() -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=16,
        nhead=4,
        dim_feedforward=32,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)


def test_adopted_encoder_matches_and_doubling_one_head_preserves_output() -> None:
    torch.manual_seed(0)
    model = _encoder()
    tokens = torch.randn(2, 5, 16)
    model.eval()
    with torch.no_grad():
        original = model(tokens).clone()
    replaced = adopt_multihead_attention(model)
    assert replaced == 2
    with torch.no_grad():
        adopted = model(tokens).clone()
    assert torch.allclose(original, adopted, rtol=1e-4, atol=1e-5)

    ffn_weight = model.layers[0].linear1.weight
    norm_weight = model.layers[0].norm1.weight
    losses = {
        "layers.0.self_attn": torch.tensor([0.01, 100.0, 0.01, 0.01]),
        "layers.1.self_attn": torch.tensor([0.01, 0.01, 0.01, 100.0]),
    }
    split_attention_heads(model, losses, optimizer=None, splits=1, cutoffadd=0.5, bias_nudge=0.0)
    assert model.layers[0].self_attn.num_heads == 5
    assert model.layers[1].self_attn.num_heads == 5
    assert model.layers[0].linear1.out_features == 32
    assert model.layers[0].norm1.normalized_shape == (16,)
    assert model.layers[0].linear1.weight is ffn_weight
    assert model.layers[0].norm1.weight is norm_weight
    # Head 1 was the high-loss head in layer 0, so slots 1 and 2 are copies.
    copied = model.layers[0].self_attn.q_proj.weight
    head_dim = model.layers[0].self_attn.head_dim
    assert torch.allclose(copied[head_dim : 2 * head_dim], copied[2 * head_dim : 3 * head_dim])
    model.eval()
    with torch.no_grad():
        after = model(tokens)
    assert torch.allclose(original, after, rtol=1e-4, atol=1e-5)


def test_value_bias_nudge_still_preserves_output() -> None:
    torch.manual_seed(0)
    attn = MultiHeadAttention(16, 4, head_dim=4)
    tokens = torch.randn(2, 6, 16)
    attn.eval()
    with torch.no_grad():
        before, _ = attn(tokens)
    holder = nn.Sequential(attn)
    split_attention_heads(
        holder,
        {"0": torch.tensor([5.0, 0.1, 0.1, 0.1])},
        optimizer=None,
        cutoffadd=0.5,
        bias_nudge=1e-3,
    )
    attn.eval()
    with torch.no_grad():
        after, _ = attn(tokens)
    assert attn.num_heads == 5
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)
    # The two copies of head 0 differ by 2e-3 on the value bias and match on the query.
    assert torch.allclose(attn.q_proj.bias[:4], attn.q_proj.bias[4:8])
    assert torch.allclose(attn.v_proj.bias[:4] - attn.v_proj.bias[4:8], torch.full((4,), 2e-3))


def test_head_losses_stay_separate_and_training_continues() -> None:
    torch.manual_seed(0)
    attn = MultiHeadAttention(16, 4, head_dim=4)
    optimizer = torch.optim.Adam(attn.parameters(), lr=1e-2)
    tokens = torch.randn(4, 5, 16)
    accumulated: dict[str, torch.Tensor] = {}
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        output, _ = attn(tokens)
        loss = output.square().mean()
        loss.backward()
        accumulate_head_losses(attn, accumulated)
        optimizer.step()
    assert "" in accumulated
    assert accumulated[""].shape == (4,)
    assert torch.all(accumulated[""] > 0)
    # A single shared bucket would not have four independent totals. They are
    # not a broadcast of one number.
    assert not torch.allclose(accumulated[""], accumulated[""][:1].expand_as(accumulated[""]))

    accumulated[""] = torch.tensor([0.01, 0.01, 50.0, 0.01])
    attn.eval()
    with torch.no_grad():
        before, _ = attn(tokens)
    old_moment = optimizer.state[attn.q_proj.weight]["exp_avg"].clone()
    split_attention_heads(attn, accumulated, optimizer, cutoffadd=0.5, bias_nudge=0.0)
    attn.eval()
    with torch.no_grad():
        after, _ = attn(tokens)
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)
    moment = optimizer.state[attn.q_proj.weight]["exp_avg"]
    head_dim = attn.head_dim
    # Head 2 was doubled into slots 2 and 3.
    assert torch.allclose(moment[2 * head_dim : 3 * head_dim], old_moment[2 * head_dim : 3 * head_dim])
    assert torch.allclose(moment[3 * head_dim : 4 * head_dim], old_moment[2 * head_dim : 3 * head_dim])
    before_weight = attn.q_proj.weight.detach().clone()
    attn.train()
    optimizer.zero_grad(set_to_none=True)
    output, _ = attn(tokens)
    loss = output.square().mean()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before_weight, attn.q_proj.weight.detach())
