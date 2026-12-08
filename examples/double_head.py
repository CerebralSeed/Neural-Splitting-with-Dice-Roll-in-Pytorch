# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Train a small transformer, score each attention head on its own, double one.

The same tokens go in before and after the split. The block output stays put,
and d_model does not change. Only the head count grows.

Per-head scores are |dL/dh| summed into a separate bucket for each head, then
added across steps. The head above the mean of its layer is the one doubled.

    python examples/double_head.py
"""

from __future__ import annotations

import torch
from torch import nn

import splitnn


class TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(32, 16)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(tokens))


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyBlock().to(device)
    replaced = splitnn.adopt_multihead_attention(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    print(f"replaced {replaced} attention module(s)  parameters {splitnn.count_parameters(model)}")

    tokens = torch.randn(8, 6, 32, device=device)
    target = torch.randn(8, 6, 16, device=device)
    head_losses: dict[str, torch.Tensor] = {}
    model.train()
    total = 0.0
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(tokens), target)
        loss.backward()
        splitnn.accumulate_head_losses(model, head_losses)
        optimizer.step()
        total += float(loss.detach())
    scores = head_losses["encoder.layers.0.self_attn"].detach().cpu()
    print("per-head loss " + " ".join(f"{value:.4f}" for value in scores.tolist()))

    model.eval()
    with torch.no_grad():
        before = model(tokens).clone()
    splitnn.split_attention_heads(
        model,
        head_losses,
        optimizer,
        splits=1,
        cutoffadd=0.0,
        bias_nudge=0.0,
        verbose=1,
    )
    model.eval()
    with torch.no_grad():
        delta = (before - model(tokens)).abs().max().item()
    heads = model.encoder.layers[0].self_attn.num_heads
    width = model.encoder.layers[0].norm1.normalized_shape[0]
    print(f"heads {heads}  d_model {width}  max |delta| {delta:.3e}  loss {total / 4:.4f}")
    if heads == 4:
        raise SystemExit("no head was doubled")
    if width != 32:
        raise SystemExit(f"residual width changed to {width}")
    if delta > 1e-4:
        raise SystemExit(f"doubling a head changed the output by {delta}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(tokens), target)
    loss.backward()
    optimizer.step()
    if not torch.isfinite(loss):
        raise SystemExit("loss was not finite after the split")
    print(f"step after split loss {float(loss.detach()):.4f}")
    print("head double ok")


if __name__ == "__main__":
    main()
