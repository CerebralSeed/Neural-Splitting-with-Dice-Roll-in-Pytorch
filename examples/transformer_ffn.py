# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Train a tiny transformer, split FFN neurons, save the grown model, keep going.

The growth is the per-neuron version of Shen et al., "Staged Training for
Transformer Language Models", https://arxiv.org/abs/2203.06211. Their operator
doubles the residual width of a GPT-2. This script grows only the feed-forward
hidden size, which leaves the block output in place.

    python examples/transformer_ffn.py
"""

from __future__ import annotations

import torch
from torch import nn

import splitnn


class TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, 32)
        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(32, 64)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embed(tokens)))


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyLM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    print(f"device {device}  parameters {splitnn.count_parameters(model)}")

    def one_batch() -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.randint(0, 64, (16, 8), device=device)
        targets = torch.randint(0, 64, (16, 8), device=device)
        return tokens, targets

    def run_steps(steps: int) -> tuple[float, dict[str, torch.Tensor]]:
        model.train()
        accumulated: dict[str, torch.Tensor] = {}
        total = 0.0
        seen = 0
        for _ in range(steps):
            tokens, targets = one_batch()
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            splitnn.accumulate_gradients(model, accumulated)
            optimizer.step()
            total += float(loss.detach()) * targets.numel()
            seen += int(targets.numel())
        splitnn.gradients_average(accumulated, seen)
        return total / seen, accumulated

    loss_before, accumulated = run_steps(5)
    probe, _ = one_batch()
    model.eval()
    with torch.no_grad():
        before = model(probe).clone()

    # cutoffadd=0 splits every hidden unit above the layer mean. Removal is off.
    splitnn.split_ffn_neurons(
        model,
        accumulated,
        optimizer,
        splits=1,
        cutoffadd=0.0,
        cutoffrem=1.0,
        verbose=1,
    )
    model.eval()
    with torch.no_grad():
        delta = (before - model(probe)).abs().max().item()
    hidden = model.encoder.layers[0].linear1.out_features
    print(f"loss {loss_before:.4f}  FFN hidden {hidden}  max |delta logits| {delta:.3e}")
    if delta > 1e-3:
        raise SystemExit(f"FFN split moved the logits by {delta}")
    if hidden == 64:
        raise SystemExit("no feed-forward neuron was split")

    # The grown module is what you ship. A state_dict from this object will not
    # load into a TinyLM() that was built at the old hidden size.
    path = "/tmp/splitnn-grown-transformer.pt"
    torch.save(model, path)
    loaded = torch.load(path, weights_only=False, map_location=device)
    loaded.eval()
    with torch.no_grad():
        reloaded = (loaded(probe) - before).abs().max().item()
    print(f"reloaded checkpoint max |delta| {reloaded:.3e}")
    if reloaded > 1e-3:
        raise SystemExit("checkpoint did not round-trip")

    loss_after, _ = run_steps(3)
    print(f"loss after split {loss_after:.4f}  parameters {splitnn.count_parameters(model)}")
    if loss_after != loss_after:
        raise SystemExit("loss was not finite")
    print("transformer split ok")


if __name__ == "__main__":
    main()
