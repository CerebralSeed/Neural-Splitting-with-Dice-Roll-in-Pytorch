# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Short CPU/CUDA run: dice roll, train, split, check the function is unchanged.

The pictures are 8x8. After the pool the conv map is 4x4, which is not the 3x3
kernel, so this also exercises a conv -> linear split that follows ``flatten``.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import splitnn


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(4, 6, 3, padding=1)
        self.fc1 = nn.Linear(6 * 4 * 4, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = torch.relu(self.conv2(x))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Two workers even on CPU: the set is tiny, this is here to exercise the path.
    loader_kw = splitnn.loader_kwargs(device, num_workers=2)
    pin = bool(loader_kw["pin_memory"])

    inputs = torch.randn(128, 1, 8, 8)
    targets = torch.randint(0, 3, (128,))
    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, **loader_kw)

    model = TinyNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"device {device}  parameters {splitnn.count_parameters(model)}  loader {loader_kw}")

    splitnn.roll_dice(
        model,
        criterion,
        loader,
        batches=2,
        rolls=4,
        device=device,
        seed=1,
        verbose=True,
    )

    def run_epoch(split: bool) -> float:
        model.train()
        accumulated: dict[str, torch.Tensor] = {}
        total = 0.0
        seen = 0
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device, non_blocking=pin)
            batch_targets = batch_targets.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_inputs), batch_targets)
            loss.backward()
            splitnn.accumulate_gradients(model, accumulated)
            optimizer.step()
            total += float(loss.detach()) * batch_targets.size(0)
            seen += int(batch_targets.size(0))
        mean_loss = total / seen
        if split:
            # Snapshot in eval, grow with the default +eps/-eps bias nudge, and
            # demand the function stay near the unsplit one.
            probe_x = inputs[:16].to(device)
            model.eval()
            with torch.no_grad():
                before = model(probe_x).clone()
            splitnn.gradients_average(accumulated, seen)
            splitnn.split_neurons(
                model,
                accumulated,
                optimizer,
                splits=1,
                cutoffadd=0.0,
                cutoffrem=1.0,
                max_params=1_000_000,
                verbose=1,
            )
            model.eval()
            with torch.no_grad():
                after = model(probe_x)
            delta = (before - after).abs().max().item()
            print(f"max |delta output| after split: {delta:.3e}")
            if delta > 1e-3:
                raise SystemExit(f"split changed the outputs by {delta}")
        print(f"loss {mean_loss:.4f}  parameters {splitnn.count_parameters(model)}")
        print(f"widths {splitnn.layer_sizes(model)}")
        return mean_loss

    first = run_epoch(split=True)
    # The retargeted optimizer has to accept another epoch, including another split.
    second = run_epoch(split=True)
    third = run_epoch(split=False)
    if not all(math.isfinite(value) for value in (first, second, third)):
        raise SystemExit("loss was not finite")
    if model.conv1.out_channels == 4 and model.conv2.out_channels == 6 and model.fc1.out_features == 8:
        raise SystemExit("cutoffadd=0 did not split any neuron; the smoke run did not exercise growth")
    print("smoke ok")


if __name__ == "__main__":
    main()
