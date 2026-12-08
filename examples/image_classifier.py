# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""MNIST or CIFAR-10 with one device path, dice roll, and neuron splitting.

Forward widths come from ``torch.flatten``, not from a hard-coded view, so a
split can change channel counts without a second model definition. On CUDA the
loader pins memory and batches move with ``non_blocking=True``.

    python examples/image_classifier.py --dataset mnist --epochs 1 --max-steps 30
    python examples/image_classifier.py --dataset cifar10 --epochs 1 --max-steps 20
"""

from __future__ import annotations

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

import splitnn


class Net(nn.Module):
    def __init__(self, in_channels: int, spatial: int, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        flat = 16 * (spatial // 4) * (spatial // 4)
        self.fc1 = nn.Linear(flat, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def _dataset(name: str, root: str):
    try:
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise SystemExit("Install torchvision to run this example: pip install torchvision") from exc

    if name == "mnist":
        transform = transforms.ToTensor()
        train = datasets.MNIST(root, train=True, download=True, transform=transform)
        test = datasets.MNIST(root, train=False, download=True, transform=transform)
        return train, test, 1, 28, 10
    if name == "cifar10":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        train = datasets.CIFAR10(root, train=True, download=True, transform=transform)
        test = datasets.CIFAR10(root, train=False, download=True, transform=transform)
        return train, test, 3, 32, 10
    raise SystemExit(f"unknown dataset {name}")


def _accuracy(model: nn.Module, loader: DataLoader, device: torch.device, pin: bool, limit: int) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=pin)
            targets = targets.to(device, non_blocking=pin)
            predicted = model(inputs).argmax(dim=1)
            correct += int((predicted == targets).sum())
            total += int(targets.size(0))
            if limit and total >= limit:
                break
    model.train()
    return 100.0 * correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--data", default="./data")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--rolls", type=int, default=4)
    parser.add_argument("--batches", type=int, default=2, help="minibatches scored per dice roll")
    parser.add_argument("--max-steps", type=int, default=0, help="stop each epoch after this many steps; 0 means all")
    parser.add_argument("--cutoffadd", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=-1, help="-1 uses the device default")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = None if args.workers < 0 else args.workers
    loader_kw = splitnn.loader_kwargs(device, num_workers=workers)
    pin = bool(loader_kw["pin_memory"])

    train_set, test_set, in_ch, spatial, classes = _dataset(args.dataset, args.data)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, **loader_kw
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False, **loader_kw
    )

    model = Net(in_ch, spatial, classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"{args.dataset} on {device}  parameters {splitnn.count_parameters(model)}")
    splitnn.roll_dice(
        model,
        criterion,
        train_loader,
        batches=args.batches,
        rolls=args.rolls,
        device=device,
        verbose=True,
    )

    for epoch in range(args.epochs):
        model.train()
        accumulated: dict[str, torch.Tensor] = {}
        total = 0.0
        seen = 0
        for step, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=pin)
            targets = targets.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            splitnn.accumulate_gradients(model, accumulated)
            optimizer.step()
            total += float(loss.detach()) * targets.size(0)
            seen += int(targets.size(0))
            if args.max_steps and step + 1 >= args.max_steps:
                break
        splitnn.gradients_average(accumulated, seen)
        probe = next(iter(test_loader))
        probe_x = probe[0][:32].to(device)
        model.eval()
        with torch.no_grad():
            before = model(probe_x).clone()
        optimizer = splitnn.split_neurons(
            model,
            accumulated,
            optimizer,
            splits=1,
            cutoffadd=args.cutoffadd,
            cutoffrem=1.0,
            verbose=1,
        )
        model.eval()
        with torch.no_grad():
            delta = (before - model(probe_x)).abs().max().item()
        accuracy = _accuracy(model, test_loader, device, pin, limit=1000)
        print(
            f"epoch {epoch}  loss {total / seen:.4f}  "
            f"acc@1k {accuracy:.2f}%  |delta| {delta:.3e}  "
            f"parameters {splitnn.count_parameters(model)}"
        )
        print(splitnn.layer_sizes(model))


if __name__ == "__main__":
    main()
