# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Rerun the limited-time CIFAR-10 trial on the current splitnn package.

Protocol, from Research/Limited Time Trial:

* Test: Conv 300 -> 25 -> Linear 15 -> 10. Thirty dice rolls of 10 batches,
  counted inside a 7-minute budget. After each completed epoch, split neurons.
* Control: a fresh network built at the width that test run finished with.
  No dice roll and no splitting. Same 7-minute budget.
* Record the last epoch that finished inside the budget: its training loss
  and full test-set accuracy.

The modern cutoff is ``mean * (1 + cutoffadd)`` rather than the 2021 absolute
threshold. ``cutoffadd=0.15`` is the setting used here. Head count and the
research folder are otherwise unchanged.

    python examples/cifar10_limited_trial.py
    MINUTES=0.5 RUNS=1 python examples/cifar10_limited_trial.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import splitnn

MINUTES = float(os.environ.get("MINUTES", "7"))
RUNS = int(os.environ.get("RUNS", "10"))
ROLLS = int(os.environ.get("ROLLS", "30"))
DICE_BATCHES = int(os.environ.get("DICE_BATCHES", "10"))
CUTOFFADD = float(os.environ.get("CUTOFFADD", "0.15"))
BATCH = int(os.environ.get("BATCH", "128"))
OUT = Path(os.environ.get("OUT", "cifar10_limited_trial.json"))


class Net(nn.Module):
    def __init__(self, conv1: int = 300, conv2: int = 25, hidden: int = 15) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, conv1, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(conv1, conv2, 5)
        self.fc1 = nn.Linear(conv2 * 5 * 5, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def widths(model: Net) -> dict[str, int]:
    return {
        "conv1": model.conv1.out_channels,
        "conv2": model.conv2.out_channels,
        "fc1": model.fc1.out_features,
        "parameters": splitnn.count_parameters(model),
    }


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        predicted = model(inputs).argmax(dim=1)
        correct += int((predicted == targets).sum())
        total += int(targets.size(0))
    model.train()
    return 100.0 * correct / total


def train_budget(
    model: Net,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    seconds: float,
    split: bool,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    deadline = time.perf_counter() + seconds
    if split:
        splitnn.roll_dice(
            model,
            criterion,
            train_loader,
            batches=DICE_BATCHES,
            rolls=ROLLS,
            device=device,
            seed=seed,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    last = None
    epoch = 0
    while time.perf_counter() < deadline:
        model.train()
        accumulated: dict[str, torch.Tensor] = {}
        total = 0.0
        seen = 0
        for inputs, targets in train_loader:
            if time.perf_counter() >= deadline:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            if split:
                splitnn.accumulate_gradients(model, accumulated)
            optimizer.step()
            total += float(loss.detach()) * targets.size(0)
            seen += int(targets.size(0))
        if seen < len(train_loader.dataset):
            break
        epoch += 1
        train_loss = total / seen
        test_acc = accuracy(model, test_loader, device)
        shape = widths(model)
        last = {
            "epoch": epoch,
            "train_loss": train_loss,
            "test_accuracy": test_acc,
            **shape,
        }
        print(
            f"  epoch {epoch} loss {train_loss:.4f} acc {test_acc:.2f}% "
            f"params {shape['parameters']} conv {shape['conv1']}/{shape['conv2']} fc {shape['fc1']}",
            flush=True,
        )
        if split and time.perf_counter() < deadline:
            splitnn.gradients_average(accumulated, seen)
            returned = splitnn.split_neurons(
                model,
                accumulated,
                optimizer,
                splits=1,
                cutoffadd=CUTOFFADD,
                cutoffrem=1.0,
                max_params=12_000_000,
                verbose=0,
            )
            if returned is not None:
                optimizer = returned
    if last is None:
        raise RuntimeError("no epoch finished inside the time budget")
    last["seconds"] = seconds - max(0.0, deadline - time.perf_counter())
    return last


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    root = Path("./data")
    train_set = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=BATCH, shuffle=False, num_workers=2)
    seconds = MINUTES * 60
    print(
        f"device {device}  budget {MINUTES} min  runs {RUNS}  rolls {ROLLS}  cutoffadd {CUTOFFADD}",
        flush=True,
    )
    results = {"minutes": MINUTES, "runs": [], "device": str(device), "cutoffadd": CUTOFFADD, "rolls": ROLLS}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    done = len(results["runs"])
    for index in range(done, RUNS):
        print(f"\nrun {index} test", flush=True)
        test = train_budget(Net(), train_loader, test_loader, device, seconds, split=True, seed=index)
        print(f"run {index} control at {test['conv1']}/{test['conv2']}/{test['fc1']}", flush=True)
        control = train_budget(
            Net(test["conv1"], test["conv2"], test["fc1"]),
            train_loader,
            test_loader,
            device,
            seconds,
            split=False,
            seed=1000 + index,
        )
        row = {"index": index, "test": test, "control": control}
        results["runs"].append(row)
        OUT.write_text(json.dumps(results, indent=2))
        print(
            f"run {index} test acc {test['test_accuracy']:.2f} loss {test['train_loss']:.4f} | "
            f"control acc {control['test_accuracy']:.2f} loss {control['train_loss']:.4f}",
            flush=True,
        )
    tests = [row["test"] for row in results["runs"]]
    controls = [row["control"] for row in results["runs"]]
    mean_test_acc = sum(row["test_accuracy"] for row in tests) / len(tests)
    mean_control_acc = sum(row["test_accuracy"] for row in controls) / len(controls)
    mean_test_loss = sum(row["train_loss"] for row in tests) / len(tests)
    mean_control_loss = sum(row["train_loss"] for row in controls) / len(controls)
    summary = {
        "test_accuracy": mean_test_acc,
        "control_accuracy": mean_control_acc,
        "accuracy_increase_pct": 100.0 * (mean_test_acc - mean_control_acc) / mean_control_acc,
        "test_loss": mean_test_loss,
        "control_loss": mean_control_loss,
        "loss_decrease_pct": 100.0 * (mean_control_loss - mean_test_loss) / mean_control_loss,
    }
    results["summary"] = summary
    OUT.write_text(json.dumps(results, indent=2))
    print(
        f"\nmean accuracy {mean_test_acc:.2f}% vs {mean_control_acc:.2f}% "
        f"({summary['accuracy_increase_pct']:+.2f}% relative)\n"
        f"mean loss {mean_test_loss:.4f} vs {mean_control_loss:.4f} "
        f"({summary['loss_decrease_pct']:+.2f}% relative decrease)",
        flush=True,
    )


if __name__ == "__main__":
    main()
