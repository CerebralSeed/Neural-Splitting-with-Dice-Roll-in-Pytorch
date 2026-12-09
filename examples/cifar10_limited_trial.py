# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Three-arm CIFAR-10 study: dice+split, split only, and a full-width control.

Timed mode matches the 2021 limited-time trial. Each run has a wall-clock
budget (default 7 minutes). Dice-roll time counts against the ``dice_split``
budget. The last epoch that finishes inside the budget is the result.

Untimed mode matches the 2021 unlimited-time rule. Training continues until
test accuracy peaks, then for twice as many epochs as it took to reach that
peak. A new peak extends the window. ``MAX_EPOCHS`` (default 100) is a hard
cap.

Arms are interleaved (dice_split, split, control) so a slow drift in GPU
speed does not land on one arm. Run index ``i`` uses seed ``i`` for every
arm. The control for index ``i`` is built at the width ``dice_split`` reached
on that index.

Results are written after every epoch and after every run. A checkpoint
(model, optimizer, history) is saved at the end of every epoch. Restarting
skips completed runs and resumes the in-progress run from that checkpoint.

    MODE=timed MINUTES=7 RUNS=10 python -u examples/cifar10_limited_trial.py
    MODE=untimed RUNS=10 MAX_EPOCHS=100 python -u examples/cifar10_limited_trial.py
    python -u examples/cifar10_limited_trial.py --smoke --mode timed
    python -u examples/cifar10_limited_trial.py --smoke --mode untimed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import splitnn

ARMS = ("dice_split", "split", "control")
START_WIDTH = (300, 25, 15)


def iter_jobs(n_runs: int) -> list[tuple[int, str]]:
    return [(index, arm) for index in range(n_runs) for arm in ARMS]


def untimed_decision(epoch: int, peak_epoch: int, max_epochs: int) -> tuple[bool, str]:
    """Stop after the post-peak window, or at the hard cap.

    The peak at epoch ``p`` was reached after ``p`` epochs. Keep training for
    ``2p`` further epochs, which means stop once ``epoch >= 3p`` without a
    newer peak. A new peak replaces ``p``.
    """
    if peak_epoch > 0 and epoch >= 3 * peak_epoch:
        return True, "window"
    if epoch >= max_epochs:
        return True, "cap"
    return False, ""


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3e-14
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_prefix = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_prefix) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_prefix) * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t. For t > 0 this is ``1 - 0.5 * I_x(df/2, 1/2)``."""
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t > 0.0:
        return 1.0 - tail
    return tail


def student_t_ppf(probability: float, df: float) -> float:
    lo, hi = 0.0, 1e6
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < probability:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_sd(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mu = sum(values) / n
    if n < 2:
        return mu, 0.0
    var = sum((value - mu) ** 2 for value in values) / (n - 1)
    return mu, math.sqrt(var)


def mean_ci(values: list[float]) -> dict[str, float]:
    mu, sd = mean_sd(values)
    n = len(values)
    if n < 2 or sd == 0.0:
        return {"n": n, "mean": mu, "sd": sd, "ci95_low": mu, "ci95_high": mu}
    half = student_t_ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": mu, "sd": sd, "ci95_low": mu - half, "ci95_high": mu + half}


def welch_pvalue(a: list[float], b: list[float]) -> dict[str, float | None]:
    """Two-sided Welch t-test. Uses SciPy when it is installed."""
    n1, n2 = len(a), len(b)
    m1, s1 = mean_sd(a)
    m2, s2 = mean_sd(b)
    diff = m1 - m2
    if n1 < 2 or n2 < 2:
        return {"diff": diff, "t": None, "df": None, "p": None}
    se2 = s1**2 / n1 + s2**2 / n2
    if se2 == 0.0:
        p = 1.0 if diff == 0.0 else 0.0
        return {"diff": diff, "t": 0.0 if diff == 0.0 else math.inf, "df": None, "p": p}
    try:
        from scipy import stats

        result = stats.ttest_ind(a, b, equal_var=False)
        return {
            "diff": diff,
            "t": float(result.statistic),
            "df": float(getattr(result, "df", float("nan"))),
            "p": float(result.pvalue),
        }
    except ImportError:
        pass
    t_stat = diff / math.sqrt(se2)
    df = se2**2 / ((s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1))
    p = 2.0 * (1.0 - student_t_cdf(abs(t_stat), df))
    return {"diff": diff, "t": t_stat, "df": df, "p": min(1.0, max(0.0, p))}


def cohens_d(a: list[float], b: list[float]) -> float | None:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return None
    m1, s1 = mean_sd(a)
    m2, s2 = mean_sd(b)
    pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled == 0.0:
        return 0.0 if m1 == m2 else math.inf
    return (m1 - m2) / pooled


def summarize(runs: list[dict], accuracy_key: str, loss_key: str) -> dict:
    completed = [row for row in runs if row.get("status") == "completed" and row.get("epochs", 0) > 0]
    by_arm: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for row in completed:
        by_arm[row["arm"]].append(row)
    arms = {}
    for arm, rows in by_arm.items():
        acc = [float(row[accuracy_key]) for row in rows]
        loss = [float(row[loss_key]) for row in rows]
        arms[arm] = {
            "n": len(rows),
            "accuracy": mean_ci(acc) if acc else None,
            "loss": mean_ci(loss) if loss else None,
        }
    comparisons = []
    pairs = (("dice_split", "split"), ("dice_split", "control"), ("split", "control"))
    for left, right in pairs:
        for metric, key in (("accuracy", accuracy_key), ("loss", loss_key)):
            a = [float(row[key]) for row in by_arm[left]]
            b = [float(row[key]) for row in by_arm[right]]
            if not a or not b:
                continue
            test = welch_pvalue(a, b)
            comparisons.append({
                "a": left,
                "b": right,
                "metric": metric,
                **test,
                "cohen_d": cohens_d(a, b),
            })
    return {"accuracy_key": accuracy_key, "loss_key": loss_key, "arms": arms, "comparisons": comparisons}


def format_summary(summary: dict) -> str:
    lines = ["", "Summary"]
    for arm in ARMS:
        block = summary["arms"].get(arm)
        if not block or not block["accuracy"]:
            lines.append(f"  {arm}: no completed runs")
            continue
        acc, loss = block["accuracy"], block["loss"]
        lines.append(
            f"  {arm:11} n={acc['n']:2}  "
            f"acc {acc['mean']:.2f} ± {acc['sd']:.2f} "
            f"(95% CI {acc['ci95_low']:.2f}, {acc['ci95_high']:.2f})  "
            f"loss {loss['mean']:.4f} ± {loss['sd']:.4f} "
            f"(95% CI {loss['ci95_low']:.4f}, {loss['ci95_high']:.4f})"
        )
    for row in summary["comparisons"]:
        p_value = "n/a" if row["p"] is None else f"{row['p']:.4f}"
        effect = "n/a" if row["cohen_d"] is None else f"{row['cohen_d']:.3f}"
        t_stat = "n/a" if row["t"] is None else f"{row['t']:.3f}"
        lines.append(
            f"  {row['a']} - {row['b']} {row['metric']}: "
            f"diff {row['diff']:+.4f}  t={t_stat}  p={p_value}  d={effect}"
        )
    return "\n".join(lines)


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


def build_net(conv1: int, conv2: int, hidden: int) -> Net:
    return Net(conv1, conv2, hidden)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        total_loss += float(criterion(logits, targets).detach()) * targets.size(0)
        correct += int((logits.argmax(dim=1) == targets).sum())
        total += int(targets.size(0))
    model.train()
    return 100.0 * correct / total, total_loss / total


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def _checkpoint_path(out: Path, index: int, arm: str) -> Path:
    return out.parent / f"{out.stem}_ckpts" / f"{index:02d}_{arm}.pt"


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _load_results(path: Path, meta: dict) -> dict:
    if not path.exists():
        return {**meta, "runs": []}
    results = json.loads(path.read_text())
    if results.get("mode") != meta["mode"]:
        raise RuntimeError(
            f"{path} is a {results.get('mode')} study. Use another --out for mode {meta['mode']}."
        )
    results.update({key: value for key, value in meta.items() if key != "runs"})
    results.setdefault("runs", [])
    return results


def _upsert(results: dict, record: dict) -> None:
    for index, row in enumerate(results["runs"]):
        if row["index"] == record["index"] and row["arm"] == record["arm"]:
            results["runs"][index] = record
            return
    results["runs"].append(record)


def _completed_keys(results: dict) -> set[tuple[int, str]]:
    return {
        (row["index"], row["arm"])
        for row in results["runs"]
        if row.get("status") == "completed"
    }


def _find_run(results: dict, index: int, arm: str) -> dict | None:
    for row in results["runs"]:
        if row["index"] == index and row["arm"] == arm:
            return row
    return None


def _control_widths(results: dict, index: int) -> tuple[int, int, int]:
    row = _find_run(results, index, "dice_split")
    if row is None or "conv1" not in row:
        raise RuntimeError(
            f"control run {index} needs the finished dice_split architecture for that index"
        )
    return int(row["conv1"]), int(row["conv2"]), int(row["fc1"])


def _peak(history: list[dict]) -> dict | None:
    if not history:
        return None
    return max(history, key=lambda row: (row["test_accuracy"], -row["epoch"]))


def run_arm(
    arm: str,
    index: int,
    seed: int,
    arch: tuple[int, int, int],
    train_set: Dataset,
    test_set: Dataset,
    device: torch.device,
    mode: str,
    seconds: float,
    max_epochs: int,
    batch_size: int,
    out: Path,
    results: dict,
    rolls: int = 30,
    dice_batches: int = 10,
    cutoffadd: float = 0.15,
    max_params: int = 12_000_000,
) -> dict:
    criterion = nn.CrossEntropyLoss()
    ckpt = _checkpoint_path(out, index, arm)
    history: list[dict] = []
    elapsed_base = 0.0
    start_epoch = 0
    dice_done = arm != "dice_split"
    train_gen = torch.Generator()
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        arch = (saved["widths"]["conv1"], saved["widths"]["conv2"], saved["widths"]["fc1"])
        model = build_net(*arch).to(device)
        model.load_state_dict(saved["model"])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.load_state_dict(saved["optimizer"])
        history = list(saved["history"])
        elapsed_base = float(saved["elapsed"])
        start_epoch = int(saved["epoch"])
        dice_done = True
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        train_gen.set_state(saved["loader_rng"])
        print(f"resume {arm} i={index} from epoch {start_epoch} elapsed {elapsed_base:.1f}s", flush=True)
    else:
        torch.manual_seed(seed)
        model = build_net(*arch).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        train_gen.manual_seed(seed)

    workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers, generator=train_gen,
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=workers)
    clock = time.perf_counter()

    def elapsed() -> float:
        return elapsed_base + (time.perf_counter() - clock)

    def snapshot(epoch_done: int) -> None:
        _save_checkpoint(ckpt, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "widths": widths(model),
            "history": history,
            "epoch": epoch_done,
            "elapsed": elapsed(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "loader_rng": train_gen.get_state(),
            "arm": arm,
            "index": index,
            "seed": seed,
        })

    if arm == "dice_split" and not dice_done:
        dice_gen = torch.Generator()
        dice_gen.manual_seed(seed)
        dice_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True, num_workers=0, generator=dice_gen,
        )
        splitnn.roll_dice(
            model,
            criterion,
            dice_loader,
            batches=dice_batches,
            rolls=rolls,
            device=device,
            seed=seed,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        snapshot(0)

    do_split = arm in ("dice_split", "split")
    epoch = start_epoch
    stop_reason = ""
    while True:
        if mode == "timed" and elapsed() >= seconds:
            break
        if mode == "untimed":
            # Also covers a restart whose last checkpoint already sat on the
            # stopping epoch (the JSON may still say in_progress).
            peak_now = _peak(history)
            peak_epoch = 0 if peak_now is None else int(peak_now["epoch"])
            should_stop, reason = untimed_decision(epoch, peak_epoch, max_epochs)
            if should_stop:
                stop_reason = reason
                break
        epoch_started = time.perf_counter()
        model.train()
        accumulated: dict[str, torch.Tensor] = {}
        total = 0.0
        seen = 0
        incomplete = False
        for inputs, targets in train_loader:
            if mode == "timed" and elapsed() >= seconds:
                incomplete = True
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            if do_split:
                splitnn.accumulate_gradients(model, accumulated)
            optimizer.step()
            total += float(loss.detach()) * int(targets.size(0))
            seen += int(targets.size(0))
        if incomplete or seen < len(train_set):
            break
        epoch += 1
        train_loss = total / seen
        test_acc, test_loss = evaluate(model, test_loader, device, criterion)
        if do_split and (mode == "untimed" or elapsed() < seconds):
            splitnn.gradients_average(accumulated, seen)
            returned = splitnn.split_neurons(
                model,
                accumulated,
                optimizer,
                splits=1,
                cutoffadd=cutoffadd,
                cutoffrem=1.0,
                max_params=max_params,
                verbose=0,
            )
            if returned is not None:
                optimizer = returned
        shape = widths(model)
        epoch_seconds = time.perf_counter() - epoch_started
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "epoch_seconds": epoch_seconds,
            "elapsed_seconds": elapsed(),
            **shape,
        })
        print(
            f"[{arm} i={index}] epoch {epoch} train {train_loss:.4f} "
            f"test {test_loss:.4f} acc {test_acc:.2f}% params {shape['parameters']} "
            f"epoch_s {epoch_seconds:.1f} elapsed_s {elapsed():.1f}",
            flush=True,
        )
        snapshot(epoch)
        record = _record(arm, index, seed, history, elapsed(), stop_reason, widths(model))
        record["status"] = "in_progress"
        _upsert(results, record)
        _atomic_write(out, results)
        if mode == "untimed":
            peak = _peak(history)
            assert peak is not None
            should_stop, reason = untimed_decision(epoch, int(peak["epoch"]), max_epochs)
            if should_stop:
                stop_reason = reason
                break
        elif elapsed() >= seconds:
            break

    if stop_reason == "" and mode == "untimed" and epoch >= max_epochs:
        stop_reason = "cap"
    record = _record(arm, index, seed, history, elapsed(), stop_reason, widths(model))
    record["status"] = "completed"
    _upsert(results, record)
    _atomic_write(out, results)
    return record


def _record(
    arm: str,
    index: int,
    seed: int,
    history: list[dict],
    elapsed_seconds: float,
    stop_reason: str,
    shape: dict[str, int] | None = None,
) -> dict:
    peak = _peak(history)
    last = history[-1] if history else None
    if shape is None:
        shape = last or {
            "conv1": START_WIDTH[0],
            "conv2": START_WIDTH[1],
            "fc1": START_WIDTH[2],
            "parameters": 0,
        }
    return {
        "index": index,
        "arm": arm,
        "seed": seed,
        "epochs": len(history),
        "epochs_completed": len(history),
        "history": history,
        "final_test_accuracy": None if last is None else last["test_accuracy"],
        "final_test_loss": None if last is None else last["test_loss"],
        "final_train_loss": None if last is None else last["train_loss"],
        "peak_test_accuracy": None if peak is None else peak["test_accuracy"],
        "peak_epoch": None if peak is None else peak["epoch"],
        "test_loss_at_peak": None if peak is None else peak["test_loss"],
        "wall_time_seconds": elapsed_seconds,
        "parameters": shape["parameters"],
        "conv1": shape["conv1"],
        "conv2": shape["conv2"],
        "fc1": shape["fc1"],
        "cap_hit": stop_reason == "cap",
        "stop_reason": stop_reason,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="1 run per arm on a tiny subset")
    parser.add_argument("--mode", choices=("timed", "untimed"), default=os.environ.get("MODE", "timed"))
    parser.add_argument("--runs", type=int, default=int(os.environ.get("RUNS", "10")))
    parser.add_argument("--minutes", type=float, default=float(os.environ.get("MINUTES", "7")))
    parser.add_argument("--max-epochs", type=int, default=int(os.environ.get("MAX_EPOCHS", "100")))
    parser.add_argument("--out", default=os.environ.get("OUT", ""))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH", "128")))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    smoke = args.smoke
    mode = args.mode
    runs = 1 if smoke else args.runs
    minutes = 0.25 if smoke else args.minutes
    max_epochs = 3 if smoke else args.max_epochs
    batch_size = 32 if smoke else args.batch_size
    rolls = 2 if smoke else int(os.environ.get("ROLLS", "30"))
    dice_batches = 2 if smoke else int(os.environ.get("DICE_BATCHES", "10"))
    cutoffadd = float(os.environ.get("CUTOFFADD", "0.15"))
    max_params = 20_000 if smoke else int(os.environ.get("MAX_PARAMS", "12000000"))
    arch = (8, 4, 8) if smoke else START_WIDTH
    out = Path(args.out or f"cifar10_trial_{mode}{'_smoke' if smoke else ''}.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    root = Path("./data")
    train_full = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test_full = datasets.CIFAR10(root, train=False, download=True, transform=transform)
    train_set: Dataset = Subset(train_full, range(256)) if smoke else train_full
    test_set: Dataset = Subset(test_full, range(128)) if smoke else test_full
    meta = {
        "mode": mode,
        "smoke": smoke,
        "minutes": minutes,
        "max_epochs": max_epochs,
        "runs_per_arm": runs,
        "batch_size": batch_size,
        "cutoffadd": cutoffadd,
        "rolls": rolls,
        "device": str(device),
        "start_width": list(arch),
    }
    results = _load_results(out, meta)
    done = _completed_keys(results)
    print(
        f"device {device} mode {mode} runs/arm {runs} minutes {minutes} max_epochs {max_epochs}",
        flush=True,
    )
    for index, arm in iter_jobs(runs):
        if (index, arm) in done:
            print(f"skip completed {arm} i={index}", flush=True)
            continue
        width = _control_widths(results, index) if arm == "control" else arch
        print(f"\nstart {arm} i={index} seed {index} width {width}", flush=True)
        record = run_arm(
            arm, index, index, width, train_set, test_set, device,
            mode, minutes * 60.0, max_epochs, batch_size, out, results,
            rolls=rolls, dice_batches=dice_batches, cutoffadd=cutoffadd, max_params=max_params,
        )
        print(
            f"done {arm} i={index} epochs {record['epochs']} "
            f"final_acc {record['final_test_accuracy']} peak_acc {record['peak_test_accuracy']} "
            f"cap_hit {record['cap_hit']}",
            flush=True,
        )
    if mode == "untimed":
        summary = summarize(results["runs"], "peak_test_accuracy", "test_loss_at_peak")
    else:
        summary = summarize(results["runs"], "final_test_accuracy", "final_test_loss")
    results["summary"] = summary
    _atomic_write(out, results)
    print(format_summary(summary), flush=True)


if __name__ == "__main__":
    main()
