# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Statistics and the untimed stopping rule for the CIFAR-10 study."""

import importlib.util
from pathlib import Path

import pytest


def _trial():
    path = Path("examples/cifar10_limited_trial.py")
    spec = importlib.util.spec_from_file_location("cifar10_limited_trial", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_student_t_critical_value_matches_the_known_df9_quantile() -> None:
    trial = _trial()
    # Two-sided 5% critical value for df=9 is 2.262157.
    critical = trial.student_t_ppf(0.975, 9)
    assert critical == pytest.approx(2.262157, abs=1e-3)
    assert trial.student_t_cdf(critical, 9) == pytest.approx(0.975, abs=1e-3)


def test_welch_and_cohen_on_a_known_shift() -> None:
    trial = _trial()
    left = [1.0, 2.0, 3.0, 4.0, 5.0]
    right = [1.2, 2.2, 3.2, 4.2, 5.2]
    result = trial.welch_pvalue(left, right)
    assert result["diff"] == pytest.approx(-0.2)
    assert result["p"] is not None and result["p"] > 0.5
    effect = trial.cohens_d(left, right)
    assert effect is not None and effect < 0


def test_untimed_window_is_twice_the_epochs_to_the_peak() -> None:
    trial = _trial()
    # Peak at epoch 4: train through epoch 12 (8 more epochs), then stop.
    assert trial.untimed_decision(11, 4, 100) == (False, "")
    assert trial.untimed_decision(12, 4, 100) == (True, "window")
    # A later peak at epoch 10 extends the window to epoch 30.
    assert trial.untimed_decision(12, 10, 100) == (False, "")
    assert trial.untimed_decision(30, 10, 100) == (True, "window")
    # Still inside the window at the cap: the cap is what stops the run.
    assert trial.untimed_decision(30, 20, 30) == (True, "cap")


def test_jobs_are_interleaved_and_completed_runs_are_skipped() -> None:
    trial = _trial()
    jobs = trial.iter_jobs(2)
    assert jobs == [
        (0, "dice_split"),
        (0, "split"),
        (0, "control"),
        (1, "dice_split"),
        (1, "split"),
        (1, "control"),
    ]
    done = {(0, "dice_split"), (0, "split")}
    remaining = [job for job in jobs if job not in done]
    assert remaining[0] == (0, "control")


def test_summary_uses_peak_metrics_for_the_three_arms() -> None:
    trial = _trial()
    runs = []
    for index in range(4):
        for arm, acc, loss in (
            ("dice_split", 50 + index, 1.0),
            ("split", 40 + index, 1.2),
            ("control", 30 + index, 1.5),
        ):
            runs.append({
                "status": "completed",
                "epochs": 3,
                "arm": arm,
                "peak_test_accuracy": acc,
                "test_loss_at_peak": loss,
            })
    summary = trial.summarize(runs, "peak_test_accuracy", "test_loss_at_peak")
    assert summary["arms"]["dice_split"]["n"] == 4
    assert summary["arms"]["dice_split"]["accuracy"]["mean"] == pytest.approx(51.5)
    paired = [row for row in summary["comparisons"] if row["a"] == "dice_split" and row["b"] == "control" and row["metric"] == "accuracy"]
    assert paired and paired[0]["p"] is not None and paired[0]["p"] < 0.05
    text = trial.format_summary(summary)
    assert "dice_split" in text and "p=" in text
