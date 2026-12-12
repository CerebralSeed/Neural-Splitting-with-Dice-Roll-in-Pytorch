# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Delete the deadest hidden neurons, scored from their activations.

Splitting copies a neuron and rescales its outgoing weights so the function
stays the same. Deletion drops a neuron's contribution. It is optional.
``cutoffrem`` of ``0`` or at least ``1`` (the default on the split functions)
deletes nothing. A fraction between those values deletes that portion of the
deadest neurons, and the deletion finishes before the split ranks whoever is
left. :func:`delete_dead_neurons` is the same pass on its own.

What "dead" means depends on the activation. :func:`deadness_rule` is the
short form of each rule. Higher keys are deader. Ties break toward the lower
neuron index, so the same statistics always drop the same units.

* **ReLU.** Off when the output is at or below ``zero_tol``. Rank by that
  fraction, then by the smaller mean.
* **ReLU6.** Stuck at either clamp (``0`` or ``6``), where the gradient is
  zero. The same fraction, then the smaller mean, so a unit parked at ``0``
  goes before a unit parked at ``6``.
* **LeakyReLU, PReLU, ELU, CELU, SELU.** A non-positive output is the idle
  side. Rank by that fraction, then by the smaller mean.
* **GELU, SiLU, Swish, Mish, Hardswish, Softplus.** No hard off switch. Rank
  by the fraction of outputs with absolute value at or below ``near_tol``,
  then by the smaller mean absolute activation.
* **Sigmoid, Hardsigmoid.** Saturated near ``0`` or ``1``. Rank by that
  fraction, then by time spent near ``0`` (the off state), then by the
  smaller mean.
* **Tanh, Hardtanh.** The origin is the live region. Rank by saturation on
  the rails, then by the smaller mean, so the negative rail goes first.
* **No activation.** Least mean absolute output. This is the fallback.

The tracker stores a few running sums per neuron, not the activation tensor.
A convolution reduces ``(N, C, *)`` over the batch and the spatial axes. A
linear layer, including a token axis, reduces every axis except the last.
Sums live on the activation's device, so CPU and CUDA are the same code.

The output layer is never pruned. At least ``min_width`` neurons remain.
Surviving outgoing weights are copied, not divided: a deletion is not a
split. Batch-norm channels on a pruned layer are dropped with it, and Adam
or SGD moments are index-mapped onto the new shapes. Pass ``example_inputs``
to use the same legal sites as :func:`splitnn.split_graph`, so a skip keeps
its width and a fan-out updates every consumer.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.fx as fx
import torch.nn as nn

from splitnn.graph import _legal_sites, _trace
from splitnn.split import (
    _BATCHNORM,
    _CONV,
    _expand_affine,
    _expand_batchnorm,
    _expand_between,
    _expand_outgoing,
    _is_batchnorm,
    _leaves,
    _module_touched,
    _rebuild_batchnorm,
    _rebuild_conv,
    _rebuild_linear,
    _rebuild_prelu,
    _replace_module,
    _retarget_optimizer,
)
from splitnn.util import count_parameters

DEFAULT_ZERO_TOL = 0.0
DEFAULT_NEAR_TOL = 1e-3
DEFAULT_SAT_TOL = 0.05

# Collapsed spelling (no underscores) -> the name used everywhere else.
_SPECIFIC = {
    "relu": "relu",
    "relu6": "relu6",
    "leakyrelu": "leaky_relu",
    "prelu": "prelu",
    "elu": "elu",
    "celu": "celu",
    "selu": "selu",
    "gelu": "gelu",
    "silu": "silu",
    "swish": "swish",
    "mish": "mish",
    "hardswish": "hardswish",
    "softplus": "softplus",
    "sigmoid": "sigmoid",
    "hardsigmoid": "hardsigmoid",
    "tanh": "tanh",
    "hardtanh": "hardtanh",
    "linear": "linear",
    "identity": "linear",
    "none": "linear",
}

_FAMILY = {
    "relu": "relu",
    "relu6": "relu6",
    "leaky_relu": "leaky",
    "prelu": "leaky",
    "elu": "leaky",
    "celu": "leaky",
    "selu": "leaky",
    "gelu": "smooth",
    "silu": "smooth",
    "swish": "smooth",
    "mish": "smooth",
    "hardswish": "smooth",
    "softplus": "smooth",
    "sigmoid": "sigmoid",
    "hardsigmoid": "sigmoid",
    "tanh": "tanh",
    "hardtanh": "tanh",
    "linear": "linear",
}

_RULES = {
    "relu": (
        "A ReLU neuron is dead when its output is off. Rank by the fraction of "
        "outputs at or below zero_tol, then by the smaller mean output, then by "
        "the lower index."
    ),
    "relu6": (
        "A ReLU6 neuron is dead when it is stuck at either clamp (0 or 6), where "
        "the gradient is zero. Rank by the fraction of outputs at or below zero_tol "
        "or at or above 6 - zero_tol. Ties break toward the smaller mean, so a unit "
        "stuck at 0 is removed before a unit stuck at 6."
    ),
    "leaky": (
        "Leaky ReLU, PReLU, ELU, CELU, and SELU still pass a gradient for negative "
        "inputs, but a unit that stays non-positive is idle. Rank by the fraction of "
        "outputs at or below zero_tol, then by the smaller mean."
    ),
    "smooth": (
        "GELU, SiLU, Swish, Mish, Hardswish, and Softplus decay toward zero on the "
        "negative side and have no hard off switch. Rank by the fraction of outputs "
        "whose absolute value is at or below near_tol (default 1e-3), then by the "
        "smaller mean absolute activation. When nothing is near zero, the smallest "
        "activations are removed first."
    ),
    "sigmoid": (
        "Sigmoid and Hardsigmoid are dead when they saturate. The gradient vanishes "
        "near 0 and near 1. Rank by the fraction of outputs within sat_tol of either "
        "rail (default 0.05), then by the fraction spent near 0 (the off state, the "
        "least activation), then by the smaller mean."
    ),
    "tanh": (
        "Tanh and Hardtanh are dead on the rails, not near the origin. A value near "
        "zero is the live region. Rank by the fraction of outputs within sat_tol of "
        "either rail (±1, or the Hardtanh limits), then by the smaller mean, so the "
        "negative rail is removed before the positive rail."
    ),
    "linear": (
        "With no nonlinearity, deadness is the least activation. Rank by the smaller "
        "mean absolute output. This is the fallback when no activation is specified, "
        "and it is also the rule for Identity."
    ),
}

# Checked before ReLU so a future ReLU6 subclass is not scored as a plain ReLU.
_MODULE_KINDS: tuple[tuple[type, str], ...] = (
    (nn.ReLU6, "relu6"),
    (nn.ReLU, "relu"),
    (nn.LeakyReLU, "leaky_relu"),
    (nn.PReLU, "prelu"),
    (nn.CELU, "celu"),
    (nn.SELU, "selu"),
    (nn.ELU, "elu"),
    (nn.GELU, "gelu"),
    (nn.Hardswish, "hardswish"),
    (nn.SiLU, "silu"),
    (nn.Mish, "mish"),
    (nn.Hardsigmoid, "hardsigmoid"),
    (nn.Sigmoid, "sigmoid"),
    (nn.Hardtanh, "hardtanh"),
    (nn.Tanh, "tanh"),
    (nn.Softplus, "softplus"),
)

_FUNCTION_KIND = {
    "relu": "relu",
    "relu6": "relu6",
    "leaky_relu": "leaky_relu",
    "elu": "elu",
    "celu": "celu",
    "selu": "selu",
    "gelu": "gelu",
    "silu": "silu",
    "mish": "mish",
    "hardswish": "hardswish",
    "softplus": "softplus",
    "sigmoid": "sigmoid",
    "hardsigmoid": "hardsigmoid",
    "tanh": "tanh",
    "hardtanh": "hardtanh",
}

_WALK_FUNCTIONS = {
    "dropout",
    "dropout1d",
    "dropout2d",
    "dropout3d",
    "alpha_dropout",
    "feature_alpha_dropout",
    "identity",
}


def _dropout_and_pool() -> tuple[type, ...]:
    names = (
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "Dropout3d",
        "AlphaDropout",
        "FeatureAlphaDropout",
        "MaxPool1d",
        "MaxPool2d",
        "MaxPool3d",
        "AvgPool1d",
        "AvgPool2d",
        "AvgPool3d",
        "AdaptiveAvgPool1d",
        "AdaptiveAvgPool2d",
        "AdaptiveAvgPool3d",
    )
    return tuple(getattr(nn, name) for name in names if hasattr(nn, name))


_TRANSPARENT = _dropout_and_pool() + (nn.Flatten, nn.Identity) + _BATCHNORM


def known_activations() -> tuple[str, ...]:
    """Activation names :class:`ActivationTracker` accepts.

    ``identity`` and ``none`` are accepted too and use the linear fallback.
    """
    return (
        "relu",
        "relu6",
        "leaky_relu",
        "prelu",
        "elu",
        "celu",
        "selu",
        "gelu",
        "silu",
        "swish",
        "mish",
        "hardswish",
        "softplus",
        "sigmoid",
        "hardsigmoid",
        "tanh",
        "hardtanh",
        "linear",
    )


def _collapse(kind: str) -> str:
    return kind.strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _normalize(kind: str) -> str:
    if not isinstance(kind, str):
        raise TypeError(f"activation kind must be a string, got {type(kind).__name__}")
    specific = _SPECIFIC.get(_collapse(kind))
    if specific is None:
        names = ", ".join(known_activations())
        raise ValueError(
            f"Unknown activation {kind!r}. Expected one of: {names}. "
            "'identity' and 'none' use the linear fallback. "
            "Pass a function (stats) -> scores for a custom rule."
        )
    return specific


def kind_family(kind: str) -> str:
    """Scoring family for ``kind`` (``swish`` and ``silu`` share one family)."""
    return _FAMILY[_normalize(kind)]


def deadness_rule(kind: str) -> str:
    """One-paragraph description of how ``kind`` ranks dead neurons."""
    return _RULES[kind_family(kind)]


def _module_kind(module: nn.Module) -> str | None:
    for cls, kind in _MODULE_KINDS:
        if isinstance(module, cls):
            return kind
    return None


def _is_transparent(module: nn.Module) -> bool:
    return isinstance(module, _TRANSPARENT)


def _target_name(target) -> str:
    return getattr(target, "__name__", "")


def _numeric_arg(node: fx.Node, index: int, key: str, default: float) -> float:
    if len(node.args) > index and isinstance(node.args[index], (int, float)):
        return float(node.args[index])
    value = node.kwargs.get(key, default)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _functional(
    specific: str,
    module: nn.Module | None = None,
    node: fx.Node | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Elementwise activation that returns a new tensor and does not modify its input."""
    if specific == "relu":
        return nn.functional.relu
    if specific == "relu6":
        return nn.functional.relu6
    if specific == "leaky_relu":
        slope = 0.01
        if isinstance(module, nn.LeakyReLU):
            slope = float(module.negative_slope)
        elif node is not None:
            slope = _numeric_arg(node, 1, "negative_slope", 0.01)
        return lambda tensor, slope=slope: nn.functional.leaky_relu(tensor, negative_slope=slope)
    if specific == "prelu":
        if isinstance(module, nn.PReLU):
            weight = module.weight
            return lambda tensor, weight=weight: nn.functional.prelu(tensor, weight)
        return lambda tensor: nn.functional.prelu(
            tensor, torch.as_tensor(0.25, device=tensor.device, dtype=tensor.dtype)
        )
    if specific == "elu":
        alpha = 1.0
        if isinstance(module, nn.ELU):
            alpha = float(module.alpha)
        elif node is not None:
            alpha = _numeric_arg(node, 1, "alpha", 1.0)
        return lambda tensor, alpha=alpha: nn.functional.elu(tensor, alpha=alpha)
    if specific == "celu":
        alpha = 1.0
        if isinstance(module, nn.CELU):
            alpha = float(module.alpha)
        elif node is not None:
            alpha = _numeric_arg(node, 1, "alpha", 1.0)
        return lambda tensor, alpha=alpha: nn.functional.celu(tensor, alpha=alpha)
    if specific == "selu":
        return nn.functional.selu
    if specific == "gelu":
        approximate = "none"
        if isinstance(module, nn.GELU):
            approximate = str(module.approximate)
        elif node is not None and isinstance(node.kwargs.get("approximate", "none"), str):
            approximate = node.kwargs["approximate"]
        return lambda tensor, approximate=approximate: nn.functional.gelu(
            tensor, approximate=approximate
        )
    if specific in ("silu", "swish"):
        return nn.functional.silu
    if specific == "mish":
        return nn.functional.mish
    if specific == "hardswish":
        return nn.functional.hardswish
    if specific == "softplus":
        beta, threshold = 1.0, 20.0
        if isinstance(module, nn.Softplus):
            beta = float(module.beta)
            threshold = float(module.threshold)
        elif node is not None:
            beta = _numeric_arg(node, 1, "beta", 1.0)
            threshold = _numeric_arg(node, 2, "threshold", 20.0)
        return lambda tensor, beta=beta, threshold=threshold: nn.functional.softplus(
            tensor, beta=beta, threshold=threshold
        )
    if specific == "sigmoid":
        return torch.sigmoid
    if specific == "hardsigmoid":
        return nn.functional.hardsigmoid
    if specific == "tanh":
        return torch.tanh
    if specific == "hardtanh":
        min_val, max_val = -1.0, 1.0
        if isinstance(module, nn.Hardtanh):
            min_val = float(module.min_val)
            max_val = float(module.max_val)
        elif node is not None:
            min_val = _numeric_arg(node, 1, "min_val", -1.0)
            max_val = _numeric_arg(node, 2, "max_val", 1.0)
        return lambda tensor, min_val=min_val, max_val=max_val: nn.functional.hardtanh(
            tensor, min_val, max_val
        )
    if specific == "linear":
        return lambda tensor: tensor
    raise ValueError(f"No functional form for activation {specific!r}")


def _bounds(
    specific: str,
    module: nn.Module | None,
    zero_tol: float,
    sat_tol: float,
) -> tuple[float, float]:
    family = _FAMILY[specific]
    if family in ("relu", "leaky"):
        return zero_tol, math.inf
    if family == "relu6":
        return zero_tol, 6.0 - zero_tol
    if family == "sigmoid":
        return sat_tol, 1.0 - sat_tol
    if family == "tanh":
        if isinstance(module, nn.Hardtanh):
            return float(module.min_val) + sat_tol, float(module.max_val) - sat_tol
        return -(1.0 - sat_tol), 1.0 - sat_tol
    return -math.inf, math.inf


class ActivationStats:
    """Running per-neuron activation sums. One entry per output channel.

    ``count`` is the number of scalar activations reduced into each neuron
    (batch, token, and spatial positions), not the number of optimizer steps.
    ``batches`` is how many forwards have been folded in. The tensors are
    updated in place and live on the activation's device.
    """

    def __init__(
        self,
        width: int,
        kind: str,
        *,
        layer: str = "",
        zero_tol: float = DEFAULT_ZERO_TOL,
        near_tol: float = DEFAULT_NEAR_TOL,
        sat_tol: float = DEFAULT_SAT_TOL,
        sat_low_bound: float = -math.inf,
        sat_high_bound: float = math.inf,
        count: float | torch.Tensor | None = None,
        total: torch.Tensor | None = None,
        total_abs: torch.Tensor | None = None,
        nonpositive: torch.Tensor | None = None,
        near_zero: torch.Tensor | None = None,
        sat_low: torch.Tensor | None = None,
        sat_high: torch.Tensor | None = None,
        batches: int = 0,
    ) -> None:
        if width < 1:
            raise ValueError(f"width must be >= 1, got {width}")
        self.width = width
        self.kind = _normalize(kind)
        self.layer = layer
        self.zero_tol = float(zero_tol)
        self.near_tol = float(near_tol)
        self.sat_tol = float(sat_tol)
        self.sat_low_bound = float(sat_low_bound)
        self.sat_high_bound = float(sat_high_bound)
        self.batches = int(batches)
        if total is None:
            self.count = torch.zeros((), dtype=torch.float64)
            self.total = torch.zeros(width, dtype=torch.float64)
            self.total_abs = torch.zeros(width, dtype=torch.float64)
            self.nonpositive = torch.zeros(width, dtype=torch.float64)
            self.near_zero = torch.zeros(width, dtype=torch.float64)
            self.sat_low = torch.zeros(width, dtype=torch.float64)
            self.sat_high = torch.zeros(width, dtype=torch.float64)
            return
        self.count = torch.as_tensor(0.0 if count is None else count, dtype=torch.float64)
        self.total = self._vector("total", total)
        self.total_abs = self._vector("total_abs", total_abs, fallback=self.total.abs())
        self.nonpositive = self._vector("nonpositive", nonpositive)
        self.near_zero = self._vector("near_zero", near_zero)
        self.sat_low = self._vector("sat_low", sat_low)
        self.sat_high = self._vector("sat_high", sat_high)

    def _vector(
        self,
        name: str,
        value: torch.Tensor | None,
        fallback: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if value is None:
            if fallback is not None:
                tensor = fallback.to(dtype=torch.float64).reshape(-1)
            else:
                tensor = torch.zeros(self.width, dtype=torch.float64)
        else:
            tensor = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
        if tensor.numel() != self.width:
            raise ValueError(f"{name} has length {tensor.numel()}, expected {self.width}")
        return tensor

    def _move(self, device: torch.device) -> None:
        if self.total.device == device:
            return
        for name in (
            "count",
            "total",
            "total_abs",
            "nonpositive",
            "near_zero",
            "sat_low",
            "sat_high",
        ):
            setattr(self, name, getattr(self, name).to(device))

    def update(self, flat: torch.Tensor) -> None:
        """Fold a ``(samples, neurons)`` matrix into the running sums.

        The reduction is queued before this returns, so a later inplace
        activation cannot change the sums, and the full activation is not kept.
        """
        if flat.ndim != 2 or flat.shape[1] != self.width:
            where = self.layer or "layer"
            raise ValueError(
                f"{where}: activation reduced to {tuple(flat.shape)}, expected (*, {self.width})"
            )
        self._move(flat.device)
        self.batches += 1
        self.count += flat.shape[0]
        self.total += flat.sum(dim=0, dtype=torch.float64)
        self.total_abs += flat.abs().sum(dim=0, dtype=torch.float64)
        self.nonpositive += (flat <= self.zero_tol).to(dtype=torch.float64).sum(dim=0)
        self.near_zero += (flat.abs() <= self.near_tol).to(dtype=torch.float64).sum(dim=0)
        self.sat_low += (flat <= self.sat_low_bound).to(dtype=torch.float64).sum(dim=0)
        self.sat_high += (flat >= self.sat_high_bound).to(dtype=torch.float64).sum(dim=0)

    def reset(self) -> None:
        """Zero the sums and keep the device, the kind, and the thresholds."""
        self.batches = 0
        self.count.zero_()
        self.total.zero_()
        self.total_abs.zero_()
        self.nonpositive.zero_()
        self.near_zero.zero_()
        self.sat_low.zero_()
        self.sat_high.zero_()

    @property
    def mean(self) -> torch.Tensor:
        return self.total / self.count.to(dtype=self.total.dtype)

    @property
    def mean_abs(self) -> torch.Tensor:
        return self.total_abs / self.count.to(dtype=self.total_abs.dtype)

    def fraction(self, part: torch.Tensor) -> torch.Tensor:
        return part.to(dtype=torch.float64) / self.count.to(dtype=torch.float64)


@dataclass(frozen=True)
class Deadness:
    """Lexicographic deadness. ``keys[0]`` is the main score; later keys break ties.

    Every key is higher-is-deader. Equal keys keep the lower neuron index.
    """

    keys: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("deadness needs at least one key")

    @property
    def primary(self) -> torch.Tensor:
        return self.keys[0]


def score_deadness(kind: str, stats: ActivationStats) -> Deadness:
    """Score ``stats`` with the rule for ``kind``. Higher keys are deader."""
    if float(stats.count) <= 0.0:
        where = stats.layer or "layer"
        raise ValueError(f"{where}: no activations recorded yet. Run a forward pass first.")
    family = kind_family(kind)
    if family == "relu":
        keys = (stats.fraction(stats.nonpositive), -stats.mean)
    elif family == "relu6":
        keys = (stats.fraction(stats.sat_low + stats.sat_high), -stats.mean)
    elif family == "leaky":
        keys = (stats.fraction(stats.nonpositive), -stats.mean)
    elif family == "smooth":
        keys = (stats.fraction(stats.near_zero), -stats.mean_abs)
    elif family == "sigmoid":
        keys = (
            stats.fraction(stats.sat_low + stats.sat_high),
            stats.fraction(stats.sat_low),
            -stats.mean,
        )
    elif family == "tanh":
        keys = (stats.fraction(stats.sat_low + stats.sat_high), -stats.mean)
    elif family == "linear":
        keys = (-stats.mean_abs,)
    else:
        raise ValueError(f"No deadness rule for {kind!r}")
    return Deadness(tuple(key.to(dtype=torch.float64) for key in keys))


def rank_deadest(deadness: Deadness) -> torch.Tensor:
    """Indices from deadest to most alive. Equal keys keep the lower index."""
    order = torch.arange(deadness.keys[0].numel(), device=deadness.keys[0].device)
    for key in reversed(deadness.keys):
        order = order[torch.argsort(key[order], descending=True, stable=True)]
    return order


def _coerce_deadness(value, width: int, device: torch.device, layer: str) -> Deadness:
    if isinstance(value, Deadness):
        raw_keys: tuple = value.keys
    elif isinstance(value, tuple):
        raw_keys = value
    else:
        raw_keys = (value,)
    if not raw_keys:
        raise ValueError(f"{layer}: scorer returned no scores")
    keys = []
    for raw in raw_keys:
        tensor = torch.as_tensor(raw, dtype=torch.float64, device=device).reshape(-1).detach()
        if tensor.numel() != width:
            raise ValueError(
                f"{layer}: scorer returned {tensor.numel()} scores for {width} neurons"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{layer}: deadness scores must be finite")
        keys.append(tensor)
    return Deadness(tuple(keys))


def _neuron_matrix(values: torch.Tensor, layout: str, width: int, layer: str) -> torch.Tensor:
    if layout == "conv":
        if values.ndim < 3:
            raise ValueError(
                f"{layer}: convolution activations have shape (N, C, ...), got {tuple(values.shape)}"
            )
        channels = int(values.shape[1])
        if channels != width:
            raise ValueError(
                f"{layer}: convolution activation has {channels} channels, expected {width}"
            )
        return values.movedim(1, -1).reshape(-1, width)
    if values.ndim < 2:
        raise ValueError(
            f"{layer}: linear activations have shape (N, ..., C), got {tuple(values.shape)}"
        )
    features = int(values.shape[-1])
    if features != width:
        raise ValueError(
            f"{layer}: linear activation has {features} features in the last dimension, expected {width}"
        )
    return values.reshape(-1, width)


@dataclass(frozen=True)
class _Detected:
    kind: str
    observe_name: str
    apply: Callable[[torch.Tensor], torch.Tensor] | None


def _call_name(node: fx.Node) -> str:
    if node.op == "call_method":
        return str(node.target)
    if node.op == "call_function":
        return _target_name(node.target)
    return ""


def _is_flatten_node(node: fx.Node) -> bool:
    if node.op == "call_method":
        return node.target == "flatten"
    if node.op == "call_function":
        return _target_name(node.target) == "flatten"
    return False


def _walk(node: fx.Node, hook_name: str, model: nn.Module, hits: list[_Detected], seen: set[int], frozen: bool) -> None:
    for user in list(node.users):
        if id(user) in seen:
            continue
        seen.add(id(user))
        if user.op in ("call_function", "call_method"):
            fname = _call_name(user)
            specific = _FUNCTION_KIND.get(fname)
            if specific is not None:
                hits.append(_Detected(specific, hook_name, _functional(specific, node=user)))
                continue
            if fname in _WALK_FUNCTIONS:
                _walk(user, hook_name, model, hits, seen, frozen)
                continue
            if _is_flatten_node(user):
                _walk(user, hook_name, model, hits, seen, True)
                continue
            continue
        if user.op != "call_module":
            continue
        try:
            module = model.get_submodule(user.target)
        except AttributeError:
            continue
        specific = _module_kind(module)
        if specific is not None:
            if frozen:
                # The activation sits on a flattened vector. Apply it to the
                # unflattened map so each channel still gets one score.
                hits.append(_Detected(specific, hook_name, _functional(specific, module=module)))
            else:
                hits.append(_Detected(specific, user.target, None))
            continue
        if not _is_transparent(module):
            continue
        if isinstance(module, nn.Flatten) or frozen:
            _walk(user, hook_name, model, hits, seen, True)
        else:
            _walk(user, user.target, model, hits, seen, False)


def _choose_hit(layer: str, hits: list[_Detected]) -> _Detected | None:
    if not hits:
        return None
    kinds = sorted({hit.kind for hit in hits})
    if len(kinds) > 1:
        raise ValueError(
            f"{layer} reaches more than one activation ({', '.join(kinds)}). "
            f"Pass activations={{'{layer}': ...}} to choose the deadness rule."
        )
    for hit in hits:
        if hit.apply is None:
            return hit
    return hits[0]


def _detect_leaves(leaves: list[tuple[str, nn.Module]]) -> dict[str, _Detected]:
    found: dict[str, _Detected] = {}
    for index, (name, module) in enumerate(leaves):
        if not isinstance(module, (nn.Linear, *_CONV)):
            continue
        for later_name, later in leaves[index + 1 :]:
            if isinstance(later, (nn.Linear, *_CONV)):
                break
            if isinstance(later, nn.Flatten):
                break
            if _is_transparent(later):
                continue
            kind = _module_kind(later)
            if kind is None:
                break
            found[name] = _Detected(kind, later_name, None)
            break
    return found


def _trace_model(model: nn.Module, example_inputs):
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        traced = fx.symbolic_trace(model)
        if isinstance(example_inputs, (tuple, list)):
            args = tuple(
                value.to(device) if torch.is_tensor(value) else value for value in example_inputs
            )
            fx.passes.shape_prop.ShapeProp(traced).propagate(*args)
        else:
            tensor = example_inputs.to(device) if torch.is_tensor(example_inputs) else example_inputs
            fx.passes.shape_prop.ShapeProp(traced).propagate(tensor)
    except Exception as exc:
        raise RuntimeError(
            "ActivationTracker could not trace this forward pass to find functional "
            "activations. Pass activations={'layer': 'relu'} (or another kind) instead, "
            "or register the activation as a module. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        model.train(was_training)
    return traced


def _detect_trace(model: nn.Module, traced: fx.GraphModule) -> dict[str, _Detected]:
    found: dict[str, _Detected] = {}
    for node in traced.graph.nodes:
        if node.op != "call_module":
            continue
        try:
            module = model.get_submodule(node.target)
        except AttributeError:
            continue
        if not isinstance(module, (nn.Linear, *_CONV)):
            continue
        hits: list[_Detected] = []
        _walk(node, node.target, model, hits, set(), False)
        chosen = _choose_hit(node.target, hits)
        if chosen is not None:
            found[node.target] = chosen
    return found


def _plain_number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _check_tolerances(zero_tol: float, near_tol: float, sat_tol: float) -> tuple[float, float, float]:
    zero = _plain_number("zero_tol", zero_tol)
    near = _plain_number("near_tol", near_tol)
    sat = _plain_number("sat_tol", sat_tol)
    if zero < 0.0 or near < 0.0:
        raise ValueError(f"zero_tol and near_tol must be >= 0, got {zero} and {near}")
    if not 0.0 < sat < 0.5:
        raise ValueError(f"sat_tol must be between 0 and 0.5 so the two rails do not overlap, got {sat}")
    return zero, near, sat


def _remove_handles(handles: list) -> None:
    while handles:
        handles.pop().remove()


@dataclass
class _Record:
    stats: ActivationStats
    scorer: Callable | None
    layout: str


class ActivationTracker:
    """Running activation statistics for every ``Linear`` and convolution.

    A following activation module (``ReLU``, ``GELU``, ``BatchNorm`` then
    ``ReLU``, and so on) is picked up from the registered modules. Functional
    calls such as ``F.relu`` are picked up when ``example_inputs`` is passed,
    because that traces the forward. Otherwise name the kind yourself:

    ``ActivationTracker(model, activations={"fc1": "relu"})``

    A value may also be an activation module, or a scorer
    ``(ActivationStats) -> Tensor`` whose higher scores are deader. A scorer
    may return a tuple of tensors; the first is the main key and the rest
    break ties. The same scorer may return a :class:`Deadness`.

    The output layer is tracked too. :func:`delete_dead_neurons` does not
    prune it. Call :meth:`close` when you are done, or use the tracker as a
    context manager. Statistics stay readable after the hooks are removed.
    """

    def __init__(
        self,
        model: nn.Module,
        activations: Mapping[str, str | nn.Module | Callable] | None = None,
        example_inputs=None,
        *,
        zero_tol: float = DEFAULT_ZERO_TOL,
        near_tol: float = DEFAULT_NEAR_TOL,
        sat_tol: float = DEFAULT_SAT_TOL,
    ) -> None:
        if activations is not None and not isinstance(activations, Mapping):
            raise TypeError(
                "activations must be a dict of layer name -> kind, module, or scorer"
            )
        zero_tol, near_tol, sat_tol = _check_tolerances(zero_tol, near_tol, sat_tol)
        self._model_id = id(model)
        self._records: dict[str, _Record] = {}
        self._order: list[str] = []
        self._handles: list = []
        self._closed = False

        producers: dict[str, nn.Module] = {}
        for name, module in model.named_modules():
            if name and isinstance(module, (nn.Linear, *_CONV)):
                producers[name] = module
        if activations:
            unknown = [name for name in activations if name not in producers]
            if unknown:
                known = ", ".join(producers) or "(none)"
                raise KeyError(
                    f"Unknown layer(s) {unknown}. Statistics attach to Linear and Conv "
                    f"layers: {known}"
                )
            for name, spec in activations.items():
                _validate_spec(name, spec)

        detected = _detect_leaves(_leaves(model))
        if example_inputs is not None:
            traced = _trace_model(model, example_inputs)
            detected.update(_detect_trace(model, traced))

        observe_owner: dict[int, str] = {}
        for name, module in producers.items():
            spec = None if activations is None else activations.get(name)
            kind, observe, apply, scorer, bound_module = _resolve(name, module, detected.get(name), spec, model)
            owner = observe_owner.get(id(observe))
            if owner is not None:
                raise ValueError(
                    f"{name} and {owner} would share {type(observe).__name__}. "
                    "Give each hidden layer its own activation module, or pass a scorer."
                )
            observe_owner[id(observe)] = name
            low, high = _bounds(kind, bound_module, zero_tol, sat_tol)
            stats = ActivationStats(
                int(module.weight.shape[0]),
                kind,
                layer=name,
                zero_tol=zero_tol,
                near_tol=near_tol,
                sat_tol=sat_tol,
                sat_low_bound=low,
                sat_high_bound=high,
            )
            layout = "conv" if isinstance(module, _CONV) else "linear"
            record = _Record(stats, scorer, layout)
            self._records[name] = record
            self._order.append(name)
            handle = observe.register_forward_hook(_make_hook(record, layout, apply))
            self._handles.append(handle)
        self._finalizer = weakref.finalize(self, _remove_handles, self._handles)

    def layers(self) -> tuple[str, ...]:
        """Linear and convolution names, in registration order."""
        return tuple(self._order)

    def kind(self, name: str) -> str:
        """Detected or requested activation name for ``name``."""
        return self._record(name).stats.kind

    def rule(self, name: str) -> str:
        """Deadness rule currently used for ``name``."""
        record = self._record(name)
        if record.scorer is not None:
            return "Custom scorer. Higher scores are deader. Ties keep the lower index."
        return deadness_rule(record.stats.kind)

    def stats(self, name: str) -> ActivationStats:
        """Live statistics for ``name``. Later forwards update the same object."""
        return self._record(name).stats

    def scores(self, name: str) -> Deadness:
        """Current deadness for ``name``. Higher keys are deader."""
        record = self._record(name)
        stats = record.stats
        if float(stats.count) <= 0.0:
            raise ValueError(f"{name}: no activations recorded yet. Run a forward pass first.")
        if record.scorer is None:
            return score_deadness(stats.kind, stats)
        try:
            value = record.scorer(stats)
        except TypeError as exc:
            raise TypeError(
                f"Scorer for {name} must accept ActivationStats and return a score tensor "
                "(or a tuple of tensors, or a Deadness)."
            ) from exc
        return _coerce_deadness(value, stats.width, stats.total.device, name)

    def deadness(self, name: str) -> torch.Tensor:
        """Primary deadness score for ``name``. Higher means deader."""
        return self.scores(name).primary

    def ranking(self, name: str) -> torch.Tensor:
        """Neuron indices from deadest to most alive."""
        return rank_deadest(self.scores(name))

    def reset(self) -> None:
        """Zero every running sum. Hooks stay in place."""
        for record in self._records.values():
            record.stats.reset()

    @property
    def active(self) -> bool:
        """False after :meth:`close`. Statistics remain readable."""
        return not self._closed

    def close(self) -> None:
        """Remove forward hooks. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        _remove_handles(self._handles)

    def __enter__(self) -> "ActivationTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _record(self, name: str) -> _Record:
        try:
            return self._records[name]
        except KeyError:
            known = ", ".join(self._order) or "(none)"
            raise KeyError(f"No activation statistics for {name!r}. Tracked layers: {known}") from None


def _validate_spec(name: str, spec) -> None:
    if isinstance(spec, str):
        _normalize(spec)
        return
    if isinstance(spec, nn.Module):
        if _module_kind(spec) is None and not isinstance(spec, nn.Identity):
            raise TypeError(
                f"{name}: {type(spec).__name__} is not a supported activation. "
                "Pass a kind string, an activation module, or a scorer."
            )
        return
    if callable(spec):
        return
    raise TypeError(
        f"{name}: expected a kind string, an activation module, or a scorer function, "
        f"got {type(spec).__name__}"
    )


def _resolve(name, producer, detected: _Detected | None, spec, model: nn.Module):
    """Return ``(kind, observe_module, apply, scorer, bound_module)``."""
    scorer = None
    if spec is not None and not isinstance(spec, (str, nn.Module)):
        scorer = spec
        spec = None

    if isinstance(spec, nn.Module):
        specific = _module_kind(spec)
        if specific is None:
            specific = "linear"
        registered = any(spec is candidate for candidate in model.modules())
        if registered:
            return specific, spec, None, None, spec
        return specific, producer, _functional(specific, module=spec), None, spec

    if isinstance(spec, str):
        specific = _normalize(spec)
        if detected is not None:
            observe = model.get_submodule(detected.observe_name)
            bound = observe if detected.apply is None and _module_kind(observe) == specific else None
            return specific, observe, detected.apply, None, bound
        apply = None if specific == "linear" else _functional(specific)
        return specific, producer, apply, None, None

    if detected is not None:
        observe = model.get_submodule(detected.observe_name)
        bound = observe if detected.apply is None else None
        return detected.kind, observe, detected.apply, scorer, bound
    return "linear", producer, None, scorer, None


def _make_hook(record: _Record, layout: str, apply):
    stats = record.stats

    def hook(_module, _inputs, output) -> None:
        if not torch.is_tensor(output):
            return
        # Detach and reduce inside the hook. The full activation is not stored,
        # and the reduction is queued before a later inplace op can run.
        with torch.no_grad():
            values = output.detach()
            if apply is not None:
                values = apply(values)
            stats.update(_neuron_matrix(values, layout, stats.width, stats.layer))

    return hook


def _removal_count(width: int, fraction: float, min_width: int) -> int:
    """How many neurons to drop. ``floor(fraction * width)``, never below ``min_width``."""
    if fraction <= 0.0 or width <= min_width:
        return 0
    count = int(math.floor(fraction * width + 1e-9))
    return max(0, min(count, width - min_width))


def _resolve_fraction(fraction: float | None, percent: float | None) -> float:
    if fraction is None and percent is None:
        raise ValueError("Pass fraction (for example 0.1) or percent (for example 10).")
    resolved: float | None = None
    if percent is not None:
        percent_f = _plain_number("percent", percent)
        if not 0.0 <= percent_f <= 100.0:
            raise ValueError(f"percent must be between 0 and 100, got {percent_f}")
        resolved = percent_f / 100.0
    if fraction is not None:
        fraction_f = _plain_number("fraction", fraction)
        if not 0.0 <= fraction_f <= 1.0:
            raise ValueError(f"fraction must be between 0 and 1, got {fraction_f}")
        if resolved is not None and abs(resolved - fraction_f) > 1e-8:
            raise ValueError(
                f"fraction {fraction_f} and percent {percent} describe different portions"
            )
        resolved = fraction_f
    if resolved is None:
        raise ValueError("Pass fraction (for example 0.1) or percent (for example 10).")
    return resolved


def _check_min_width(min_width: int) -> int:
    if isinstance(min_width, bool) or not isinstance(min_width, int):
        raise TypeError(f"min_width must be an int >= 1, got {min_width!r}")
    if min_width < 1:
        raise ValueError(
            f"min_width must be >= 1 so a layer cannot be deleted entirely, got {min_width}"
        )
    return min_width


def _plan_repeats(
    tracker: ActivationTracker,
    name: str,
    module: nn.Module,
    fraction: float,
    min_width: int,
) -> tuple[torch.Tensor, int] | None:
    if isinstance(module, _CONV) and module.groups != 1:
        return None
    record = tracker._records.get(name)
    if record is None:
        return None
    stats = record.stats
    width = int(module.weight.shape[0])
    if stats.width != width:
        raise ValueError(
            f"{name}: activation stats have length {stats.width} but the layer has "
            f"{width} outputs. Create a new ActivationTracker after the width changes."
        )
    if float(stats.count) <= 0.0:
        return None
    count = _removal_count(width, fraction, min_width)
    if count <= 0:
        return None
    dead = tracker.scores(name)
    device = module.weight.device
    aligned = Deadness(tuple(key.to(device=device) for key in dead.keys))
    order = rank_deadest(aligned)
    repeats = torch.ones(width, dtype=torch.long, device=device)
    repeats[order[:count]] = 0
    return repeats, count


def _apply_kept(
    tensors: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    name: str,
    module: nn.Module,
    repeats: torch.Tensor,
    *,
    between: list[tuple[str, nn.Module]] | None = None,
    destination: nn.Module | None = None,
    destination_name: str | None = None,
    batchnorm_names: list[str] | None = None,
    consumer_names: list[str] | None = None,
    modules: dict[str, nn.Module] | None = None,
) -> None:
    """Drop neurons whose repeat is 0. Survivors have repeat 1, so outgoing weights are copied.

    The shared expand path divides each copy by its multiplicity so a split
    preserves the dot product. A deletion's multiplicity is 1, which leaves
    the surviving outgoing weights unchanged and simply discards the rest.
    """
    old_channels = int(repeats.numel())
    index = torch.repeat_interleave(torch.arange(old_channels, device=repeats.device), repeats)
    weight = tensors[f"{name}.weight"]
    divisors = repeats[index].to(dtype=weight.dtype)
    offsets = torch.zeros(int(index.numel()), device=repeats.device)
    _expand_affine(tensors, expansions, touched, name, module, index, offsets)
    if between is not None:
        _expand_between(between, tensors, buffers, expansions, touched, index, old_channels)
        if destination is None or destination_name is None:
            raise RuntimeError(f"Internal error: {name} has no following layer")
        _expand_outgoing(
            tensors,
            expansions,
            touched,
            module,
            name,
            destination,
            destination_name,
            index,
            divisors,
            old_channels,
        )
        return
    if modules is None or batchnorm_names is None or consumer_names is None:
        raise RuntimeError(f"Internal error: {name} has no graph consumers")
    for bn_name in batchnorm_names:
        _expand_batchnorm(
            tensors,
            buffers,
            expansions,
            touched,
            bn_name,
            modules[bn_name],
            index,
            old_channels,
        )
    for consumer_name in consumer_names:
        _expand_outgoing(
            tensors,
            expansions,
            touched,
            module,
            name,
            modules[consumer_name],
            consumer_name,
            index,
            divisors,
            old_channels,
        )


def _commit(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None,
    tensors: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    expansions: dict[str, list],
    touched: set[str],
    old_params: dict[str, nn.Parameter],
    params_before: int,
    removed_total: int,
    verbose: int,
) -> torch.optim.Optimizer | None:
    modules = {name: module for name, module in model.named_modules() if name}
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in modules.items():
        if not _module_touched(name, module, touched):
            continue
        if isinstance(module, nn.Linear):
            rebuilt = _rebuild_linear(module, name, tensors)
        elif isinstance(module, _CONV):
            rebuilt = _rebuild_conv(module, name, tensors)
        elif _is_batchnorm(module):
            rebuilt = _rebuild_batchnorm(module, name, tensors, buffers)
        elif isinstance(module, nn.PReLU):
            rebuilt = _rebuild_prelu(module, name, tensors)
        else:
            raise RuntimeError(f"No rebuild rule for touched module {name}")
        replacements.append((name, rebuilt))
    # Hooks capture the old width. Remove them before the modules change shape
    # so the next forward cannot write a mismatched sum.
    tracker.close()
    for name, rebuilt in replacements:
        _replace_module(model, name, rebuilt)
    if optimizer is not None:
        _retarget_optimizer(optimizer, model, old_params, expansions)
    if verbose:
        print(
            f"Parameters: {params_before} -> {count_parameters(model)} "
            f"(-{removed_total} neurons)"
        )
    return optimizer


def _begin(model: nn.Module):
    tensors = {name: param.detach().clone() for name, param in model.named_parameters()}
    buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    expansions: dict[str, list] = {name: [] for name in tensors}
    old_params = {name: param for name, param in model.named_parameters()}
    return tensors, buffers, expansions, old_params


def _delete_sequential(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None,
    fraction: float,
    min_width: int,
    verbose: int,
) -> tuple[torch.optim.Optimizer | None, dict[str, list] | None]:
    leaves = _leaves(model)
    splittable = [
        index
        for index, (_, module) in enumerate(leaves)
        if isinstance(module, (nn.Linear, *_CONV))
    ]
    # The last linear or convolution is the output head. It is never pruned,
    # including when its activations are the deadest in the model.
    if len(splittable) < 2:
        if verbose:
            print("No hidden layer to prune (the output layer is left as it is).")
        return optimizer, None

    planned: list[tuple[int, torch.Tensor, int]] = []
    for position, leaf_index in enumerate(splittable[:-1]):
        name, module = leaves[leaf_index]
        if isinstance(module, _CONV) and module.groups != 1:
            if verbose:
                print(f"{name}: grouped convolution is not pruned")
            continue
        decision = _plan_repeats(tracker, name, module, fraction, min_width)
        if decision is None:
            continue
        repeats, removed = decision
        planned.append((position, repeats, removed))
    if not planned:
        if verbose:
            print(
                "No dead neurons removed. A layer with no statistics, a fraction that "
                "rounds down to zero, or a layer already at min_width is left as it is."
            )
        return optimizer, None

    params_before = count_parameters(model)
    tensors, buffers, expansions, old_params = _begin(model)
    touched: set[str] = set()
    removed_total = 0
    for position, repeats, removed in planned:
        leaf_index = splittable[position]
        name, module = leaves[leaf_index]
        next_index = splittable[position + 1]
        next_name, next_module = leaves[next_index]
        _apply_kept(
            tensors,
            buffers,
            expansions,
            touched,
            name,
            module,
            repeats,
            between=leaves[leaf_index + 1 : next_index],
            destination=next_module,
            destination_name=next_name,
        )
        removed_total += removed
        if verbose:
            print(
                f"{name}: -{removed} neurons "
                f"({int(repeats.numel())} -> {int((repeats > 0).sum().item())}) "
                f"[{tracker.kind(name)}]"
            )
    optimizer = _commit(
        model,
        tracker,
        optimizer,
        tensors,
        buffers,
        expansions,
        touched,
        old_params,
        params_before,
        removed_total,
        verbose,
    )
    return optimizer, expansions


def _delete_graph(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None,
    example_inputs,
    fraction: float,
    min_width: int,
    verbose: int,
) -> tuple[torch.optim.Optimizer | None, dict[str, list] | None]:
    try:
        traced = _trace(model, example_inputs)
    except RuntimeError as exc:
        raise RuntimeError(
            "delete_dead_neurons could not trace this forward pass. example_inputs must be "
            "a batch the forward accepts, and the forward must be free of data-dependent "
            f"Python control flow. Underlying error: {exc}"
        ) from exc
    sites = _legal_sites(model, traced)
    if verbose:
        legal = ", ".join(name for name, _, _ in sites) or "(none)"
        print(f"legal prune sites: {legal}")

    modules = dict(model.named_modules())
    planned = []
    for name, module, uses in sites:
        if isinstance(module, _CONV) and module.groups != 1:
            if verbose:
                print(f"{name}: grouped convolution is not pruned")
            continue
        decision = _plan_repeats(tracker, name, module, fraction, min_width)
        if decision is None:
            continue
        repeats, removed = decision
        planned.append((name, module, uses, repeats, removed))
    if not planned:
        if verbose:
            print(
                "No legal neuron pruned. Skips, fan-ins that are not contractions, "
                "and the output layer keep their width."
            )
        return optimizer, None

    params_before = count_parameters(model)
    tensors, buffers, expansions, old_params = _begin(model)
    touched: set[str] = set()
    removed_total = 0
    for name, module, uses, repeats, removed in planned:
        _apply_kept(
            tensors,
            buffers,
            expansions,
            touched,
            name,
            module,
            repeats,
            batchnorm_names=list(uses.batchnorms),
            consumer_names=list(uses.consumers),
            modules=modules,
        )
        removed_total += removed
        if verbose:
            print(
                f"{name}: -{removed} neurons "
                f"({int(repeats.numel())} -> {int((repeats > 0).sum().item())}) "
                f"[{tracker.kind(name)}] into {', '.join(uses.consumers)}"
            )
    optimizer = _commit(
        model,
        tracker,
        optimizer,
        tensors,
        buffers,
        expansions,
        touched,
        old_params,
        params_before,
        removed_total,
        verbose,
    )
    return optimizer, expansions


def _delete_ffn(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None,
    pairs,
    fraction: float,
    min_width: int,
    verbose: int,
) -> tuple[torch.optim.Optimizer | None, dict[str, list] | None]:
    """Delete dead hidden units inside feed-forward pairs. ``d_model`` stays put."""
    planned = []
    for up_name, up, down_name, down in pairs:
        decision = _plan_repeats(tracker, up_name, up, fraction, min_width)
        if decision is None:
            continue
        repeats, removed = decision
        planned.append((up_name, up, down_name, down, repeats, removed))
    if not planned:
        if verbose:
            print("No feed-forward neurons removed before the split.")
        return optimizer, None

    params_before = count_parameters(model)
    tensors, buffers, expansions, old_params = _begin(model)
    touched: set[str] = set()
    removed_total = 0
    for up_name, up, down_name, down, repeats, removed in planned:
        _apply_kept(
            tensors,
            buffers,
            expansions,
            touched,
            up_name,
            up,
            repeats,
            between=[],
            destination=down,
            destination_name=down_name,
        )
        removed_total += removed
        if verbose:
            print(
                f"{up_name}: -{removed} hidden neurons "
                f"({int(repeats.numel())} -> {int((repeats > 0).sum().item())}) "
                f"before the split, {down_name} still outputs {down.out_features}"
            )
    optimizer = _commit(
        model,
        tracker,
        optimizer,
        tensors,
        buffers,
        expansions,
        touched,
        old_params,
        params_before,
        removed_total,
        verbose,
    )
    return optimizer, expansions


def _remap_accumulated(
    accumulated: dict[str, torch.Tensor],
    expansions: dict[str, list],
    old_shapes: dict[str, tuple[int, ...]],
) -> None:
    """Index-map gradient totals onto the neurons that survived deletion.

    The split reads these tensors next. A removed neuron's score is gone, so
    it cannot be chosen for a copy.
    """
    for name, old_shape in old_shapes.items():
        steps = expansions.get(name) or []
        if not steps:
            continue
        tensor = accumulated.get(name)
        if tensor is None:
            continue
        if tuple(tensor.shape) != tuple(old_shape):
            raise ValueError(
                f"Accumulated gradient for {name} has shape {tuple(tensor.shape)}, "
                f"but {name} was {tuple(old_shape)} before removal."
            )
        out = tensor.detach()
        for step in steps:
            out = step.apply(out)
        accumulated[name] = out


def remove_before_split(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None,
    accumulated_grad: dict[str, torch.Tensor],
    *,
    fraction: float,
    min_width: int,
    example_inputs=None,
    ffn_pairs=None,
    verbose: int = 0,
) -> torch.optim.Optimizer | None:
    """Delete dead neurons, then align ``accumulated_grad`` with the new widths."""
    if verbose:
        print("Deleting dead neurons before the split.")
    old_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    if ffn_pairs is not None:
        optimizer, expansions = _delete_ffn(
            model, tracker, optimizer, ffn_pairs, fraction, min_width, verbose
        )
    elif example_inputs is not None:
        optimizer, expansions = _delete_graph(
            model, tracker, optimizer, example_inputs, fraction, min_width, verbose
        )
    else:
        optimizer, expansions = _delete_sequential(
            model, tracker, optimizer, fraction, min_width, verbose
        )
    if expansions:
        _remap_accumulated(accumulated_grad, expansions, old_shapes)
    return optimizer


def delete_dead_neurons(
    model: nn.Module,
    tracker: ActivationTracker,
    optimizer: torch.optim.Optimizer | None = None,
    fraction: float | None = None,
    percent: float | None = None,
    min_width: int = 1,
    example_inputs=None,
    verbose: int = 0,
) -> torch.optim.Optimizer | None:
    """Delete the deadest fraction of neurons in each eligible hidden layer.

    Parameters
    ----------
    model:
        The module ``tracker`` was built on. Linear and convolution leaves are
        the neurons. Without ``example_inputs``, hidden layers are every linear
        or convolution except the last one, paired with the next one in
        registration order (the same pairing as :func:`splitnn.split_neurons`).
    tracker:
        Statistics from :class:`ActivationTracker`. Layers that have not seen a
        forward are left unchanged. When a width actually changes, the tracker's
        hooks are removed; build a new tracker to keep scoring.
    optimizer:
        Adam or SGD currently holding ``model``'s parameters. Moments are
        index-mapped onto the surviving neurons and are not rescaled. Pass
        ``None`` to edit the module only.
    fraction:
        Portion of each eligible layer to delete, from ``0`` to ``1``. The
        count is ``floor(fraction * width)``, then reduced so at least
        ``min_width`` neurons remain. ``0.1`` of 4 neurons removes nothing,
        because ``floor(0.4)`` is ``0``. ``1`` leaves ``min_width`` neurons,
        which are the least dead.
    percent:
        Same portion on a 0–100 scale. ``10`` is ``fraction=0.1``. If both are
        passed they must agree.
    min_width:
        Smallest width a pruned layer may have. Must be at least ``1``, so a
        layer cannot disappear. A layer that is already that narrow is skipped.
    example_inputs:
        One input, or a tuple of inputs, that ``forward`` accepts. When this is
        given, only the sites :func:`splitnn.split_graph` would consider are
        pruned: a skip locks the width on both sides of the add, the model
        output is never a site, and every consumer of a pruned neuron is
        updated. Omit it only for a plain stack with no fan-out and no skip.
    verbose:
        ``0`` silent, otherwise print each layer that changes.

    Returns
    -------
    The same optimizer instance, or ``None`` when ``optimizer`` was ``None``.

    Notes
    -----
    Grouped convolutions are not pruned. A per-channel ``PReLU`` slope is
    index-selected with its neuron; a single shared slope is left as it is.
    A ``LayerNorm`` (or any other parameterized layer that is not batch-norm
    or PReLU) sitting between two neurons raises, the same limit as
    :func:`splitnn.split_neurons`. Ties in the deadness keys keep the lower
    index. In graph mode a ``PReLU`` still blocks a site, because that is
    how :func:`splitnn.split_graph` treats it; pair layers in registration
    order (omit ``example_inputs``) to prune through a ``PReLU``.
    """
    if not isinstance(tracker, ActivationTracker):
        raise TypeError(
            "tracker must be an ActivationTracker. Create one with ActivationTracker(model)."
        )
    if id(model) != tracker._model_id:
        raise ValueError("tracker was built for a different model")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer or None")
    portion = _resolve_fraction(fraction, percent)
    width_floor = _check_min_width(min_width)
    if example_inputs is None:
        optimizer, _expansions = _delete_sequential(
            model, tracker, optimizer, portion, width_floor, verbose
        )
    else:
        optimizer, _expansions = _delete_graph(
            model, tracker, optimizer, example_inputs, portion, width_floor, verbose
        )
    return optimizer
