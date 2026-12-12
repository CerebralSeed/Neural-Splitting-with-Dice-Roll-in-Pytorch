# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Grow a PyTorch network by splitting neurons without changing its output.

Splitting replaces one neuron by several copies that compute the same
activation, and divides the outgoing weights so the copies add up to the
original neuron. Training can then pull the copies apart. Dice roll is a
best-of-n search over random initializations, which is cheap while the
network is still narrow.

Removal is optional and off by default. When ``cutoffrem`` is strictly
between 0 and 1, the deadest fraction of hidden neurons is deleted from
activations before the split ranks the survivors. ``delete_dead_neurons``
is that same deletion on its own. The output layer is left intact.

CPU and CUDA use the same functions. Tensors follow each parameter's device.
"""

from splitnn.attention import (
    MultiHeadAttention,
    accumulate_head_losses,
    adopt_multihead_attention,
    split_attention_heads,
)
from splitnn.dead import (
    ActivationStats,
    ActivationTracker,
    Deadness,
    deadness_rule,
    delete_dead_neurons,
    known_activations,
    rank_deadest,
    score_deadness,
)
from splitnn.dice import roll_dice
from splitnn.graph import split_graph
from splitnn.gradients import accumulate_gradients, gradients_average
from splitnn.split import DEFAULT_BIAS_NUDGE, split_neurons
from splitnn.transformer import split_ffn_neurons
from splitnn.util import count_parameters, layer_sizes, loader_kwargs

__all__ = [
    "DEFAULT_BIAS_NUDGE",
    "ActivationStats",
    "ActivationTracker",
    "Deadness",
    "MultiHeadAttention",
    "accumulate_gradients",
    "accumulate_head_losses",
    "adopt_multihead_attention",
    "count_parameters",
    "deadness_rule",
    "delete_dead_neurons",
    "gradients_average",
    "known_activations",
    "layer_sizes",
    "loader_kwargs",
    "rank_deadest",
    "roll_dice",
    "score_deadness",
    "split_attention_heads",
    "split_graph",
    "split_ffn_neurons",
    "split_neurons",
]

__version__ = "2.0.0"
