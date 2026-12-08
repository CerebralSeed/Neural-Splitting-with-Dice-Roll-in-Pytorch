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

CPU and CUDA use the same functions. Tensors follow each parameter's device.
"""

from splitnn.attention import (
    MultiHeadAttention,
    accumulate_head_losses,
    adopt_multihead_attention,
    split_attention_heads,
)
from splitnn.dice import roll_dice
from splitnn.graph import split_graph
from splitnn.gradients import accumulate_gradients, gradients_average
from splitnn.split import DEFAULT_BIAS_NUDGE, split_neurons
from splitnn.transformer import split_ffn_neurons
from splitnn.util import count_parameters, layer_sizes, loader_kwargs

__all__ = [
    "DEFAULT_BIAS_NUDGE",
    "MultiHeadAttention",
    "accumulate_gradients",
    "accumulate_head_losses",
    "adopt_multihead_attention",
    "count_parameters",
    "gradients_average",
    "layer_sizes",
    "loader_kwargs",
    "roll_dice",
    "split_attention_heads",
    "split_graph",
    "split_ffn_neurons",
    "split_neurons",
]

__version__ = "2.0.0"
