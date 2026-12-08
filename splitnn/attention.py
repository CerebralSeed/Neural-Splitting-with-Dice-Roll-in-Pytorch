# Neural Splitting with Dice Roll
# Copyright (C) 2021 CerebralSeed; modernized 2026.
# SPDX-License-Identifier: GPL-2.0-only
# There is NO WARRANTY. See the LICENSE file.

"""Double one attention head without widening the rest of the layer.

``nn.MultiheadAttention`` ties three widths together: the residual stream, the
concatenation of the heads, and the output. Adding a head there would change
``d_model``. :class:`MultiHeadAttention` keeps the residual width fixed and
lets the head count grow. Head ``h`` contributes

    y_h = W_out[:, h]  softmax(Q_h K_h^T / sqrt(d)) V_h

and the block adds ``sum_h y_h`` back onto the stream. Cloning ``Q_h``, ``K_h``,
and ``V_h``, and giving each copy half of ``W_out[:, h]``, leaves that sum
unchanged. Layer-norm, the feed-forward block, and the embeddings are not
touched.

Which head to double comes from a loss recorded per head. The forward keeps
each head's attention output. After ``backward``, ``|dL/dh|`` is summed into
that head's own bucket. Buckets are added across steps and are never mixed, so
a head that carries the loss can be told apart from one that does not.

Shen et al., "Staged Training for Transformer Language Models",
https://arxiv.org/abs/2203.06211 , double the whole residual stream. This
doubles a single head inside it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from splitnn.split import (
    _Select,
    _bias_offsets,
    _rebuild_linear,
    _replace_module,
    _retarget_optimizer,
)
from splitnn.util import count_parameters


class MultiHeadAttention(nn.Module):
    """Self-attention whose head count can grow without changing ``d_model``.

    ``forward`` matches ``nn.MultiheadAttention`` closely enough to replace it:
    it takes ``(query, key, value)`` and returns ``(output, weights)``. The
    output's last dimension is ``d_model`` whether or not a head has been doubled.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if head_dim is None:
            if d_model % num_heads != 0:
                raise ValueError(
                    f"d_model={d_model} is not divisible by num_heads={num_heads}. "
                    "Pass head_dim explicitly, or pick a head count that divides d_model."
                )
            head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout_p = float(dropout)
        self.batch_first = batch_first
        inner = num_heads * head_dim
        self.q_proj = nn.Linear(d_model, inner, bias=bias)
        self.k_proj = nn.Linear(d_model, inner, bias=bias)
        self.v_proj = nn.Linear(d_model, inner, bias=bias)
        self.out_proj = nn.Linear(inner, d_model, bias=bias)
        # TransformerEncoderLayer probes this fused bias to decide whether it
        # can take its fast path. None makes it use the ordinary self-attention
        # call, which is the path that can grow one head.
        self.in_proj_bias = None
        self._head_output: torch.Tensor | None = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        average_attn_weights: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if key is None:
            key = query
        if value is None:
            value = key
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        batch, tgt_len, _ = query.shape
        src_len = key.shape[1]
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        mask = self._merge_mask(attn_mask, key_padding_mask, batch, tgt_len, src_len, query.device, query.dtype)
        dropout_p = self.dropout_p if self.training else 0.0
        # SDPA's boolean mask keeps positions where the mask is True. Callers
        # coming from MultiheadAttention pass True for positions to drop, so a
        # boolean mask is inverted here. Float masks are added as usual.
        sdpa_mask = None if mask is None else (~mask if mask.dtype == torch.bool else mask)
        # (batch, heads, seq, head_dim). retain_grad so each head has its own
        # dL/dh after the task loss calls backward.
        head_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=dropout_p, is_causal=is_causal and mask is None
        )
        if self.training and torch.is_grad_enabled():
            head_out.retain_grad()
        self._head_output = head_out
        mixed = head_out.transpose(1, 2).contiguous().view(batch, tgt_len, self.num_heads * self.head_dim)
        out = self.out_proj(mixed)
        weights = None
        if need_weights:
            scale = self.head_dim ** -0.5
            logits = torch.matmul(q * scale, k.transpose(-2, -1))
            if sdpa_mask is not None:
                if sdpa_mask.dtype == torch.bool:
                    logits = logits.masked_fill(~sdpa_mask, float("-inf"))
                else:
                    logits = logits + sdpa_mask
            if is_causal and mask is None:
                causal = torch.ones(tgt_len, src_len, dtype=torch.bool, device=query.device).tril()
                logits = logits.masked_fill(~causal, float("-inf"))
            weights = torch.softmax(logits, dim=-1)
            if average_attn_weights:
                weights = weights.mean(dim=1)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, weights

    def _split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        batch, length, _ = projected.shape
        return projected.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_mask(
        self,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        batch: int,
        tgt_len: int,
        src_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        mask = attn_mask
        if mask is not None and mask.dim() == 2:
            mask = mask.view(1, 1, tgt_len, src_len)
        elif mask is not None and mask.dim() == 3:
            # (batch * heads, tgt, src) or (batch, tgt, src)
            if mask.shape[0] == batch * self.num_heads:
                mask = mask.view(batch, self.num_heads, tgt_len, src_len)
            else:
                mask = mask.unsqueeze(1)
        if key_padding_mask is None:
            return mask
        # True marks a key the head must ignore, matching MultiheadAttention.
        pad = key_padding_mask
        if pad.dtype != torch.bool:
            pad = pad.to(dtype=dtype).view(batch, 1, 1, src_len)
            return pad if mask is None else mask + pad
        pad = pad.view(batch, 1, 1, src_len)
        if mask is None:
            return pad.expand(batch, self.num_heads, tgt_len, src_len)
        if mask.dtype == torch.bool:
            return mask | pad
        return mask.masked_fill(pad, float("-inf"))


def adopt_multihead_attention(model: nn.Module) -> int:
    """Swap each ``nn.MultiheadAttention`` for :class:`MultiHeadAttention`.

    Weights are copied, so the module computes the same function. The new
    module can then grow one head at a time. Returns how many modules were
    replaced. ``kdim`` or ``vdim`` different from ``embed_dim`` is rejected.
    """
    found: list[tuple[str, nn.MultiheadAttention]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            if not module._qkv_same_embed_dim:
                raise ValueError(
                    f"{name or type(module).__name__} uses separate key/value widths. "
                    "Head doubling expects query, key, and value to share embed_dim."
                )
            found.append((name, module))
    for name, module in found:
        if name == "":
            raise ValueError(
                "adopt_multihead_attention replaces modules inside a parent. "
                "Wrap the attention module, or build a MultiHeadAttention directly."
            )
        _replace_module(model, name, _from_multihead(module))
    return len(found)


def _from_multihead(module: nn.MultiheadAttention) -> MultiHeadAttention:
    embed = module.embed_dim
    heads = module.num_heads
    attn = MultiHeadAttention(
        embed,
        heads,
        head_dim=module.head_dim,
        dropout=module.dropout,
        bias=module.in_proj_bias is not None,
        batch_first=module.batch_first,
    )
    attn = attn.to(device=module.out_proj.weight.device, dtype=module.out_proj.weight.dtype)
    with torch.no_grad():
        weight = module.in_proj_weight
        attn.q_proj.weight.copy_(weight[:embed])
        attn.k_proj.weight.copy_(weight[embed : 2 * embed])
        attn.v_proj.weight.copy_(weight[2 * embed :])
        if module.in_proj_bias is not None:
            bias = module.in_proj_bias
            attn.q_proj.bias.copy_(bias[:embed])
            attn.k_proj.bias.copy_(bias[embed : 2 * embed])
            attn.v_proj.bias.copy_(bias[2 * embed :])
        attn.out_proj.weight.copy_(module.out_proj.weight)
        if module.out_proj.bias is not None:
            attn.out_proj.bias.copy_(module.out_proj.bias)
    attn.train(module.training)
    return attn


def accumulate_head_losses(
    model: nn.Module,
    accumulated: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Add each head's ``|dL/dh|`` into its own slot.

    Call this after ``backward`` and before ``zero_grad``, once per step. The
    forward must have been in train mode so each head output kept its gradient.
    Head ``h`` gets ``sum |dL/dh|`` over the batch, the sequence, and the head
    channels. That scalar is added to head ``h`` only. A later step adds to the
    same slots. Start a fresh dict after a head is doubled, because the head
    count has changed.

    The task loss itself is unchanged. These per-head sums only decide which
    head to double.
    """
    if accumulated is None:
        accumulated = {}
    elif not isinstance(accumulated, dict):
        raise TypeError("accumulated head losses must be a dict of module name -> vector")
    for name, module in model.named_modules():
        if not isinstance(module, MultiHeadAttention):
            continue
        head = module._head_output
        if head is None or head.grad is None:
            continue
        # head is (batch, heads, seq, head_dim). Sum every axis but the head axis.
        score = head.grad.detach().abs().sum(dim=(0, 2, 3))
        slot = accumulated.get(name)
        if slot is None:
            accumulated[name] = score.clone()
        else:
            if slot.shape != score.shape:
                raise ValueError(
                    f"{name}: stored head losses have shape {tuple(slot.shape)} "
                    f"but this step has {tuple(score.shape)}. "
                    "Start a new accumulator after doubling a head."
                )
            slot.add_(score)
        module._head_output = None
    return accumulated


def _head_index(num_heads: int, head_dim: int, repeats: torch.Tensor) -> torch.Tensor:
    """Feature index that repeats each head's ``head_dim`` slice ``repeats[h]`` times."""
    source = torch.repeat_interleave(torch.arange(num_heads, device=repeats.device), repeats)
    offset = torch.arange(head_dim, device=repeats.device)
    return (source[:, None] * head_dim + offset[None, :]).reshape(-1)


def split_attention_heads(
    model: nn.Module,
    head_losses: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer | None = None,
    splits: int = 1,
    cutoffadd: float = 0.0,
    bias_nudge: float = 0.0,
    max_params: int = 12_000_000,
    verbose: int = 0,
) -> torch.optim.Optimizer | None:
    """Double attention heads whose accumulated loss is above the layer mean.

    ``splits`` is how many extra copies to add, so a selected head is replaced
    by ``splits + 1`` copies. Query and key weights are cloned, which keeps the
    attention weights identical. Each copy receives ``1 / (splits + 1)`` of that
    head's output-projection slice, so the copies add up to the original head
    and the same input still produces the same output. ``d_model`` does not change.

    ``bias_nudge`` adds ``+eps`` to one copy's value bias and ``-eps`` to the
    other. Query and key biases are not nudged: a query or key shift would
    change the softmax. A value-bias shift cancels because each attention row
    sums to one, so the output is still the same. The default is ``0`` (exact
    clone). Pass :data:`splitnn.DEFAULT_BIAS_NUDGE` to let the copies diverge.

    ``head_losses`` is the dict from :func:`accumulate_head_losses`. A head is
    doubled when its score is above ``mean * (1 + cutoffadd)``. ``cutoffadd=0``
    doubles every head strictly above the mean of that layer.
    """
    if not isinstance(head_losses, dict):
        raise TypeError("head_losses must be a dict of module name -> per-head scores")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer or None")
    if splits < 1:
        raise ValueError(f"splits must be >= 1, got {splits}")

    params_before = count_parameters(model)
    if params_before > max_params:
        if verbose:
            print(f"Max network size reached: {params_before} > {max_params}")
        return optimizer

    attentions = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, MultiHeadAttention)
    ]
    if not attentions:
        raise ValueError(
            "No MultiHeadAttention found. nn.MultiheadAttention cannot grow a "
            "single head, because its input width, head stack, and output width "
            "are the same number. Call adopt_multihead_attention(model) first."
        )

    tensors = {name: param.detach().clone() for name, param in model.named_parameters()}
    expansions: dict[str, list] = {name: [] for name in tensors}
    touched: set[str] = set()
    new_head_counts: dict[str, int] = {}
    added_total = 0

    for name, attn in attentions:
        scores = head_losses.get(name)
        if scores is None:
            if verbose:
                print(f"{name or 'attention'}: no per-head loss; skipping")
            continue
        scores = scores.detach().to(device=attn.q_proj.weight.device, dtype=torch.float32).reshape(-1).abs()
        if scores.numel() != attn.num_heads:
            raise ValueError(
                f"{name or 'attention'}: {scores.numel()} head losses for {attn.num_heads} heads"
            )
        mean = scores.mean()
        selected = scores > mean * (1.0 + cutoffadd)
        if not bool(selected.any()):
            continue
        repeats = torch.ones(attn.num_heads, dtype=torch.long, device=scores.device)
        repeats = repeats.masked_fill(selected, splits + 1)
        index = _head_index(attn.num_heads, attn.head_dim, repeats)
        select_out = _Select(0, index)
        select_in = _Select(1, index)
        prefix = f"{name}." if name else ""
        for proj in ("q_proj", "k_proj", "v_proj"):
            weight_key = f"{prefix}{proj}.weight"
            bias_key = f"{prefix}{proj}.bias"
            tensors[weight_key] = select_out.apply(tensors[weight_key])
            expansions[weight_key].append(select_out)
            touched.add(weight_key)
            if bias_key in tensors:
                bias = select_out.apply(tensors[bias_key])
                if proj == "v_proj" and bias_nudge:
                    per_head = _bias_offsets(repeats, float(bias_nudge))
                    bias = bias + per_head.repeat_interleave(attn.head_dim).to(device=bias.device, dtype=bias.dtype)
                tensors[bias_key] = bias
                expansions[bias_key].append(select_out)
                touched.add(bias_key)
        out_key = f"{prefix}out_proj.weight"
        expanded = select_in.apply(tensors[out_key])
        source = torch.repeat_interleave(torch.arange(attn.num_heads, device=repeats.device), repeats)
        divisors = repeats[source].repeat_interleave(attn.head_dim).to(dtype=expanded.dtype)
        tensors[out_key] = expanded / divisors.view(1, -1)
        expansions[out_key].append(select_in)
        touched.add(out_key)
        added = int((repeats - 1).sum().item())
        added_total += added
        new_head_counts[name] = int(repeats.sum().item())
        if verbose:
            chosen = [str(i) for i, flag in enumerate(selected.tolist()) if flag]
            print(
                f"{name or 'attention'}: doubled head(s) {', '.join(chosen)} "
                f"({attn.num_heads} -> {new_head_counts[name]} heads, d_model {attn.d_model})"
            )

    if not touched:
        if verbose:
            print("No attention head doubled. Lower cutoffadd if a head should split.")
        return optimizer

    old_params = {param_name: param for param_name, param in model.named_parameters()}
    replacements: list[tuple[str, nn.Module]] = []
    for param_name, module in model.named_modules():
        if param_name and isinstance(module, nn.Linear):
            weight_key = f"{param_name}.weight"
            if weight_key in touched or f"{param_name}.bias" in touched:
                replacements.append((param_name, _rebuild_linear(module, param_name, tensors)))
    for param_name, rebuilt in replacements:
        _replace_module(model, param_name, rebuilt)
    for name, attn in attentions:
        if name in new_head_counts:
            attn.num_heads = new_head_counts[name]
    if optimizer is not None:
        _retarget_optimizer(optimizer, model, old_params, expansions)
    if verbose:
        print(f"Parameters: {params_before} -> {count_parameters(model)} (+{added_total} heads)")
    return optimizer
