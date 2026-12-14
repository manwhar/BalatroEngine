"""Transformer encoder building blocks matching AnteZero's `az_run95` Policy.

Credits: Ported from `namecallfilter/antezero` (`agent/src/antezero_agent/models/layers.py`),
preserving exact parameter names, initialization order, and `scaled_dot_product_attention`
execution.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_inputs(lin: nn.Linear, n_in: int) -> None:
    """Grow `lin` to `n_in` input features by zero-padding new columns without random draws."""
    w = lin.weight
    if n_in > w.shape[1]:
        lin.weight = nn.Parameter(
            torch.cat([w.data, w.data.new_zeros(w.shape[0], n_in - w.shape[1])], dim=1)
        )
        lin.in_features = n_in


class ZeroLinear(nn.Module):
    """Bias-free linear layer initialized to exact zeros."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_out, n_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric log compression `sign(x) * log(1 + |x|)` for unbounded scalar features."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


class FastSelfAttention(nn.Module):
    """Multi-head self-attention backed by PyTorch `scaled_dot_product_attention`."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.out_proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d = x.shape
        q, k, v = (
            F.linear(x, self.in_proj_weight, self.in_proj_bias)
            .view(batch_size, seq_len, 3, self.h, self.dh)
            .permute(2, 0, 3, 1, 4)
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        return self.out_proj(out.transpose(1, 2).reshape(batch_size, seq_len, d))


class FastEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer (`norm1` -> attn -> `norm2` -> ReLU MLP)."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.self_attn = FastSelfAttention(d, heads)
        self.linear1 = nn.Linear(d, 4 * d)
        self.linear2 = nn.Linear(4 * d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), pad)
        return x + self.linear2(F.relu(self.linear1(self.norm2(x))))


class FastEncoder(nn.Module):
    """Stack of `n` `FastEncoderLayer` blocks accepting `(src, src_key_padding_mask)`."""

    def __init__(self, layer: FastEncoderLayer, n: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        *,
        return_mid: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mid_idx = max(0, len(self.layers) - 2)
        h_mid = x
        for i, layer in enumerate(self.layers):
            x = layer(x, src_key_padding_mask)
            if return_mid and i == mid_idx:
                h_mid = x
        return (x, h_mid) if return_mid else x
