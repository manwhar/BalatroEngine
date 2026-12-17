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


class GatedLoRA(nn.Module):
    """Low-rank residual adapter initialized to exact zero, scaled per-batch-row by an optional gate."""

    def __init__(self, n_in: int, n_out: int, rank: int, alpha: float | None = None) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha if alpha is not None else rank) / float(max(1, self.rank))
        self.lora_a = nn.Parameter(torch.empty(self.rank, int(n_in)))
        self.lora_b = nn.Parameter(torch.zeros(int(n_out), self.rank))
        nn.init.normal_(self.lora_a, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class FastSelfAttention(nn.Module):
    """Multi-head self-attention backed by PyTorch `scaled_dot_product_attention`."""

    def __init__(self, d: int, heads: int, lora_rank: int = 0) -> None:
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.out_proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)
        nn.init.zeros_(self.out_proj.bias)
        r = int(lora_rank)
        self.in_proj_lora = GatedLoRA(d, 3 * d, r) if r > 0 else None
        self.out_proj_lora = GatedLoRA(d, d, r) if r > 0 else None

    def forward(self, x: torch.Tensor, pad: torch.Tensor, macro_gate: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, d = x.shape
        qkv_lin = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        if self.in_proj_lora is not None and macro_gate is not None:
            qkv_lin = qkv_lin + macro_gate.to(qkv_lin.dtype)[:, None, None] * self.in_proj_lora(x)
        q, k, v = (
            qkv_lin
            .view(batch_size, seq_len, 3, self.h, self.dh)
            .permute(2, 0, 3, 1, 4)
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        flat = out.transpose(1, 2).reshape(batch_size, seq_len, d)
        res = self.out_proj(flat)
        if self.out_proj_lora is not None and macro_gate is not None:
            res = res + macro_gate.to(res.dtype)[:, None, None] * self.out_proj_lora(flat)
        return res


class FastEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer (`norm1` -> attn -> `norm2` -> ReLU MLP)."""

    def __init__(self, d: int, heads: int, lora_rank: int = 0) -> None:
        super().__init__()
        self.self_attn = FastSelfAttention(d, heads, lora_rank=lora_rank)
        self.linear1 = nn.Linear(d, 4 * d)
        self.linear2 = nn.Linear(4 * d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        r = int(lora_rank)
        self.lin1_lora = GatedLoRA(d, 4 * d, r) if r > 0 else None
        self.lin2_lora = GatedLoRA(4 * d, d, r) if r > 0 else None

    def forward(self, x: torch.Tensor, pad: torch.Tensor, macro_gate: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), pad, macro_gate=macro_gate)
        h2 = self.norm2(x)
        ff = self.linear1(h2)
        if self.lin1_lora is not None and macro_gate is not None:
            ff = ff + macro_gate.to(ff.dtype)[:, None, None] * self.lin1_lora(h2)
        act = F.relu(ff)
        out = self.linear2(act)
        if self.lin2_lora is not None and macro_gate is not None:
            out = out + macro_gate.to(out.dtype)[:, None, None] * self.lin2_lora(act)
        return x + out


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
        macro_gate: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mid_idx = max(0, len(self.layers) - 2)
        h_mid = x
        active_gate = macro_gate if (macro_gate is not None and bool(macro_gate.any())) else None
        for i, layer in enumerate(self.layers):
            x = layer(x, src_key_padding_mask, macro_gate=active_gate)
            if return_mid and i == mid_idx:
                h_mid = x
        return (x, h_mid) if return_mid else x
