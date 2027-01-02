"""Optimizers (`BatchedMuon` + fused `Adam`, or `AdamW` alone).

Credits: Ported from `namecallfilter/antezero` (`agent/src/antezero_agent/algorithms/optim.py`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .speed import BatchedMuon


class Optimizers:
    """Wraps multiple PyTorch optimizers so the training loop treats them as one."""

    def __init__(self, *opts: torch.optim.Optimizer) -> None:
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self) -> None:
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, state_list) -> None:
        for o, s in zip(self.opts, state_list):
            o.load_state_dict(s)


def muon_params(model: nn.Module, *, embed_adam: bool = True, emb_params=()):
    """Selects 2D hidden transformer weight matrices suitable for Muon orthogonalized updates."""
    emb_ids = {id(q) for q in emb_params}
    table_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    heads = ("verb_head.", "glob_head.", "v.", "v_dist.", "aux.", "rust_mask.", "shop_preview.", "shop_econ.", "center_enc.", "rc_skip_gate.", "luch_sell_gate.", "jf_joker_bias.", "jmove_gate.")
    return [
        p
        for n, p in model.named_parameters()
        if p.requires_grad
        and p.ndim == 2
        and not n.startswith(heads)
        and "emb" not in n
        and id(p) not in emb_ids
        and not (embed_adam and id(p) in table_ids)
    ]


def build_optimizer(
    model: nn.Module,
    *,
    optimizer: str = "muon",
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    muon_wd: float = 0.05,
    embed_adam: bool = True,
    fast_opt: bool = True,
    dev: torch.device | str = "cuda",
    emb_params=(),
    shop_preview_lr_mult: float = 1.0,
) -> tuple[Optimizers, set[int]]:
    """Builds `BatchedMuon + fused Adam` (default for `az_run95`) or `Adam`/`AdamW`."""
    device = torch.device(dev)
    all_emb_ids = (
        {id(q) for q in emb_params if q.requires_grad}
        | {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding) and m.weight.requires_grad}
        | {
            id(p)
            for n, p in model.named_parameters()
            if p.requires_grad and n.endswith("role_mat")
        }
    )
    fast = {"fused": True} if fast_opt and device.type == "cuda" else {"foreach": True} if fast_opt else {}

    trainable = [p for p in model.parameters() if p.requires_grad]
    hidden = muon_params(model, embed_adam=embed_adam, emb_params=emb_params) if optimizer == "muon" else []
    h_ids = {id(p) for p in hidden}

    shop_pv_list = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and n.startswith(("shop_preview.", "shop_econ.")) and id(p) not in all_emb_ids and id(p) not in h_ids
    ]
    sp_ids = {id(p) for p in shop_pv_list}

    rest = [p for p in trainable if id(p) not in all_emb_ids and id(p) not in h_ids and id(p) not in sp_ids]
    groups: list[dict] = []
    if rest:
        groups.append({"params": rest, "lr": lr})
    if shop_pv_list:
        groups.append({"params": shop_pv_list, "lr": lr * float(shop_preview_lr_mult), "lr_mult": float(shop_preview_lr_mult)})
    seen_emb: set[int] = set()
    emb_list: list[torch.nn.Parameter] = []
    for p in trainable:
        if id(p) in all_emb_ids and id(p) not in seen_emb:
            seen_emb.add(id(p))
            emb_list.append(p)

    if optimizer == "adamw":
        adam = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, eps=1e-5, **fast)
        if emb_list:
            emb_opt = torch.optim.Adam(emb_list, lr=lr, weight_decay=0.0, eps=1e-8, **fast)
            return Optimizers(adam, emb_opt), all_emb_ids
        return Optimizers(adam), all_emb_ids

    adam = torch.optim.Adam(groups, lr=lr, weight_decay=weight_decay, eps=1e-5, **fast)
    opts_out: list[torch.optim.Optimizer] = []
    if hidden:
        muon_cls = BatchedMuon if fast_opt else torch.optim.Muon
        muon = muon_cls(hidden, lr=lr, weight_decay=muon_wd, adjust_lr_fn="match_rms_adamw")
        opts_out.append(muon)
    if groups:
        opts_out.append(adam)
    if emb_list:
        opts_out.append(torch.optim.Adam(emb_list, lr=lr, weight_decay=0.0, eps=1e-8, **fast))
    return Optimizers(*opts_out), all_emb_ids
