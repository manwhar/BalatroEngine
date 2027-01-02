"""Frozen anchor-policy KL regularizer for stable shaped -> `P(win)` transitions (Phase 3).

Keeps a frozen snapshot of the pre-transition Phase 2 policy and computes the unbiased
non-negative Schulman `k3` KL penalty (`exp(logp_ref - logp_cur) - 1 - (logp_ref - logp_cur)`)
over joint `(action, card_picks)` trajectories so annealing `reward_blind -> 0` does not cause
catastrophic policy drift while the `0/1` critic recalibrates.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from ..models.io import build_policy
from .config import RLConfig


class AnchorPolicy:
    """Frozen reference `Policy` used solely for forward KL regularization during PPO updates."""

    def __init__(
        self,
        weights_path: str | Path,
        groups,
        dev: torch.device,
        *,
        len_buckets: int = 4,
        multi_glob_tokens: bool | None = None,
        joker_filters: bool | None = None,
        joker_filter_direct: bool | None = None,
        rc_skip_gate: bool | None = None,
        luch_sell_gate: bool | None = None,
        compile_model: bool = False,
        compile_mode: str = "default",
    ) -> None:
        net = build_policy(
            groups,
            dev,
            weights=weights_path,
            len_buckets=len_buckets,
            multi_glob_tokens=multi_glob_tokens,
            joker_filters=joker_filters,
            joker_filter_direct=joker_filter_direct,
            rc_skip_gate=rc_skip_gate,
            luch_sell_gate=luch_sell_gate,
            compile_model=compile_model,
            compile_mode=compile_mode,
        )
        self.model = net.model
        self.pick_fn = net.pick_train or net.model.pick_cards
        self.model.eval()
        self.model.requires_grad_(False)

    @classmethod
    def from_model(cls, model) -> "AnchorPolicy":
        """Creates an independent frozen `AnchorPolicy` directly from an in-memory `Policy`."""
        obj = object.__new__(cls)
        rows_fn = getattr(model, "rows_fn", None)
        if rows_fn is not None:
            model.rows_fn = None
        try:
            obj.model = copy.deepcopy(model)
        finally:
            if rows_fn is not None:
                model.rows_fn = rows_fn
        obj.pick_fn = obj.model.pick_cards
        obj.model.eval()
        obj.model.requires_grad_(False)
        return obj

    def kl_penalty(
        self,
        xb: torch.Tensor,
        mb_mask: torch.Tensor,
        mb_actions: torch.Tensor,
        mb_specs: torch.Tensor,
        mb_picks: torch.Tensor,
        mb_pick_masks: torch.Tensor,
        cur_lp: torch.Tensor,
        *,
        amp: bool = False,
        pick_fn=None,
        row_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Returns `(k3_kl_mean_tensor, scalar_value)` measuring `KL(pi_cur || pi_anchor)`."""
        with torch.no_grad():
            ref_lp, _, _ = self.model.evaluate_actions(
                xb,
                mb_mask,
                mb_actions,
                mb_specs,
                mb_picks,
                mb_pick_masks,
                amp=amp,
                pick_fn=pick_fn or self.pick_fn,
                return_extras=False,
            )
        delta = (ref_lp.float() - cur_lp.float()).clamp(-3.0, 3.0)
        kl_vec = delta.exp() - 1.0 - delta
        if row_mask is not None:
            rm = row_mask.float()
            kl_mean = (kl_vec * rm).sum() / rm.sum().clamp(min=1.0)
        else:
            kl_mean = kl_vec.mean()
        return kl_mean, float(kl_mean.detach().item())

    @staticmethod
    def macro_state_mask(xb: torch.Tensor, sc_off: int = 0) -> torch.Tensor:
        """True on macro decision states (`BlindSelect`, `Shop`, `*_Pack`) where BU priors apply."""
        s = xb[:, sc_off : sc_off + 10]
        return (s[:, 0] > 0.5) | (s[:, 3] > 0.5) | (s[:, 4:9].max(dim=1).values > 0.5)

    def _forward_kl_on_idx(
        self,
        xb: torch.Tensor,
        mb_mask: torch.Tensor,
        cur_lp_all: torch.Tensor,
        idx: torch.Tensor,
        *,
        amp: bool = False,
    ) -> tuple[torch.Tensor, float]:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            ref_out = self.model(xb.index_select(0, idx), extra=True)
            ref_lp_all, _ = self.model.action_dist(ref_out[0], ref_out[3], mb_mask.index_select(0, idx))
        sub_mask = mb_mask.index_select(0, idx)
        cur_sub = cur_lp_all.index_select(0, idx).float().clamp(min=-30.0)
        ref_sub = ref_lp_all.float().clamp(min=-30.0)
        ref_p = torch.where(sub_mask, ref_sub.exp(), torch.zeros_like(ref_sub))
        kl_rows = torch.where(sub_mask & (ref_p > 1e-12), ref_p * (ref_sub - cur_sub), torch.zeros_like(ref_sub)).sum(dim=1)
        kl_mean = kl_rows.mean()
        return kl_mean, float(kl_mean.detach().item())

    def action_kl(
        self,
        xb: torch.Tensor,
        mb_mask: torch.Tensor,
        cur_lp_all: torch.Tensor,
        *,
        amp: bool = False,
        row_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Forward KL `KL(pi_anchor(.|s) || pi_theta(.|s))` over arbitrary legal decision states."""
        if row_mask is None:
            idx = torch.arange(xb.shape[0], device=xb.device, dtype=torch.long)
        else:
            idx = torch.nonzero(row_mask.bool(), as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            z = torch.zeros((), device=xb.device, dtype=torch.float32)
            return z, 0.0
        return self._forward_kl_on_idx(xb, mb_mask, cur_lp_all, idx, amp=amp)

    def macro_action_kl(
        self,
        xb: torch.Tensor,
        mb_mask: torch.Tensor,
        cur_lp_all: torch.Tensor,
        *,
        amp: bool = False,
        row_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Forward KL `KL(pi_BU(.|s) || pi_theta(.|s))` restricted to macro states (`Shop`/`Pack`/`BlindSelect`)."""
        sc_off = int(self.model.g["scalars"][0]) if "scalars" in getattr(self.model, "g", {}) else 0
        m_mac = self.macro_state_mask(xb, sc_off=sc_off)
        if row_mask is not None:
            m_mac = m_mac & row_mask.bool()
        if not bool(m_mac.any().item()):
            z = torch.zeros((), device=xb.device, dtype=torch.float32)
            return z, 0.0
        idx = torch.nonzero(m_mac, as_tuple=False).squeeze(1)
        return self._forward_kl_on_idx(xb, mb_mask, cur_lp_all, idx, amp=amp)

    @staticmethod
    def should_release(cfg: RLConfig, update: int) -> bool:
        """True once the anchor KL schedule has permanently annealed down to zero."""
        if cfg.anchor_kl_at(update) > 0.0:
            return False
        if cfg.anchor_kl_coef <= 0.0:
            return True
        return cfg.anchor_kl_anneal_updates > 0 and update >= cfg.anchor_kl_anneal_updates

    @staticmethod
    def should_release_bu(cfg: RLConfig, update: int) -> bool:
        """True once the Step B BU macro KL schedule has permanently annealed down to zero."""
        if not hasattr(cfg, "bu_kl_at"):
            return True
        if cfg.bu_kl_at(update) > 0.0:
            return False
        if float(getattr(cfg, "bu_kl_coef", 0.0)) <= 0.0 or not str(getattr(cfg, "bu_teacher_weights", "")):
            return True
        ann = int(getattr(cfg, "bu_kl_anneal_updates", 0))
        return ann > 0 and update >= ann
