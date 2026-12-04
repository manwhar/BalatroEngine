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
    ) -> None:
        net = build_policy(
            groups,
            dev,
            weights=weights_path,
            len_buckets=len_buckets,
            compile_model=False,
        )
        self.model = net.model
        self.pick_fn = net.pick_train or net.model.pick_cards
        self.model.eval()
        self.model.requires_grad_(False)

    @classmethod
    def from_model(cls, model) -> "AnchorPolicy":
        """Creates an independent frozen `AnchorPolicy` directly from an in-memory `Policy`."""
        obj = object.__new__(cls)
        obj.model = copy.deepcopy(model)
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
        delta = (ref_lp.float() - cur_lp.float()).clamp(-10.0, 10.0)
        kl_vec = delta.exp() - 1.0 - delta
        kl_mean = kl_vec.mean()
        return kl_mean, float(kl_mean.detach().item())

    @staticmethod
    def should_release(cfg: RLConfig, update: int) -> bool:
        """True once the anchor KL schedule has permanently annealed down to zero."""
        if cfg.anchor_kl_at(update) > 0.0:
            return False
        if cfg.anchor_kl_coef <= 0.0:
            return True
        return cfg.anchor_kl_anneal_updates > 0 and update >= cfg.anchor_kl_anneal_updates
