"""Direct Factored 512-Arm Combat Set-Scorer (`Sel_h`, `Ret_h`, `arm_feats`).

Scores all enumerated `(Play + Discard)` card-subset arms simultaneously inside
`State::SelectingHand` using contextual card/joker embeddings from `Policy` and
zero-peeking Rust `ScoreEnv + KnownDeck` physics features (`COMBAT_ARM_F = 24`),
eliminating autoregressive 5-card permutation mismatch and `PLAY` vs `DISCARD`
myopia.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


MAX_COMBAT_ARMS = 512
COMBAT_ARM_F = 24


class DirectCombatSetScorer(nn.Module):
    """Factored bilinear/MLP scorer over enumerated `(Play + Discard)` combat arms."""

    def __init__(
        self,
        d_model: int = 512,
        arm_feat_dim: int = COMBAT_ARM_F,
        d_arm: int = 128,
        n_hand: int = 24,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.arm_feat_dim = int(arm_feat_dim)
        self.d_arm = int(d_arm)
        self.n_hand = int(n_hand)

        self.register_buffer(
            "bit_masks",
            (1 << torch.arange(self.n_hand, dtype=torch.int32)),
            persistent=False,
        )
        self.hand_proj = nn.Linear(self.d_model, self.d_arm)
        self.ctx_proj = nn.Linear(self.d_model, self.d_arm)
        self.joker_proj = nn.Linear(self.d_model, self.d_arm)
        self.set_ln = nn.LayerNorm(self.d_arm)
        self.ret_ln = nn.LayerNorm(self.d_arm)
        self.ctx_ln = nn.LayerNorm(self.d_arm)
        self.joker_ln = nn.LayerNorm(self.d_arm)

        self.feat_mlp = nn.Sequential(
            nn.Linear(self.arm_feat_dim, self.d_arm),
            nn.GELU(),
            nn.LayerNorm(self.d_arm),
        )
        self.head = nn.Sequential(
            nn.Linear(5 * self.d_arm, 2 * self.d_arm),
            nn.GELU(),
            nn.Linear(2 * self.d_arm, 1),
        )
        self.feat_prior = nn.Linear(self.arm_feat_dim, 1, bias=False)
        self.base_prior_scale = nn.Parameter(torch.tensor(1.0))
        # Distinct learned verb embeddings so PLAY vs DISCARD are never bit-identical
        # even though Policy.sel_vtok[0] == Policy.sel_vtok[1] == 0.
        self.play_verb_emb = nn.Parameter(torch.empty(self.d_arm))
        self.disc_verb_emb = nn.Parameter(torch.empty(self.d_arm))
        nn.init.normal_(self.play_verb_emb, std=0.02)
        nn.init.normal_(self.disc_verb_emb, std=0.02)

        # Start near neutral residual over base Play/Discard priors so initial policy
        # does not collapse before CombatVine / BC calibration.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.feat_prior.weight)

    def forward(
        self,
        hand_h: torch.Tensor,
        sel_h: torch.Tensor,
        joker_h: torch.Tensor,
        hand_present: torch.Tensor,
        joker_present: torch.Tensor,
        arm_masks: torch.Tensor,
        arm_is_disc: torch.Tensor,
        arm_feats: torch.Tensor,
        arm_valid: torch.Tensor,
        *,
        base_play_lp: torch.Tensor | None = None,
        base_disc_lp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scores `(B, K)` combat arms and masks invalid entries to `-1e9`.

        Args:
            hand_h: `(B, H, d)` contextual hand-card embeddings (`H <= n_hand`).
            sel_h: `(B, >=2, d)` contextual verb tokens (`0 = PLAY`, `1 = DISCARD`).
            joker_h: `(B, J, d)` contextual joker embeddings.
            hand_present: `(B, H)` binary/float indicator for live cards in hand.
            joker_present: `(B, J)` binary/float indicator for live jokers.
            arm_masks: `(B, K)` `int32` card bitmasks (`0..(1<<H)-1`).
            arm_is_disc: `(B, K)` bool indicator (`True = Discard`, `False = Play`).
            arm_feats: `(B, K, arm_feat_dim)` float features from Rust `ScoreEnv`.
            arm_valid: `(B, K)` bool mask of valid arms.
            base_play_lp: optional `(B,)` base log-prob of `PLAY`.
            base_disc_lp: optional `(B,)` base log-prob of `DISCARD`.
        """
        bsz, k_arms = arm_masks.shape
        h_dim = hand_h.shape[1]
        bits = self.bit_masks[:h_dim]
        sel_mask = ((arm_masks.to(torch.int32).unsqueeze(-1) & bits) != 0).to(hand_h.dtype)
        hp = hand_present[:, :h_dim].to(hand_h.dtype)
        ret_mask = (hp.unsqueeze(1) - sel_mask).clamp(min=0.0)

        w_sel = sel_mask / sel_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        w_ret = ret_mask / ret_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h_proj = self.hand_proj(hand_h)  # (B, H, d_arm)
        sel_emb = self.set_ln(torch.bmm(w_sel, h_proj))  # (B, K, d_arm)
        ret_emb = self.ret_ln(torch.bmm(w_ret, h_proj))  # (B, K, d_arm)

        play_tok = self.ctx_proj(sel_h[:, 0:1]) + self.play_verb_emb.to(hand_h.dtype).view(1, 1, -1)
        disc_tok = self.ctx_proj(sel_h[:, 1:2]) + self.disc_verb_emb.to(hand_h.dtype).view(1, 1, -1)
        ctx_emb = self.ctx_ln(
            torch.where(arm_is_disc.bool().unsqueeze(-1), disc_tok, play_tok).expand(bsz, k_arms, -1)
        )

        jp = joker_present.to(joker_h.dtype)
        j_weights = (jp / jp.sum(dim=1, keepdim=True).clamp(min=1.0)).unsqueeze(1)
        joker_mean = self.joker_ln(torch.bmm(j_weights, self.joker_proj(joker_h))).expand(bsz, k_arms, -1)

        feat_emb = self.feat_mlp(arm_feats.to(hand_h.dtype))
        joint = torch.cat([sel_emb, ret_emb, ctx_emb, joker_mean, feat_emb], dim=-1)
        logits = self.head(joint).squeeze(-1).float() + self.feat_prior(arm_feats.float()).squeeze(-1)

        if base_play_lp is not None and base_disc_lp is not None:
            prior = torch.where(
                arm_is_disc.bool(),
                base_disc_lp.float().unsqueeze(-1),
                base_play_lp.float().unsqueeze(-1),
            )
            logits = logits + self.base_prior_scale * prior.clamp(min=-20.0, max=0.0)

        return logits.masked_fill(~arm_valid.bool(), -1e9)


def joint_combat_log_probs(
    arm_logits: torch.Tensor,
    arm_valid: torch.Tensor,
    lp_a: torch.Tensor,
    mask: torch.Tensor,
    play_idxs: int | torch.Tensor,
    disc_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combines conditional `K`-arm log-probs with non-arm action log-probs (`USE_CONS_*`, `REORDER_JOKERS`).

    Sums probability mass over ALL play actions (`PLAY` + all 11 typed `PLAY_*` actions) and
    `DISCARD`, masking all of them out of `lp_other` so for rows with `has_arms == True`,
    `exp(lp_arms).sum(-1) + exp(lp_other).sum(-1) == 1.0`.
    """
    has_arms = arm_valid.bool().any(dim=-1)
    if isinstance(play_idxs, int):
        p_idx = torch.tensor([play_idxs], device=lp_a.device, dtype=torch.long)
    else:
        p_idx = play_idxs.to(device=lp_a.device, dtype=torch.long)
    # Safe finite log-sum-exp across ALL legal PLAY / PLAY_* actions and DISCARD.
    p_masked = lp_a.index_select(1, p_idx).masked_fill(~mask.index_select(1, p_idx), -1e9)
    play_lp = torch.logsumexp(p_masked, dim=-1)
    disc_lp = torch.where(mask[:, disc_idx], lp_a[:, disc_idx], torch.full_like(lp_a[:, disc_idx], -1e9))
    lp_combat_tot = torch.logaddexp(play_lp, disc_lp).unsqueeze(-1)

    safe_logits = arm_logits.masked_fill(~arm_valid.bool(), -1e9)
    lp_arms_cond = F.log_softmax(safe_logits, dim=-1).masked_fill(~arm_valid.bool(), -1e9)
    lp_arms = lp_combat_tot + lp_arms_cond

    other_mask = mask.clone()
    other_mask[:, p_idx] = False
    other_mask[:, disc_idx] = False
    lp_other = lp_a.masked_fill(~other_mask, -1e9)
    return lp_arms, lp_other, has_arms
