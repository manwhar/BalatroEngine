"""Neuro-symbolic Tactical Encoder module for Phase 2 (`play_preview` + `tactical_ctx`).

Provides zero-initialized linear projections that inject deterministic Rust tactical
scoring previews (`12 x 8` per-hand-type table and `32`-dim tactical context + best-play
card mask) into three points of `Policy` without disturbing pretrained checkpoint logits:
1. Global readout stem (`glob_proj`) alongside `round_ctx`, `deck_stats`, and `macro_ctx`.
2. Hand card token embeddings (`hand_card_proj`) marking the Rust oracle's recommended cards.
3. Direct per-action logit biases (`play_bias` on the 12 `PLAY_*` actions and `reorder_bias`
   on `REORDER_JOKERS`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import ZeroLinear, symlog

N_HAND_TYPES: int = 12
PLAY_PREVIEW_FEATURES: int = 8
TACTICAL_SCALAR_FEATURES: int = 8
TACTICAL_CTX_FEATURES: int = TACTICAL_SCALAR_FEATURES + 24

# Exact HandType::ALL ordering (0..10 declared hands, 11 = unconstrained PLAY / High Card)
PLAY_HAND_ACTION_NAMES: tuple[str, ...] = (
    "PLAY_FLUSH_FIVE",
    "PLAY_FLUSH_HOUSE",
    "PLAY_FIVE_OF_A_KIND",
    "PLAY_STRAIGHT_FLUSH",
    "PLAY_FOUR_OF_A_KIND",
    "PLAY_FULL_HOUSE",
    "PLAY_FLUSH",
    "PLAY_STRAIGHT",
    "PLAY_THREE_OF_A_KIND",
    "PLAY_TWO_PAIR",
    "PLAY_PAIR",
    "PLAY",
)


class TacticalEncoder(nn.Module):
    """Encodes Rust tactical previews and emits step-0 zero-preserving action/token biases."""

    def __init__(self, d: int, actions: list[str]) -> None:
        super().__init__()
        self.d = int(d)
        self.glob_proj = ZeroLinear(
            N_HAND_TYPES * PLAY_PREVIEW_FEATURES + TACTICAL_SCALAR_FEATURES, 2 * self.d
        )
        self.play_bias = ZeroLinear(PLAY_PREVIEW_FEATURES, 1)
        self.reorder_bias = ZeroLinear(4, 1)
        self.hand_card_proj = ZeroLinear(1, self.d)

        play_ids = [actions.index(name) for name in PLAY_HAND_ACTION_NAMES]
        self.register_buffer("play_action_ids", torch.tensor(play_ids, dtype=torch.long), persistent=False)
        self.reorder_action_id = actions.index("REORDER_JOKERS")

    def global_features(self, play_preview: torch.Tensor, tactical_ctx: torch.Tensor) -> torch.Tensor:
        """Projects `symlog([play_preview.flat, tactical_ctx[:8]])` into `glob` hidden space `(B, 2*d)`."""
        bsz = play_preview.shape[0]
        feats = torch.cat(
            [
                symlog(play_preview.reshape(bsz, N_HAND_TYPES * PLAY_PREVIEW_FEATURES)),
                symlog(tactical_ctx[:, :TACTICAL_SCALAR_FEATURES]),
            ],
            dim=1,
        )
        return self.glob_proj(feats)

    def hand_token_bias(self, tactical_ctx: torch.Tensor) -> torch.Tensor:
        """Projects `best_play_card_mask` (`tactical_ctx[:, 8:32]`) to `(B, 24, d)` token biases."""
        mask_bits = tactical_ctx[:, TACTICAL_SCALAR_FEATURES:TACTICAL_CTX_FEATURES]
        return self.hand_card_proj(mask_bits.unsqueeze(-1))

    def apply_action_bias(
        self,
        logits: torch.Tensor,
        play_preview: torch.Tensor,
        tactical_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Adds learned tactical score/lethal/reorder biases onto the 12 PLAY* and REORDER logits."""
        p_bias = self.play_bias(symlog(play_preview)).squeeze(-1).to(logits.dtype)
        # Reorder signal: [unlocks_lethal, reorder_gain_log, utility_conflict, any_guaranteed_lethal]
        r_feats = torch.stack(
            [tactical_ctx[:, 3], tactical_ctx[:, 4], tactical_ctx[:, 5], tactical_ctx[:, 0]],
            dim=-1,
        )
        r_bias = self.reorder_bias(symlog(r_feats)).squeeze(-1).to(logits.dtype)

        out = logits.clone()
        out[:, self.play_action_ids] = out[:, self.play_action_ids] + p_bias
        out[:, self.reorder_action_id] = out[:, self.reorder_action_id] + r_bias
        return out
