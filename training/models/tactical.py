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
PLAY_MASKS_FEATURES: int = 24
TACTICAL_SCALAR_FEATURES: int = 8
TACTICAL_CTX_FEATURES: int = TACTICAL_SCALAR_FEATURES + 24

SHOP_CAP_CTX_FEATURES: int = 16
ITEM_PREVIEW_FEATURES: int = 4
SHOP_PREVIEW_SLOTS: int = 8
VOUCHER_PREVIEW_SLOTS: int = 4
PACK_PREVIEW_SLOTS: int = 8
JOKER_PREVIEW_SLOTS: int = 20
CONS_PREVIEW_SLOTS: int = 10
TOTAL_ITEM_PREVIEW_SLOTS: int = (
    SHOP_PREVIEW_SLOTS + VOUCHER_PREVIEW_SLOTS + PACK_PREVIEW_SLOTS + JOKER_PREVIEW_SLOTS + CONS_PREVIEW_SLOTS
)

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


class RustMaskGate(nn.Module):
    """Differentiable binary gate deciding whether to execute Rust's candidate card mask directly."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        in_dim = 3 * self.d + PLAY_PREVIEW_FEATURES + TACTICAL_SCALAR_FEATURES
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.d),
            nn.GELU(),
            ZeroLinear(self.d, 1),
        )

    def forward(
        self,
        ro: torch.Tensor,
        verb_emb: torch.Tensor,
        mask_card_h: torch.Tensor,
        pp_row: torch.Tensor,
        tc_scalars: torch.Tensor,
        pm_ht: torch.Tensor,
    ) -> torch.Tensor:
        """Returns gate logits `(B,)` (`> 0` selects direct Rust-mask play execution)."""
        feats = torch.cat(
            [ro, verb_emb, mask_card_h, symlog(pp_row), symlog(tc_scalars)],
            dim=-1,
        )
        learned = self.net(feats).squeeze(-1)
        is_lethal = pp_row[:, 3] > 0.5
        is_five_card = (pm_ht <= 7) & (pm_ht != 4)
        prior = torch.where(is_lethal, 1.5, torch.where(is_five_card, 0.05, -0.05)).to(learned.dtype)
        return learned + prior


class ShopPreviewEncoder(nn.Module):
    """Encodes Rust Stage A shop/pack/blind capacity & item-delta previews with zero-init projections."""

    def __init__(self, d: int, actions: list[str]) -> None:
        super().__init__()
        self.d = int(d)
        glob_in = SHOP_CAP_CTX_FEATURES + TOTAL_ITEM_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES
        self.glob_proj = ZeroLinear(glob_in, 2 * self.d)

        self.joker_card_proj = ZeroLinear(ITEM_PREVIEW_FEATURES, self.d)
        self.cons_card_proj = ZeroLinear(ITEM_PREVIEW_FEATURES, self.d)
        self.shop_card_proj = ZeroLinear(ITEM_PREVIEW_FEATURES, self.d)
        self.voucher_card_proj = ZeroLinear(ITEM_PREVIEW_FEATURES, self.d)
        self.pack_card_proj = ZeroLinear(ITEM_PREVIEW_FEATURES, self.d)

        pair_in = ITEM_PREVIEW_FEATURES + SHOP_CAP_CTX_FEATURES
        self.buy_bias = ZeroLinear(pair_in, 1)
        self.buy_use_bias = ZeroLinear(pair_in, 1)
        self.redeem_bias = ZeroLinear(pair_in, 1)
        self.pack_bias = ZeroLinear(pair_in, 1)
        self.sell_joker_bias = ZeroLinear(pair_in, 1)
        self.use_cons_bias = ZeroLinear(pair_in, 1)
        self.sell_cons_bias = ZeroLinear(pair_in, 1)
        self.macro_shop_bias = ZeroLinear(SHOP_CAP_CTX_FEATURES, 4)
        self.shop_reorder_bias = ZeroLinear(SHOP_CAP_CTX_FEATURES, 1)

        self.register_buffer("buy_ids", torch.tensor([actions.index(f"BUY_{i}") for i in range(SHOP_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("buy_use_ids", torch.tensor([actions.index(f"BUY_USE_{i}") for i in range(SHOP_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("redeem_ids", torch.tensor([actions.index(f"REDEEM_{i}") for i in range(VOUCHER_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("pick_ids", torch.tensor([actions.index(f"PICK_{i}") for i in range(PACK_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("sell_joker_ids", torch.tensor([actions.index(f"SELL_JOKER_{i}") for i in range(JOKER_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("use_cons_ids", torch.tensor([actions.index(f"USE_CONS_{i}") for i in range(CONS_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("sell_cons_ids", torch.tensor([actions.index(f"SELL_CONS_{i}") for i in range(CONS_PREVIEW_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer(
            "macro_shop_ids",
            torch.tensor([actions.index(n) for n in ("SELECT_BLIND", "SKIP_BLIND", "END_SHOP", "REROLL")], dtype=torch.long),
            persistent=False,
        )
        self.reorder_action_id = actions.index("REORDER_JOKERS")

    def global_features(
        self,
        shop_cap_ctx: torch.Tensor,
        shop_pv: torch.Tensor,
        vouch_pv: torch.Tensor,
        pack_pv: torch.Tensor,
        joker_pv: torch.Tensor,
        cons_pv: torch.Tensor,
    ) -> torch.Tensor:
        """Projects shop capacity and flattened item previews into `glob` hidden space `(B, 2*d)`."""
        bsz = shop_cap_ctx.shape[0]
        has_pv = (shop_cap_ctx[:, 0:1] > 0.5).to(shop_cap_ctx.dtype)
        feats = torch.cat(
            [
                symlog(shop_cap_ctx),
                symlog(shop_pv.reshape(bsz, SHOP_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES)),
                symlog(vouch_pv.reshape(bsz, VOUCHER_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES)),
                symlog(pack_pv.reshape(bsz, PACK_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES)),
                symlog(joker_pv.reshape(bsz, JOKER_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES)),
                symlog(cons_pv.reshape(bsz, CONS_PREVIEW_SLOTS * ITEM_PREVIEW_FEATURES)),
            ],
            dim=1,
        )
        return self.glob_proj(feats) * has_pv

    @staticmethod
    def _masked_slot_proj(proj: nn.Module, pv: torch.Tensor) -> torch.Tensor:
        mark = (pv[..., 3:4] > 0.5).to(pv.dtype)
        return proj(symlog(pv)) * mark

    def card_token_biases(
        self,
        shop_pv: torch.Tensor,
        vouch_pv: torch.Tensor,
        pack_pv: torch.Tensor,
        joker_pv: torch.Tensor,
        cons_pv: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `(B, 78, d)` residual biases aligned with `CARD_GROUPS`."""
        bsz, dev, dt = shop_pv.shape[0], shop_pv.device, shop_pv.dtype
        z_hand = torch.zeros((bsz, 24, self.d), device=dev, dtype=dt)
        z_boost = torch.zeros((bsz, 4, self.d), device=dev, dtype=dt)
        return torch.cat(
            [
                z_hand,
                self._masked_slot_proj(self.joker_card_proj, joker_pv),
                self._masked_slot_proj(self.cons_card_proj, cons_pv),
                self._masked_slot_proj(self.shop_card_proj, shop_pv),
                self._masked_slot_proj(self.voucher_card_proj, vouch_pv),
                z_boost,
                self._masked_slot_proj(self.pack_card_proj, pack_pv),
            ],
            dim=1,
        )

    @staticmethod
    def _slot_bias(head: nn.Module, pv: torch.Tensor, sc_sym: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        sc_exp = sc_sym[:, None, :].expand(-1, pv.shape[1], -1)
        inp = torch.cat([symlog(pv), sc_exp], dim=-1)
        mark = (pv[..., 3] > 0.5).to(dtype)
        return head(inp).squeeze(-1).to(dtype) * mark

    def apply_action_bias(
        self,
        logits: torch.Tensor,
        shop_cap_ctx: torch.Tensor,
        shop_pv: torch.Tensor,
        vouch_pv: torch.Tensor,
        pack_pv: torch.Tensor,
        joker_pv: torch.Tensor,
        cons_pv: torch.Tensor,
    ) -> torch.Tensor:
        """Adds learned capacity/item-delta biases onto shop, blind-select, pack, and sell/use logits."""
        has_pv = (shop_cap_ctx[:, 0:1] > 0.5).to(logits.dtype)
        sc_sym = symlog(shop_cap_ctx)
        dt = logits.dtype

        out = logits.clone()
        out[:, self.buy_ids] = out[:, self.buy_ids] + self._slot_bias(self.buy_bias, shop_pv, sc_sym, dt)
        out[:, self.buy_use_ids] = out[:, self.buy_use_ids] + self._slot_bias(self.buy_use_bias, shop_pv, sc_sym, dt)
        out[:, self.redeem_ids] = out[:, self.redeem_ids] + self._slot_bias(self.redeem_bias, vouch_pv, sc_sym, dt)
        out[:, self.pick_ids] = out[:, self.pick_ids] + self._slot_bias(self.pack_bias, pack_pv, sc_sym, dt)
        out[:, self.sell_joker_ids] = out[:, self.sell_joker_ids] + self._slot_bias(self.sell_joker_bias, joker_pv, sc_sym, dt)
        out[:, self.use_cons_ids] = out[:, self.use_cons_ids] + self._slot_bias(self.use_cons_bias, cons_pv, sc_sym, dt)
        out[:, self.sell_cons_ids] = out[:, self.sell_cons_ids] + self._slot_bias(self.sell_cons_bias, cons_pv, sc_sym, dt)
        out[:, self.macro_shop_ids] = out[:, self.macro_shop_ids] + self.macro_shop_bias(sc_sym).to(dt) * has_pv
        out[:, self.reorder_action_id] = out[:, self.reorder_action_id] + self.shop_reorder_bias(sc_sym).squeeze(-1).to(dt) * has_pv[:, 0]
        return out


SHOP_ECON_CTX_FEATURES = 16
SHOP_ECON_ITEM_SLOTS = 8
SHOP_ECON_ITEM_FEATURES = 6
BOOSTER_ECON_SLOTS = 4
BOOSTER_ECON_FEATURES = 6
JOKER_ECON_SLOTS = 20
JOKER_ECON_FEATURES = 4

DISCARD_CTX_FEATURES: int = 16
DISCARD_CARD_FEATURES: int = 4
RUN_HISTORY_FEATURES: int = 32


class ShopEconEncoder(nn.Module):
    """Encodes Phase E1 shop interest-break, booster, and rental/perishable consequences via ZeroLinear."""

    def __init__(self, d: int, actions: list[str]) -> None:
        super().__init__()
        self.d = int(d)
        glob_in = (
            SHOP_ECON_CTX_FEATURES
            + SHOP_ECON_ITEM_SLOTS * SHOP_ECON_ITEM_FEATURES
            + BOOSTER_ECON_SLOTS * BOOSTER_ECON_FEATURES
            + JOKER_ECON_SLOTS * JOKER_ECON_FEATURES
        )
        self.glob_proj = ZeroLinear(glob_in, 2 * self.d)
        self.shop_card_proj = ZeroLinear(SHOP_ECON_ITEM_FEATURES, self.d)
        self.booster_card_proj = ZeroLinear(BOOSTER_ECON_FEATURES, self.d)
        self.joker_card_proj = ZeroLinear(JOKER_ECON_FEATURES, self.d)

        self.buy_bias = ZeroLinear(SHOP_ECON_ITEM_FEATURES + SHOP_ECON_CTX_FEATURES, 1)
        self.buy_use_bias = ZeroLinear(SHOP_ECON_ITEM_FEATURES + SHOP_ECON_CTX_FEATURES, 1)
        self.open_bias = ZeroLinear(BOOSTER_ECON_FEATURES + SHOP_ECON_CTX_FEATURES, 1)
        self.sell_joker_bias = ZeroLinear(JOKER_ECON_FEATURES + SHOP_ECON_CTX_FEATURES, 1)
        self.macro_econ_bias = ZeroLinear(SHOP_ECON_CTX_FEATURES, 2)

        self.register_buffer("buy_ids", torch.tensor([actions.index(f"BUY_{i}") for i in range(SHOP_ECON_ITEM_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("buy_use_ids", torch.tensor([actions.index(f"BUY_USE_{i}") for i in range(SHOP_ECON_ITEM_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("open_ids", torch.tensor([actions.index(f"OPEN_{i}") for i in range(BOOSTER_ECON_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("sell_joker_ids", torch.tensor([actions.index(f"SELL_JOKER_{i}") for i in range(JOKER_ECON_SLOTS)], dtype=torch.long), persistent=False)
        self.register_buffer("macro_econ_ids", torch.tensor([actions.index("END_SHOP"), actions.index("REROLL")], dtype=torch.long), persistent=False)

    def global_features(
        self,
        econ_ctx: torch.Tensor,
        shop_econ: torch.Tensor,
        boost_econ: torch.Tensor,
        joker_econ: torch.Tensor,
    ) -> torch.Tensor:
        bsz = econ_ctx.shape[0]
        active = (econ_ctx[:, 0:1] > 0.5).to(econ_ctx.dtype)
        feats = torch.cat(
            [
                econ_ctx,
                shop_econ.reshape(bsz, SHOP_ECON_ITEM_SLOTS * SHOP_ECON_ITEM_FEATURES),
                boost_econ.reshape(bsz, BOOSTER_ECON_SLOTS * BOOSTER_ECON_FEATURES),
                joker_econ.reshape(bsz, JOKER_ECON_SLOTS * JOKER_ECON_FEATURES),
            ],
            dim=1,
        )
        return self.glob_proj(feats) * active

    @staticmethod
    def _masked_proj(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
        present = (x[..., 0:1] > 0.5).to(x.dtype)
        return proj(x) * present

    def card_token_biases(
        self,
        shop_econ: torch.Tensor,
        boost_econ: torch.Tensor,
        joker_econ: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `(B, 78, d)` residual biases aligned with `CARD_GROUPS`."""
        bsz, dev, dt = shop_econ.shape[0], shop_econ.device, shop_econ.dtype
        z_hand = torch.zeros((bsz, 24, self.d), device=dev, dtype=dt)
        z_cons = torch.zeros((bsz, 10, self.d), device=dev, dtype=dt)
        z_vouch = torch.zeros((bsz, 4, self.d), device=dev, dtype=dt)
        z_pack = torch.zeros((bsz, 8, self.d), device=dev, dtype=dt)
        return torch.cat(
            [
                z_hand,
                self._masked_proj(self.joker_card_proj, joker_econ),
                z_cons,
                self._masked_proj(self.shop_card_proj, shop_econ),
                z_vouch,
                self._masked_proj(self.booster_card_proj, boost_econ),
                z_pack,
            ],
            dim=1,
        )

    @staticmethod
    def _slot_bias(head: nn.Module, item: torch.Tensor, ctx: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        inp = torch.cat([item, ctx[:, None, :].expand(-1, item.shape[1], -1)], dim=-1)
        present = (item[..., 0] > 0.5).to(dtype)
        return head(inp).squeeze(-1).to(dtype) * present

    def apply_action_bias(
        self,
        logits: torch.Tensor,
        econ_ctx: torch.Tensor,
        shop_econ: torch.Tensor,
        boost_econ: torch.Tensor,
        joker_econ: torch.Tensor,
    ) -> torch.Tensor:
        active = (econ_ctx[:, 0:1] > 0.5).to(logits.dtype)
        dt = logits.dtype
        out = logits.clone()
        out[:, self.buy_ids] = out[:, self.buy_ids] + self._slot_bias(self.buy_bias, shop_econ, econ_ctx, dt)
        out[:, self.buy_use_ids] = out[:, self.buy_use_ids] + self._slot_bias(self.buy_use_bias, shop_econ, econ_ctx, dt)
        out[:, self.open_ids] = out[:, self.open_ids] + self._slot_bias(self.open_bias, boost_econ, econ_ctx, dt)
        out[:, self.sell_joker_ids] = out[:, self.sell_joker_ids] + self._slot_bias(self.sell_joker_bias, joker_econ, econ_ctx, dt)
        out[:, self.macro_econ_ids] = out[:, self.macro_econ_ids] + self.macro_econ_bias(econ_ctx).to(dt) * active
        return out


class DiscardEncoder(nn.Module):
    """Encodes Tier 2A Rust hypergeometric discard draw-odds and per-card discard utility."""

    def __init__(self, d: int, actions: list[str]) -> None:
        super().__init__()
        self.d = int(d)
        self.glob_proj = ZeroLinear(DISCARD_CTX_FEATURES, 2 * self.d)
        self.hand_card_proj = ZeroLinear(DISCARD_CARD_FEATURES, self.d)
        self.discard_bias = ZeroLinear(DISCARD_CTX_FEATURES, 1)
        self.discard_action_id = actions.index("DISCARD")

    def global_features(self, disc_ctx: torch.Tensor) -> torch.Tensor:
        has_pv = (disc_ctx[:, 0:1] > 0.5).to(disc_ctx.dtype)
        return self.glob_proj(symlog(disc_ctx)) * has_pv

    def hand_token_bias(self, disc_ctx: torch.Tensor, disc_cards: torch.Tensor) -> torch.Tensor:
        has_pv = (disc_ctx[:, 0:1] > 0.5).to(disc_cards.dtype).unsqueeze(-1)
        return self.hand_card_proj(disc_cards) * has_pv

    def apply_action_bias(self, logits: torch.Tensor, disc_ctx: torch.Tensor) -> torch.Tensor:
        has_pv = (disc_ctx[:, 0:1] > 0.5).to(logits.dtype)
        bias = self.discard_bias(symlog(disc_ctx)).to(logits.dtype) * has_pv
        out = logits.clone()
        out[:, self.discard_action_id] = out[:, self.discard_action_id] + bias.squeeze(-1)
        return out
