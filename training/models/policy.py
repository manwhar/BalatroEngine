"""AnteZero `az_run95` Entity Transformer policy + factored action & pointer heads.

Credits: Ported from `namecallfilter/antezero` (`agent/src/antezero_agent/models/policy.py`,
commit `4f964ec` / `487f025`), preserving exact layer names, initialization order,
`action_dist` two-level joker-move gating, sequential card-pick pointer, and `len_buckets`
dynamic length packing, with added `act_greedy` and `bc_loss` helpers for Behavior Cloning.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim.env import ACTIONS, IDS, PLAY_HAND_ACTIONS, SEL_FEATURES, SEL_VERBS
from . import hand_select as HS
from . import speed as SP
from .combat_scorer import COMBAT_ARM_F, DirectCombatSetScorer, joint_combat_log_probs
from .critic import AuxiliaryHeads, CrossFittedCriticEnsemble, HLGaussValueHead, make_hl_gauss_head
from .entity_encoder import RoleMatEntityEncoder
from .layers import FastEncoder, FastEncoderLayer, GatedLoRA, ZeroLinear, pad_inputs, symlog
from .tactical import (
    RUN_HISTORY_FEATURES,
    DiscardEncoder,
    RustMaskGate,
    ShopEconEncoder,
    ShopPreviewEncoder,
    TacticalEncoder,
)

CARD_GROUPS = ["hand", "jokers", "consumables", "shop", "vouchers", "boosters", "pack"]
MAX_HAND = 24
CENTER = IDS["center"]
HAND_CENTERS = {
    k: CENTER[k] + 1
    for k in ("m_wild", "m_stone", "j_four_fingers", "j_shortcut", "j_smeared")
}
PLANET_HANDS = {
    "c_eris": 0, "c_ceres": 1, "c_planet_x": 2, "c_neptune": 3,
    "c_mars": 4, "c_earth": 5, "c_jupiter": 6, "c_saturn": 7,
    "c_venus": 8, "c_uranus": 9, "c_mercury": 10, "c_pluto": 11,
}
C_BASE = CENTER["c_base"] + 1
N_CENTER, N_BLIND, N_TAG = 300, 31, 25
_HAND_TABLES: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _sample_categorical_lp(lp: torch.Tensor) -> torch.Tensor:
    """Exact sync-free categorical sample from log-probs (zero GPU->CPU syncs, compile-friendly)."""
    u = torch.empty_like(lp, dtype=torch.float32).exponential_().clamp_min_(1e-12)
    return (lp.float() - u.log()).argmax(dim=-1)


def _hand_tables(dev: torch.device):
    """Per-device LUT evaluating formed poker hand from picked cards in real time."""
    t = _HAND_TABLES.get(dev)
    if t is not None:
        return t
    bits = torch.arange(8192)
    pres = torch.zeros((8192, 15), dtype=torch.bool)
    for r in range(2, 15):
        pres[:, r] = ((bits >> (r - 2)) & 1).bool()
    pres[:, 1] = pres[:, 14]
    straight_lut = torch.zeros((4, 8192), dtype=torch.long)
    for ff in (0, 1):
        need = 4 if ff else 5
        for sc in (0, 1):
            prev1 = prev2 = best = torch.zeros(8192, dtype=torch.long)
            for r in range(1, 15):
                c = pres[:, r].long() * (
                    1 + torch.maximum(prev1, prev2 if sc else torch.zeros_like(prev1))
                )
                prev2, prev1 = prev1, c
                best = torch.maximum(best, c)
            straight_lut[ff * 2 + sc] = (best >= need).long()

    hand_lut = torch.full((2, 6, 6, 2, 2), 12, dtype=torch.long)
    for n_pos in (0, 1):
        for m1 in range(6):
            for m2 in range(6):
                for st in (0, 1):
                    for fl in (0, 1):
                        h = 11 if n_pos else 12
                        for cond, k in (
                            (m1 >= 2, 10),
                            ((m1 == 2) & (m2 == 2), 9),
                            (m1 >= 3, 8),
                            (st == 1, 7),
                            (fl == 1, 6),
                            ((m1 == 3) & (m2 == 2), 5),
                            (m1 >= 4, 4),
                            ((st == 1) & (fl == 1), 3),
                            (m1 == 5, 2),
                            ((m1 == 3) & (m2 == 2) & (fl == 1), 1),
                            ((m1 == 5) & (fl == 1), 0),
                        ):
                            if cond:
                                h = k
                        hand_lut[n_pos, m1, m2, st, fl] = h
    rank_bit = torch.zeros(16, dtype=torch.long)
    for r in range(2, 15):
        rank_bit[r] = 1 << (r - 2)
    t = (straight_lut.to(dev), hand_lut.to(dev), rank_bit.to(dev))
    _HAND_TABLES[dev] = t
    return t


VERBS = [
    ("BUY_USE_", "shop"),
    ("BUY_", "shop"),
    ("REDEEM_", "vouchers"),
    ("OPEN_", "boosters"),
    ("PICK_", "pack"),
    ("SELL_JOKER_", "jokers"),
    ("SELL_CONS_", "consumables"),
    ("USE_CONS_", "consumables"),
    ("JOKER_RIGHT_", "jokers"),
    ("JOKER_FRONT_", "jokers"),
    ("JOKER_BACK_", "jokers"),
]
JOKER_MOVES = ("JOKER_RIGHT_", "JOKER_FRONT_", "JOKER_BACK_")


def action_table(actions: list[str] = ACTIONS):
    """Maps every action id to `(verb_idx_or_-1, slot_or_glob_idx, global_action_names)`."""
    verb, slot, glob = [], [], []
    for a in actions:
        for v, (p, _g) in enumerate(VERBS):
            if a.startswith(p) and a[len(p) :].isdigit():
                verb.append(v)
                slot.append(int(a[len(p) :]))
                break
        else:
            verb.append(-1)
            slot.append(len(glob))
            glob.append(a)
    return verb, slot, glob


class Policy(nn.Module):
    """Entity Transformer policy + value network with sequential card-pick pointer head."""

    def __init__(
        self,
        groups,
        d: int = 384,
        layers: int = 8,
        heads: int = 12,
        deck_emb: bool = True,
        critic_type: str = "scalar",
        aux_heads: bool = False,
        aux_version: int = 1,
        critic_folds: int = 0,
        multi_glob_tokens: bool = False,
        deck_seal_tokens: bool = False,
        macro_lora_rank: int = 0,
        combat_arm_dim: int = 0,
        emb_fix: bool = False,
        ent_enc: str = "id",
        joker_filters: bool = False,
        joker_filter_direct: bool = False,
        rc_skip_gate: bool = False,
        luch_sell_gate: bool = False,
    ):
        super().__init__()
        self.d = d
        self.n_heads = int(heads)
        self.critic_type = str(critic_type)
        self.has_aux_heads = bool(aux_heads)
        self.aux_version = int(aux_version)
        self.n_critic_folds = int(critic_folds) if int(critic_folds) >= 2 else 0
        self.multi_glob_tokens = bool(multi_glob_tokens)
        self.deck_seal_tokens = bool(deck_seal_tokens)
        self.macro_lora_rank = max(0, int(macro_lora_rank))
        self.combat_arm_dim = max(0, int(combat_arm_dim))
        self.emb_fix = bool(emb_fix)
        self.ent_enc = str(ent_enc or "id")
        self.joker_filters = bool(joker_filters)
        self.joker_filter_direct = bool(joker_filter_direct and self.joker_filters)
        self.rc_skip_gate_enabled = bool(rc_skip_gate)
        self.luch_sell_gate_enabled = bool(luch_sell_gate)
        if self.ent_enc not in ("id", "rolemat"):
            raise ValueError(f"Unknown ent_enc: {self.ent_enc!r} (expected 'id' or 'rolemat')")
        self.prefix_tokens = (7 if self.multi_glob_tokens else 4) + (4 if self.deck_seal_tokens else 0)
        self.actions, self.sel_verbs = ACTIONS, SEL_VERBS
        self.play_action_id = self.actions.index("PLAY")
        self.disc_action_id = self.actions.index("DISCARD")
        play_all_ids = [self.play_action_id] + [self.actions.index(n) for n in PLAY_HAND_ACTIONS]
        self.register_buffer("play_action_ids", torch.tensor(play_all_ids, dtype=torch.long), persistent=False)
        self.deck_emb = nn.Embedding(20, d) if deck_emb else None
        self.stake_emb = nn.Embedding(10, d) if deck_emb else None
        self.g = {name: (off, r, c) for name, off, r, c in groups}
        self.n_sel = len(SEL_FEATURES)
        self.len_buckets, self.len_round = 1, 1
        self.rows_fn = None

        if self.ent_enc == "rolemat":
            self.center = None
            self.center_enc: RoleMatEntityEncoder | None = RoleMatEntityEncoder(d, n_center=N_CENTER)
        else:
            self.center = nn.Embedding(N_CENTER + 1, d)
            self.center_enc = None
        self.rank = nn.Embedding(16, d)
        self.suit = nn.Embedding(6, d)
        self.edition = nn.Embedding(6, d)
        self.seal = nn.Embedding(6, d)
        self.cf = self.g["hand"][2]
        self.n_num = self.cf - 6
        self.num = nn.Linear(14, d)
        pad_inputs(self.num, self.n_num)
        self.group = nn.Embedding(len(CARD_GROUPS) + 4, d)
        self.slot = nn.Embedding(24, d)

        n_glob = (
            self.g["scalars"][2]
            + self.g["hand_levels"][1] * self.g["hand_levels"][2]
            + self.g["counts"][2]
            + self.n_sel
        )
        self.glob = nn.Sequential(nn.Linear(n_glob, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        if self.multi_glob_tokens:
            self.glob_split_heads = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Linear(2 * d, d)) for _ in range(4)])
        else:
            self.glob_split_heads = None
        if self.deck_seal_tokens:
            self.seal_tok_proj = nn.Linear(2, d)
            self.seal_tok_emb = nn.Embedding(4, d)
            nn.init.normal_(self.seal_tok_emb.weight, std=0.02)
        else:
            self.seal_tok_proj = None
            self.seal_tok_emb = None
        self.blind = nn.Embedding(N_BLIND + 1, d)
        self.boss = nn.Embedding(N_BLIND + 1, d)
        self.tag = nn.Embedding(N_TAG + 1, d)
        self.big_tag_delta = nn.Embedding(N_TAG + 1, d)
        nn.init.zeros_(self.big_tag_delta.weight)
        self.tag_hand_emb = nn.Embedding(13, d)
        nn.init.zeros_(self.tag_hand_emb.weight)
        n_hist = 16 * 6 + N_CENTER + 1 + 6 + 6 + 2
        self.deck = nn.Sequential(nn.Linear(n_hist, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.readout = nn.Parameter(torch.zeros(d))
        self.enc = FastEncoder(FastEncoderLayer(d, heads, lora_rank=self.macro_lora_rank), layers)
        self.norm = nn.LayerNorm(d)

        verb, slot, glob = action_table(self.actions)
        self.register_buffer("verb", torch.tensor(verb), persistent=False)
        self.register_buffer("aslot", torch.tensor(slot), persistent=False)
        self.n_glob_act = len(glob)
        self.verb_head = nn.Linear(d, len(VERBS))
        self.glob_head = nn.Linear(d, self.n_glob_act)
        self.verb_lora = GatedLoRA(d, len(VERBS), self.macro_lora_rank) if self.macro_lora_rank > 0 else None
        self.glob_act_lora = GatedLoRA(d, self.n_glob_act, self.macro_lora_rank) if self.macro_lora_rank > 0 else None
        if self.critic_type in ("hl_gauss", "hl_gauss_pwin"):
            self.v = None
            self.v_dist: HLGaussValueHead | None = make_hl_gauss_head(d, self.critic_type)
        elif self.critic_type == "scalar":
            self.v = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self.v_dist = None
        else:
            raise ValueError(f"Unknown critic_type: {self.critic_type!r} (expected 'scalar', 'hl_gauss', or 'hl_gauss_pwin')")
        self.critic_folds: CrossFittedCriticEnsemble | None = (
            CrossFittedCriticEnsemble(
                d,
                self.n_heads,
                n_folds=self.n_critic_folds,
                critic_type=("hl_gauss" if self.critic_type == "hl_gauss" else "hl_gauss_pwin"),
            )
            if self.n_critic_folds >= 2
            else None
        )
        self.aux: AuxiliaryHeads | None = (
            AuxiliaryHeads(d, n_ante_survival=(7 if self.aux_version >= 2 else 0)) if self.has_aux_heads else None
        )

        self.tok_off: dict[str, int] = {}
        off = self.prefix_tokens
        for name in CARD_GROUPS:
            self.tok_off[name] = off
            off += self.g[name][1]
        idx = [self.tok_off[VERBS[v][1]] + s if v >= 0 else 0 for v, s in zip(verb, slot)]
        self.register_buffer("atok", torch.tensor(idx), persistent=False)
        nn.init.zeros_(self.verb_head.weight)
        nn.init.zeros_(self.glob_head.weight)

        self.sel_verb = nn.Embedding(len(self.sel_verbs), d)
        self.sel_q = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.sel_k = nn.Linear(d, d)
        self.sel_cond = nn.Linear(d, d)
        self.sel_stop = nn.Parameter(torch.zeros(d))
        nn.init.zeros_(self.sel_q[2].weight)

        act_map = {a: i for i, a in enumerate(self.actions)}
        vmap = torch.full((len(self.actions),), -1, dtype=torch.long)
        vtok = torch.zeros(len(self.sel_verbs), dtype=torch.long)
        ht_, he_ = HS.verb_targets(self.sel_verbs)
        self.register_buffer("sel_ht", torch.tensor(ht_), persistent=False)
        self.register_buffer("sel_pm_ht", torch.where(self.sel_ht == HS.HS_ANY, 11, self.sel_ht), persistent=False)
        for v, name in enumerate(self.sel_verbs):
            vmap[act_map[name]] = v
            if name.startswith("USE_CONS_"):
                vtok[v] = self.tok_off["consumables"] + int(name.split("_")[-1])
            elif name.startswith("PICK_"):
                vtok[v] = self.tok_off["pack"] + int(name.split("_")[-1])
        self.register_buffer("sel_vmap", vmap, persistent=False)
        self.register_buffer("sel_vtok", vtok, persistent=False)
        self.register_buffer("sel_he", torch.tensor(he_, dtype=torch.bool), persistent=False)
        self.sel_verb_reorder_jokers = self.sel_verbs.index("REORDER_JOKERS")
        self.register_buffer(
            "jmove_mask",
            torch.tensor([a.startswith(JOKER_MOVES) for a in self.actions]),
            persistent=False,
        )
        self.register_buffer(
            "jfront_mask",
            torch.tensor([a.startswith("JOKER_FRONT_") for a in self.actions]),
            persistent=False,
        )
        _ent_excl = ("JOKER_RIGHT_", "JOKER_BACK_") if self.joker_filters else JOKER_MOVES
        self.register_buffer(
            "reorder_ent_mask",
            torch.tensor([a == "REORDER_JOKERS" or a.startswith(_ent_excl) for a in self.actions]),
            persistent=False,
        )
        self.register_buffer(
            "sell_ent_mask",
            torch.tensor([a.startswith(("SELL_JOKER_", "SELL_CONS_")) for a in self.actions]),
            persistent=False,
        )

        self.count_emb = nn.Embedding(17, d)
        self.hand_emb = nn.Embedding(13, d)
        nn.init.zeros_(self.hand_emb.weight)
        self.pick_step_emb = nn.Embedding(6, d)
        nn.init.zeros_(self.pick_step_emb.weight)
        self.pick_pos_gate = nn.Embedding(5, d)
        nn.init.zeros_(self.pick_pos_gate.weight)
        # Zero-init PickLoop v2 residuals (`pick_pair_exact` + `pick_set_attn`):
        # 0.000% step-0 logit shift on migrated checkpoints.
        self.pick_pair_mlp = nn.Sequential(
            nn.Linear(8, 64),
            nn.SiLU(),
            ZeroLinear(64, 1),
        )
        self.pick_set_q = nn.Linear(d, d, bias=False)
        self.pick_set_k = nn.Linear(d, d, bias=False)
        self.pick_set_v = nn.Linear(d, d, bias=False)
        self.pick_set_out = ZeroLinear(d, d)
        # Zero-init PickLoop v3 residual (`pick_lookahead`): exact hand type of chosen | {j}.
        self.pick_lookahead_mlp = nn.Sequential(
            nn.Linear(15, 32),
            nn.SiLU(),
            ZeroLinear(32, 1),
        )
        # Zero-init PickLoop v3 completion (`pick_chosen_emb` + `pick_step_key`).
        self.pick_chosen_emb = nn.Embedding(2, d)
        nn.init.zeros_(self.pick_chosen_emb.weight)
        self.pick_step_key = nn.Embedding(5, d)
        nn.init.zeros_(self.pick_step_key.weight)
        self.jmove_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.jmove_gate.weight)
        nn.init.zeros_(self.jmove_gate.bias)
        if self.joker_filters:
            nn.init.constant_(self.jmove_gate.bias, -3.0)
        if self.joker_filter_direct:
            # Direct lse_other-centered per-joker logits replace the single shared jmove_gate.
            self.jmove_gate.requires_grad_(False)
            jf_v = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
            nn.init.zeros_(self.verb_head.weight[jf_v])
            if self.verb_head.bias is not None:
                nn.init.constant_(self.verb_head.bias[jf_v], -3.5)
            # Independent per-joker scalar bias for JOKER_FRONT_0..19 (zero-init, Adam-routed)
            # so PPO updates on one filter joker never drag another joker's threshold.
            self.jf_joker_bias: nn.Embedding | None = nn.Embedding(N_CENTER + 1, 1)
            nn.init.zeros_(self.jf_joker_bias.weight)
            self.register_buffer(
                "jfront_ids",
                torch.tensor([self.actions.index(f"JOKER_FRONT_{i}") for i in range(20)], dtype=torch.long),
                persistent=False,
            )
        else:
            self.jf_joker_bias = None
        if self.rc_skip_gate_enabled:
            self.rc_skip_gate: nn.Linear | None = nn.Linear(d, 1)
            nn.init.zeros_(self.rc_skip_gate.weight)
            nn.init.constant_(self.rc_skip_gate.bias, math.log(0.15 / 0.85))
            self.skip_pack_id = self.actions.index("SKIP_PACK")
            self.register_buffer(
                "rc_pick_ids",
                torch.tensor([self.actions.index(f"PICK_{i}") for i in range(8)], dtype=torch.long),
                persistent=False,
            )
            self.redcard_center_id = int(CENTER["j_red_card"]) + 1
        else:
            self.rc_skip_gate = None
        if self.luch_sell_gate_enabled:
            self.luch_sell_gate: nn.Linear | None = nn.Linear(d, 1)
            nn.init.zeros_(self.luch_sell_gate.weight)
            nn.init.constant_(self.luch_sell_gate.bias, math.log(0.15 / 0.85))
            self.luchador_center_id = int(CENTER["j_luchador"]) + 1
            self.register_buffer(
                "luch_sell_ids",
                torch.tensor([self.actions.index(f"SELL_JOKER_{i}") for i in range(20)], dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "luch_combat_ids",
                torch.tensor(
                    [self.actions.index(n) for n in PLAY_HAND_ACTIONS] + [self.play_action_id, self.disc_action_id],
                    dtype=torch.long,
                ),
                persistent=False,
            )
        else:
            self.luch_sell_gate = None

        card_hand = torch.full((N_CENTER + 1,), -1, dtype=torch.long)
        for k, h in PLANET_HANDS.items():
            card_hand[CENTER[k] + 1] = h
        self.register_buffer("card_hand", card_hand, persistent=False)
        self.todo_feature = CENTER["j_todo_list"] + 1
        self.card_off = self.g[CARD_GROUPS[0]][0]
        self.card_rows = sum(self.g[name][1] for name in CARD_GROUPS)
        self.register_buffer(
            "card_gi",
            torch.cat([torch.full((self.g[name][1],), gi, dtype=torch.long) for gi, name in enumerate(CARD_GROUPS)]),
            persistent=False,
        )
        self.register_buffer(
            "card_si",
            torch.cat([torch.arange(self.g[name][1], dtype=torch.long) for name in CARD_GROUPS]),
            persistent=False,
        )
        self.register_buffer(
            "mod_centers",
            torch.tensor([HAND_CENTERS[k] for k in ("j_four_fingers", "j_shortcut", "j_smeared")]),
            persistent=False,
        )
        self.n_ctx = self.g["round_ctx"][2]
        self.glob_ctx = ZeroLinear(self.n_ctx, 2 * d)
        self.glob_deck_stats: ZeroLinear | None = (
            ZeroLinear(self.g["deck_stats"][1] * self.g["deck_stats"][2], 2 * d)
            if "deck_stats" in self.g
            else None
        )
        self.glob_macro: ZeroLinear | None = (
            ZeroLinear(self.g["macro_ctx"][2], 2 * d)
            if "macro_ctx" in self.g
            else None
        )
        self.glob_bosses_seen: ZeroLinear | None = (
            ZeroLinear(self.g["bosses_seen"][2], 2 * d)
            if "bosses_seen" in self.g
            else None
        )
        self.tactical: TacticalEncoder | None = (
            TacticalEncoder(d, self.actions)
            if ("play_preview" in self.g and "tactical_ctx" in self.g)
            else None
        )
        self.rust_mask: RustMaskGate | None = (
            RustMaskGate(d) if "play_masks" in self.g else None
        )
        self.shop_preview: ShopPreviewEncoder | None = (
            ShopPreviewEncoder(d, self.actions) if "shop_cap_ctx" in self.g else None
        )
        self.shop_econ: ShopEconEncoder | None = (
            ShopEconEncoder(d, self.actions) if "shop_econ_ctx" in self.g else None
        )
        self.discard_enc: DiscardEncoder | None = (
            DiscardEncoder(d, self.actions)
            if ("discard_preview" in self.g and "discard_card_ev" in self.g)
            else None
        )
        self.run_hist_proj: ZeroLinear | None = (
            ZeroLinear(RUN_HISTORY_FEATURES, 2 * d)
            if "run_history_ctx" in self.g
            else None
        )
        self.fool_proj: ZeroLinear | None = (
            ZeroLinear(d, d) if "run_history_ctx" in self.g else None
        )
        self.combat_scorer: DirectCombatSetScorer | None = (
            DirectCombatSetScorer(d, COMBAT_ARM_F, self.combat_arm_dim, n_hand=MAX_HAND)
            if self.combat_arm_dim > 0
            else None
        )
        if self.emb_fix:
            _zero_init_embs = {
                "hand_emb",
                "big_tag_delta",
                "tag_hand_emb",
                "pick_step_emb",
                "pick_pos_gate",
                "pick_chosen_emb",
                "pick_step_key",
            }
            for _name, _mod in self.named_modules():
                if _name.startswith("center_enc."):
                    continue
                if isinstance(_mod, nn.Embedding) and _name not in _zero_init_embs:
                    nn.init.normal_(_mod.weight, mean=0.0, std=0.02)

    def _embed_center(self, ids: torch.Tensor) -> torch.Tensor:
        if self.center_enc is not None:
            return self.center_enc(ids)
        assert self.center is not None
        return self.center(ids)

    def _value_scalar(self, ro: torch.Tensor) -> torch.Tensor:
        if self.v_dist is not None:
            return self.v_dist(ro)
        assert self.v is not None
        return self.v(ro).squeeze(-1)

    def part(self, x: torch.Tensor, name: str) -> torch.Tensor:
        off, r, c = self.g[name]
        return x[:, off : off + r * c].reshape(-1, r, c)

    def deck_counts(self, f: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        ids, present = f[..., 1:6].long(), (f[..., 0] > 0).float()
        if keep is not None:
            present = present * keep.float()
        bsz = f.shape[0]
        k0 = ids[..., 1].clamp(0, 15) * 6 + ids[..., 2].clamp(0, 5)
        k1 = ids[..., 0].clamp(0, N_CENTER) + 96
        k2 = ids[..., 3].clamp(0, 5) + (96 + N_CENTER + 1)
        k3 = ids[..., 4].clamp(0, 5) + (96 + N_CENTER + 1 + 6)
        tot = 96 + (N_CENTER + 1) + 6 + 6
        hist = torch.zeros(bsz, tot + 2, device=f.device, dtype=f.dtype)
        hist[:, :tot].scatter_add_(1, torch.cat([k0, k1, k2, k3], dim=1), present.repeat(1, 4))
        hist[:, tot] = present.sum(1)
        hist[:, tot + 1] = (symlog(f[..., 16]) * present).sum(1)
        return hist / 13.0

    def row_lens(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        f_cards = x[:, self.card_off : self.card_off + self.card_rows * self.cf].reshape(
            bsz, self.card_rows, self.cf
        )
        n = self.prefix_tokens + (f_cards[..., 0] > 0).sum(1) + (self.part(x, "tags")[..., 0].long() > 0).sum(1)
        fdeck = self.part(x, "deck")
        ids_d = fdeck.long()
        n = n + ((fdeck[..., 0] > 0) & ((ids_d[..., 1] != C_BASE) | (ids_d[..., 4] > 0) | (ids_d[..., 5] > 0))).sum(1)
        return n

    def n_slots(self) -> int:
        return self.prefix_tokens + self.card_rows + self.g["tags"][1] + self.g["deck"][1]

    def forward(self, x: torch.Tensor, extra: bool = False, *, return_folds: bool = False):
        use_folds = bool(return_folds and self.critic_folds is not None)
        if self.len_buckets <= 1 and self.len_round <= 1 and self.rows_fn is None:
            return self._rows(x, extra, return_folds=use_folds)
        rows = self._rows if (self.rows_fn is None or use_folds) else self.rows_fn[self.training]
        # Compute & cache RoleMat table in eager Python OUTSIDE torch.compile so zero graph breaks!
        ctbl = self.center_enc.weight_table() if self.center_enc is not None else None
        slots_cap = self.n_slots()
        lens = self.row_lens(x)
        if self.len_buckets <= 1:
            ln = int(lens.max())
            bl = min(slots_cap, -(-ln // self.len_round) * self.len_round)
            return rows(x, extra, bl, return_folds=use_folds, ctbl=ctbl) if use_folds else rows(x, extra, bl, ctbl=ctbl)
        plan = SP.bucket_plan(torch.bincount(lens, minlength=slots_cap + 1).tolist(), self.len_buckets, self.len_round, slots_cap)
        if len(plan) == 1:
            return rows(x, extra, plan[0][1], return_folds=use_folds, ctbl=ctbl) if use_folds else rows(x, extra, plan[0][1], ctbl=ctbl)
        order = torch.argsort(lens, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=order.device)
        outs, s0 = [], 0
        for nb, max_len in plan:
            idx = order[s0 : s0 + nb]
            outs.append(
                rows(x.index_select(0, idx), extra, max_len, return_folds=use_folds, ctbl=ctbl)
                if use_folds
                else rows(x.index_select(0, idx), extra, max_len, ctbl=ctbl)
            )
            s0 += nb

        def merge(parts):
            if parts[0] is None:
                return None
            if isinstance(parts[0], torch.Tensor):
                return torch.cat(parts, dim=0).index_select(0, inv)
            return type(parts[0])(merge([p[i] for p in parts]) for i in range(len(parts[0])))

        return merge(outs)

    def _rows(self, x: torch.Tensor, extra: bool = False, L: int | None = None, *, return_folds: bool = False, ctbl: torch.Tensor | None = None):
        bsz = x.shape[0]
        sc = self.part(x, "scalars")[:, 0]
        parts = [sc, self.part(x, "hand_levels").reshape(bsz, -1), self.part(x, "counts")[:, 0], x[:, -self.n_sel :]]
        h_base = self.glob[0](symlog(torch.cat(parts, dim=1)))
        h_ctx = self.glob_ctx(self.part(x, "round_ctx")[:, 0])
        h_ds = (
            self.glob_deck_stats(symlog(self.part(x, "deck_stats").reshape(bsz, -1)))
            if self.glob_deck_stats is not None
            else 0
        )
        h_mac = self.glob_macro(symlog(self.part(x, "macro_ctx")[:, 0])) if self.glob_macro is not None else 0
        h_bs = self.glob_bosses_seen(self.part(x, "bosses_seen")[:, 0]) if self.glob_bosses_seen is not None else 0
        if self.tactical is not None:
            pp_tact = self.part(x, "play_preview")
            tc_tact = self.part(x, "tactical_ctx")[:, 0]
            h_tact = self.tactical.global_features(pp_tact, tc_tact)
        else:
            pp_tact = tc_tact = None
            h_tact = 0
        if self.shop_preview is not None:
            sc_pv = self.part(x, "shop_cap_ctx")[:, 0]
            shop_pv = self.part(x, "shop_preview")
            vouch_pv = self.part(x, "voucher_preview")
            pack_pv = self.part(x, "pack_preview")
            joker_pv = self.part(x, "joker_preview")
            cons_pv = self.part(x, "cons_preview")
            h_spv = self.shop_preview.global_features(sc_pv, shop_pv, vouch_pv, pack_pv, joker_pv, cons_pv)
        else:
            sc_pv = shop_pv = vouch_pv = pack_pv = joker_pv = cons_pv = None
            h_spv = 0
        if self.shop_econ is not None:
            ec_ctx = self.part(x, "shop_econ_ctx")[:, 0]
            ec_shop = self.part(x, "shop_econ_items")
            ec_boost = self.part(x, "booster_econ")
            ec_joker = self.part(x, "joker_econ")
            h_sec = self.shop_econ.global_features(ec_ctx, ec_shop, ec_boost, ec_joker)
        else:
            ec_ctx = ec_shop = ec_boost = ec_joker = None
            h_sec = 0
        if self.discard_enc is not None:
            dc_ctx = self.part(x, "discard_preview")[:, 0]
            dc_cards = self.part(x, "discard_card_ev")
            h_disc = self.discard_enc.global_features(dc_ctx)
        else:
            dc_ctx = dc_cards = None
            h_disc = 0
        if self.run_hist_proj is not None:
            rh_ctx = self.part(x, "run_history_ctx")[:, 0]
            h_rhist = self.run_hist_proj(symlog(rh_ctx))
        else:
            rh_ctx = None
            h_rhist = 0
        if self.glob_split_heads is not None:
            glob_toks = torch.stack(
                [
                    self.glob_split_heads[0](h_base + h_spv + h_sec),
                    self.glob_split_heads[1](h_base + h_ds),
                    self.glob_split_heads[2](h_ctx + h_mac + h_bs + h_rhist),
                    self.glob_split_heads[3](h_base + h_tact + h_disc),
                ],
                dim=1,
            )
        else:
            h0 = h_base + h_ctx + h_ds + h_mac + h_bs + h_tact + h_spv + h_sec + h_disc + h_rhist
            glob_toks = self.glob[2](self.glob[1](h0))[:, None]
        bt = self.part(x, "blind_tags")[:, 0].long()
        blind = (
            self.blind(sc[:, 17].long().clamp(0, N_BLIND))
            + self.boss(sc[:, 27].long().clamp(0, N_BLIND))
            + self.tag(bt[:, 0].clamp(0, N_TAG))
            + self.tag(bt[:, 1].clamp(0, N_TAG))
            + self.big_tag_delta(bt[:, 1].clamp(0, N_TAG))
            + self.boss(bt[:, 2].clamp(0, N_BLIND))
        )
        if ctbl is None and self.center_enc is not None:
            ctbl = self.center_enc.weight_table()
        if self.fool_proj is not None and rh_ctx is not None:
            fool_id = rh_ctx[:, 1].long().clamp(0, N_CENTER)
            has_fool = (rh_ctx[:, 0:1] > 0.5).to(blind.dtype)
            fool_e = F.embedding(fool_id, ctbl) if ctbl is not None else self._embed_center(fool_id)
            blind = blind + self.fool_proj(fool_e) * has_fool
        if self.deck_emb is not None and self.stake_emb is not None:
            blind = blind + self.deck_emb(sc[:, 38].long().clamp(0, 19)) + self.stake_emb(sc[:, 37].long().clamp(0, 9))

        fdeck = self.part(x, "deck")
        ids_d = fdeck.long()
        special = (fdeck[..., 0] > 0) & ((ids_d[..., 1] != C_BASE) | (ids_d[..., 4] > 0) | (ids_d[..., 5] > 0))
        deck = self.deck(self.deck_counts(fdeck, keep=~special))
        f_cards = x[:, self.card_off : self.card_off + self.card_rows * self.cf].reshape(bsz, self.card_rows, self.cf)
        cm = f_cards[..., 0] > 0
        tg_raw = self.part(x, "tags")
        tg = tg_raw[..., 0].long()
        tg_hand = tg_raw[..., 1].long()
        tm = tg > 0
        keep = torch.cat([torch.ones(bsz, self.prefix_tokens, dtype=torch.bool, device=x.device), cm, tm, special], dim=1)
        all_cards = torch.cat([f_cards, fdeck], dim=1)
        total_slots = keep.shape[1]
        if L is None:
            L = int(keep.sum(1).max())
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :L]
        keep = keep.gather(1, order)
        inv = torch.zeros(bsz, total_slots, dtype=torch.long, device=x.device)
        inv.scatter_(1, order, torch.arange(L, device=x.device).expand(bsz, L))
        tok = inv[:, self.atok]

        sub = order[:, self.prefix_tokens :] - self.prefix_tokens
        is_tag = (sub >= self.card_rows) & (sub < self.card_rows + tg.shape[1])
        c_idx = torch.where(
            sub < self.card_rows,
            sub,
            torch.where(sub >= self.card_rows + tg.shape[1], sub - tg.shape[1], 0),
        )
        fc = all_cards.gather(1, c_idx[..., None].expand(-1, -1, self.cf))
        ids = fc.long()
        cid = ids[..., 1].clamp(0, N_CENTER)
        gi = torch.where(sub < self.card_rows, self.card_gi[c_idx.clamp(max=self.card_rows - 1)], len(CARD_GROUPS) + 2)
        c_emb = F.embedding(cid, ctbl) if ctbl is not None else self._embed_center(cid)
        ct = (
            c_emb
            + self.rank(ids[..., 2].clamp(0, 15))
            + self.suit(ids[..., 3].clamp(0, 5))
            + self.edition(ids[..., 4].clamp(0, 5))
            + self.seal(ids[..., 5].clamp(0, 5))
            + self.num(symlog(fc[..., 6 : 6 + self.n_num]))
            + self.group(gi)
            + self.slot(self.card_si[c_idx.clamp(max=self.card_rows - 1)])
        )
        h_id = torch.where(cid == self.todo_feature, ids[..., 18] - 1, self.card_hand[cid])
        ct = ct + self.hand_emb(h_id.clamp(0, 12)) * (h_id >= 0)[..., None]
        if self.tactical is not None and tc_tact is not None:
            h_bias = self.tactical.hand_token_bias(tc_tact)
            is_hand_tok = (sub < self.card_rows) & (c_idx < MAX_HAND)
            ct = ct + h_bias.gather(1, c_idx.clamp(max=MAX_HAND - 1)[..., None].expand(-1, -1, self.d)) * is_hand_tok[..., None]
        if self.discard_enc is not None and dc_ctx is not None and dc_cards is not None:
            d_bias = self.discard_enc.hand_token_bias(dc_ctx, dc_cards)
            is_hand_tok = (sub < self.card_rows) & (c_idx < MAX_HAND)
            ct = ct + d_bias.gather(1, c_idx.clamp(max=MAX_HAND - 1)[..., None].expand(-1, -1, self.d)) * is_hand_tok[..., None]
        if self.shop_preview is not None and shop_pv is not None:
            sp_bias = self.shop_preview.card_token_biases(shop_pv, vouch_pv, pack_pv, joker_pv, cons_pv)
            is_card_tok = sub < self.card_rows
            ct = ct + sp_bias.gather(1, c_idx.clamp(max=self.card_rows - 1)[..., None].expand(-1, -1, self.d)) * is_card_tok[..., None]
        if self.shop_econ is not None and ec_shop is not None:
            ec_bias = self.shop_econ.card_token_biases(ec_shop, ec_boost, ec_joker)
            is_card_tok = sub < self.card_rows
            ct = ct + ec_bias.gather(1, c_idx.clamp(max=self.card_rows - 1)[..., None].expand(-1, -1, self.d)) * is_card_tok[..., None]
        t_idx = (sub - self.card_rows).clamp(0, tg.shape[1] - 1)
        th = tg_hand.gather(1, t_idx)
        tt = (
            self.tag(tg.gather(1, t_idx).clamp(0, N_TAG))
            + self.tag_hand_emb(th.clamp(0, 12))
            + self.group.weight[len(CARD_GROUPS) + 1]
        )
        ct = torch.where(is_tag[..., None], tt, ct)

        if self.seal_tok_proj is not None and self.seal_tok_emb is not None and "deck_stats" in self.g:
            ds_raw = self.part(x, "deck_stats")
            seal_in = torch.stack([symlog(ds_raw[:, 0, 68:72]), symlog(ds_raw[:, 1, 68:72])], dim=-1)
            seal_toks = self.seal_tok_proj(seal_in) + self.seal_tok_emb.weight[None]
            seq = torch.cat([self.readout.expand(bsz, -1)[:, None], glob_toks, blind[:, None], deck[:, None], seal_toks, ct], dim=1)
        else:
            seq = torch.cat([self.readout.expand(bsz, -1)[:, None], glob_toks, blind[:, None], deck[:, None], ct], dim=1)
        pad = ~keep
        use_folds = bool(return_folds and self.critic_folds is not None)
        macro_gate = (
            ((sc[:, 0] > 0.5) | (sc[:, 3] > 0.5) | (sc[:, 4:9].max(dim=1).values > 0.5))
            if self.macro_lora_rank > 0
            else None
        )
        has_macro_gate = macro_gate is not None and bool(macro_gate.any())
        if use_folds:
            h_raw, h_mid = self.enc(seq, src_key_padding_mask=pad, return_mid=True, macro_gate=macro_gate)
            h = self.norm(h_raw)
        else:
            h_mid = None
            h = self.norm(self.enc(seq, src_key_padding_mask=pad, macro_gate=macro_gate))
        ro = h[:, 0]
        verb_logits = self.verb_head(h)
        if self.verb_lora is not None and has_macro_gate:
            assert macro_gate is not None
            verb_logits = verb_logits + macro_gate.to(verb_logits.dtype)[:, None, None] * self.verb_lora(h)
        card = verb_logits[torch.arange(bsz, device=x.device)[:, None], tok, self.verb.clamp(min=0)]
        glob_act = self.glob_head(ro)
        if self.glob_act_lora is not None and has_macro_gate:
            assert macro_gate is not None
            glob_act = glob_act + macro_gate.to(glob_act.dtype)[:, None] * self.glob_act_lora(ro)
        glob_l = glob_act[:, self.aslot.clamp(max=self.n_glob_act - 1)]
        logits = torch.where(self.verb >= 0, card, glob_l)
        if self.tactical is not None and pp_tact is not None and tc_tact is not None:
            logits = self.tactical.apply_action_bias(logits, pp_tact, tc_tact)
        if self.discard_enc is not None and dc_ctx is not None:
            logits = self.discard_enc.apply_action_bias(logits, dc_ctx)
        if self.shop_preview is not None and sc_pv is not None:
            logits = self.shop_preview.apply_action_bias(
                logits, sc_pv, shop_pv, vouch_pv, pack_pv, joker_pv, cons_pv
            )
        if self.shop_econ is not None and ec_ctx is not None:
            logits = self.shop_econ.apply_action_bias(
                logits, ec_ctx, ec_shop, ec_boost, ec_joker
            )
        _logits_cloned = False
        if self.jf_joker_bias is not None:
            jok_cids = self.part(x, "jokers")[..., 1].long().clamp(0, N_CENTER)
            jf_b = self.jf_joker_bias(jok_cids).squeeze(-1).to(logits.dtype)
            logits = logits.clone()
            _logits_cloned = True
            logits[:, self.jfront_ids] = logits[:, self.jfront_ids] + jf_b
        if self.rc_skip_gate is not None:
            jok = self.part(x, "jokers")
            has_active_rc = (
                (jok[..., 0] > 0.5)
                & (jok[..., 1].long() == self.redcard_center_id)
                & (jok[..., 6] < 0.5)
                & (jok[..., 7] < 0.5)
            ).any(dim=1)
            in_pack = sc[:, 4:9].max(dim=1).values > 0.5
            pk_pres = self.part(x, "pack")[..., 0] > 0.5
            has_pk = pk_pres.any(dim=1)
            apply_rc = has_active_rc & in_pack & has_pk
            pick_l = logits[:, self.rc_pick_ids].float().masked_fill(~pk_pres, -1e9)
            safe_pick = torch.where(has_pk[:, None], pick_l, torch.zeros_like(pick_l))
            lse_pick = torch.logsumexp(safe_pick, dim=-1)
            rc_logit = (lse_pick + self.rc_skip_gate(ro).squeeze(-1).float()).to(logits.dtype)
            if not _logits_cloned:
                logits = logits.clone()
                _logits_cloned = True
            logits[:, self.skip_pack_id] = torch.where(apply_rc, rc_logit, logits[:, self.skip_pack_id])
        if self.luch_sell_gate is not None and ec_joker is not None and "play_preview" in self.g:
            jok = self.part(x, "jokers")
            in_sel = sc[:, 1] > 0.5
            active_boss = (sc[:, 18] > 0.5) & (sc[:, 19] < 0.5)
            luch_slots = (
                (ec_joker[..., 0] > 0.5)
                & (ec_joker[..., 3] > 0.5)
                & (jok[..., 0] > 0.5)
                & (jok[..., 1].long() == self.luchador_center_id)
                & (jok[..., 6] < 0.5)
                & (jok[..., 7] < 0.5)
            )
            apply_luch = in_sel[:, None] & active_boss[:, None] & luch_slots
            pp_pres = self.part(x, "play_preview")[..., 0] > 0.5
            c_ok = torch.cat([pp_pres[:, :11], pp_pres.any(dim=1, keepdim=True), sc[:, 14:15] > 0.5], dim=1)
            has_c = c_ok.any(dim=1)
            c_logits = logits[:, self.luch_combat_ids].float().masked_fill(~c_ok, -1e9)
            safe_c = torch.where(has_c[:, None], c_logits, torch.zeros_like(c_logits))
            lse_c = torch.logsumexp(safe_c, dim=-1)
            luch_logit = (lse_c + self.luch_sell_gate(ro).squeeze(-1).float()).to(logits.dtype)
            if not _logits_cloned:
                logits = logits.clone()
                _logits_cloned = True
            cur_sell = logits[:, self.luch_sell_ids]
            logits[:, self.luch_sell_ids] = torch.where(
                apply_luch & has_c[:, None], luch_logit[:, None].expand_as(cur_sell), cur_sell
            )
        fold_logits = self.critic_folds.forward_logits(h_mid, pad, ro) if use_folds else None
        if not extra:
            if return_folds:
                return logits, self._value_scalar(ro), fold_logits
            return logits, self._value_scalar(ro)

        off = self.tok_off["hand"]
        hpos = inv[:, off : off + MAX_HAND]
        hand_h = h.gather(1, hpos[..., None].expand(-1, -1, h.shape[2]))
        vpos = inv[:, self.sel_vtok]
        sel_h = h.gather(1, vpos[..., None].expand(-1, -1, h.shape[2]))
        joff = self.tok_off["jokers"]
        jpos = inv[:, joff : joff + 20]
        joker_h = h.gather(1, jpos[..., None].expand(-1, -1, h.shape[2]))
        jc = self.part(x, "jokers")[..., 1].long()
        mods = (jc[..., None] == self.mod_centers).any(1)
        out6 = (logits, self._value_scalar(ro), hand_h, sel_h, (self.part(x, "hand")[..., 1:4].long(), mods), joker_h)
        if return_folds:
            return (*out6, fold_logits)
        return out6

    def action_dist(self, logits: torch.Tensor, ro: torch.Tensor, mask: torch.Tensor):
        if ro.dim() == 3:
            ro = ro[:, 0]
        if self.joker_filters and self.joker_filter_direct:
            m_other = mask & ~self.jfront_mask
            has_other = m_other.any(1, keepdim=True)
            other_logits = logits.float().masked_fill(~m_other, -1e9)
            safe_other = torch.where(has_other, other_logits, torch.zeros_like(other_logits))
            lse_other = torch.logsumexp(safe_other, dim=-1, keepdim=True)
            jf_logits = torch.where(has_other, lse_other + logits.float(), logits.float())
            combined = torch.where(self.jfront_mask, jf_logits, logits.float()).masked_fill(~mask, -1e9)
            lp_all = F.log_softmax(combined, dim=-1)
            p_all = lp_all.exp()
            ent_full = -(p_all * lp_all).sum(-1)
        else:
            m_jm = mask & self.jmove_mask
            m_other = mask & ~self.jmove_mask
            any_jm = m_jm.any(1, keepdim=True)
            other_logits = logits.float().masked_fill(~m_other, -1e9)
            if self.joker_filters:
                has_other = m_other.any(1, keepdim=True)
                safe_other = torch.where(has_other, other_logits, torch.zeros_like(other_logits))
                lse_other = torch.logsumexp(safe_other, dim=-1, keepdim=True)
                gate_raw = torch.where(has_other, lse_other + self.jmove_gate(ro).float(), self.jmove_gate(ro).float())
            else:
                gate_raw = self.jmove_gate(ro).float()
            gate_l = gate_raw.masked_fill(~any_jm, -1e9)
            lp_top = F.log_softmax(torch.cat([other_logits, gate_l], dim=1), -1)
            lp_sub = F.log_softmax(logits.float().masked_fill(~m_jm, -1e9), -1)
            lp_all = torch.where(self.jmove_mask, lp_top[:, -1:] + lp_sub, lp_top[:, :-1]).masked_fill(~mask, -1e9)
            p_top, p_sub = lp_top.exp(), lp_sub.exp()
            ent_full = -(p_top * lp_top).sum(-1) + p_top[:, -1].detach() * (-(p_sub * lp_sub).sum(-1)) * any_jm.squeeze(1)
        # Exclude REORDER_JOKERS / JOKER_* and SELL_* from the action entropy bonus so PPO cannot farm
        # no-op reorders or dump 50-60% of the shop entropy bonus onto 5-7 SELL_* slots over END_SHOP/REROLL.
        m_non_ro = mask & ~(self.reorder_ent_mask | self.sell_ent_mask)
        has_non_ro = m_non_ro.any(1)
        lp_nr = F.log_softmax(lp_all.masked_fill(~m_non_ro, -1e9), dim=-1)
        ent_nr = -(lp_nr.exp() * lp_nr).sum(-1)
        ent = torch.where(has_non_ro, ent_nr, ent_full)
        return lp_all, ent

    @staticmethod
    def _prep_hand_info(hand_info):
        hf, mods = hand_info
        ff, shortcut, smeared = mods.unbind(1)
        wild = hf[..., 0] == HAND_CENTERS["m_wild"]
        stone = hf[..., 0] == HAND_CENTERS["m_stone"]
        r_idx = torch.where(stone, 0, hf[..., 1].clamp(0, 15))
        suit = hf[..., 2].clamp(0, 4)
        suit = torch.where(
            smeared[:, None],
            torch.where((suit == 2) | (suit == 4), 2, torch.where((suit == 1) | (suit == 3), 1, suit)),
            suit,
        )
        s_idx = torch.where(stone | wild, 0, suit)
        need = torch.where(ff, 4, 5)
        ff_sc = ff.long() * 2 + shortcut.long()
        return r_idx, s_idx, wild, need, ff_sc

    @staticmethod
    def _eval_hand(chosen: torch.Tensor, prep):
        r_idx, s_idx, wild, need, ff_sc = prep
        straight_lut, hand_lut, rank_bit = _hand_tables(chosen.device)
        ch_l = chosen.long()
        cr = torch.zeros(chosen.shape[0], 16, dtype=torch.long, device=chosen.device)
        cr.scatter_add_(1, r_idx * ch_l, ch_l)
        cr[:, 0] = 0
        cs = torch.zeros(chosen.shape[0], 5, dtype=torch.long, device=chosen.device)
        cs.scatter_add_(1, s_idx * ch_l, ch_l)
        m = cr.topk(2, dim=1).values.clamp(max=5)
        flush = (cs[:, 1:5].max(1).values + (wild & chosen).sum(1)) >= need
        rmask = ((cr > 0).long() * rank_bit).sum(1)
        straight = straight_lut[ff_sc, rmask]
        return hand_lut[chosen.any(1).long(), m[:, 0], m[:, 1], straight, flush.long()]

    def _pick_pair_bias(
        self,
        chosen: torch.Tensor,
        r_idx: torch.Tensor,
        s_idx: torch.Tensor,
        wild: torch.Tensor,
        count: torch.Tensor,
        verb: torch.Tensor,
    ) -> torch.Tensor:
        """Computes `(N, MAX_HAND)` zero-init combinatorial pairwise bias against `chosen`."""
        ch_f = chosen.float()
        r_pos = r_idx > 0
        ch_exp = chosen[:, None, :]
        same_r = ((r_idx[:, :, None] == r_idx[:, None, :]) & r_pos[:, :, None] & ch_exp).float().sum(-1) / 4.0
        wild_ch = (wild & chosen).float().sum(-1, keepdim=True)
        same_s_raw = ((s_idx[:, :, None] == s_idx[:, None, :]) & (s_idx[:, :, None] > 0) & ch_exp).float().sum(-1)
        same_s = torch.where(wild, ch_f.sum(-1, keepdim=True), same_s_raw + wild_ch) / 4.0
        diff_r = (r_idx[:, :, None] - r_idx[:, None, :]).abs()
        pair_vr = r_pos[:, :, None] & r_pos[:, None, :] & ch_exp
        adj1 = (((diff_r == 1) | (diff_r == 12)) & pair_vr).float().sum(-1) / 2.0
        adj2 = (((diff_r == 2) | (diff_r == 11)) & pair_vr).float().sum(-1) / 2.0
        cr = torch.zeros(chosen.shape[0], 16, dtype=torch.float32, device=chosen.device)
        cr.scatter_add_(1, r_idx, ch_f)
        cr[:, 0] = 0.0
        has_pair = (cr.max(-1, keepdim=True).values >= 2.0).float().expand(-1, MAX_HAND)
        cnt_f = (count[:, None].float() / 4.0).expand(-1, MAX_HAND)
        is_wild_f = wild.float()
        is_disc_f = (verb[:, None] == 1).float().expand(-1, MAX_HAND)
        feats = torch.stack([same_r, same_s, adj1, adj2, has_pair, cnt_f, is_wild_f, is_disc_f], dim=-1)
        out_dtype = self.pick_pair_mlp[0].weight.dtype
        return self.pick_pair_mlp(feats.to(out_dtype)).squeeze(-1).float()

    def _pick_lookahead_bias(
        self,
        chosen: torch.Tensor,
        prep,
        verb: torch.Tensor,
    ) -> torch.Tensor:
        """Computes `(N, MAX_HAND)` zero-init exact hand-type lookahead bias for `chosen | {j}`."""
        r_idx, s_idx, wild, need, ff_sc = prep
        straight_lut, hand_lut, rank_bit = _hand_tables(chosen.device)
        ch_l = chosen.long()
        cr = torch.zeros(chosen.shape[0], 16, dtype=torch.long, device=chosen.device)
        cr.scatter_add_(1, r_idx * ch_l, ch_l)
        cr[:, 0] = 0
        cs = torch.zeros(chosen.shape[0], 5, dtype=torch.long, device=chosen.device)
        cs.scatter_add_(1, s_idx * ch_l, ch_l)
        cs[:, 0] = 0
        wild_ch = (wild & chosen).long().sum(1)

        top2_v, top2_i = cr.topk(2, dim=1)
        m0 = top2_v[:, 0].clamp(max=5)
        m1 = top2_v[:, 1].clamp(max=5)
        r0_idx = top2_i[:, 0]

        not_ch = ~chosen
        r_pos = (r_idx > 0) & not_ch
        c_rj = cr.gather(1, r_idx) + r_pos.long()
        same_top = (r_idx == r0_idx[:, None]) & r_pos
        beat_top = (~same_top) & (c_rj > m0[:, None])
        m0_j = torch.where(same_top, m0[:, None] + 1, torch.where(beat_top, c_rj, m0[:, None])).clamp(max=5)
        m1_j = torch.where(same_top, m1[:, None], torch.where(beat_top, m0[:, None], torch.maximum(m1[:, None], c_rj))).clamp(max=5)

        cs_max = cs[:, 1:5].max(1).values
        s_pos = (s_idx > 0) & not_ch
        cs_j = torch.where(s_pos, cs.gather(1, s_idx) + 1, cs_max[:, None])
        flush_j = (torch.maximum(cs_max[:, None], cs_j) + wild_ch[:, None] + (wild & not_ch).long()) >= need[:, None]

        rmask = ((cr > 0).long() * rank_bit).sum(1)
        rmask_j = rmask[:, None] | (rank_bit[r_idx] * r_pos.long())
        straight_j = straight_lut[ff_sc[:, None], rmask_j]

        ht_j = hand_lut[torch.ones_like(m0_j), m0_j, m1_j, straight_j, flush_j.long()]
        ht_cur = hand_lut[chosen.any(1).long(), m0, m1, straight_lut[ff_sc, rmask], ((cs_max + wild_ch) >= need).long()]
        feats = torch.cat(
            [
                F.one_hot(ht_j, 13).float(),
                (ht_j < ht_cur[:, None]).float().unsqueeze(-1),
                (verb[:, None] == 1).float().expand(-1, MAX_HAND).unsqueeze(-1),
            ],
            dim=-1,
        )
        out_dtype = self.pick_lookahead_mlp[0].weight.dtype
        return self.pick_lookahead_mlp(feats.to(out_dtype)).squeeze(-1).float()

    def _pick_set_attn_delta(
        self,
        q: torch.Tensor,
        items_k: torch.Tensor,
        items_v: torch.Tensor,
        chosen: torch.Tensor,
    ) -> torch.Tensor:
        """Single-head attention delta from query `q (N, d)` over chosen `items_k/v (N, H, d)`."""
        has_ch = chosen.any(-1, keepdim=True)
        q_p = self.pick_set_q(q.to(self.pick_set_q.weight.dtype))
        scores = (items_k * q_p[:, None, :]).sum(-1).float() * (self.d**-0.5)
        scores = scores.masked_fill(~chosen, -1e9)
        attn = F.softmax(scores, dim=-1).to(items_v.dtype)
        ctx = (attn[..., None] * items_v).sum(1)
        return self.pick_set_out(ctx).to(q.dtype) * has_ch.to(q.dtype)

    def pick_cards(
        self,
        hand_h: torch.Tensor,
        ro: torch.Tensor,
        verb: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        elig: torch.Tensor,
        picks: torch.Tensor | None = None,
        hand_info=None,
        masker=None,
        pmask: torch.Tensor | None = None,
        record: bool = False,
        joker_h: torch.Tensor | None = None,
        greedy: bool = False,
        return_match: bool = False,
        set_invariant: bool = False,
    ):
        bsz, dev = hand_h.shape[0], hand_h.device
        active = (verb >= 0) & (hi >= 0)
        vh = ro[torch.arange(bsz, device=dev), verb.clamp(min=0)] if ro.dim() == 3 else ro
        q0 = self.sel_q(torch.cat([vh, self.sel_verb(verb.clamp(min=0))], dim=1))
        tgt = torch.where(verb >= 0, self.sel_ht[verb.clamp(min=0)], -1)
        q0 = q0 + self.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
        is_joker = (verb == self.sel_verb_reorder_jokers)[:, None, None]
        joker_h_24 = F.pad(joker_h, (0, 0, 0, MAX_HAND - joker_h.shape[1]))
        items_h = torch.where(is_joker, joker_h_24, hand_h)
        keys = self.sel_k(items_h)
        sa_dtype = self.pick_set_k.weight.dtype
        items_sa_k = self.pick_set_k(items_h.to(sa_dtype))
        items_sa_v = self.pick_set_v(items_h.to(sa_dtype))
        ok = ((elig[:, None] >> torch.arange(MAX_HAND, device=dev)) & 1).bool()
        use_he = (verb >= 0) & self.sel_he[verb.clamp(min=0)]
        is_card_verb = (verb >= 0) & (verb != self.sel_verb_reorder_jokers)
        scale = self.d**-0.5

        if picks is not None:
            is_card = active[:, None] & (picks >= 0)
            live = torch.zeros(bsz, 5, dtype=torch.bool, device=dev)
            live[:, 0] = active
            live[:, 1:] = is_card[:, :-1]
            c = torch.where(picks >= 0, picks, torch.full_like(picks, MAX_HAND))
            cc = picks.clamp(min=0, max=MAX_HAND - 1)
            oh = F.one_hot(cc, MAX_HAND).bool() & is_card[..., None]
            chosen = torch.zeros(bsz, 5, MAX_HAND, dtype=torch.bool, device=dev)
            chosen[:, 1:] = oh[:, :-1].cumsum(1) > 0
            count = is_card.long().cumsum(1) - is_card.long()
            picked_h = (
                items_h.gather(1, cc[..., None].expand(-1, -1, items_h.shape[2]))
                * (1.0 + self.pick_pos_gate.weight[None, :5, :])
                * is_card[..., None]
            )
            cond = torch.zeros_like(picked_h)
            cond[:, 1:] = picked_h[:, :-1].cumsum(1)
            q = q0[:, None, :] + self.sel_cond(cond) + self.pick_step_emb.weight[None, :5, :]
            pair_bias_tf: torch.Tensor | None = None
            look_bias_tf: torch.Tensor | None = None
            if hand_info is not None:
                # 64cde8f incremental running accumulators over the 4 picked cards (no 5*B x 24 x 24 tensors).
                r_idx, s_idx, wild, need, ff_sc = self._prep_hand_info(hand_info)
                straight_lut, hand_lut, rank_bit = _hand_tables(dev)
                pk4 = cc[:, :4]  # (B, 4)
                pv4 = is_card[:, :4]  # (B, 4)
                pr4 = r_idx.gather(1, pk4)  # (B, 4)
                ps4 = s_idx.gather(1, pk4)  # (B, 4)
                pw4 = wild.gather(1, pk4) & pv4  # (B, 4)
                r_pos_h = r_idx > 0
                pv4_f = pv4.float()
                pv4_l = pv4.long()

                z_b1 = torch.zeros(bsz, 1, dtype=torch.long, device=dev)
                z_b1h = torch.zeros(bsz, 1, MAX_HAND, dtype=torch.float32, device=dev)
                # Cumulative rank/suit counts & wild count across steps 0..4.
                d_cr = F.one_hot(pr4 * pv4_l, 16).long() * (pv4 & (pr4 > 0)).long()[..., None]
                cr = torch.cat([torch.zeros(bsz, 1, 16, dtype=torch.long, device=dev), d_cr.cumsum(1)], dim=1)
                d_cs = F.one_hot(ps4 * pv4_l, 5).long() * (pv4 & (ps4 > 0)).long()[..., None]
                cs = torch.cat([torch.zeros(bsz, 1, 5, dtype=torch.long, device=dev), d_cs.cumsum(1)], dim=1)
                wild_ch_l = torch.cat([z_b1, pw4.long().cumsum(1)], dim=1)  # (B, 5)

                top2_v, top2_i = cr.topk(2, dim=-1)
                m0 = top2_v[..., 0].clamp(max=5)
                m1 = top2_v[..., 1].clamp(max=5)
                r0_idx = top2_i[..., 0]
                cs_max = cs[..., 1:5].max(-1).values
                rmask = ((cr > 0).long() * rank_bit).sum(-1)
                has_any_ch = chosen.any(-1).long()
                ht_cur = hand_lut[
                    has_any_ch,
                    m0,
                    m1,
                    straight_lut[ff_sc[:, None], rmask],
                    ((cs_max + wild_ch_l) >= need[:, None]).long(),
                ]
                ht = torch.full((bsz, 5), 12, dtype=torch.long, device=dev)
                ht[:, 1:] = ht_cur[:, 1:]
                q = q + self.hand_emb(ht) * use_he[:, None, None]

                # Incremental pairwise features (B, 4, 24) -> cumsum (B, 5, 24).
                pr_pos = (pr4 > 0) & pv4
                same_r_d = ((r_idx[:, None, :] == pr4[:, :, None]) & r_pos_h[:, None, :] & pv4[:, :, None]).float()
                same_r = torch.cat([z_b1h, same_r_d.cumsum(1)], dim=1) / 4.0
                same_s_d = ((s_idx[:, None, :] == ps4[:, :, None]) & (s_idx[:, None, :] > 0) & pv4[:, :, None]).float()
                same_s_raw = torch.cat([z_b1h, same_s_d.cumsum(1)], dim=1)
                ch_cnt_f = torch.cat([torch.zeros(bsz, 1, dtype=torch.float32, device=dev), pv4_f.cumsum(1)], dim=1)
                wild_ch_f = wild_ch_l.float()
                same_s = torch.where(wild[:, None, :], ch_cnt_f[:, :, None], same_s_raw + wild_ch_f[:, :, None]) / 4.0
                diff_r = (r_idx[:, None, :] - pr4[:, :, None]).abs()
                pair_vr = r_pos_h[:, None, :] & pr_pos[:, :, None]
                adj1_d = (((diff_r == 1) | (diff_r == 12)) & pair_vr).float()
                adj2_d = (((diff_r == 2) | (diff_r == 11)) & pair_vr).float()
                adj1 = torch.cat([z_b1h, adj1_d.cumsum(1)], dim=1) / 2.0
                adj2 = torch.cat([z_b1h, adj2_d.cumsum(1)], dim=1) / 2.0
                has_pair = (m0 >= 2).float()[..., None].expand(-1, -1, MAX_HAND)
                cnt_f = (count.float() / 4.0)[..., None].expand(-1, -1, MAX_HAND)
                is_wild_f = wild[:, None, :].float().expand(-1, 5, -1)
                is_disc_f = (verb == 1).float()[:, None, None].expand(-1, 5, MAX_HAND)
                pair_feats = torch.stack([same_r, same_s, adj1, adj2, has_pair, cnt_f, is_wild_f, is_disc_f], dim=-1)
                pair_bias_tf = (
                    self.pick_pair_mlp(pair_feats.to(self.pick_pair_mlp[0].weight.dtype)).squeeze(-1).float()
                    * is_card_verb[:, None, None].float()
                )

                # Lookahead bias directly from cumulative cr/cs/wild_ch_l.
                not_ch = ~chosen
                r_pos_la = r_pos_h[:, None, :] & not_ch
                c_rj = cr.gather(2, r_idx[:, None, :].expand(-1, 5, -1)) + r_pos_la.long()
                same_top = (r_idx[:, None, :] == r0_idx[..., None]) & r_pos_la
                beat_top = (~same_top) & (c_rj > m0[..., None])
                m0_j = torch.where(same_top, m0[..., None] + 1, torch.where(beat_top, c_rj, m0[..., None])).clamp(max=5)
                m1_j = torch.where(same_top, m1[..., None], torch.where(beat_top, m0[..., None], torch.maximum(m1[..., None], c_rj))).clamp(max=5)
                s_pos_la = (s_idx[:, None, :] > 0) & not_ch
                cs_j = torch.where(s_pos_la, cs.gather(2, s_idx[:, None, :].expand(-1, 5, -1)) + 1, cs_max[..., None])
                flush_j = (torch.maximum(cs_max[..., None], cs_j) + wild_ch_l[..., None] + (wild[:, None, :] & not_ch).long()) >= need[:, None, None]
                rmask_j = rmask[..., None] | (rank_bit[r_idx][:, None, :] * r_pos_la.long())
                straight_j = straight_lut[ff_sc[:, None, None], rmask_j]
                ht_j = hand_lut[torch.ones_like(m0_j), m0_j, m1_j, straight_j, flush_j.long()]
                look_feats = torch.cat(
                    [
                        F.one_hot(ht_j, 13).float(),
                        (ht_j < ht_cur[..., None]).float().unsqueeze(-1),
                        is_disc_f.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                look_bias_tf = (
                    self.pick_lookahead_mlp(look_feats.to(self.pick_lookahead_mlp[0].weight.dtype)).squeeze(-1).float()
                    * is_card_verb[:, None, None].float()
                )
            # 64cde8f <=4-slot set_attn: gather only the 4 picked cards (replaces (5*B, 24, d) expansion).
            pk4_idx = cc[:, :4, None].expand(-1, -1, self.d)
            pk_sa_k = items_sa_k.gather(1, pk4_idx)  # (B, 4, d)
            pk_sa_v = items_sa_v.gather(1, pk4_idx)  # (B, 4, d)
            q_sa = self.pick_set_q(q[:, 1:].to(sa_dtype))  # (B, 4, d)
            sa_scores = torch.bmm(q_sa, pk_sa_k.transpose(1, 2)).float() * scale  # (B, 4, 4)
            tril4 = torch.tril(torch.ones(4, 4, dtype=torch.bool, device=dev))
            sa_valid = tril4[None, :, :] & is_card[:, None, :4]  # (B, 4, 4)
            sa_has = sa_valid.any(-1, keepdim=True)
            sa_attn = F.softmax(sa_scores.masked_fill(~sa_valid, -1e9), dim=-1).to(pk_sa_v.dtype)
            sa_ctx = torch.bmm(sa_attn, pk_sa_v)
            sa_delta = self.pick_set_out(sa_ctx).to(q.dtype) * sa_has.to(q.dtype)
            q = torch.cat([q[:, :1], q[:, 1:] + sa_delta], dim=1)
            # 64cde8f factored card logits (eliminates (B, 5, 24, d) keys_tf tensor).
            ch_w = self.pick_chosen_emb.weight.to(q.dtype)
            ch0_lg = (q * ch_w[0]).sum(-1, keepdim=True).float()
            ch1_lg = (q * ch_w[1]).sum(-1, keepdim=True).float()
            sk_lg = (q * self.pick_step_key.weight[None, :5, :].to(q.dtype)).sum(-1, keepdim=True).float()
            card_lg = (torch.bmm(q.to(keys.dtype), keys.transpose(1, 2)).float() + torch.where(chosen, ch1_lg, ch0_lg) + sk_lg) * scale
            if pair_bias_tf is not None:
                card_lg = card_lg + pair_bias_tf
            if look_bias_tf is not None:
                card_lg = card_lg + look_bias_tf
            stop_lg = (q * self.sel_stop).sum(-1, keepdim=True).float() * scale
            lg = torch.cat([card_lg, stop_lg], dim=-1)
            if pmask is not None:
                al = HS.unpack_allow(pmask)
                allow_cards = al[..., :MAX_HAND]
                any_card = allow_cards.any(-1)
                allow_stop = al[..., MAX_HAND] | ~live
            else:
                allow_cards = ok[:, None, :] & ~chosen & (count < hi[:, None])[..., None]
                any_card = allow_cards.any(-1)
                allow_stop = (count >= lo[:, None]) | ~live | ~any_card
            allow = torch.cat([allow_cards, allow_stop[..., None]], dim=-1)
            masked_lg = lg.masked_fill(~allow, -1e9)
            lp_all = F.log_softmax(masked_lg, dim=-1)
            seq_lp = lp_all.gather(2, c[..., None]).squeeze(2)
            if set_invariant:
                # PLAY (0), DISCARD (1), and PLAY_* declared hands (>=21) are unordered card sets;
                # REORDER_JOKERS (20) and consumables (2..19, e.g. Death) remain sequence-ordered.
                is_set = (verb == 0) | (verb == 1) | (verb > self.sel_verb_reorder_jokers)
                target_set = oh.any(1)  # (B, 24)
                rem_ok = target_set[:, None, :] & ~chosen & allow_cards  # (B, 5, 24)
                has_rem = rem_ok.any(-1)
                set_card_lp = torch.logsumexp(lp_all[..., :MAX_HAND].masked_fill(~rem_ok, -1e9), dim=-1)
                use_set_step = is_set[:, None] & is_card & has_rem
                step_lp = torch.where(use_set_step, set_card_lp, seq_lp)
                lp_sum = (step_lp * live).sum(1)
            else:
                lp_sum = (seq_lp * live).sum(1)
            p_all = lp_all.exp()
            p_stop = p_all[..., MAX_HAND].clamp(1e-7, 1.0 - 1e-7)
            p_cont = (1.0 - p_stop).clamp(1e-7, 1.0)
            ent_stop = -(p_stop * p_stop.log() + p_cont * p_cont.log())
            lp_cards = F.log_softmax(lg[..., :MAX_HAND].masked_fill(~allow_cards, -1e9), dim=-1)
            ent_cards = -(lp_cards.exp() * lp_cards).sum(-1) * any_card
            ent_step = torch.where(allow_stop & any_card, ent_stop + p_cont.detach() * ent_cards, ent_cards)
            ent_mean = (ent_step * live).sum(1) / live.sum(1).clamp(min=1)
            if return_match:
                pred_c = masked_lg.argmax(-1)
                if set_invariant:
                    pred_in_rem = rem_ok.gather(2, pred_c.clamp(max=MAX_HAND - 1)[..., None]).squeeze(2) & (pred_c < MAX_HAND)
                    step_ok = torch.where(use_set_step, pred_in_rem, pred_c == c) | ~live
                    all_ok = step_ok.all(1)
                else:
                    all_ok = ((pred_c == c) | ~live).all(1)
                return picks, lp_sum, ent_mean, all_ok
            return picks, lp_sum, ent_mean

        prep = self._prep_hand_info(hand_info) if hand_info is not None else None
        chosen = torch.zeros(bsz, MAX_HAND, dtype=torch.bool, device=dev)
        count = torch.zeros(bsz, dtype=torch.long, device=dev)
        cond = torch.zeros_like(q0)
        done = ~active
        outs = []
        lp_sum = torch.zeros(bsz, device=dev)
        ent_sum = torch.zeros(bsz, device=dev)
        n_live = torch.zeros(bsz, device=dev)
        rec = []
        sa_k_list: list[torch.Tensor] = []
        sa_v_list: list[torch.Tensor] = []
        sa_val_list: list[torch.Tensor] = []
        ch_w_roll = self.pick_chosen_emb.weight
        is_disc_roll = (verb == 1).float()[:, None].expand(-1, MAX_HAND)
        if prep is not None:
            r_idx_r, s_idx_r, wild_r, need_r, ff_sc_r = prep
            straight_lut_r, hand_lut_r, rank_bit_r = _hand_tables(dev)
            r_pos_r = r_idx_r > 0
            cr_r = torch.zeros(bsz, 16, dtype=torch.long, device=dev)
            cs_r = torch.zeros(bsz, 5, dtype=torch.long, device=dev)
            wild_ch_r = torch.zeros(bsz, dtype=torch.long, device=dev)
            same_r_r = torch.zeros(bsz, MAX_HAND, dtype=torch.float32, device=dev)
            same_s_raw_r = torch.zeros(bsz, MAX_HAND, dtype=torch.float32, device=dev)
            adj1_r = torch.zeros(bsz, MAX_HAND, dtype=torch.float32, device=dev)
            adj2_r = torch.zeros(bsz, MAX_HAND, dtype=torch.float32, device=dev)
        for k in range(5):
            q = q0 + self.sel_cond(cond) + self.pick_step_emb.weight[k]
            if prep is not None:
                if k == 0:
                    ht_cur_r = torch.full((bsz,), 12, dtype=torch.long, device=dev)
                    m0_r = torch.zeros(bsz, dtype=torch.long, device=dev)
                    m1_r = torch.zeros(bsz, dtype=torch.long, device=dev)
                    r0_r = torch.zeros(bsz, dtype=torch.long, device=dev)
                    cs_max_r = torch.zeros(bsz, dtype=torch.long, device=dev)
                    rmask_r = torch.zeros(bsz, dtype=torch.long, device=dev)
                else:
                    top2_v, top2_i = cr_r.topk(2, dim=1)
                    m0_r = top2_v[:, 0].clamp(max=5)
                    m1_r = top2_v[:, 1].clamp(max=5)
                    r0_r = top2_i[:, 0]
                    cs_max_r = cs_r[:, 1:5].max(1).values
                    rmask_r = ((cr_r > 0).long() * rank_bit_r).sum(1)
                    ht_cur_r = hand_lut_r[
                        chosen.any(1).long(),
                        m0_r,
                        m1_r,
                        straight_lut_r[ff_sc_r, rmask_r],
                        ((cs_max_r + wild_ch_r) >= need_r).long(),
                    ]
                q = q + self.hand_emb(ht_cur_r) * use_he[:, None]
            if k > 0:
                ck_cat = sa_k_list[0].unsqueeze(1) if k == 1 else torch.stack(sa_k_list, dim=1)
                cv_cat = sa_v_list[0].unsqueeze(1) if k == 1 else torch.stack(sa_v_list, dim=1)
                kv_r = sa_val_list[0].unsqueeze(1) if k == 1 else torch.stack(sa_val_list, dim=1)
                q_sa_r = self.pick_set_q(q.to(sa_dtype)).unsqueeze(1)
                sa_sc_r = torch.bmm(q_sa_r, ck_cat.transpose(1, 2)).squeeze(1).float() * scale
                sa_has_r = kv_r.any(-1, keepdim=True)
                sa_at_r = F.softmax(sa_sc_r.masked_fill(~kv_r, -1e9), dim=-1).to(cv_cat.dtype)
                sa_cx_r = torch.bmm(sa_at_r.unsqueeze(1), cv_cat).squeeze(1)
                q = q + self.pick_set_out(sa_cx_r).to(q.dtype) * sa_has_r.to(q.dtype)
            ch_w_k = ch_w_roll.to(q.dtype)
            ch0_k = (q * ch_w_k[0]).sum(-1, keepdim=True).float()
            ch1_k = (q * ch_w_k[1]).sum(-1, keepdim=True).float()
            sk_k = (q * self.pick_step_key.weight[k].to(q.dtype)).sum(-1, keepdim=True).float()
            card_lg = (torch.bmm(keys, q.to(keys.dtype).unsqueeze(-1)).squeeze(-1).float() + torch.where(chosen, ch1_k, ch0_k) + sk_k) * scale
            if prep is not None:
                same_s_k = torch.where(wild_r, count[:, None].float(), same_s_raw_r + wild_ch_r[:, None].float()) / 4.0
                has_pair_k = (m0_r >= 2).float()[:, None].expand(-1, MAX_HAND)
                cnt_f_k = (count[:, None].float() / 4.0).expand(-1, MAX_HAND)
                pb_feats = torch.stack(
                    [same_r_r / 4.0, same_s_k, adj1_r / 2.0, adj2_r / 2.0, has_pair_k, cnt_f_k, wild_r.float(), is_disc_roll],
                    dim=-1,
                )
                pb_k = self.pick_pair_mlp(pb_feats.to(self.pick_pair_mlp[0].weight.dtype)).squeeze(-1).float()
                not_ch_k = ~chosen
                r_pos_k = r_pos_r & not_ch_k
                c_rj_k = cr_r.gather(1, r_idx_r) + r_pos_k.long()
                same_top_k = (r_idx_r == r0_r[:, None]) & r_pos_k
                beat_top_k = (~same_top_k) & (c_rj_k > m0_r[:, None])
                m0_jk = torch.where(same_top_k, m0_r[:, None] + 1, torch.where(beat_top_k, c_rj_k, m0_r[:, None])).clamp(max=5)
                m1_jk = torch.where(same_top_k, m1_r[:, None], torch.where(beat_top_k, m0_r[:, None], torch.maximum(m1_r[:, None], c_rj_k))).clamp(max=5)
                s_pos_k = (s_idx_r > 0) & not_ch_k
                cs_jk = torch.where(s_pos_k, cs_r.gather(1, s_idx_r) + 1, cs_max_r[:, None])
                flush_jk = (torch.maximum(cs_max_r[:, None], cs_jk) + wild_ch_r[:, None] + (wild_r & not_ch_k).long()) >= need_r[:, None]
                rmask_jk = rmask_r[:, None] | (rank_bit_r[r_idx_r] * r_pos_k.long())
                straight_jk = straight_lut_r[ff_sc_r[:, None], rmask_jk]
                ht_jk = hand_lut_r[torch.ones_like(m0_jk), m0_jk, m1_jk, straight_jk, flush_jk.long()]
                lb_feats = torch.cat(
                    [
                        F.one_hot(ht_jk, 13).float(),
                        (ht_jk < ht_cur_r[:, None]).float().unsqueeze(-1),
                        is_disc_roll.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                lb_k = self.pick_lookahead_mlp(lb_feats.to(self.pick_lookahead_mlp[0].weight.dtype)).squeeze(-1).float()
                card_lg = card_lg + (pb_k + lb_k) * is_card_verb[:, None].float()
            stop_lg = (q * self.sel_stop).sum(-1, keepdim=True).float() * scale
            lg = torch.cat([card_lg, stop_lg], dim=1)
            allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], dim=1)
            if masker is not None:
                card_ok, stop_ok = masker.card_stop(chosen)
                allow = torch.where(masker.active[:, None], torch.cat([card_ok, stop_ok[:, None]], dim=1), allow)
            allow[:, MAX_HAND] |= done | ~allow[:, :MAX_HAND].any(1)
            if record:
                rec.append(HS.pack_allow(allow))
            masked_lg = lg.masked_fill(~allow, -1e9)
            lp_all = F.log_softmax(masked_lg, dim=-1)
            probs = lp_all.exp()
            c = masked_lg.argmax(-1) if greedy else _sample_categorical_lp(lp_all)
            live = ~done
            n_live = n_live + live.float()
            lp_sum = lp_sum + lp_all.gather(1, c[:, None]).squeeze(1) * live
            ent_sum = ent_sum - (probs * lp_all).sum(-1) * live
            card = live & (c < MAX_HAND)
            outs.append(torch.where(card, c, -1))
            if k < 4:
                cc = c.clamp(max=MAX_HAND - 1)
                cc_d = cc[:, None, None].expand(-1, 1, self.d)
                chosen = chosen | (F.one_hot(cc, MAX_HAND).bool() & card[:, None])
                count = count + card.long()
                cond = cond + (
                    items_h.gather(1, cc[:, None, None].expand(-1, 1, items_h.shape[2])).squeeze(1)
                    * (1.0 + self.pick_pos_gate.weight[k])
                    * card[:, None]
                )
                sa_k_list.append(items_sa_k.gather(1, cc_d).squeeze(1))
                sa_v_list.append(items_sa_v.gather(1, cc_d).squeeze(1))
                sa_val_list.append(card)
                if prep is not None:
                    card_f = card.float()[:, None]
                    pr_k = r_idx_r.gather(1, cc[:, None]).squeeze(1)
                    ps_k = s_idx_r.gather(1, cc[:, None]).squeeze(1)
                    cr_r.scatter_add_(1, (pr_k * card.long())[:, None], (card & (pr_k > 0)).long()[:, None])
                    cs_r.scatter_add_(1, (ps_k * card.long())[:, None], (card & (ps_k > 0)).long()[:, None])
                    wild_ch_r = wild_ch_r + (wild_r.gather(1, cc[:, None]).squeeze(1) & card).long()
                    same_r_r = same_r_r + ((r_idx_r == pr_k[:, None]) & r_pos_r).float() * card_f
                    same_s_raw_r = same_s_raw_r + ((s_idx_r == ps_k[:, None]) & (s_idx_r > 0)).float() * card_f
                    diff_k = (r_idx_r - pr_k[:, None]).abs()
                    pvr_k = r_pos_r & (pr_k[:, None] > 0)
                    adj1_r = adj1_r + (((diff_k == 1) | (diff_k == 12)) & pvr_k).float() * card_f
                    adj2_r = adj2_r + (((diff_k == 2) | (diff_k == 11)) & pvr_k).float() * card_f
                done = done | (c == MAX_HAND)
        if record:
            return torch.stack(outs, 1), lp_sum, ent_sum / n_live.clamp(min=1), torch.stack(rec, 1)
        return torch.stack(outs, 1), lp_sum, ent_sum / n_live.clamp(min=1)

    def pick_cards_roll_nomask(
        self,
        hand_h: torch.Tensor,
        ro: torch.Tensor,
        verb: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        elig: torch.Tensor,
        hand_info_hf: torch.Tensor,
        hand_info_mods: torch.Tensor,
        joker_h: torch.Tensor,
        greedy: bool = False,
        record: bool = True,
    ):
        """Pure-tensor rollout card-picker (no `HandMasker`) suitable for `torch.compile`."""
        return self.pick_cards(
            hand_h,
            ro,
            verb,
            lo,
            hi,
            elig,
            picks=None,
            hand_info=(hand_info_hf, hand_info_mods),
            masker=None,
            record=record,
            joker_h=joker_h,
            greedy=greedy,
        )

    @staticmethod
    def strip_rust_mask_flag(mb_pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(used_rust, clean_pick_masks)` with `HS.RUST_MASK_BIT` cleared branchlessly (zero sync)."""
        used_rust = (mb_pm[:, 0].long() & HS.RUST_MASK_BIT) != 0
        pm_clean = mb_pm.clone()
        pm_clean[:, 0] = (pm_clean[:, 0].long() & ~HS.RUST_MASK_BIT).to(mb_pm.dtype)
        return used_rust, pm_clean

    def _eval_rust_mask_gate(
        self,
        x: torch.Tensor,
        verb: torch.Tensor,
        hi_: torch.Tensor,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates `RustMaskGate` for batch verb `verb`, returning `(mask_avail, gate_z, rmask)`."""
        bsz = x.shape[0]
        dev = x.device
        rmask = torch.zeros(bsz, MAX_HAND, dtype=torch.bool, device=dev)
        if self.rust_mask is None:
            return torch.zeros(bsz, dtype=torch.bool, device=dev), torch.zeros(bsz, dtype=torch.float32, device=dev), rmask

        v_c = verb.clamp(min=0)
        pm_ht = self.sel_pm_ht[v_c]
        is_play_v = (verb >= 0) & (hi_ >= 0) & (pm_ht >= 0)
        pm_ht_c = pm_ht.clamp(min=0)

        pm_all = self.part(x, "play_masks")
        rmask = (pm_all.gather(1, pm_ht_c[:, None, None].expand(-1, 1, MAX_HAND)).squeeze(1) > 0.5) & is_play_v[:, None]
        # Rust write_tactical_preview_with_core intersects play_masks with active joker_filters directly.
        mask_avail = is_play_v & rmask.any(dim=1)
        ro = glob_h[:, 0].float()
        verb_emb = self.sel_verb(v_c).float()
        rmask_f = rmask.float()
        mask_card_h = (hand_h.float() * rmask_f[:, :, None]).sum(dim=1) / rmask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pp_all = self.part(x, "play_preview")
        pp_row = pp_all.gather(1, pm_ht_c[:, None, None].expand(-1, 1, pp_all.shape[2])).squeeze(1).float()
        tc_scalars = self.part(x, "tactical_ctx")[:, 0, :8].float()

        gate_z = self.rust_mask(ro, verb_emb, mask_card_h, pp_row, tc_scalars, pm_ht_c).float()
        gate_z = torch.where(mask_avail, gate_z, torch.zeros_like(gate_z))
        return mask_avail, gate_z, rmask

    def _rmask_to_picks(
        self,
        rmask: torch.Tensor,
        *,
        hctx_t: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Converts `(B, 24)` Rust candidate mask into `(B, 5)` ascending hand indices (forced cards stripped)."""
        if hctx_t is not None:
            cards_ctx = hctx_t[:, :MAX_HAND].long()
            forced = (((cards_ctx >> 9) & 1) & ((cards_ctx >> 10) & 1)).bool()
        elif x is not None:
            forced = self.part(x, "hand")[..., 30] > 0.5
        else:
            forced = torch.zeros_like(rmask)
        pick_bits = rmask & ~forced
        idx = torch.arange(MAX_HAND, device=rmask.device, dtype=torch.long).expand_as(pick_bits)
        key = torch.where(pick_bits, idx, 99)
        vals, _ = key.topk(5, dim=1, largest=False, sorted=True)
        return torch.where(vals < MAX_HAND, vals, -1)

    @torch.no_grad()
    def decode_action_picks(
        self,
        x: torch.Tensor,
        a_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hctx_np,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
        hand_info: tuple[torch.Tensor, ...],
        joker_h: torch.Tensor,
        *,
        amp: bool = False,
        pick_fn=None,
        pick_roll_nomask=None,
        greedy: bool = False,
        record: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decodes `(picks, lp_pk, sel_spec, pick_masks)` using `rust_mask` gate with split compiled `pick_roll_nomask` + eager masked fallback."""
        pick_fn = pick_fn or self.pick_cards
        dev = x.device
        use_amp = bool(amp and dev.type == "cuda")
        bsz = x.shape[0]
        vi = self.sel_vmap[a_t]
        lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
        sp_t = torch.stack([vi, lo_, hi_, el_], dim=1)

        mask_avail, gate_z, rmask = self._eval_rust_mask_gate(x, vi, hi_, hand_h, glob_h)
        if greedy:
            want_rust = gate_z >= 0.0
        else:
            want_rust = torch.bernoulli(torch.sigmoid(gate_z).clamp(0.0, 1.0)) > 0.5
        use_rust = mask_avail & want_rust

        need_ptr = (vi >= 0) & (hi_ >= 0) & ~use_rust
        pk = torch.full((bsz, 5), -1, dtype=torch.long, device=dev)
        lp_ptr = torch.zeros(bsz, dtype=torch.float32, device=dev)
        pm_ = torch.full((bsz, 5), HS.STOP_BIT if record else 0, dtype=torch.int32, device=dev)

        def _run_subset(sub_idx: torch.Tensor, *, use_mask: bool) -> None:
            if sub_idx.numel() == 0:
                return
            hi_sub = (hand_info[0].index_select(0, sub_idx), hand_info[1].index_select(0, sub_idx))
            if not use_mask and pick_roll_nomask is not None:
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    pk_out = pick_roll_nomask(
                        hand_h.index_select(0, sub_idx),
                        glob_h.index_select(0, sub_idx),
                        vi.index_select(0, sub_idx),
                        lo_.index_select(0, sub_idx),
                        hi_.index_select(0, sub_idx),
                        el_.index_select(0, sub_idx),
                        hi_sub[0],
                        hi_sub[1],
                        joker_h.index_select(0, sub_idx),
                        greedy=greedy,
                        record=record,
                    )
            else:
                tgt_sub = self.sel_ht[vi.index_select(0, sub_idx).clamp(min=0)]
                if use_mask:
                    hctx_sub_np = None if hctx_np is None else np.asarray(hctx_np)[sub_idx.cpu().numpy()]
                    msk = HS.HandMasker(hctx_t.index_select(0, sub_idx), tgt_sub, boss=True, ctx_host=hctx_sub_np)
                else:
                    msk = None
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    pk_out = pick_fn(
                        hand_h.index_select(0, sub_idx),
                        glob_h.index_select(0, sub_idx),
                        vi.index_select(0, sub_idx),
                        lo_.index_select(0, sub_idx),
                        hi_.index_select(0, sub_idx),
                        el_.index_select(0, sub_idx),
                        hand_info=hi_sub,
                        masker=msk,
                        record=record,
                        joker_h=joker_h.index_select(0, sub_idx),
                        greedy=greedy,
                    )
            if record:
                pk_s, lp_s, _, pm_s = pk_out
                pm_.index_copy_(0, sub_idx, pm_s)
            else:
                pk_s, lp_s, _ = pk_out
            pk.index_copy_(0, sub_idx, pk_s)
            lp_ptr.index_copy_(0, sub_idx, lp_s.float())

        if pick_roll_nomask is not None:
            # Fast split: compile-accelerated no-mask path handles ~75-85% of picks; HandMasker only touches declared hands.
            has_tgt = self.sel_ht[vi.clamp(min=0)] >= 0
            idx_nm = torch.nonzero(need_ptr & ~has_tgt, as_tuple=False).squeeze(1)
            idx_mk = torch.nonzero(need_ptr & has_tgt, as_tuple=False).squeeze(1)
            _run_subset(idx_nm, use_mask=False)
            _run_subset(idx_mk, use_mask=True)
        else:
            ptr_idx = torch.nonzero(need_ptr, as_tuple=False).squeeze(1)
            if ptr_idx.numel() > 0:
                tgt_sub = self.sel_ht[vi.index_select(0, ptr_idx).clamp(min=0)]
                _run_subset(ptr_idx, use_mask=bool((tgt_sub >= 0).any().item()))

        if self.rust_mask is not None:
            rust_pk = self._rmask_to_picks(rmask, hctx_t=hctx_t, x=x)
            pk = torch.where(use_rust[:, None], rust_pk, pk)
            if record:
                pm_ = pm_.clone()
                pm_[:, 0] = torch.where(use_rust, pm_[:, 0] | HS.RUST_MASK_BIT, pm_[:, 0])

        lp_gate = torch.where(
            mask_avail,
            torch.where(use_rust, F.logsigmoid(gate_z), F.logsigmoid(-gate_z)),
            torch.zeros_like(gate_z),
        )
        lp_pk = lp_gate + torch.where(need_ptr, lp_ptr.float(), torch.zeros_like(lp_ptr))
        return pk, lp_pk, sp_t, pm_

    @torch.no_grad()
    def act(
        self,
        x,
        mask,
        spec_t,
        hctx_t,
        hctx_np=None,
        amp: bool = False,
        pick_fn=None,
        pick_roll_nomask=None,
        greedy: bool = False,
        action_temp: torch.Tensor | float = 1.0,
        return_behav_lp: bool = False,
    ):
        """Samples (or takes greedy argmax when `greedy=True`) an action and its card picks."""
        with torch.autocast("cuda", torch.bfloat16, enabled=amp and x.device.type == "cuda"):
            out = self(x, extra=True)
            logits, v = out[0], out[1]
            lp_a, _ = self.action_dist(logits, out[3], mask)
        if greedy:
            a = lp_a.argmax(-1)
            lp = lp_a.gather(1, a[:, None]).squeeze(1)
            mu_lp = lp
        elif isinstance(action_temp, torch.Tensor) or float(action_temp) != 1.0:
            if isinstance(action_temp, torch.Tensor):
                t = action_temp.to(lp_a.device, dtype=torch.float32).clamp(min=1e-3)[:, None]
            else:
                t = max(1e-3, float(action_temp))
            mu_lp_a = F.log_softmax((lp_a.float() / t).masked_fill(~mask, -1e9), dim=-1)
            a = _sample_categorical_lp(mu_lp_a)
            lp = lp_a.gather(1, a[:, None]).squeeze(1)
            mu_lp = mu_lp_a.gather(1, a[:, None]).squeeze(1).to(lp.dtype)
        else:
            a = _sample_categorical_lp(lp_a)
            lp = lp_a.gather(1, a[:, None]).squeeze(1)
            mu_lp = lp
        pk, lp_pk, sp_t, pm_ = self.decode_action_picks(
            x,
            a,
            spec_t,
            hctx_t,
            hctx_np,
            out[2],
            out[3],
            out[4],
            out[5],
            amp=amp,
            pick_fn=pick_fn,
            pick_roll_nomask=pick_roll_nomask,
            greedy=greedy,
            record=True,
        )
        lp = lp + lp_pk
        if return_behav_lp:
            return a, lp, v.float(), pk, sp_t, pm_, (mu_lp + lp_pk)
        return a, lp, v.float(), pk, sp_t, pm_

    def act_greedy(self, x, mask, spec_t, hctx_t, hctx_np=None, amp: bool = False, pick_fn=None):
        """Deterministic argmax inference matching RL simulation action decoding."""
        return self.act(x, mask, spec_t, hctx_t, hctx_np=hctx_np, amp=amp, pick_fn=pick_fn, greedy=True)

    @torch.no_grad()
    def predict_value_and_aux(
        self, x: torch.Tensor, *, amp: bool = False
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Returns `(value (B,), (p_win, p_ante, pred_dlr) | None)` for rollout bootstrapping."""
        use_amp = amp and x.device.type == "cuda"
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out = self(x, extra=True)
            v = out[1].float()
            if self.aux is None:
                return v, None
            ro = out[3][:, 0]
            lw, la, pd = self.aux(ro)
            return v, (torch.sigmoid(lw), torch.sigmoid(la), pd)

    @torch.no_grad()
    def predict_value_oof(
        self, x: torch.Tensor, seed_folds: torch.Tensor | None = None, *, amp: bool = False
    ) -> torch.Tensor:
        """Evaluates scalar value cleanly, using out-of-fold cross-fitted heads when enabled."""
        use_amp = bool(amp and x.device.type == "cuda")
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            if self.critic_folds is not None:
                _, _, fold_logits = self(x, extra=False, return_folds=True)
                v_folds = self.critic_folds.values_from_logits(fold_logits)
                return self.critic_folds.aggregate_oof(v_folds, seed_folds)
            _, val_t = self(x, extra=False)
            return val_t.float()

    @torch.no_grad()
    def predict_value_lcb(
        self,
        x: torch.Tensor,
        seed_folds: torch.Tensor | None = None,
        *,
        lcb_beta: float = 0.5,
        amp: bool = False,
    ) -> torch.Tensor:
        """Evaluates LCB `(mean - lcb_beta * std)` across cross-fitted critic heads."""
        use_amp = bool(amp and x.device.type == "cuda")
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            if self.critic_folds is not None:
                _, _, fold_logits = self(x, extra=False, return_folds=True)
                v_folds = self.critic_folds.values_from_logits(fold_logits)
                return self.critic_folds.aggregate_lcb(v_folds, seed_folds, lcb_beta=lcb_beta)
            _, val_t = self(x, extra=False)
            return val_t.float()

    def evaluate_actions(
        self,
        xb,
        mb_mask,
        mb_a,
        mb_sp,
        mb_pk,
        mb_pm,
        amp: bool = False,
        pick_fn=None,
        return_extras: bool = False,
        ent_mask: torch.Tensor | None = None,
        return_fold_logits: bool = False,
        set_invariant: bool = False,
    ):
        """Teacher-forced `(logp, value, summed entropy)` (or plus `(v_logits, aux_preds)` when `return_extras=True`)."""
        pick_fn = pick_fn or self.pick_cards
        use_amp = amp and xb.device.type == "cuda"
        use_folds = bool(return_fold_logits and self.critic_folds is not None)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out = self(xb, extra=True, return_folds=use_folds)
            fold_logits = out[6] if (use_folds and len(out) > 6) else None
            logits, v = out[0], out[1]
            ro = out[3][:, 0]
            lp_all, ent_a = self.action_dist(logits, ro, mb_mask)
            v_logits = self.v_dist.forward_logits(ro) if (return_extras and self.v_dist is not None) else None
            aux_preds = self.aux.forward_all(ro) if (return_extras and self.aux is not None) else None
        v = v.float()
        lp = lp_all.gather(1, mb_a[:, None]).squeeze(1)

        used_rust, pm_clean = self.strip_rust_mask_flag(mb_pm)
        mask_avail, gate_z, _ = self._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], out[2], out[3])
        used_rust_valid = used_rust & mask_avail
        hi_pk = torch.where(used_rust_valid, -1, mb_sp[:, 2])

        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            _, lp_pk, ent_pk = pick_fn(
                out[2],
                out[3],
                mb_sp[:, 0],
                mb_sp[:, 1],
                hi_pk,
                mb_sp[:, 3],
                picks=mb_pk,
                hand_info=out[4],
                pmask=pm_clean,
                joker_h=out[5],
                set_invariant=set_invariant,
            )
        lp_gate = torch.where(
            mask_avail,
            torch.where(used_rust_valid, F.logsigmoid(gate_z), F.logsigmoid(-gate_z)),
            torch.zeros_like(gate_z),
        )
        p_use = torch.sigmoid(gate_z)
        ent_gate = torch.where(
            mask_avail,
            -(p_use * F.logsigmoid(gate_z) + (1.0 - p_use) * F.logsigmoid(-gate_z)),
            torch.zeros_like(gate_z),
        )
        is_reorder = mb_sp[:, 0] == self.sel_verb_reorder_jokers
        ent_pk = torch.where(is_reorder, torch.zeros_like(ent_pk), ent_pk)
        lp_total = lp + lp_gate + torch.where(used_rust_valid, torch.zeros_like(lp_pk), lp_pk)
        if ent_mask is not None:
            em = ent_mask.float()
            ent_total = (ent_a * em).sum() + (ent_gate * em).sum() + (ent_pk * em).sum()
        else:
            ent_total = ent_a.sum() + ent_gate.sum() + ent_pk.sum()
        if return_fold_logits:
            return lp_total, v, ent_total, v_logits, aux_preds, fold_logits
        if return_extras:
            return lp_total, v, ent_total, v_logits, aux_preds
        return lp_total, v, ent_total

    @staticmethod
    def augment_discard_picks(mb_sp: torch.Tensor, mb_pk: torch.Tensor, mb_pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly permutes picks on unordered `DISCARD` rows and rebuilds exact step bitmasks."""
        pk_in = mb_pk
        pm_in = mb_pm
        is_disc = (mb_sp[:, 0] == 1) & (mb_sp[:, 2] >= 0)
        if not is_disc.any():
            return pk_in, pm_in
        pk_in = mb_pk.clone()
        pm_in = mb_pm.clone()
        valid = pk_in >= 0
        rnd = torch.rand(pk_in.shape, device=pk_in.device).masked_fill(~valid, 2.0)
        perm_pk = pk_in.gather(1, rnd.argsort(dim=1))
        pk_in = torch.where(is_disc[:, None], perm_pk, pk_in)
        d_idx = is_disc.nonzero(as_tuple=True)[0]
        d_pk = pk_in[d_idx]
        d_lo = mb_sp[d_idx, 1]
        d_hi = mb_sp[d_idx, 2]
        d_ok = ((mb_sp[d_idx, 3][:, None] >> torch.arange(MAX_HAND, device=pk_in.device)) & 1).bool()
        d_chosen = torch.zeros(len(d_idx), MAX_HAND, dtype=torch.bool, device=pk_in.device)
        d_done = torch.zeros(len(d_idx), dtype=torch.bool, device=pk_in.device)
        d_pms = []
        for k in range(5):
            cnt_ok = k < d_hi
            allow_c = d_ok & ~d_chosen & cnt_ok[:, None] & ~d_done[:, None]
            allow_s = (k >= d_lo) | d_done | ~allow_c.any(1)
            d_pms.append(HS.pack_allow(torch.cat([allow_c, allow_s[:, None]], dim=1)))
            ck = d_pk[:, k]
            has_c = (ck >= 0) & ~d_done
            d_chosen = d_chosen | (F.one_hot(ck.clamp(min=0, max=MAX_HAND - 1), MAX_HAND).bool() & has_c[:, None])
            d_done = d_done | ~has_c
        pm_in[d_idx] = torch.stack(d_pms, dim=1)
        return pk_in, pm_in

    def bc_loss(
        self,
        xb: torch.Tensor,
        mb_mask: torch.Tensor,
        mb_a: torch.Tensor,
        mb_sp: torch.Tensor,
        mb_pk: torch.Tensor,
        mb_pm: torch.Tensor,
        *,
        label_smoothing: float = 0.0,
        pick_weight: float = 1.0,
        amp: bool = False,
        pick_fn=None,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Supervised Behavior Cloning loss and accuracy breakdown on factored `(action, picks)`."""
        pick_fn = pick_fn or self.pick_cards
        use_amp = amp and xb.device.type == "cuda"
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out = self(xb, extra=True)
            logits, v = out[0], out[1]
            lp_all, ent_a = self.action_dist(logits, out[3], mb_mask)
        v = v.float()

        action_nll = -lp_all.gather(1, mb_a[:, None]).squeeze(1)
        if label_smoothing > 0.0:
            n_legal = mb_mask.sum(1).clamp(min=1).float()
            uniform_loss = -(lp_all.masked_fill(~mb_mask, 0.0).sum(1) / n_legal)
            action_loss_vec = (1.0 - label_smoothing) * action_nll + label_smoothing * uniform_loss
        else:
            action_loss_vec = action_nll

        if self.training:
            pk_in, pm_in = self.augment_discard_picks(mb_sp, mb_pk, mb_pm)
        else:
            pk_in, pm_in = mb_pk, mb_pm

        used_rust, pm_clean = self.strip_rust_mask_flag(pm_in)
        mask_avail, gate_z, _ = self._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], out[2], out[3])
        used_rust_valid = used_rust & mask_avail
        hi_pk = torch.where(used_rust_valid, -1, mb_sp[:, 2])

        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            _, lp_pk, ent_pk, pick_match = pick_fn(
                out[2].float(),
                out[3].float(),
                mb_sp[:, 0],
                mb_sp[:, 1],
                hi_pk,
                mb_sp[:, 3],
                picks=pk_in,
                hand_info=out[4],
                pmask=pm_clean,
                joker_h=out[5].float(),
                return_match=True,
                set_invariant=True,
            )

        gate_nll = F.binary_cross_entropy_with_logits(gate_z, used_rust_valid.float(), reduction="none")
        active_pick = (mb_sp[:, 0] >= 0) & (mb_sp[:, 2] >= 0)
        active_ptr = active_pick & ~used_rust_valid
        pick_nll = torch.where(mask_avail, gate_nll, torch.zeros_like(gate_nll)) + torch.where(
            active_ptr, -lp_pk.float(), torch.zeros_like(lp_pk, dtype=torch.float32)
        )
        total_loss_vec = action_loss_vec + float(pick_weight) * pick_nll
        if sample_weights is not None:
            sw = sample_weights.float() / sample_weights.float().mean().clamp(min=1e-6)
            loss_scalar = (total_loss_vec * sw).mean()
        else:
            loss_scalar = total_loss_vec.mean()

        with torch.no_grad():
            pred_a = lp_all.argmax(dim=1)
            top1_ok = pred_a == mb_a
            k3 = min(3, lp_all.shape[1])
            top3_ok = (lp_all.topk(k3, dim=1).indices == mb_a[:, None]).any(dim=1)
            gate_ok = torch.where(mask_avail, (gate_z >= 0.0) == used_rust_valid, torch.ones_like(active_pick))
            ptr_ok = torch.where(active_ptr, pick_match, torch.ones_like(active_pick))
            joint_match = gate_ok & ptr_ok
            full_ok = top1_ok & joint_match
            confidence = lp_all.gather(1, pred_a[:, None]).squeeze(1).exp()
            target_prob = (-action_nll).exp()

        return {
            "loss": loss_scalar,
            "lp_all": lp_all,
            "action_ce": action_nll.mean().detach(),
            "pick_ce": pick_nll.mean().detach(),
            "top1_ok": top1_ok,
            "top3_ok": top3_ok,
            "pick_ok": joint_match,
            "active_pick": active_pick,
            "full_ok": full_ok,
            "entropy": ent_a.mean().detach(),
            "pick_entropy": ent_pk.mean().detach(),
            "confidence": confidence,
            "target_prob": target_prob,
            "pred_v": v.detach(),
        }

    def score_combat_arms(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        arm_masks: torch.Tensor,
        arm_is_disc: torch.Tensor,
        arm_feats: torch.Tensor,
        arm_valid: torch.Tensor,
        *,
        amp: bool = False,
        out6: tuple[Any, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Scores `(K_arms <= 512)` Play/Discard subsets jointly with non-arm legal actions."""
        if self.combat_scorer is None:
            raise RuntimeError("Policy.combat_scorer is None (initialize with combat_arm_dim > 0)")
        use_amp = bool(amp and x.device.type == "cuda")
        if out6 is None:
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out6 = self(x, extra=True)
        logits, v, hand_h, sel_h, _, joker_h = out6[:6]
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            lp_a, _ = self.action_dist(logits, sel_h, mask)
        hand_present = self.part(x, "hand")[..., 0] > 0
        joker_present = self.part(x, "jokers")[..., 0] > 0
        p_ids = self.play_action_ids
        p_masked = lp_a.index_select(1, p_ids).masked_fill(~mask.index_select(1, p_ids), -1e9)
        base_play_lp = torch.logsumexp(p_masked, dim=-1)
        base_disc_lp = torch.where(
            mask[:, self.disc_action_id],
            lp_a[:, self.disc_action_id],
            torch.full_like(lp_a[:, self.disc_action_id], -1e9),
        )
        arm_logits = self.combat_scorer(
            hand_h,
            sel_h,
            joker_h,
            hand_present,
            joker_present,
            arm_masks,
            arm_is_disc,
            arm_feats,
            arm_valid,
            base_play_lp=base_play_lp,
            base_disc_lp=base_disc_lp,
        )
        lp_arms, lp_other, has_arms = joint_combat_log_probs(
            arm_logits,
            arm_valid,
            lp_a,
            mask,
            p_ids,
            self.disc_action_id,
        )
        return {
            "arm_logits": arm_logits,
            "lp_arms": lp_arms,
            "lp_other": lp_other,
            "lp_a": lp_a,
            "has_arms": has_arms,
            "v": v.float(),
            "hand_h": hand_h,
            "sel_h": sel_h,
            "hand_info": out6[4],
            "joker_h": joker_h,
        }

    @torch.no_grad()
    def act_combat_arms(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hctx_np: np.ndarray | None,
        arm_masks: torch.Tensor,
        arm_is_disc: torch.Tensor,
        arm_actions: torch.Tensor,
        arm_picks: torch.Tensor,
        arm_feats: torch.Tensor,
        arm_valid: torch.Tensor,
        *,
        amp: bool = False,
        greedy: bool = True,
        temp: float = 1.0,
        pick_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects unified `(action, picks)` across enumerated Play/Discard arms + consumables/reorder."""
        scored = self.score_combat_arms(
            x,
            mask,
            arm_masks,
            arm_is_disc,
            arm_feats,
            arm_valid,
            amp=amp,
        )
        lp_arms = scored["lp_arms"]
        lp_other = scored["lp_other"]
        has_arms = scored["has_arms"]
        k_arms = lp_arms.shape[1]
        unified_lp = torch.cat([lp_arms, lp_other], dim=1)
        bsz = x.shape[0]
        dev = x.device

        if greedy:
            choice = unified_lp.argmax(dim=1)
        else:
            t = max(1e-3, float(temp))
            logits_u = (unified_lp / t).masked_fill(unified_lp <= -1e8, -1e9)
            choice = torch.multinomial(F.softmax(logits_u, dim=-1), 1, True).squeeze(1)

        is_arm_choice = has_arms & (choice < k_arms)
        arm_idx = choice.clamp(max=max(0, k_arms - 1))
        chosen_lp = unified_lp.gather(1, choice[:, None]).squeeze(1)

        a_arm = arm_actions.long().gather(1, arm_idx[:, None]).squeeze(1)
        pk_arm = arm_picks.long().gather(1, arm_idx[:, None, None].expand(-1, 1, 5)).squeeze(1)

        a_out = a_arm.clone()
        pk_out = pk_arm.clone()
        lp_out = chosen_lp.clone()

        fallback_mask = ~is_arm_choice
        if bool(fallback_mask.any().item()):
            fb_idx = torch.nonzero(fallback_mask, as_tuple=False).squeeze(1)
            lp_fb = scored["lp_a"].index_select(0, fb_idx)
            fb_has_arms = has_arms.index_select(0, fb_idx)
            # For rows that had arms but chose a non-arm action (`USE_CONS_*` / `REORDER_JOKERS`), use choice - k_arms.
            fb_act = torch.where(
                fb_has_arms,
                (choice.index_select(0, fb_idx) - k_arms).clamp(min=0),
                lp_fb.argmax(dim=1) if greedy else torch.multinomial(lp_fb.exp(), 1, True).squeeze(1),
            )
            fb_hctx_np = hctx_np[fb_idx.cpu().numpy()] if hctx_np is not None else None
            pk_fb, lp_pk_fb, _, _ = self.decode_action_picks(
                x.index_select(0, fb_idx),
                fb_act,
                spec_t.index_select(0, fb_idx),
                hctx_t.index_select(0, fb_idx),
                fb_hctx_np,
                scored["hand_h"].index_select(0, fb_idx),
                scored["sel_h"].index_select(0, fb_idx),
                (scored["hand_info"][0].index_select(0, fb_idx), scored["hand_info"][1].index_select(0, fb_idx)),
                scored["joker_h"].index_select(0, fb_idx),
                amp=amp,
                pick_fn=pick_fn,
                greedy=greedy,
                record=False,
            )
            a_out.index_copy_(0, fb_idx, fb_act)
            pk_out.index_copy_(0, fb_idx, pk_fb)
            fb_lp_tot = lp_fb.gather(1, fb_act[:, None]).squeeze(1) + lp_pk_fb
            lp_out.index_copy_(0, fb_idx, fb_lp_tot)

        return a_out, pk_out, lp_out, torch.where(is_arm_choice, arm_idx, torch.full_like(arm_idx, -1))
