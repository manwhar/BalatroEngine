"""Comprehensive 10,000-game Gold Stake Bot Audit (apples-to-apples with BU reference).

Tracks all metrics from `tools/audit_bu_reference.py` directly from `BalatroVecEnv.obs_buffer`
(zero peeking, exact `OBS=9487` layout) plus sim-only diagnostics (lethal-avail misses,
`REORDER_JOKERS`, `TRIGGER_JOKER`, and reservoir examples of key anomalies).

Usage:
    python -m tools.audit_bot_10k \
      --weights training/weights/rl_d512_rolemat_v3_leg2_500m/ckpt.pt \
      --episodes 10000 --seed 500000 --compile \
      --out-json tools/audit_leg2_bot_10k.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroVecEnv, DECKS, HANDS, IDS, VOUCHER_KEYS, obs_layout

_CENTER_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["center"].items()}
_TAG_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["tag"].items()}
_BLIND_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["blind"].items()}
_DOUBLE_TAG_OBS = int(IDS["tag"]["tag_double"]) + 1
_DC_VOUCH_IDX = VOUCHER_KEYS.index("v_directors_cut")
_RETCON_VOUCH_IDX = VOUCHER_KEYS.index("v_retcon")

_JOKER_OBS_SET = {oid for oid, k in _CENTER_OBS_TO_KEY.items() if k.startswith("j_")}
_CONS_OBS_SET = {oid for oid, k in _CENTER_OBS_TO_KEY.items() if k.startswith("c_") and k != "c_base"}
_VOUCH_OBS_SET = {oid for oid, k in _CENTER_OBS_TO_KEY.items() if k.startswith("v_")}
_BOOST_OBS_TO_NORM = {
    oid: re.sub(r"_[0-9]+$", "", k)
    for oid, k in _CENTER_OBS_TO_KEY.items()
    if k.startswith("p_")
}
_ENH_OBS = {k: int(v) + 1 for k, v in IDS["center"].items() if k.startswith("m_")}
_SEAL_GOLD, _SEAL_RED, _SEAL_BLUE, _SEAL_PURPLE = 1, 2, 3, 4

ENH_NAMES = ["base", "bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky"]
ED_NAMES = ["none", "foil", "holo", "polychrome", "negative"]
SEAL_NAMES = ["none", "gold", "red", "blue", "purple"]
_HAND_KEY_TO_BU = {
    "Flush Five": "Flush Five",
    "Flush House": "Flush House",
    "Five of a Kind": "Five of a Kind",
    "Straight Flush": "Straight Flush",
    "Four of a Kind": "Four of a Kind",
    "Full House": "Full House",
    "Flush": "Flush",
    "Straight": "Straight",
    "Three of a Kind": "Three of a Kind",
    "Two Pair": "Two Pair",
    "Pair": "Pair",
    "High Card": "High Card",
}

_ACT_PLAY = ACTION_INDEX["PLAY"]
_ACT_DISCARD = ACTION_INDEX["DISCARD"]
_ACT_SELECT_BLIND = ACTION_INDEX["SELECT_BLIND"]
_ACT_SKIP_BLIND = ACTION_INDEX["SKIP_BLIND"]
_ACT_REROLL_BOSS = ACTION_INDEX["REROLL_BOSS"]
_ACT_END_SHOP = ACTION_INDEX["END_SHOP"]
_ACT_REROLL = ACTION_INDEX["REROLL"]
_ACT_BUY_0 = ACTION_INDEX["BUY_0"]
_ACT_BUY_USE_0 = ACTION_INDEX["BUY_USE_0"]
_ACT_REDEEM_0 = ACTION_INDEX["REDEEM_0"]
_ACT_OPEN_0 = ACTION_INDEX["OPEN_0"]
_ACT_PICK_0 = ACTION_INDEX["PICK_0"]
_ACT_SKIP_PACK = ACTION_INDEX["SKIP_PACK"]
_ACT_SELL_J_0 = ACTION_INDEX["SELL_JOKER_0"]
_ACT_SELL_C_0 = ACTION_INDEX["SELL_CONS_0"]
_ACT_USE_C_0 = ACTION_INDEX["USE_CONS_0"]
_ACT_J_FRONT_0 = ACTION_INDEX["JOKER_FRONT_0"]
_ACT_REORDER = ACTION_INDEX["REORDER_JOKERS"]
_PLAY_ANY_MASK = np.zeros(len(ACTIONS), dtype=bool)
_PLAY_ANY_MASK[_ACT_PLAY] = True
for _a in ACTIONS:
    if _a.startswith("PLAY_"):
        _PLAY_ANY_MASK[ACTION_INDEX[_a]] = True

_PACK_STATE_TO_TYPE = {4: "tarot", 5: "planet", 6: "spectral", 7: "standard", 8: "buffoon"}


def _sticker_bucket(eternal: bool, perishable: bool, rental: bool) -> str:
    if eternal and rental:
        return "eternal+rental"
    if perishable and rental:
        return "perishable+rental"
    if eternal:
        return "eternal"
    if perishable:
        return "perishable"
    if rental:
        return "rental"
    return "clean"


def _ante_bucket(ante: int) -> str:
    if ante <= 1:
        return "A1"
    if ante <= 4:
        return "A2-4"
    return "A5-8"


def _blueprint_targets(jkeys: list[str]) -> set[str]:
    targets: set[str] = set()
    for i, k in enumerate(jkeys):
        if k == "j_blueprint":
            seen = {i}
            cur = i + 1
            while 0 <= cur < len(jkeys):
                ck = jkeys[cur]
                if ck == "j_blueprint":
                    nxt = cur + 1
                elif ck == "j_brainstorm":
                    nxt = 0
                else:
                    if ck:
                        targets.add(ck)
                    break
                if nxt in seen or nxt >= len(jkeys):
                    break
                seen.add(nxt)
                cur = nxt
        elif k == "j_brainstorm":
            seen = {i}
            cur = 0
            while 0 <= cur < len(jkeys):
                ck = jkeys[cur]
                if ck == "j_brainstorm":
                    break
                elif ck == "j_blueprint":
                    if cur in seen:
                        break
                    seen.add(cur)
                    cur += 1
                else:
                    if ck:
                        targets.add(ck)
                    break
    return targets


def _dd_float() -> dict[str, float]:
    return defaultdict(float)


def _new_acc() -> dict[str, Any]:
    return {
        "games": 0,
        "wins": 0,
        "loss_antes": [],
        "joker_shop_offered": Counter(),
        "joker_shop_bought": Counter(),
        "joker_pack_offered": Counter(),
        "joker_pack_picked": Counter(),
        "joker_sold": Counter(),
        "joker_rounds_held": Counter(),
        "sticker_shop_offered": Counter(),
        "sticker_shop_bought": Counter(),
        "sticker_pack_offered": Counter(),
        "sticker_pack_picked": Counter(),
        "sticker_sold": Counter(),
        "sticker_rounds_held": Counter(),
        "perish_sold_t1": 0,
        "perish_sold_other": 0,
        "perish_expired": 0,
        "rental_bought_total": 0,
        "rental_churn_same_shop": 0,
        "jokers_held_by_ante_sum": defaultdict(float),
        "jokers_held_by_ante_cnt": Counter(),
        "cons_shop_offered": Counter(),
        "cons_shop_bought": Counter(),
        "cons_shop_buy_use": Counter(),
        "cons_used": Counter(),
        "cons_sold": Counter(),
        "cons_pack_offered": Counter(),
        "cons_pack_picked": Counter(),
        "cons_pack_used_in_pack": Counter(),
        "booster_offered": Counter(),
        "booster_opened": Counter(),
        "pack_opened_by_type": Counter(),
        "pack_skipped_by_type": Counter(),
        "voucher_offered": Counter(),
        "voucher_redeemed": Counter(),
        "tag_offered": Counter(),
        "tag_skipped": Counter(),
        "tag_offered_by_ante": defaultdict(Counter),
        "tag_skipped_by_ante": defaultdict(Counter),
        "tag_offered_by_dbl": defaultdict(Counter),
        "tag_skipped_by_dbl": defaultdict(Counter),
        "hand_by_ante": defaultdict(Counter),
        "hand_level_sum": defaultdict(_dd_float),
        "hand_level_cnt": Counter(),
        "deck_round_sum": defaultdict(_dd_float),
        "deck_round_cnt": Counter(),
        "deck_ante_sum": defaultdict(_dd_float),
        "deck_ante_cnt": Counter(),
        "econ_shop_entry_sum": defaultdict(float),
        "econ_shop_entry_cnt": Counter(),
        "econ_shop_exit_sum": defaultdict(float),
        "econ_shop_exit_cnt": Counter(),
        "econ_exit_ge25_cnt": 0,
        "econ_exit_a2p_tot": 0,
        "rerolls_total": 0,
        "shops_visited": 0,
        "loss_dollars_sum": 0.0,
        "loss_dollars_cnt": 0,
        "hands_per_blind_sum": defaultdict(float),
        "discards_per_blind_sum": defaultdict(float),
        "blinds_played_by_ante": Counter(),
        "r1_outcomes": Counter(),
        "boss_seen": Counter(),
        "boss_lost": Counter(),
        "boss_reroll_opp": 0,
        "boss_reroll_used": 0,
        "joker_stat_delta": defaultdict(_dd_float),
        "joker_act_cnt": Counter(),
        "joker_cond_opp": Counter(),
        "joker_cond_hit": Counter(),
        "bp_opp": Counter(),
        "bp_hit": Counter(),
        "seal_opp": Counter(),
        "seal_hit": Counter(),
        "total_actions": Counter(),
        "sim_extra": Counter(),
    }


def _record_deck_stats_row(acc: dict[str, Any], ds_row: np.ndarray, r: int, a: int, r_seen: set[int], a_seen: set[int]) -> None:
    need_r = 1 <= r <= 24 and r not in r_seen
    need_a = 1 <= a <= 8 and a not in a_seen
    if not need_r and not need_a:
        return
    tot = float(ds_row[0])
    if tot <= 0:
        return
    sr = ds_row[1:53].reshape(4, 13)
    suit_max = float(sr.sum(axis=1).max()) / tot
    rank_max = float(sr.sum(axis=0).max())
    enhs = ds_row[53:62]
    eds = ds_row[62:67]
    seals = ds_row[67:72]
    snap = {
        "total": tot,
        "enh_any": float(enhs[1:].sum()),
        "ed_any": float(eds[1:].sum()),
        "seal_any": float(seals[1:].sum()),
        "max_suit_share": suit_max,
        "max_rank_cnt": rank_max,
        "faces": float(ds_row[102]),
        "perma_bonus": float(ds_row[101]),
    }
    for idx_e, en in enumerate(ENH_NAMES):
        snap[f"enh_{en}"] = float(enhs[idx_e])
    for idx_ed, ed in enumerate(ED_NAMES):
        snap[f"ed_{ed}"] = float(eds[idx_ed])
    for idx_s, sl in enumerate(SEAL_NAMES):
        snap[f"seal_{sl}"] = float(seals[idx_s])
    if need_r:
        r_seen.add(r)
        acc["deck_round_cnt"][r] += 1
        dsum = acc["deck_round_sum"][r]
        for k, v in snap.items():
            dsum[k] += v
    if need_a:
        a_seen.add(a)
        acc["deck_ante_cnt"][a] += 1
        asum = acc["deck_ante_sum"][a]
        for k, v in snap.items():
            asum[k] += v


def _finalize_acc(acc: dict[str, Any]) -> dict[str, Any]:
    g = max(1, int(acc["games"]))
    return {
        "games": int(acc["games"]),
        "wins": int(acc["wins"]),
        "win_rate": float(acc["wins"]) / g,
        "loss_antes": dict(Counter(acc["loss_antes"])),
        "joker_shop_offered": dict(acc["joker_shop_offered"]),
        "joker_shop_bought": dict(acc["joker_shop_bought"]),
        "joker_pack_offered": dict(acc["joker_pack_offered"]),
        "joker_pack_picked": dict(acc["joker_pack_picked"]),
        "joker_sold": dict(acc["joker_sold"]),
        "joker_rounds_held": dict(acc["joker_rounds_held"]),
        "sticker_shop_offered": dict(acc["sticker_shop_offered"]),
        "sticker_shop_bought": dict(acc["sticker_shop_bought"]),
        "sticker_pack_offered": dict(acc["sticker_pack_offered"]),
        "sticker_pack_picked": dict(acc["sticker_pack_picked"]),
        "sticker_sold": dict(acc["sticker_sold"]),
        "sticker_rounds_held": dict(acc["sticker_rounds_held"]),
        "perish_sold_t1": int(acc["perish_sold_t1"]),
        "perish_sold_other": int(acc["perish_sold_other"]),
        "perish_expired": int(acc["perish_expired"]),
        "rental_bought_total": int(acc["rental_bought_total"]),
        "rental_churn_same_shop": int(acc["rental_churn_same_shop"]),
        "jokers_held_by_ante": {
            str(a): float(acc["jokers_held_by_ante_sum"][a]) / max(1, acc["jokers_held_by_ante_cnt"][a])
            for a in sorted(acc["jokers_held_by_ante_cnt"])
        },
        "cons_shop_offered": dict(acc["cons_shop_offered"]),
        "cons_shop_bought": dict(acc["cons_shop_bought"]),
        "cons_shop_buy_use": dict(acc["cons_shop_buy_use"]),
        "cons_used": dict(acc["cons_used"]),
        "cons_sold": dict(acc["cons_sold"]),
        "cons_pack_offered": dict(acc["cons_pack_offered"]),
        "cons_pack_picked": dict(acc["cons_pack_picked"]),
        "cons_pack_used_in_pack": dict(acc["cons_pack_used_in_pack"]),
        "booster_offered": dict(acc["booster_offered"]),
        "booster_opened": dict(acc["booster_opened"]),
        "pack_opened_by_type": dict(acc["pack_opened_by_type"]),
        "pack_skipped_by_type": dict(acc["pack_skipped_by_type"]),
        "voucher_offered": dict(acc["voucher_offered"]),
        "voucher_redeemed": dict(acc["voucher_redeemed"]),
        "tag_offered": dict(acc["tag_offered"]),
        "tag_skipped": dict(acc["tag_skipped"]),
        "tag_offered_by_ante": {k: dict(v) for k, v in acc["tag_offered_by_ante"].items()},
        "tag_skipped_by_ante": {k: dict(v) for k, v in acc["tag_skipped_by_ante"].items()},
        "tag_offered_by_dbl": {k: dict(v) for k, v in acc["tag_offered_by_dbl"].items()},
        "tag_skipped_by_dbl": {k: dict(v) for k, v in acc["tag_skipped_by_dbl"].items()},
        "hand_by_ante": {str(k): dict(v) for k, v in sorted(acc["hand_by_ante"].items())},
        "hand_level_mean": {
            str(a): {hk: float(hv) / max(1, acc["hand_level_cnt"][a]) for hk, hv in acc["hand_level_sum"][a].items()}
            for a in sorted(acc["hand_level_cnt"])
        },
        "deck_round_mean": {
            str(r): {dk: float(dv) / max(1, acc["deck_round_cnt"][r]) for dk, dv in acc["deck_round_sum"][r].items()}
            for r in sorted(acc["deck_round_cnt"])
        },
        "deck_ante_mean": {
            str(a): {dk: float(dv) / max(1, acc["deck_ante_cnt"][a]) for dk, dv in acc["deck_ante_sum"][a].items()}
            for a in sorted(acc["deck_ante_cnt"])
        },
        "econ": {
            "shop_entry_by_ante": {
                str(a): float(acc["econ_shop_entry_sum"][a]) / max(1, acc["econ_shop_entry_cnt"][a])
                for a in sorted(acc["econ_shop_entry_cnt"])
            },
            "shop_exit_by_ante": {
                str(a): float(acc["econ_shop_exit_sum"][a]) / max(1, acc["econ_shop_exit_cnt"][a])
                for a in sorted(acc["econ_shop_exit_cnt"])
            },
            "exit_ge25_rate_a2p": float(acc["econ_exit_ge25_cnt"]) / max(1, acc["econ_exit_a2p_tot"]),
            "exit_ge25_cnt": int(acc["econ_exit_ge25_cnt"]),
            "exit_a2p_tot": int(acc["econ_exit_a2p_tot"]),
            "rerolls_per_game": float(acc["rerolls_total"]) / g,
            "rerolls_per_shop": float(acc["rerolls_total"]) / max(1, acc["shops_visited"]),
            "shops_per_game": float(acc["shops_visited"]) / g,
            "mean_loss_dollars": float(acc["loss_dollars_sum"]) / max(1, acc["loss_dollars_cnt"]),
        },
        "pacing": {
            "hands_per_blind_by_ante": {
                str(a): float(acc["hands_per_blind_sum"][a]) / max(1, acc["blinds_played_by_ante"][a])
                for a in sorted(acc["blinds_played_by_ante"])
            },
            "discards_per_blind_by_ante": {
                str(a): float(acc["discards_per_blind_sum"][a]) / max(1, acc["blinds_played_by_ante"][a])
                for a in sorted(acc["blinds_played_by_ante"])
            },
            "blinds_played_by_ante": {str(a): int(c) for a, c in sorted(acc["blinds_played_by_ante"].items())},
            "r1_outcomes": dict(acc["r1_outcomes"]),
        },
        "boss_seen": dict(acc["boss_seen"]),
        "boss_lost": dict(acc["boss_lost"]),
        "boss_reroll_opp": int(acc["boss_reroll_opp"]),
        "boss_reroll_used": int(acc["boss_reroll_used"]),
        "joker_stat_delta": {k: dict(v) for k, v in acc["joker_stat_delta"].items()},
        "joker_act_cnt": dict(acc["joker_act_cnt"]),
        "joker_cond_opp": dict(acc["joker_cond_opp"]),
        "joker_cond_hit": dict(acc["joker_cond_hit"]),
        "bp_opp": dict(acc["bp_opp"]),
        "bp_hit": dict(acc["bp_hit"]),
        "seal_opp": dict(acc["seal_opp"]),
        "seal_hit": dict(acc["seal_hit"]),
        "total_actions": dict(acc["total_actions"]),
        "sim_extra": dict(acc["sim_extra"]),
    }


def _merge_acc(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k in (
        "games", "wins", "perish_sold_t1", "perish_sold_other", "perish_expired",
        "rental_bought_total", "rental_churn_same_shop", "econ_exit_ge25_cnt",
        "econ_exit_a2p_tot", "rerolls_total", "shops_visited", "loss_dollars_cnt",
        "boss_reroll_opp", "boss_reroll_used",
    ):
        dst[k] += src[k]
    dst["loss_dollars_sum"] += src["loss_dollars_sum"]
    dst["loss_antes"].extend(src["loss_antes"])
    for k in (
        "joker_shop_offered", "joker_shop_bought", "joker_pack_offered", "joker_pack_picked",
        "joker_sold", "joker_rounds_held", "sticker_shop_offered", "sticker_shop_bought",
        "sticker_pack_offered", "sticker_pack_picked", "sticker_sold", "sticker_rounds_held",
        "jokers_held_by_ante_cnt", "cons_shop_offered", "cons_shop_bought", "cons_shop_buy_use",
        "cons_used", "cons_sold", "cons_pack_offered", "cons_pack_picked", "cons_pack_used_in_pack",
        "booster_offered", "booster_opened", "pack_opened_by_type", "pack_skipped_by_type",
        "voucher_offered", "voucher_redeemed", "tag_offered", "tag_skipped",
        "hand_level_cnt", "deck_round_cnt", "deck_ante_cnt", "econ_shop_entry_cnt",
        "econ_shop_exit_cnt", "blinds_played_by_ante", "r1_outcomes", "boss_seen", "boss_lost",
        "joker_act_cnt", "joker_cond_opp", "joker_cond_hit", "bp_opp", "bp_hit",
        "seal_opp", "seal_hit", "total_actions", "sim_extra",
    ):
        dst[k].update(src[k])
    for k in (
        "jokers_held_by_ante_sum", "econ_shop_entry_sum", "econ_shop_exit_sum",
        "hands_per_blind_sum", "discards_per_blind_sum",
    ):
        for kk, vv in src[k].items():
            dst[k][kk] += vv
    for k in (
        "tag_offered_by_ante", "tag_skipped_by_ante", "tag_offered_by_dbl",
        "tag_skipped_by_dbl", "hand_by_ante",
    ):
        for kk, ctr in src[k].items():
            dst[k][kk].update(ctr)
    for k in ("hand_level_sum", "deck_round_sum", "deck_ante_sum", "joker_stat_delta"):
        for kk, dd in src[k].items():
            for sk, sv in dd.items():
                dst[k][kk][sk] += sv


def run_bot_audit(
    weights_path: str,
    *,
    episodes: int = 10000,
    stake: int = 8,
    seed: int = 500_000,
    threads: int = 16,
    n_envs: int = 240,
    compile_model: bool = True,
    out_json: str = "tools/audit_leg2_bot_10k.json",
) -> dict[str, Any]:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    groups, obs_size = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}

    net = build_policy(
        groups,
        dev,
        weights=weights_path,
        len_buckets=4,
        joker_filters=True,
        compile_model=compile_model,
    )
    use_jf = bool(getattr(net.model, "joker_filters", False))
    net.model.eval()

    n_envs = min(max(len(DECKS), int(n_envs)), max(len(DECKS), episodes))
    n_envs = (n_envs // len(DECKS)) * len(DECKS)
    quotas = [episodes // len(DECKS) + (1 if d_i < episodes % len(DECKS) else 0) for d_i in range(len(DECKS))]
    env_decks = [DECKS[i % len(DECKS)] for i in range(n_envs)]
    deck_slots: dict[str, list[int]] = {d: [] for d in DECKS}
    for i, d in enumerate(env_decks):
        deck_slots[d].append(i)
    slot_target = [0] * n_envs
    for d_i, d in enumerate(DECKS):
        slots = deck_slots[d]
        qb, qr = divmod(quotas[d_i], len(slots))
        for rnk, si in enumerate(slots):
            slot_target[si] = qb + (1 if rnk < qr else 0)
    slot_done = [0] * n_envs
    slot_active_arr = np.array([slot_done[i] < slot_target[i] for i in range(n_envs)], dtype=bool)
    total_target = sum(slot_target)

    vec = BalatroVecEnv(
        n_envs,
        deck=DECKS[0],
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=seed,
        reorder_mask=True,
        joker_filters=use_jf,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)
    init_seeds = np.arange(seed, seed + n_envs, dtype=np.uint64)
    slot_ep_seed = init_seeds.copy()
    o, info = vec.reset(seeds=init_seeds)

    # Offsets
    sc_off = gmap["scalars"][0]
    hl_off, hl_r, hl_c = gmap["hand_levels"]
    hd_off, hd_r, hd_c = gmap["hand"]
    jk_off, jk_r, jk_c = gmap["jokers"]
    cn_off, cn_r, cn_c = gmap["consumables"]
    sh_off, sh_r, sh_c = gmap["shop"]
    vu_off, vu_r, vu_c = gmap["vouchers"]
    bo_off, bo_r, bo_c = gmap["boosters"]
    pk_off, pk_r, pk_c = gmap["pack"]
    tg_off, tg_r, tg_c = gmap["tags"]
    bt_off = gmap["blind_tags"][0]
    rctx_off = gmap["round_ctx"][0]
    ds_off, ds_r, ds_c = gmap["deck_stats"]
    tc_off = gmap["tactical_ctx"][0]

    by_deck: dict[str, dict[str, Any]] = {d: _new_acc() for d in DECKS}
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Per-slot tracking state
    shop_offer_rec = np.zeros(n_envs, dtype=bool)
    shop_entry_key = [(-1, -1)] * n_envs
    pack_offer_rec = np.zeros(n_envs, dtype=bool)
    cur_pack_type = [""] * n_envs
    cur_pack_picked = np.zeros(n_envs, dtype=bool)
    joker_round_seen: list[set[tuple[int, int, str, str]]] = [set() for _ in range(n_envs)]
    perish_exp_seen: list[set[tuple[int, str]]] = [set() for _ in range(n_envs)]
    rental_bought_shop: list[set[str]] = [set() for _ in range(n_envs)]
    deck_r_seen: list[set[int]] = [set() for _ in range(n_envs)]
    deck_a_seen: list[set[int]] = [set() for _ in range(n_envs)]
    boss_seen_ep: list[set[tuple[int, str]]] = [set() for _ in range(n_envs)]
    blind_rec_ep: list[set[tuple[int, int]]] = [set() for _ in range(n_envs)]
    r1_done = np.zeros(n_envs, dtype=bool)
    r1_hands = np.zeros(n_envs, dtype=np.int32)
    last_blind_key = ["bl_small"] * n_envs
    last_blind_hands = np.zeros(n_envs, dtype=np.int32)
    last_blind_discards = np.zeros(n_envs, dtype=np.int32)
    prev_jk_stats: list[dict[str, dict[str, float]]] = [{} for _ in range(n_envs)]
    prev_jk_cnts: list[dict[str, int]] = [{} for _ in range(n_envs)]
    prev_perma = np.zeros(n_envs, dtype=np.float32)

    pre_rctx_played_buf = np.empty((n_envs, 12), dtype=np.float32)

    def reset_slot(si: int, new_seed: int) -> None:
        shop_offer_rec[si] = False
        shop_entry_key[si] = (-1, -1)
        pack_offer_rec[si] = False
        cur_pack_type[si] = ""
        cur_pack_picked[si] = False
        joker_round_seen[si].clear()
        perish_exp_seen[si].clear()
        rental_bought_shop[si].clear()
        deck_r_seen[si].clear()
        deck_a_seen[si].clear()
        boss_seen_ep[si].clear()
        blind_rec_ep[si].clear()
        r1_done[si] = False
        r1_hands[si] = 0
        last_blind_key[si] = "bl_small"
        last_blind_hands[si] = 0
        last_blind_discards[si] = 0
        prev_jk_stats[si].clear()
        prev_jk_cnts[si].clear()
        prev_perma[si] = 0.0
        slot_ep_seed[si] = new_seed

    done_games = 0
    done_wins = 0
    step_i = 0

    try:
        from tqdm import tqdm
        pbar = tqdm(total=total_target, desc=f"Bot 10k Audit (S{stake})", unit="game", dynamic_ncols=True)
    except ImportError:
        pbar = None

    try:
        while done_games < total_target and step_i < 25000:
            step_i += 1
            buf = vec.obs_buffer

            obs_t = torch.cat(
                [torch.from_numpy(buf).to(dev), torch.from_numpy(o["selection"]).to(dev)],
                dim=1,
            )
            mask_t = torch.from_numpy(info["action_mask"]).to(dev)
            spec_t = torch.from_numpy(info["sel_spec"]).to(dev).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(dev)
            with torch.no_grad():
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    info["hand_ctx"],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=True,
                )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)

            # Pre-step vectorized state extraction
            states = np.argmax(buf[:, sc_off : sc_off + 10], axis=1)
            antes = np.rint(buf[:, sc_off + 10]).astype(np.int32)
            rounds = np.rint(buf[:, sc_off + 11]).astype(np.int32)
            dollars = buf[:, sc_off + 12].copy()
            disc_left = np.rint(buf[:, sc_off + 14]).astype(np.int32)
            hands_pl = np.rint(buf[:, sc_off + 34]).astype(np.int32)
            disc_used = np.rint(buf[:, sc_off + 35]).astype(np.int32)
            on_deck = np.rint(buf[:, sc_off + 26]).astype(np.int32)
            cons_cap = np.rint(buf[:, sc_off + 22]).astype(np.int32)
            is_lethal = (buf[:, tc_off] > 0.5).copy() if tc_off > 0 else np.zeros(n_envs, dtype=bool)
            np.copyto(pre_rctx_played_buf, buf[:, rctx_off + 16 : rctx_off + 28])

            # Pre-step audit over active slots only
            active_idxs = np.flatnonzero(slot_active_arr)
            for si in active_idxs:
                i = int(si)
                d = env_decks[i]
                acc = by_deck[d]
                st = int(states[i])
                a_now = min(8, max(1, int(antes[i])))
                r_now = int(rounds[i])
                aid = int(a_np[i])
                acc["total_actions"][ACTIONS[aid]] += 1
                row = buf[i]

                if aid == _ACT_REORDER:
                    acc["sim_extra"]["reorder_jokers"] += 1
                elif use_jf and _ACT_J_FRONT_0 <= aid < _ACT_J_FRONT_0 + 20:
                    acc["sim_extra"]["trigger_joker"] += 1

                # Parse active jokers
                jk_mat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                jk_present = jk_mat[:, 0] > 0.5
                n_jk = int(jk_present.sum())
                jkeys_list: list[str] = []
                jk_key_set: set[str] = set()
                jk_stats_now: dict[str, dict[str, float]] = {}
                jk_cnts_now: dict[str, int] = {}
                jk_rows_idx = np.flatnonzero(jk_present)
                for slot_j in jk_rows_idx:
                    jr = jk_mat[slot_j]
                    oid = int(round(float(jr[1])))
                    jk = _CENTER_OBS_TO_KEY.get(oid, "")
                    if not jk or not jk.startswith("j_"):
                        continue
                    stk = _sticker_bucket(jr[11] > 0.5, jr[12] > 0.5, jr[13] > 0.5)
                    jkeys_list.append(jk)
                    jk_key_set.add(jk)
                    jk_cnts_now[jk] = jk_cnts_now.get(jk, 0) + 1
                    st_d = jk_stats_now.get(jk)
                    if st_d is None:
                        st_d = {"mult": 0.0, "x_mult": 0.0, "chips": 0.0, "payout": 0.0, "extra_value": 0.0, "jv": 0.0}
                        jk_stats_now[jk] = st_d
                    st_d["mult"] += float(jr[14])
                    st_d["x_mult"] += float(jr[15])
                    st_d["chips"] += float(jr[18]) if jk in ("j_castle", "j_runner", "j_square", "j_wee", "j_ice_cream") else 0.0
                    st_d["payout"] += float(jr[17]) if jk == "j_rocket" else 0.0
                    st_d["extra_value"] += float(jr[10])
                    st_d["jv"] += float(jr[22])

                    # Rounds held normalized once per (ante, round, joker_key, sticker)
                    # Note: approximate distinct copy count by slot index? Better: include copy ordinal!
                    ord_c = jk_cnts_now[jk]
                    rk = (a_now, r_now, f"{jk}#{ord_c}", stk)
                    if rk not in joker_round_seen[i]:
                        joker_round_seen[i].add(rk)
                        acc["joker_rounds_held"][jk] += 1
                        acc["sticker_rounds_held"][stk] += 1
                    # Perishable expired (`f[12] == 1.0` => perish_tally == 0, or debuffed with perish flag)
                    if jr[12] > 0.5 and jr[12] < 1.5:
                        ek = (ord_c, jk)
                        if ek not in perish_exp_seen[i]:
                            perish_exp_seen[i].add(ek)
                            acc["perish_expired"] += 1

                # Shop state
                if st == 3:
                    pack_offer_rec[i] = False
                    if shop_entry_key[i] != (a_now, r_now):
                        shop_entry_key[i] = (a_now, r_now)
                        shop_offer_rec[i] = False
                        rental_bought_shop[i].clear()
                        acc["shops_visited"] += 1
                        acc["econ_shop_entry_sum"][a_now] += float(dollars[i])
                        acc["econ_shop_entry_cnt"][a_now] += 1
                        acc["jokers_held_by_ante_sum"][a_now] += float(n_jk)
                        acc["jokers_held_by_ante_cnt"][a_now] += 1
                        _record_deck_stats_row(acc, row[ds_off : ds_off + ds_c], r_now, a_now, deck_r_seen[i], deck_a_seen[i])
                        if a_now in (4, 8):
                            acc["hand_level_cnt"][a_now] += 1
                            hl_mat = row[hl_off : hl_off + hl_r * hl_c].reshape(hl_r, hl_c)
                            for hi_t, hname in enumerate(HANDS):
                                acc["hand_level_sum"][a_now][hname] += float(hl_mat[hi_t, 0])
                    if not shop_offer_rec[i]:
                        shop_offer_rec[i] = True
                        sh_mat = row[sh_off : sh_off + sh_r * sh_c].reshape(sh_r, sh_c)
                        for sr in sh_mat:
                            if sr[0] <= 0.5:
                                continue
                            oid = int(round(float(sr[1])))
                            k = _CENTER_OBS_TO_KEY.get(oid, "")
                            if k.startswith("j_"):
                                stk = _sticker_bucket(sr[11] > 0.5, sr[12] > 0.5, sr[13] > 0.5)
                                acc["joker_shop_offered"][k] += 1
                                acc["sticker_shop_offered"][stk] += 1
                            elif k.startswith("c_") and k != "c_base":
                                acc["cons_shop_offered"][k] += 1
                        vu_mat = row[vu_off : vu_off + vu_r * vu_c].reshape(vu_r, vu_c)
                        for vr in vu_mat:
                            if vr[0] > 0.5:
                                vk = _CENTER_OBS_TO_KEY.get(int(round(float(vr[1]))), "")
                                if vk.startswith("v_"):
                                    acc["voucher_offered"][vk] += 1
                        bo_mat = row[bo_off : bo_off + bo_r * bo_c].reshape(bo_r, bo_c)
                        for br in bo_mat:
                            if br[0] > 0.5:
                                bk = _BOOST_OBS_TO_NORM.get(int(round(float(br[1]))))
                                if bk:
                                    acc["booster_offered"][bk] += 1

                    # Shop actions
                    if aid == _ACT_REROLL:
                        shop_offer_rec[i] = False
                        acc["rerolls_total"] += 1
                    elif aid == _ACT_END_SHOP:
                        acc["econ_shop_exit_sum"][a_now] += float(dollars[i])
                        acc["econ_shop_exit_cnt"][a_now] += 1
                        if a_now >= 2:
                            acc["econ_exit_a2p_tot"] += 1
                            if float(dollars[i]) >= 25.0:
                                acc["econ_exit_ge25_cnt"] += 1
                        if "j_perkeo" in jk_key_set and ("j_blueprint" in jk_key_set or "j_brainstorm" in jk_key_set):
                            cn_mat = row[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)
                            if (cn_mat[:, 0] > 0.5).any():
                                acc["bp_opp"]["j_perkeo"] += 1
                                if "j_perkeo" in _blueprint_targets(jkeys_list):
                                    acc["bp_hit"]["j_perkeo"] += 1
                    elif _ACT_BUY_0 <= aid < _ACT_BUY_0 + sh_r:
                        si_sh = aid - _ACT_BUY_0
                        sr = row[sh_off + si_sh * sh_c : sh_off + (si_sh + 1) * sh_c]
                        k = _CENTER_OBS_TO_KEY.get(int(round(float(sr[1]))), "")
                        if k.startswith("j_"):
                            stk = _sticker_bucket(sr[11] > 0.5, sr[12] > 0.5, sr[13] > 0.5)
                            acc["joker_shop_bought"][k] += 1
                            acc["sticker_shop_bought"][stk] += 1
                            if "rental" in stk:
                                acc["rental_bought_total"] += 1
                                rental_bought_shop[i].add(k)
                        elif k.startswith("c_") and k != "c_base":
                            acc["cons_shop_bought"][k] += 1
                    elif _ACT_BUY_USE_0 <= aid < _ACT_BUY_USE_0 + sh_r:
                        si_sh = aid - _ACT_BUY_USE_0
                        sr = row[sh_off + si_sh * sh_c : sh_off + (si_sh + 1) * sh_c]
                        k = _CENTER_OBS_TO_KEY.get(int(round(float(sr[1]))), "")
                        if k.startswith("c_") and k != "c_base":
                            acc["cons_shop_buy_use"][k] += 1
                            acc["cons_used"][k] += 1
                    elif _ACT_REDEEM_0 <= aid < _ACT_REDEEM_0 + vu_r:
                        si_v = aid - _ACT_REDEEM_0
                        vr = row[vu_off + si_v * vu_c : vu_off + (si_v + 1) * vu_c]
                        vk = _CENTER_OBS_TO_KEY.get(int(round(float(vr[1]))), "")
                        if vk.startswith("v_"):
                            acc["voucher_redeemed"][vk] += 1
                    elif _ACT_OPEN_0 <= aid < _ACT_OPEN_0 + bo_r:
                        si_b = aid - _ACT_OPEN_0
                        br = row[bo_off + si_b * bo_c : bo_off + (si_b + 1) * bo_c]
                        bk = _BOOST_OBS_TO_NORM.get(int(round(float(br[1]))))
                        if bk:
                            acc["booster_opened"][bk] += 1
                            btype = bk.split("_")[1]
                            acc["pack_opened_by_type"][btype] += 1
                            cur_pack_type[i] = btype
                            cur_pack_picked[i] = False
                            pack_offer_rec[i] = False
                else:
                    if st not in (4, 5, 6, 7, 8):
                        shop_offer_rec[i] = False if st != 3 else shop_offer_rec[i]
                        pack_offer_rec[i] = False

                # Pack states
                if st in (4, 5, 6, 7, 8):
                    ptype = _PACK_STATE_TO_TYPE[st]
                    if not pack_offer_rec[i]:
                        pack_offer_rec[i] = True
                        cur_pack_type[i] = ptype
                        cur_pack_picked[i] = False
                        pk_mat = row[pk_off : pk_off + pk_r * pk_c].reshape(pk_r, pk_c)
                        for pr in pk_mat:
                            if pr[0] <= 0.5:
                                continue
                            k = _CENTER_OBS_TO_KEY.get(int(round(float(pr[1]))), "")
                            if k.startswith("j_"):
                                stk = _sticker_bucket(pr[11] > 0.5, pr[12] > 0.5, pr[13] > 0.5)
                                acc["joker_pack_offered"][k] += 1
                                acc["sticker_pack_offered"][stk] += 1
                            elif k.startswith("c_") and k != "c_base":
                                acc["cons_pack_offered"][k] += 1
                    if _ACT_PICK_0 <= aid < _ACT_PICK_0 + pk_r:
                        cur_pack_picked[i] = True
                        si_p = aid - _ACT_PICK_0
                        pr = row[pk_off + si_p * pk_c : pk_off + (si_p + 1) * pk_c]
                        k = _CENTER_OBS_TO_KEY.get(int(round(float(pr[1]))), "")
                        if k.startswith("j_"):
                            stk = _sticker_bucket(pr[11] > 0.5, pr[12] > 0.5, pr[13] > 0.5)
                            acc["joker_pack_picked"][k] += 1
                            acc["sticker_pack_picked"][stk] += 1
                            if "rental" in stk:
                                acc["rental_bought_total"] += 1
                                rental_bought_shop[i].add(k)
                        elif k.startswith("c_") and k != "c_base":
                            acc["cons_pack_picked"][k] += 1
                            acc["cons_pack_used_in_pack"][k] += 1
                            acc["cons_used"][k] += 1
                    elif aid == _ACT_SKIP_PACK:
                        if not cur_pack_picked[i] and cur_pack_type[i]:
                            acc["pack_skipped_by_type"][cur_pack_type[i]] += 1

                # Sell / Use Consumables / Sell Jokers (any state)
                if _ACT_SELL_J_0 <= aid < _ACT_SELL_J_0 + jk_r:
                    si_j = aid - _ACT_SELL_J_0
                    jr = jk_mat[si_j]
                    jk = _CENTER_OBS_TO_KEY.get(int(round(float(jr[1]))), "")
                    if jk.startswith("j_"):
                        stk = _sticker_bucket(jr[11] > 0.5, jr[12] > 0.5, jr[13] > 0.5)
                        acc["joker_sold"][jk] += 1
                        acc["sticker_sold"][stk] += 1
                        if jr[12] > 0.5:
                            if 1.5 <= jr[12] < 2.5:
                                acc["perish_sold_t1"] += 1
                            else:
                                acc["perish_sold_other"] += 1
                                if len(examples["perish_sold_non_t1"]) < 20:
                                    examples["perish_sold_non_t1"].append({"seed": int(slot_ep_seed[i]), "deck": d, "ante": a_now, "joker": jk, "perish_tally": int(round(float(jr[12]) - 1.0))})
                        if jk in rental_bought_shop[i]:
                            acc["rental_churn_same_shop"] += 1
                            rental_bought_shop[i].discard(jk)
                        if jk == "j_invisible":
                            acc["joker_cond_opp"]["j_invisible_sell"] += 1
                            if float(jr[22]) >= 2.0:
                                acc["joker_cond_hit"]["j_invisible_sell"] += 1
                elif _ACT_SELL_C_0 <= aid < _ACT_SELL_C_0 + cn_r:
                    si_c = aid - _ACT_SELL_C_0
                    cr = row[cn_off + si_c * cn_c : cn_off + (si_c + 1) * cn_c]
                    ck = _CENTER_OBS_TO_KEY.get(int(round(float(cr[1]))), "")
                    if ck.startswith("c_") and ck != "c_base":
                        acc["cons_sold"][ck] += 1
                elif _ACT_USE_C_0 <= aid < _ACT_USE_C_0 + cn_r:
                    si_c = aid - _ACT_USE_C_0
                    cr = row[cn_off + si_c * cn_c : cn_off + (si_c + 1) * cn_c]
                    ck = _CENTER_OBS_TO_KEY.get(int(round(float(cr[1]))), "")
                    if ck.startswith("c_") and ck != "c_base":
                        acc["cons_used"][ck] += 1

                # BlindSelect
                if st == 0:
                    if aid in (_ACT_SELECT_BLIND, _ACT_SKIP_BLIND):
                        od = int(on_deck[i])
                        tag_oid = int(round(float(row[bt_off]))) if od == 1 else (int(round(float(row[bt_off + 1]))) if od == 2 else 0)
                        if tag_oid > 0:
                            tk = _TAG_OBS_TO_KEY.get(tag_oid, "")
                            if tk:
                                ab = _ante_bucket(a_now)
                                tg_mat = row[tg_off : tg_off + tg_r * tg_c].reshape(tg_r, tg_c)
                                dbl_cnt = int((np.rint(tg_mat[:, 0]).astype(np.int32) == _DOUBLE_TAG_OBS).sum())
                                db_bkt = f"{min(3, dbl_cnt)}" if dbl_cnt < 3 else "3+"
                                acc["tag_offered"][tk] += 1
                                acc["tag_offered_by_ante"][ab][tk] += 1
                                acc["tag_offered_by_dbl"][db_bkt][tk] += 1
                                if aid == _ACT_SKIP_BLIND:
                                    acc["tag_skipped"][tk] += 1
                                    acc["tag_skipped_by_ante"][ab][tk] += 1
                                    acc["tag_skipped_by_dbl"][db_bkt][tk] += 1
                                    if d == "b_anaglyph" and len(examples["anaglyph_skips"]) < 20:
                                        examples["anaglyph_skips"].append({"seed": int(slot_ep_seed[i]), "ante": a_now, "tag": tk, "double_tags": dbl_cnt})
                    if aid == _ACT_REROLL_BOSS:
                        acc["boss_reroll_used"] += 1
                    elif aid == _ACT_SELECT_BLIND:
                        od = int(on_deck[i])
                        if od == 3:
                            has_dc = (row[rctx_off + 46 + _DC_VOUCH_IDX] > 0.5) or (row[rctx_off + 46 + _RETCON_VOUCH_IDX] > 0.5)
                            if has_dc:
                                acc["boss_reroll_opp"] += 1
                            bkey = _BLIND_OBS_TO_KEY.get(int(round(float(row[sc_off + 27]))), "")
                            if bkey:
                                last_blind_key[i] = bkey
                                if (a_now, bkey) not in boss_seen_ep[i]:
                                    boss_seen_ep[i].add((a_now, bkey))
                                    acc["boss_seen"][bkey] += 1
                        else:
                            last_blind_key[i] = "bl_small" if od == 1 else "bl_big"
                        _record_deck_stats_row(acc, row[ds_off : ds_off + ds_c], r_now, a_now, deck_r_seen[i], deck_a_seen[i])
                        if "j_blueprint" in jk_key_set or "j_brainstorm" in jk_key_set:
                            tgs = _blueprint_targets(jkeys_list)
                            for uj in ("j_burglar", "j_cartomancer", "j_marble", "j_certificate", "j_riff_raff"):
                                if uj in jk_key_set:
                                    acc["bp_opp"][uj] += 1
                                    if uj in tgs:
                                        acc["bp_hit"][uj] += 1

                # SelectingHand
                elif st == 1:
                    is_play = bool(_PLAY_ANY_MASK[aid])
                    is_disc = (aid == _ACT_DISCARD)
                    if is_play or is_disc:
                        hd_mat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
                        n_hand = int((hd_mat[:, 0] > 0.5).sum())
                        picks = [int(p) for p in pk_np[i] if 0 <= int(p) < n_hand]
                        pick_set = set(picks)
                        n_pick = len(picks)
                        if is_play:
                            last_blind_hands[i] = int(hands_pl[i]) + 1
                            if a_now == 1 and r_now == 1:
                                r1_hands[i] = last_blind_hands[i]
                            if "j_dna" in jk_key_set and int(hands_pl[i]) == 0:
                                acc["joker_cond_opp"]["j_dna"] += 1
                                if n_pick == 1:
                                    acc["joker_cond_hit"]["j_dna"] += 1
                                    acc["joker_act_cnt"]["j_dna"] += 1
                                    if "j_blueprint" in jk_key_set or "j_brainstorm" in jk_key_set:
                                        acc["bp_opp"]["j_dna"] += 1
                                        if "j_dna" in _blueprint_targets(jkeys_list):
                                            acc["bp_hit"]["j_dna"] += 1
                                elif len(examples["dna_miss"]) < 15:
                                    examples["dna_miss"].append({"seed": int(slot_ep_seed[i]), "deck": d, "ante": a_now, "n_pick": n_pick})
                            if "j_sixth_sense" in jk_key_set and int(hands_pl[i]) == 0:
                                has6 = any(int(round(float(hd_mat[hi, 2]))) == 6 and hd_mat[hi, 6] < 0.5 and hd_mat[hi, 7] < 0.5 and int(round(float(hd_mat[hi, 1]))) != _ENH_OBS["m_stone"] for hi in range(n_hand))
                                if has6:
                                    acc["joker_cond_opp"]["j_sixth_sense"] += 1
                                    if n_pick == 1 and int(round(float(hd_mat[picks[0], 2]))) == 6:
                                        acc["joker_cond_hit"]["j_sixth_sense"] += 1
                                        acc["joker_act_cnt"]["j_sixth_sense"] += 1
                            if "j_square" in jk_key_set:
                                acc["joker_cond_opp"]["j_square"] += 1
                                if n_pick == 4:
                                    acc["joker_cond_hit"]["j_square"] += 1
                                    acc["joker_act_cnt"]["j_square"] += 1
                            if "j_ride_the_bus" in jk_key_set:
                                acc["joker_cond_opp"]["j_ride_the_bus_play"] += 1
                                if any(int(round(float(hd_mat[pi, 2]))) in (11, 12, 13) and hd_mat[pi, 6] < 0.5 and int(round(float(hd_mat[pi, 1]))) != _ENH_OBS["m_stone"] for pi in picks):
                                    acc["joker_cond_hit"]["j_ride_the_bus_face"] += 1
                            if "j_wee" in jk_key_set:
                                t_av = sum(1 for hi in range(n_hand) if int(round(float(hd_mat[hi, 2]))) == 2 and hd_mat[hi, 6] < 0.5 and int(round(float(hd_mat[hi, 1]))) != _ENH_OBS["m_stone"])
                                if t_av > 0:
                                    t_pl = sum(1 for pi in picks if int(round(float(hd_mat[pi, 2]))) == 2 and hd_mat[pi, 6] < 0.5 and int(round(float(hd_mat[pi, 1]))) != _ENH_OBS["m_stone"])
                                    acc["joker_cond_opp"]["j_wee_2s"] += t_av
                                    acc["joker_cond_hit"]["j_wee_2s"] += t_pl
                            if "j_vagabond" in jk_key_set:
                                cn_mat = row[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)
                                if int((cn_mat[:, 0] > 0.5).sum()) < int(cons_cap[i]):
                                    acc["joker_cond_opp"]["j_vagabond"] += 1
                                    if float(dollars[i]) <= 4.0:
                                        acc["joker_cond_hit"]["j_vagabond"] += 1
                                        acc["joker_act_cnt"]["j_vagabond"] += 1
                            if "j_blackboard" in jk_key_set:
                                acc["joker_cond_opp"]["j_blackboard"] += 1
                                if all((hd_mat[hi, 25] > 0.5 or hd_mat[hi, 27] > 0.5) for hi in range(n_hand) if hi not in pick_set):
                                    acc["joker_cond_hit"]["j_blackboard"] += 1
                            if "j_baron" in jk_key_set:
                                k_tot = sum(1 for hi in range(n_hand) if int(round(float(hd_mat[hi, 2]))) == 13 and hd_mat[hi, 6] < 0.5)
                                if k_tot > 0:
                                    k_held = sum(1 for hi in range(n_hand) if hi not in pick_set and int(round(float(hd_mat[hi, 2]))) == 13 and hd_mat[hi, 6] < 0.5)
                                    acc["joker_cond_opp"]["j_baron_kings"] += k_tot
                                    acc["joker_cond_hit"]["j_baron_kings"] += k_held
                            if "j_mime" in jk_key_set and is_lethal[i] and ("j_blueprint" in jk_key_set or "j_brainstorm" in jk_key_set):
                                has_hv = any((int(round(float(hd_mat[hi, 1]))) == _ENH_OBS["m_gold"] or int(round(float(hd_mat[hi, 5]))) == _SEAL_BLUE) for hi in range(n_hand) if hi not in pick_set)
                                if has_hv:
                                    acc["bp_opp"]["j_mime"] += 1
                                    if "j_mime" in _blueprint_targets(jkeys_list):
                                        acc["bp_hit"]["j_mime"] += 1
                            # Seals & enhancements
                            leth_i = bool(is_lethal[i])
                            for hi in range(n_hand):
                                if hd_mat[hi, 7] > 0.5 or hd_mat[hi, 6] > 0.5:
                                    continue
                                cid = int(round(float(hd_mat[hi, 1])))
                                seal = int(round(float(hd_mat[hi, 5])))
                                played_it = hi in pick_set
                                if seal == _SEAL_BLUE:
                                    acc["seal_opp"]["blue_all"] += 1
                                    if not played_it:
                                        acc["seal_hit"]["blue_all"] += 1
                                    if leth_i:
                                        acc["seal_opp"]["blue_lethal"] += 1
                                        if not played_it:
                                            acc["seal_hit"]["blue_lethal"] += 1
                                if cid == _ENH_OBS["m_gold"] and leth_i:
                                    acc["seal_opp"]["gold_lethal"] += 1
                                    if not played_it:
                                        acc["seal_hit"]["gold_lethal"] += 1
                                if cid == _ENH_OBS["m_steel"]:
                                    acc["seal_opp"]["steel_all"] += 1
                                    if not played_it:
                                        acc["seal_hit"]["steel_all"] += 1
                                if seal == _SEAL_RED:
                                    acc["seal_opp"]["red_all"] += 1
                                    if played_it:
                                        acc["seal_hit"]["red_all"] += 1
                        else:  # DISCARD
                            last_blind_discards[i] = int(disc_used[i]) + 1
                            if "j_trading" in jk_key_set and int(disc_used[i]) == 0:
                                acc["joker_cond_opp"]["j_trading"] += 1
                                if n_pick == 1:
                                    acc["joker_cond_hit"]["j_trading"] += 1
                                    acc["joker_act_cnt"]["j_trading"] += 1
                            if "j_green_joker" in jk_key_set:
                                acc["joker_cond_opp"]["j_green_disc_rate"] += 1
                                acc["joker_cond_hit"]["j_green_disc_rate"] += 1
                            if "j_mail" in jk_key_set:
                                has_m = any(hd_mat[hi, 36] > 0.5 and hd_mat[hi, 6] < 0.5 for hi in range(n_hand))
                                if has_m:
                                    acc["joker_cond_opp"]["j_mail_disc"] += 1
                                    if any(hd_mat[pi, 36] > 0.5 for pi in picks):
                                        acc["joker_cond_hit"]["j_mail_disc"] += 1
                                        acc["joker_act_cnt"]["j_mail"] += 1
                            for hi in range(n_hand):
                                if hd_mat[hi, 7] < 0.5 and hd_mat[hi, 6] < 0.5 and int(round(float(hd_mat[hi, 5]))) == _SEAL_PURPLE:
                                    acc["seal_opp"]["purple_disc"] += 1
                                    if hi in pick_set:
                                        acc["seal_hit"]["purple_disc"] += 1

                # Cache pre-step joker stats for delta check
                prev_jk_stats[i] = jk_stats_now
                prev_jk_cnts[i] = jk_cnts_now
                prev_perma[i] = float(row[ds_off + 101])

            # Step VecEnv
            reset_seeds = np.arange(vec.next_seed, vec.next_seed + n_envs, dtype=np.uint64)
            vec.next_seed += n_envs
            o, _, term, trunc, info = vec.step(a_np, pk_np, reset_seeds=reset_seeds)
            done = term | trunc
            post_buf = vec.obs_buffer

            # Post-step accounting
            for si in active_idxs:
                i = int(si)
                d = env_decks[i]
                acc = by_deck[d]
                aid = int(a_np[i])
                st_pre = int(states[i])
                a_now = min(8, max(1, int(antes[i])))
                r_now = int(rounds[i])
                bl_clr = int(info["blinds"][i]) > 0

                if st_pre == 1 and bool(is_lethal[i]) and bool(_PLAY_ANY_MASK[aid]):
                    acc["sim_extra"]["lethal_avail_plays"] += 1
                    if not bl_clr:
                        acc["sim_extra"]["lethal_play_misses"] += 1

                # Detect exact hand type played via round_ctx delta on non-clear plays;
                # on blind-clearing plays, read `last_hand_played` one-hot (`rctx[4:16]`).
                if st_pre == 1 and bool(_PLAY_ANY_MASK[aid]) and not bool(done[i]):
                    if not bl_clr:
                        diff = post_buf[i, rctx_off + 16 : rctx_off + 28] - pre_rctx_played_buf[i]
                        ht_idx = int(np.argmax(diff))
                        if diff[ht_idx] > 0.5:
                            acc["hand_by_ante"][a_now][HANDS[ht_idx]] += 1
                    else:
                        lh = post_buf[i, rctx_off + 4 : rctx_off + 16]
                        lh_idx = int(np.argmax(lh))
                        if lh[lh_idx] > 0.5:
                            acc["hand_by_ante"][a_now][HANDS[lh_idx]] += 1
                        elif aid != _ACT_PLAY:
                            nm = ACTIONS[aid].replace("PLAY_", "").replace("_", " ").title()
                            nm = nm.replace("Of A Kind", "of a Kind")
                            acc["hand_by_ante"][a_now][nm] += 1

                if bl_clr:
                    if (a_now, r_now) not in blind_rec_ep[i]:
                        blind_rec_ep[i].add((a_now, r_now))
                        acc["blinds_played_by_ante"][a_now] += 1
                        acc["hands_per_blind_sum"][a_now] += float(max(1, last_blind_hands[i]))
                        acc["discards_per_blind_sum"][a_now] += float(last_blind_discards[i])
                    if a_now == 1 and r_now == 1 and not r1_done[i]:
                        r1_done[i] = True
                        acc["r1_outcomes"][f"{min(5, max(1, int(r1_hands[i])))}h"] += 1

                # Joker stat deltas on non-done steps
                if not bool(done[i]):
                    pjk = prev_jk_cnts[i]
                    if pjk:
                        pj_mat = post_buf[i, jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                        cur_st: dict[str, dict[str, float]] = {}
                        cur_cn: dict[str, int] = {}
                        for jr in pj_mat:
                            if jr[0] <= 0.5:
                                continue
                            jk = _CENTER_OBS_TO_KEY.get(int(round(float(jr[1]))), "")
                            if not jk.startswith("j_"):
                                continue
                            cur_cn[jk] = cur_cn.get(jk, 0) + 1
                            sd = cur_st.get(jk)
                            if sd is None:
                                sd = {"mult": 0.0, "x_mult": 0.0, "chips": 0.0, "payout": 0.0, "extra_value": 0.0, "jv": 0.0}
                                cur_st[jk] = sd
                            sd["mult"] += float(jr[14])
                            sd["x_mult"] += float(jr[15])
                            sd["chips"] += float(jr[18]) if jk in ("j_castle", "j_runner", "j_square", "j_wee", "j_ice_cream") else 0.0
                            sd["payout"] += float(jr[17]) if jk == "j_rocket" else 0.0
                            sd["extra_value"] += float(jr[10])
                            sd["jv"] += float(jr[22])
                        for jk, cnt in cur_cn.items():
                            if cnt == pjk.get(jk, 0):
                                ps = prev_jk_stats[i].get(jk, {})
                                cs = cur_st[jk]
                                dd = acc["joker_stat_delta"][jk]
                                for sk in ("mult", "x_mult", "chips", "payout", "jv"):
                                    pv = ps.get(sk, 0.0)
                                    cv = cs[sk]
                                    if abs(cv - pv) > 1e-4:
                                        diff = cv - pv
                                        if diff > 0:
                                            dd[f"{sk}_gain"] += diff
                                            dd[f"{sk}_trig"] += 1.0
                                        else:
                                            dd[f"{sk}_loss"] += -diff
                                            dd[f"{sk}_reset"] += 1.0
                        if "j_hiker" in cur_cn and float(post_buf[i, ds_off + 101]) > prev_perma[i] + 0.5:
                            acc["joker_stat_delta"]["j_hiker"]["perma_gain"] += float(post_buf[i, ds_off + 101]) - float(prev_perma[i])
                            acc["joker_stat_delta"]["j_hiker"]["perma_trig"] += 1.0

                # Episode termination
                if bool(done[i]):
                    won = bool(info["won"][i])
                    a_fin = min(8, max(1, int(info["ante"][i])))
                    d_fin = float(info["dollars"][i])
                    acc["games"] += 1
                    if won:
                        acc["wins"] += 1
                    else:
                        acc["loss_antes"].append(a_fin)
                        acc["loss_dollars_sum"] += d_fin
                        acc["loss_dollars_cnt"] += 1
                        if not r1_done[i] and a_fin == 1 and r_now == 1:
                            acc["r1_outcomes"]["loss"] += 1
                            if len(examples["r1_losses"]) < 20:
                                examples["r1_losses"].append({"seed": int(slot_ep_seed[i]), "deck": d, "hands_played": int(r1_hands[i])})
                        if last_blind_key[i] not in ("bl_small", "bl_big"):
                            acc["boss_lost"][last_blind_key[i]] += 1
                            if last_blind_key[i] == "bl_psychic" and len(examples["psychic_losses"]) < 15:
                                examples["psychic_losses"].append({"seed": int(slot_ep_seed[i]), "deck": d, "ante": a_fin, "jokers": sorted(jk_key_set)})
                    slot_done[i] += 1
                    done_games += 1
                    done_wins += 1 if won else 0
                    if slot_done[i] >= slot_target[i]:
                        slot_active_arr[i] = False
                    if pbar is not None:
                        pbar.update(1)
                        if done_games % 25 == 0 or done_games == total_target:
                            pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)

            for si in np.flatnonzero(done):
                reset_slot(int(si), int(reset_seeds[int(si)]))
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()

    elapsed = time.time() - t0
    raw_acc = _new_acc()
    anaglyph_acc = by_deck["b_anaglyph"]
    non_anaglyph_acc = _new_acc()
    for d in DECKS:
        _merge_acc(raw_acc, by_deck[d])
        if d != "b_anaglyph":
            _merge_acc(non_anaglyph_acc, by_deck[d])

    out = {
        "meta": {
            "weights": weights_path,
            "episodes": int(raw_acc["games"]),
            "seed_start": int(seed),
            "stake": int(stake),
            "elapsed_s": round(elapsed, 2),
            "games_per_s": round(raw_acc["games"] / max(1e-6, elapsed), 2),
            "win_rate": raw_acc["wins"] / max(1, raw_acc["games"]),
            "deck_counts": {d: int(by_deck[d]["games"]) for d in DECKS},
        },
        "raw": _finalize_acc(raw_acc),
        "anaglyph": _finalize_acc(anaglyph_acc),
        "non_anaglyph": _finalize_acc(non_anaglyph_acc),
        "by_deck": {d: _finalize_acc(by_deck[d]) for d in DECKS},
        "examples": dict(examples),
    }
    op = Path(out_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[Bot-Audit] Done in {elapsed:.1f}s ({out['meta']['games_per_s']:.2f} game/s) | "
        f"Win={out['meta']['win_rate']:.2%} ({raw_acc['wins']}/{raw_acc['games']}) -> {op}",
        flush=True,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Comprehensive Gold Stake Bot Audit.")
    p.add_argument("--weights", required=True)
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seed", type=int, default=500_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--n-envs", type=int, default=240)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out-json", default="tools/audit_leg2_bot_10k.json")
    args = p.parse_args()
    run_bot_audit(
        args.weights,
        episodes=args.episodes,
        stake=args.stake,
        seed=args.seed,
        threads=args.threads,
        n_envs=args.n_envs,
        compile_model=args.compile,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
