"""Comprehensive BU Gold Stake Reference Audit (all 495 Gold Stake trajectories).

Computes apples-to-apples reference statistics matching `tools/audit_bot_10k.py`:
1. Joker purchases & sticker breakdown (shop + buffoon packs, bought/offered, bought/game,
   rounds_held, sold/bought, perishable hygiene, rental churn, jokers held by ante).
2. Consumables (22 Tarots, 12 Planets, 18 Spectrals): shop buy/buy_use rates, inventory
   sell-to-use ratios, use-in-pack rates; plus booster pack open/skip rates by (type, size).
3. Activatable & scaling jokers: activations/round_held, scaling gain/round_held, and
   conditional hit rates normalized over distinct `(ante, round)` rounds held.
4. Skip tags (all 24): overall, by ante bucket (A1, A2-4, A5-8), and Anaglyph vs non-Anaglyph
   (with Anaglyph split by held Double Tag count: 0, 1, 2, 3+).
5. Hand type distribution by Ante (A1..A8) + hand levels at A4 & A8.
6. Deck composition curve by Round (R1..R24) and Ante (A1..A8): total cards, enhancements,
   editions, seals, max suit share, max rank count, face cards, perma bonus.
7. Vouchers (all 32), Economy curve, Round 1 Small Blind pacing, Boss mortality/rerolls,
   Blue/Gold/Steel/Purple/Red seal retention, Blueprint/Brainstorm copy rates.

Computes BOTH raw aggregate and equal-weight 15-deck balanced aggregate.

Usage:
    python -m tools.audit_bu_reference --out-json tools/audit_leg2_bu_ref.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from game.balatro_models import (
    ActionType,
    BlindName,
    BoosterPack,
    BoosterSize,
    BoosterType,
    Deck,
    Edition,
    Enhancement,
    Location,
    PokerHand,
    Rank,
    Seal,
    SkipTag,
    Stake,
    Suit,
)
from game.engine.poker_hands import evaluate_poker_hand
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta
from training.sim.env import DECKS, HANDS
from training.sim.state_bridge import (
    BLIND_NAME_TO_KEY,
    CONS_NAME_TO_KEY,
    DECK_TO_KEY,
    JOKER_NAME_TO_KEY,
    TAG_NAME_TO_KEY,
    VOUCHER_NAME_TO_KEY,
)

HAND_ORDER = list(HANDS)
ENH_NAMES = ["base", "bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky"]
ED_NAMES = ["none", "foil", "holo", "polychrome", "negative"]
SEAL_NAMES = ["none", "gold", "red", "blue", "purple"]

_ENH_MAP = {
    Enhancement.NONE: "base",
    Enhancement.BONUS: "bonus",
    Enhancement.MULT: "mult",
    Enhancement.WILD: "wild",
    Enhancement.GLASS: "glass",
    Enhancement.STEEL: "steel",
    Enhancement.STONE: "stone",
    Enhancement.GOLD: "gold",
    Enhancement.LUCKY: "lucky",
}
_ED_MAP = {
    Edition.NONE: "none",
    Edition.FOIL: "foil",
    Edition.HOLOGRAPHIC: "holo",
    Edition.POLYCHROME: "polychrome",
    Edition.NEGATIVE: "negative",
}
_SEAL_MAP = {
    Seal.NONE: "none",
    Seal.GOLD: "gold",
    Seal.RED: "red",
    Seal.BLUE: "blue",
    Seal.PURPLE: "purple",
}

_ALL_NAME_TO_KEY: dict[str, tuple[str, str]] = {}
for _n, _k in JOKER_NAME_TO_KEY.items():
    _ALL_NAME_TO_KEY[_n] = ("joker", _k)
for _n, _k in CONS_NAME_TO_KEY.items():
    _ALL_NAME_TO_KEY[_n] = ("cons", _k)
for _n, _k in VOUCHER_NAME_TO_KEY.items():
    _ALL_NAME_TO_KEY[_n] = ("voucher", _k)


def _norm_booster_key(btype: str, bsize: str) -> str:
    bt = str(btype).strip().lower()
    bs = str(bsize).strip().lower()
    if bs == "regular":
        bs = "normal"
    return f"p_{bt}_{bs}"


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


def _parse_observed_item(item: dict[str, Any]) -> tuple[str, str, str] | None:
    """Returns `(kind, key, sticker)` for a dict from `observed_shop`/`observed_pack`."""
    if not isinstance(item, dict):
        return None
    t = str(item.get("type", "")).lower()
    name = str(item.get("name", ""))
    if t == "booster_pack":
        return ("booster", _norm_booster_key(item.get("booster_type", ""), item.get("size", "")), "clean")
    if t == "voucher":
        vk = VOUCHER_NAME_TO_KEY.get(name)
        return ("voucher", vk, "clean") if vk else None
    if t == "joker":
        jk = JOKER_NAME_TO_KEY.get(name)
        if not jk:
            return None
        st = _sticker_bucket(bool(item.get("eternal")), bool(item.get("perishable")), bool(item.get("rental")))
        return ("joker", jk, st)
    if t in ("tarot", "planet", "spectral"):
        ck = CONS_NAME_TO_KEY.get(name)
        return (t, ck, "clean") if ck else None
    if name in _ALL_NAME_TO_KEY:
        knd, key = _ALL_NAME_TO_KEY[name]
        st = _sticker_bucket(bool(item.get("eternal")), bool(item.get("perishable")), bool(item.get("rental")))
        return (knd, key, st)
    return None


def _item_from_obj(obj: Any) -> tuple[str, str, str] | None:
    if obj is None:
        return None
    if isinstance(obj, BoosterPack):
        return ("booster", _norm_booster_key(obj.booster_type.value, obj.size.value), "clean")
    name_obj = getattr(obj, "name", None)
    name = name_obj.value if hasattr(name_obj, "value") else str(name_obj or "")
    ct = getattr(obj, "type", None)
    ct_val = ct.value if hasattr(ct, "value") else str(ct or "")
    if ct_val == "joker" and name in JOKER_NAME_TO_KEY:
        st = _sticker_bucket(
            bool(getattr(obj, "eternal", False)),
            bool(getattr(obj, "perishable", False)),
            bool(getattr(obj, "rental", False)),
        )
        return ("joker", JOKER_NAME_TO_KEY[name], st)
    if ct_val in ("tarot", "planet", "spectral") and name in CONS_NAME_TO_KEY:
        return (ct_val, CONS_NAME_TO_KEY[name], "clean")
    if name in VOUCHER_NAME_TO_KEY:
        return ("voucher", VOUCHER_NAME_TO_KEY[name], "clean")
    return None


def _tag_key(tag_obj: Any) -> str | None:
    if tag_obj is None:
        return None
    tname = tag_obj.value if hasattr(tag_obj, "value") else str(tag_obj)
    return TAG_NAME_TO_KEY.get(tname)


def _dd_float() -> dict[str, float]:
    return defaultdict(float)


def _new_deck_acc() -> dict[str, Any]:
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
    }


def _deck_snapshot(cards: list[Any]) -> dict[str, float]:
    n = len(cards)
    out: dict[str, float] = {"total": float(n)}
    for e in ENH_NAMES:
        out[f"enh_{e}"] = 0.0
    for ed in ED_NAMES:
        out[f"ed_{ed}"] = 0.0
    for sl in SEAL_NAMES:
        out[f"seal_{sl}"] = 0.0
    suit_cnt: Counter[str] = Counter()
    rank_cnt: Counter[str] = Counter()
    faces = 0
    perma = 0.0
    enh_any = 0
    ed_any = 0
    seal_any = 0
    for c in cards:
        en = _ENH_MAP.get(c.enhancement, "base")
        ed = _ED_MAP.get(c.edition, "none")
        sl = _SEAL_MAP.get(c.seal, "none")
        out[f"enh_{en}"] += 1.0
        out[f"ed_{ed}"] += 1.0
        out[f"seal_{sl}"] += 1.0
        if en != "base":
            enh_any += 1
        if ed != "none":
            ed_any += 1
        if sl != "none":
            seal_any += 1
        if c.enhancement != Enhancement.STONE:
            suit_cnt[c.suit.value] += 1
            rank_cnt[c.rank.value] += 1
            if c.rank in (Rank.JACK, Rank.QUEEN, Rank.KING):
                faces += 1
        perma += float(getattr(c, "bonus_chips", 0) or 0)
    out["enh_any"] = float(enh_any)
    out["ed_any"] = float(ed_any)
    out["seal_any"] = float(seal_any)
    out["max_suit_share"] = (max(suit_cnt.values()) / n) if (n > 0 and suit_cnt) else 0.0
    out["max_rank_cnt"] = float(max(rank_cnt.values())) if rank_cnt else 0.0
    out["faces"] = float(faces)
    out["perma_bonus"] = perma
    return out


def _blueprint_targets(jokers: list[Any]) -> set[str]:
    keys = [JOKER_NAME_TO_KEY.get(j.name.value, "") for j in jokers]
    targets: set[str] = set()
    for i, k in enumerate(keys):
        if k == "j_blueprint":
            seen = {i}
            cur = i + 1
            while 0 <= cur < len(keys):
                ck = keys[cur]
                if ck == "j_blueprint":
                    nxt = cur + 1
                elif ck == "j_brainstorm":
                    nxt = 0
                else:
                    if ck:
                        targets.add(ck)
                    break
                if nxt in seen or nxt >= len(keys):
                    break
                seen.add(nxt)
                cur = nxt
        elif k == "j_brainstorm":
            seen = {i}
            cur = 0
            while 0 <= cur < len(keys):
                ck = keys[cur]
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


def _process_vod(path_str: str) -> tuple[str, str, dict[str, Any] | None, str | None]:
    try:
        data = json.load(open(path_str, encoding="utf-8"))
        init_d = data.get("initial_state", {})
        if init_d.get("stake") != "Gold Stake":
            return (path_str, "skip_stake", None, f"stake={init_d.get('stake')}")
        steps = data.get("steps") or []
        if not steps:
            return (path_str, "error", None, "empty steps")

        st = _deserialize_initial_state(init_d)
        st = apply_delta(st, deserialize_delta(steps[0], prev_state=st))
        deck_key = DECK_TO_KEY.get(st.deck, "b_red")
        acc = _new_deck_acc()
        acc["games"] = 1

        won_a8 = False
        max_ante = int(st.ante)
        reroll_seq = 0
        shop_offers_seen: set[tuple[int, int, int]] = set()
        shop_entered_key: tuple[int, int] | None = None
        pack_offer_seen_id = 0
        cur_pack_session = 0
        cur_pack_type = ""
        cur_pack_picked = False
        joker_rounds_seen: set[tuple[int, int, int, str, str]] = set()
        perish_seen_expired: set[int] = set()
        rental_bought_in_shop: set[str] = set()
        deck_round_recorded: set[int] = set()
        deck_ante_recorded: set[int] = set()
        round_blind_recorded: set[tuple[int, int]] = set()
        boss_seen_key: set[tuple[int, str]] = set()
        r1_hands = 0
        r1_done = False
        last_blind_ante = 1
        last_blind_key = "bl_small"
        last_blind_hands = 0
        last_blind_discards = 0
        last_dollars = float(st.money)
        prev_joker_stats: dict[str, dict[str, float]] = {}
        prev_joker_counts: Counter[str] = Counter()

        def record_deck_snap(cur_st: Any) -> None:
            r = int(cur_st.round)
            a = min(8, max(1, int(cur_st.ante)))
            if 1 <= r <= 24 and r not in deck_round_recorded and cur_st.full_deck:
                deck_round_recorded.add(r)
                snap = _deck_snapshot(cur_st.full_deck)
                acc["deck_round_cnt"][r] += 1
                for k, v in snap.items():
                    acc["deck_round_sum"][r][k] += v
            if 1 <= a <= 8 and a not in deck_ante_recorded and cur_st.full_deck:
                deck_ante_recorded.add(a)
                snap = _deck_snapshot(cur_st.full_deck)
                acc["deck_ante_cnt"][a] += 1
                for k, v in snap.items():
                    acc["deck_ante_sum"][a][k] += v

        def extract_joker_stats(cur_st: Any) -> tuple[dict[str, dict[str, float]], Counter[str]]:
            stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            cnts: Counter[str] = Counter()
            for j in cur_st.inventory.jokers:
                jk = JOKER_NAME_TO_KEY.get(j.name.value)
                if not jk:
                    continue
                cnts[jk] += 1
                js = j.state or {}
                for sk in ("mult", "x_mult", "chips", "payout", "extra_value", "caino_xmult", "invis_rounds", "yorick_discards"):
                    val = js.get(sk)
                    if isinstance(val, (int, float)):
                        stats[jk][sk] += float(val)
                ev = getattr(j, "extra_value", 0) or 0
                if ev:
                    stats[jk]["extra_value"] += float(ev)
            return stats, cnts

        prev_joker_stats, prev_joker_counts = extract_joker_stats(st)

        # Pass through steps
        for sd in steps[1:]:
            pre = st
            dl = deserialize_delta(sd, prev_state=pre)
            act = dl.action
            st = apply_delta(pre, dl)
            max_ante = max(max_ante, int(st.ante))
            last_dollars = float(st.money)

            # Record joker rounds held once per (ante, round) per joker copy
            a_now = min(8, max(1, int(pre.ante)))
            r_now = int(pre.round)
            for j in pre.inventory.jokers:
                jk = JOKER_NAME_TO_KEY.get(j.name.value)
                if not jk:
                    continue
                stk = _sticker_bucket(bool(j.eternal), bool(j.perishable), bool(j.rental))
                jid = int(getattr(j, "id", 0) or 0)
                key_r = (a_now, r_now, jid, jk, stk)
                if key_r not in joker_rounds_seen:
                    joker_rounds_seen.add(key_r)
                    acc["joker_rounds_held"][jk] += 1
                    acc["sticker_rounds_held"][stk] += 1
                if j.perishable and getattr(j, "perish_tally", 5) is not None and int(getattr(j, "perish_tally", 5)) <= 0:
                    if jid not in perish_seen_expired:
                        perish_seen_expired.add(jid)
                        acc["perish_expired"] += 1

            # Track jokers held by ante (at round entry / shop entry)
            if pre.location == Location.SHOP and shop_entered_key != (a_now, r_now):
                shop_entered_key = (a_now, r_now)
                reroll_seq = 0
                rental_bought_in_shop.clear()
                acc["shops_visited"] += 1
                acc["econ_shop_entry_sum"][a_now] += float(pre.money)
                acc["econ_shop_entry_cnt"][a_now] += 1
                acc["jokers_held_by_ante_sum"][a_now] += float(len(pre.inventory.jokers))
                acc["jokers_held_by_ante_cnt"][a_now] += 1
                record_deck_snap(pre)
                # Hand levels snapshot at A4 / A8
                if a_now in (4, 8):
                    acc["hand_level_cnt"][a_now] += 1
                    for ph, phl in pre.hand_levels.items():
                        ph_name = ph.value if hasattr(ph, "value") else str(ph)
                        lv = float(phl.level if hasattr(phl, "level") else phl)
                        acc["hand_level_sum"][a_now][ph_name] += lv

            if act is None:
                prev_joker_stats, prev_joker_counts = extract_joker_stats(st)
                continue
            if (act.metadata or {}).get("corrupted"):
                prev_joker_stats, prev_joker_counts = extract_joker_stats(st)
                continue

            at = act.type
            acc["total_actions"][at.value] += 1
            meta = act.metadata or {}

            # Detect shop offer batch once per (ante, round, reroll_seq)
            obs_shop = meta.get("observed_shop")
            if pre.location == Location.SHOP or isinstance(obs_shop, dict):
                batch_key = (a_now, r_now, reroll_seq)
                if batch_key not in shop_offers_seen and (isinstance(obs_shop, dict) or pre.shop_cards or pre.shop_packs or pre.shop_vouchers):
                    shop_offers_seen.add(batch_key)
                    if isinstance(obs_shop, dict):
                        for ci in obs_shop.get("cards") or []:
                            p = _parse_observed_item(ci)
                            if p is None:
                                continue
                            knd, key, stk = p
                            if knd == "joker":
                                acc["joker_shop_offered"][key] += 1
                                acc["sticker_shop_offered"][stk] += 1
                            elif knd in ("tarot", "planet", "spectral"):
                                acc["cons_shop_offered"][key] += 1
                        for vi in obs_shop.get("vouchers") or []:
                            p = _parse_observed_item(vi)
                            if p and p[0] == "voucher":
                                acc["voucher_offered"][p[1]] += 1
                        for pi in obs_shop.get("packs") or []:
                            p = _parse_observed_item(pi)
                            if p and p[0] == "booster":
                                acc["booster_offered"][p[1]] += 1
                    else:
                        for c in pre.shop_cards or []:
                            p = _item_from_obj(c)
                            if p is None:
                                continue
                            knd, key, stk = p
                            if knd == "joker":
                                acc["joker_shop_offered"][key] += 1
                                acc["sticker_shop_offered"][stk] += 1
                            elif knd in ("tarot", "planet", "spectral"):
                                acc["cons_shop_offered"][key] += 1
                        for v in pre.shop_vouchers or []:
                            p = _item_from_obj(v)
                            if p and p[0] == "voucher":
                                acc["voucher_offered"][p[1]] += 1
                        for bp in pre.shop_packs or []:
                            p = _item_from_obj(bp)
                            if p and p[0] == "booster":
                                acc["booster_offered"][p[1]] += 1

            # Detect pack offer batch once per Open Pack session
            obs_pack = meta.get("observed_pack")
            if at == ActionType.OPEN_PACK:
                cur_pack_session += 1
                cur_pack_picked = False
                idx_p = act.target_idx
                if idx_p is not None and 0 <= idx_p < len(pre.shop_packs):
                    bp = pre.shop_packs[idx_p]
                    bkey = _norm_booster_key(bp.booster_type.value, bp.size.value)
                    cur_pack_type = bp.booster_type.value.lower()
                    acc["booster_opened"][bkey] += 1
                    acc["pack_opened_by_type"][cur_pack_type] += 1
                elif isinstance(meta.get("target_card"), str):
                    tc = meta["target_card"]
                    mt = re.search(r"booster_type=<BoosterType\.\w+: '([^']+)'", tc)
                    ms = re.search(r"size=<BoosterSize\.\w+: '([^']+)'", tc)
                    if mt and ms:
                        bkey = _norm_booster_key(mt.group(1), ms.group(1))
                        cur_pack_type = mt.group(1).lower()
                        acc["booster_opened"][bkey] += 1
                        acc["pack_opened_by_type"][cur_pack_type] += 1

            if pre.location == Location.PACK and pack_offer_seen_id != cur_pack_session:
                items_p = obs_pack if isinstance(obs_pack, list) and obs_pack else None
                if items_p:
                    pack_offer_seen_id = cur_pack_session
                    for pi in items_p:
                        p = _parse_observed_item(pi)
                        if p is None:
                            continue
                        knd, key, stk = p
                        if knd == "joker":
                            acc["joker_pack_offered"][key] += 1
                            acc["sticker_pack_offered"][stk] += 1
                        elif knd in ("tarot", "planet", "spectral"):
                            acc["cons_pack_offered"][key] += 1
                elif pre.pack_cards:
                    pack_offer_seen_id = cur_pack_session
                    for pc in pre.pack_cards:
                        p = _item_from_obj(pc)
                        if p is None:
                            continue
                        knd, key, stk = p
                        if knd == "joker":
                            acc["joker_pack_offered"][key] += 1
                            acc["sticker_pack_offered"][stk] += 1
                        elif knd in ("tarot", "planet", "spectral"):
                            acc["cons_pack_offered"][key] += 1

            # Action-specific accounting
            if at == ActionType.REROLL_SHOP:
                reroll_seq += 1
                acc["rerolls_total"] += 1

            elif at == ActionType.NEXT_ROUND:
                acc["econ_shop_exit_sum"][a_now] += float(pre.money)
                acc["econ_shop_exit_cnt"][a_now] += 1
                if a_now >= 2:
                    acc["econ_exit_a2p_tot"] += 1
                    if float(pre.money) >= 25.0:
                        acc["econ_exit_ge25_cnt"] += 1
                # Blueprint/Brainstorm copying Perkeo on shop exit
                jkeys = {JOKER_NAME_TO_KEY.get(j.name.value, "") for j in pre.inventory.jokers}
                if "j_perkeo" in jkeys and pre.inventory.consumables and ("j_blueprint" in jkeys or "j_brainstorm" in jkeys):
                    acc["bp_opp"]["j_perkeo"] += 1
                    if "j_perkeo" in _blueprint_targets(pre.inventory.jokers):
                        acc["bp_hit"]["j_perkeo"] += 1

            elif at == ActionType.BUY_CARD or at == ActionType.BUY_AND_USE:
                idx_c = act.target_idx
                cobj = pre.shop_cards[idx_c] if (idx_c is not None and 0 <= idx_c < len(pre.shop_cards)) else None
                parsed = _item_from_obj(cobj)
                if parsed is None and isinstance(meta.get("target_card"), str):
                    tn = meta["target_card"]
                    if tn in JOKER_NAME_TO_KEY:
                        parsed = ("joker", JOKER_NAME_TO_KEY[tn], "clean")
                    elif tn in CONS_NAME_TO_KEY:
                        parsed = ("cons", CONS_NAME_TO_KEY[tn], "clean")
                if parsed is not None:
                    knd, key, stk = parsed
                    if knd == "joker":
                        acc["joker_shop_bought"][key] += 1
                        acc["sticker_shop_bought"][stk] += 1
                        if "rental" in stk:
                            acc["rental_bought_total"] += 1
                            rental_bought_in_shop.add(key)
                    elif knd in ("tarot", "planet", "spectral", "cons"):
                        if at == ActionType.BUY_AND_USE:
                            acc["cons_shop_buy_use"][key] += 1
                            acc["cons_used"][key] += 1
                        else:
                            acc["cons_shop_bought"][key] += 1

            elif at == ActionType.REDEEM_VOUCHER:
                idx_v = act.target_idx
                vobj = pre.shop_vouchers[idx_v] if (idx_v is not None and 0 <= idx_v < len(pre.shop_vouchers)) else None
                parsed = _item_from_obj(vobj)
                if parsed is None and isinstance(meta.get("target_card"), str):
                    vk = VOUCHER_NAME_TO_KEY.get(meta["target_card"])
                    if vk:
                        parsed = ("voucher", vk, "clean")
                if parsed and parsed[0] == "voucher":
                    acc["voucher_redeemed"][parsed[1]] += 1

            elif at == ActionType.USE_IN_PACK:
                cur_pack_picked = True
                idx_p = act.target_idx
                pobj = pre.pack_cards[idx_p] if (idx_p is not None and 0 <= idx_p < len(pre.pack_cards)) else None
                parsed = _item_from_obj(pobj)
                if parsed is None and isinstance(meta.get("target_card"), str):
                    tn = meta["target_card"]
                    if tn in JOKER_NAME_TO_KEY:
                        parsed = ("joker", JOKER_NAME_TO_KEY[tn], "clean")
                    elif tn in CONS_NAME_TO_KEY:
                        parsed = ("cons", CONS_NAME_TO_KEY[tn], "clean")
                if parsed is not None:
                    knd, key, stk = parsed
                    if knd == "joker":
                        acc["joker_pack_picked"][key] += 1
                        acc["sticker_pack_picked"][stk] += 1
                        if "rental" in stk:
                            acc["rental_bought_total"] += 1
                            rental_bought_in_shop.add(key)
                    elif knd in ("tarot", "planet", "spectral", "cons"):
                        acc["cons_pack_picked"][key] += 1
                        acc["cons_pack_used_in_pack"][key] += 1
                        acc["cons_used"][key] += 1

            elif at == ActionType.SKIP_PACK:
                if not cur_pack_picked and cur_pack_type:
                    acc["pack_skipped_by_type"][cur_pack_type] += 1

            elif at == ActionType.USE_CONSUMABLE:
                idx_u = act.target_idx
                uobj = pre.inventory.consumables[idx_u] if (idx_u is not None and 0 <= idx_u < len(pre.inventory.consumables)) else None
                parsed = _item_from_obj(uobj)
                if parsed is None and isinstance(meta.get("target_card"), str):
                    ck = CONS_NAME_TO_KEY.get(meta["target_card"])
                    if ck:
                        parsed = ("cons", ck, "clean")
                if parsed and parsed[0] in ("tarot", "planet", "spectral", "cons"):
                    acc["cons_used"][parsed[1]] += 1

            elif at == ActionType.SELL_CARD:
                tn = str(meta.get("target_card", ""))
                idx_s = act.target_idx
                sobj = None
                if tn in JOKER_NAME_TO_KEY:
                    jk = JOKER_NAME_TO_KEY[tn]
                    # Try matching pre joker for sticker & perish_tally
                    matched_j = None
                    if idx_s is not None and 0 <= idx_s < len(pre.inventory.jokers):
                        cand = pre.inventory.jokers[idx_s]
                        if JOKER_NAME_TO_KEY.get(cand.name.value) == jk:
                            matched_j = cand
                    if matched_j is None:
                        for cand in pre.inventory.jokers:
                            if JOKER_NAME_TO_KEY.get(cand.name.value) == jk:
                                matched_j = cand
                                break
                    stk = _sticker_bucket(
                        bool(getattr(matched_j, "eternal", False)),
                        bool(getattr(matched_j, "perishable", False)),
                        bool(getattr(matched_j, "rental", False)),
                    ) if matched_j else "clean"
                    acc["joker_sold"][jk] += 1
                    acc["sticker_sold"][stk] += 1
                    if matched_j and matched_j.perishable:
                        pt = getattr(matched_j, "perish_tally", None)
                        if pt == 1:
                            acc["perish_sold_t1"] += 1
                        else:
                            acc["perish_sold_other"] += 1
                    if jk in rental_bought_in_shop:
                        acc["rental_churn_same_shop"] += 1
                        rental_bought_in_shop.discard(jk)
                    if jk == "j_invisible" and matched_j is not None:
                        acc["joker_cond_opp"]["j_invisible_sell"] += 1
                        if int((matched_j.state or {}).get("invis_rounds", 0) or 0) >= 2:
                            acc["joker_cond_hit"]["j_invisible_sell"] += 1
                elif tn in CONS_NAME_TO_KEY:
                    acc["cons_sold"][CONS_NAME_TO_KEY[tn]] += 1
                elif idx_s is not None and 0 <= idx_s < len(pre.inventory.jokers):
                    j = pre.inventory.jokers[idx_s]
                    jk = JOKER_NAME_TO_KEY.get(j.name.value)
                    if jk:
                        stk = _sticker_bucket(bool(j.eternal), bool(j.perishable), bool(j.rental))
                        acc["joker_sold"][jk] += 1
                        acc["sticker_sold"][stk] += 1

            elif at == ActionType.REROLL_BOSS:
                acc["boss_reroll_used"] += 1

            elif at in (ActionType.SELECT_BLIND, ActionType.SKIP_BLIND):
                cur_bl = pre.current_blind
                tag_obj = pre.small_blind_tag if cur_bl == BlindName.SMALL else (pre.big_blind_tag if cur_bl == BlindName.BIG else None)
                tk = _tag_key(tag_obj)
                if cur_bl in (BlindName.SMALL, BlindName.BIG) and tk:
                    ab = _ante_bucket(a_now)
                    acc["tag_offered"][tk] += 1
                    acc["tag_offered_by_ante"][ab][tk] += 1
                    dbl_cnt = sum(1 for tg in (pre.active_tags or []) if _tag_key(tg) == "tag_double")
                    db_bkt = f"{min(3, dbl_cnt)}" if dbl_cnt < 3 else "3+"
                    acc["tag_offered_by_dbl"][db_bkt][tk] += 1
                    if at == ActionType.SKIP_BLIND:
                        acc["tag_skipped"][tk] += 1
                        acc["tag_skipped_by_ante"][ab][tk] += 1
                        acc["tag_skipped_by_dbl"][db_bkt][tk] += 1
                if at == ActionType.SELECT_BLIND:
                    # Boss reroll opp check
                    has_dc = any(
                        VOUCHER_NAME_TO_KEY.get(
                            v.name.value if hasattr(v, "name") and hasattr(v.name, "value") else (v.value if hasattr(v, "value") else str(v))
                        ) in ("v_directors_cut", "v_retcon")
                        for v in (pre.vouchers_redeemed or [])
                    )
                    if has_dc and pre.current_blind not in (BlindName.SMALL, BlindName.BIG):
                        acc["boss_reroll_opp"] += 1
                    record_deck_snap(pre)
                    # Record boss blind seen
                    if cur_bl not in (BlindName.SMALL, BlindName.BIG) and pre.boss_blind:
                        bkey = BLIND_NAME_TO_KEY.get(pre.boss_blind)
                        if bkey and (a_now, bkey) not in boss_seen_key:
                            boss_seen_key.add((a_now, bkey))
                            acc["boss_seen"][bkey] += 1
                            last_blind_ante = a_now
                            last_blind_key = bkey
                    else:
                        last_blind_ante = a_now
                        last_blind_key = "bl_small" if cur_bl == BlindName.SMALL else "bl_big"
                    # Blueprint/Brainstorm utility copies at blind select
                    jkeys = {JOKER_NAME_TO_KEY.get(j.name.value, "") for j in pre.inventory.jokers}
                    if "j_blueprint" in jkeys or "j_brainstorm" in jkeys:
                        tgs = _blueprint_targets(pre.inventory.jokers)
                        for uj in ("j_burglar", "j_cartomancer", "j_marble", "j_certificate", "j_riff_raff"):
                            if uj in jkeys:
                                acc["bp_opp"][uj] += 1
                                if uj in tgs:
                                    acc["bp_hit"][uj] += 1

            elif at == ActionType.PLAY_HAND:
                last_blind_hands = int(pre.hands_played_this_round) + 1
                if int(pre.ante) == 1 and int(pre.round) == 1 and pre.current_blind == BlindName.SMALL and not r1_done:
                    r1_hands = last_blind_hands
                # Determine played hand type
                ht_str: str | None = None
                hpct = (dl.field_diffs or {}).get("hands_played_this_round_by_type")
                if isinstance(hpct, list) and hpct:
                    ht_str = str(hpct[-1])
                if not ht_str and act.selected_cards:
                    try:
                        ph = evaluate_poker_hand(act.selected_cards)
                        ht_str = ph.value if hasattr(ph, "value") else str(ph)
                    except Exception:
                        ht_str = None
                if ht_str:
                    acc["hand_by_ante"][a_now][ht_str] += 1

                jkeys = {JOKER_NAME_TO_KEY.get(j.name.value, "") for j in pre.inventory.jokers}
                sel_ids = {c.id for c in act.selected_cards if c.id}
                n_sel = len(act.selected_cards)
                if "j_dna" in jkeys and int(pre.hands_played_this_round) == 0:
                    acc["joker_cond_opp"]["j_dna"] += 1
                    if n_sel == 1:
                        acc["joker_cond_hit"]["j_dna"] += 1
                        acc["joker_act_cnt"]["j_dna"] += 1
                if "j_sixth_sense" in jkeys and int(pre.hands_played_this_round) == 0:
                    has6 = any(hc.card.rank == Rank.SIX and not hc.card.debuffed and hc.card.enhancement != Enhancement.STONE for hc in pre.hand.cards)
                    if has6:
                        acc["joker_cond_opp"]["j_sixth_sense"] += 1
                        if n_sel == 1 and act.selected_cards[0].rank == Rank.SIX:
                            acc["joker_cond_hit"]["j_sixth_sense"] += 1
                            acc["joker_act_cnt"]["j_sixth_sense"] += 1
                if "j_square" in jkeys:
                    acc["joker_cond_opp"]["j_square"] += 1
                    if n_sel == 4:
                        acc["joker_cond_hit"]["j_square"] += 1
                        acc["joker_act_cnt"]["j_square"] += 1
                if "j_ride_the_bus" in jkeys:
                    acc["joker_cond_opp"]["j_ride_the_bus_play"] += 1
                    has_face = any(c.rank in (Rank.JACK, Rank.QUEEN, Rank.KING) and not c.debuffed and c.enhancement != Enhancement.STONE for c in act.selected_cards)
                    if has_face:
                        acc["joker_cond_hit"]["j_ride_the_bus_face"] += 1
                if "j_wee" in jkeys:
                    t_av = sum(1 for hc in pre.hand.cards if hc.card.rank == Rank.TWO and not hc.card.debuffed and hc.card.enhancement != Enhancement.STONE)
                    if t_av > 0:
                        t_pl = sum(1 for c in act.selected_cards if c.rank == Rank.TWO and not c.debuffed and c.enhancement != Enhancement.STONE)
                        acc["joker_cond_opp"]["j_wee_2s"] += t_av
                        acc["joker_cond_hit"]["j_wee_2s"] += t_pl
                if "j_vagabond" in jkeys and len(pre.inventory.consumables) < pre.inventory.max_consumables:
                    acc["joker_cond_opp"]["j_vagabond"] += 1
                    if float(pre.money) <= 4.0:
                        acc["joker_cond_hit"]["j_vagabond"] += 1
                        acc["joker_act_cnt"]["j_vagabond"] += 1
                if "j_blackboard" in jkeys:
                    held = [hc.card for hc in pre.hand.cards if hc.card.id not in sel_ids]
                    acc["joker_cond_opp"]["j_blackboard"] += 1
                    if all(c.is_suit(Suit.SPADES) or c.is_suit(Suit.CLUBS) for c in held):
                        acc["joker_cond_hit"]["j_blackboard"] += 1
                if "j_baron" in jkeys:
                    k_tot = sum(1 for hc in pre.hand.cards if hc.card.rank == Rank.KING and not hc.card.debuffed)
                    if k_tot > 0:
                        k_held = sum(1 for hc in pre.hand.cards if hc.card.id not in sel_ids and hc.card.rank == Rank.KING and not hc.card.debuffed)
                        acc["joker_cond_opp"]["j_baron_kings"] += k_tot
                        acc["joker_cond_hit"]["j_baron_kings"] += k_held
                # Seals on play
                is_clear = bool(st.round_won or ((st.current_chips or 0) >= (pre.target_chips or 1e18)))
                for hc in pre.hand.cards:
                    if hc.facing_back or hc.card.debuffed:
                        continue
                    played_it = hc.card.id in sel_ids
                    if hc.card.seal == Seal.BLUE:
                        acc["seal_opp"]["blue_all"] += 1
                        if not played_it:
                            acc["seal_hit"]["blue_all"] += 1
                        if is_clear:
                            acc["seal_opp"]["blue_lethal"] += 1
                            if not played_it:
                                acc["seal_hit"]["blue_lethal"] += 1
                    if hc.card.enhancement == Enhancement.GOLD and is_clear:
                        acc["seal_opp"]["gold_lethal"] += 1
                        if not played_it:
                            acc["seal_hit"]["gold_lethal"] += 1
                    if hc.card.enhancement == Enhancement.STEEL:
                        acc["seal_opp"]["steel_all"] += 1
                        if not played_it:
                            acc["seal_hit"]["steel_all"] += 1
                    if hc.card.seal == Seal.RED:
                        acc["seal_opp"]["red_all"] += 1
                        if played_it:
                            acc["seal_hit"]["red_all"] += 1

            elif at == ActionType.DISCARD:
                last_blind_discards = int(pre.discards_used_this_round) + 1
                jkeys = {JOKER_NAME_TO_KEY.get(j.name.value, "") for j in pre.inventory.jokers}
                sel_ids = {c.id for c in act.selected_cards if c.id}
                if "j_trading" in jkeys and int(pre.discards_used_this_round) == 0:
                    acc["joker_cond_opp"]["j_trading"] += 1
                    if len(act.selected_cards) == 1:
                        acc["joker_cond_hit"]["j_trading"] += 1
                        acc["joker_act_cnt"]["j_trading"] += 1
                if "j_green_joker" in jkeys:
                    acc["joker_cond_opp"]["j_green_disc_rate"] += 1
                    acc["joker_cond_hit"]["j_green_disc_rate"] += 1
                if "j_mail" in jkeys:
                    acc["joker_cond_opp"]["j_mail_disc"] += 1
                    if any(getattr(j, "state", {}).get("target_rank") and any(c.rank.value == str(j.state["target_rank"]) for c in act.selected_cards) for j in pre.inventory.jokers if j.name.value == "Mail-In Rebate"):
                        acc["joker_cond_hit"]["j_mail_disc"] += 1
                        acc["joker_act_cnt"]["j_mail"] += 1
                for hc in pre.hand.cards:
                    if not hc.facing_back and not hc.card.debuffed and hc.card.seal == Seal.PURPLE:
                        acc["seal_opp"]["purple_disc"] += 1
                        if hc.card.id in sel_ids:
                            acc["seal_hit"]["purple_disc"] += 1

            elif at == ActionType.END_ROUND:
                if (a_now, r_now) not in round_blind_recorded:
                    round_blind_recorded.add((a_now, r_now))
                    acc["blinds_played_by_ante"][a_now] += 1
                    acc["hands_per_blind_sum"][a_now] += float(st.hands_played_this_round or last_blind_hands or pre.hands_played_this_round)
                    acc["discards_per_blind_sum"][a_now] += float(st.discards_used_this_round or last_blind_discards or pre.discards_used_this_round)
                if a_now == 1 and r_now == 1 and not r1_done:
                    r1_done = True
                    h_use = int(r1_hands or pre.hands_played_this_round or 1)
                    acc["r1_outcomes"][f"{min(5, max(1, h_use))}h"] += 1

            # Track joker stat deltas when count unchanged
            cur_stats, cur_cnts = extract_joker_stats(st)
            for jk, cnt in cur_cnts.items():
                if cnt == prev_joker_counts.get(jk, 0):
                    ps = prev_joker_stats.get(jk, {})
                    cs = cur_stats.get(jk, {})
                    for sk, cv in cs.items():
                        pv = ps.get(sk)
                        if pv is not None and cv != pv:
                            diff = cv - pv
                            if diff > 0:
                                acc["joker_stat_delta"][jk][f"{sk}_gain"] += diff
                                acc["joker_stat_delta"][jk][f"{sk}_trig"] += 1.0
                            elif diff < 0:
                                acc["joker_stat_delta"][jk][f"{sk}_loss"] += -diff
                                acc["joker_stat_delta"][jk][f"{sk}_reset"] += 1.0
            prev_joker_stats, prev_joker_counts = cur_stats, cur_cnts

            # Check win condition
            if st.ante > 8 or (
                pre.ante == 8
                and pre.current_blind not in (BlindName.SMALL, BlindName.BIG)
                and (st.round_won or ((st.current_chips or 0) >= (st.target_chips or 1) and (st.target_chips or 0) > 0))
            ):
                won_a8 = True

        if won_a8:
            acc["wins"] = 1
        else:
            acc["loss_antes"].append(min(8, max(1, max_ante)))
            acc["loss_dollars_sum"] += last_dollars
            acc["loss_dollars_cnt"] += 1
            if not r1_done and max_ante == 1 and int(st.round) == 1:
                acc["r1_outcomes"]["loss"] += 1
            if last_blind_key not in ("bl_small", "bl_big"):
                acc["boss_lost"][last_blind_key] += 1

        return (path_str, deck_key, acc, None)
    except Exception as exc:
        return (path_str, "error", None, f"{type(exc).__name__}: {exc}")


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
        "seal_opp", "seal_hit", "total_actions",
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
    }


def _weighted_balance_rate(by_deck: dict[str, dict[str, Any]], num_key: str, den_key: str, key: str) -> tuple[float, float]:
    """Returns `(balanced_rate, total_den)` weighting each deck equally where `den > 0`."""
    vals = []
    tot_den = 0.0
    for d in DECKS:
        dd = by_deck.get(d)
        if not dd:
            continue
        den = float(dd.get(den_key, {}).get(key, 0))
        if den > 0:
            vals.append(float(dd.get(num_key, {}).get(key, 0)) / den)
            tot_den += den
    return (sum(vals) / len(vals) if vals else 0.0, tot_den)


def main() -> None:
    p = argparse.ArgumentParser(description="Comprehensive BU Gold Stake reference audit.")
    p.add_argument("--traj-dir", default="output/prod/trajectories")
    p.add_argument("--out-json", default="tools/audit_leg2_bu_ref.json")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = p.parse_args()

    t0 = time.time()
    files = sorted(glob.glob(str(Path(args.traj_dir) / "*_trajectory.json")))
    print(f"[BU-Audit] Found {len(files)} trajectory files; running with {args.workers} workers...", flush=True)

    raw_acc = _new_deck_acc()
    anaglyph_acc = _new_deck_acc()
    non_anaglyph_acc = _new_deck_acc()
    by_deck_acc: dict[str, dict[str, Any]] = {d: _new_deck_acc() for d in DECKS}
    skipped = []
    errors = []

    try:
        from tqdm import tqdm
        pbar = tqdm(total=len(files), desc="BU Ref Audit", unit="vod", dynamic_ncols=True)
    except ImportError:
        pbar = None

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_vod, f): f for f in files}
        for fut in as_completed(futs):
            path_str, deck_key, acc, err = fut.result()
            if deck_key == "skip_stake":
                skipped.append((Path(path_str).name, err))
            elif deck_key == "error" or acc is None:
                errors.append((Path(path_str).name, err))
            else:
                _merge_acc(raw_acc, acc)
                _merge_acc(by_deck_acc[deck_key], acc)
                if deck_key == "b_anaglyph":
                    _merge_acc(anaglyph_acc, acc)
                else:
                    _merge_acc(non_anaglyph_acc, acc)
            if pbar is not None:
                pbar.update(1)
    if pbar is not None:
        pbar.close()

    by_deck_fin = {d: _finalize_acc(a) for d, a in by_deck_acc.items() if a["games"] > 0}
    balanced_wr = sum(v["win_rate"] for v in by_deck_fin.values()) / max(1, len(by_deck_fin))

    # Build deck-balanced summary rates for top comparison tables
    out = {
        "meta": {
            "files_total": len(files),
            "gold_stake_games": int(raw_acc["games"]),
            "skipped_non_gold": skipped,
            "errors": errors,
            "elapsed_s": round(time.time() - t0, 2),
            "deck_counts": {d: int(by_deck_acc[d]["games"]) for d in DECKS},
            "balanced_win_rate": balanced_wr,
        },
        "raw": _finalize_acc(raw_acc),
        "anaglyph": _finalize_acc(anaglyph_acc),
        "non_anaglyph": _finalize_acc(non_anaglyph_acc),
        "by_deck": by_deck_fin,
    }
    op = Path(args.out_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[BU-Audit] Done in {time.time() - t0:.1f}s | Gold={raw_acc['games']} (wins={raw_acc['wins']}, "
        f"raw_wr={raw_acc['wins']/max(1,raw_acc['games']):.2%}, bal_wr={balanced_wr:.2%}) | "
        f"skipped={len(skipped)} errors={len(errors)} -> {op}",
        flush=True,
    )
    if errors:
        print(f"[BU-Audit] Errors sample: {errors[:5]}", flush=True)


if __name__ == "__main__":
    main()
