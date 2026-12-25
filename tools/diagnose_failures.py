"""Empirical failure-mode & mechanic-usage diagnostic across 15 Gold Stake decks.

Runs N balanced Gold Stake games in `BalatroVecEnv` and measures:
- Per-deck win rate, mean loss Ante, failure Ante histogram
- Conditional 1-card / scaling / econ / seal joker usage & miss rates:
  DNA, Sixth Sense, Trading Card, Vagabond, Obelisk, Campfire, Green Joker,
  Ride the Bus, Square Joker, Wee Joker, Space Joker, Supernova, Card Sharp,
  Blackboard, Baron, Mime, Gold / Steel / Blue / Purple / Red Seals
- Blueprint / Brainstorm utility positioning across blind start, hand 1, discard, final/hold, shop exit
- Shop / skip / interest / reroll / reorder / lethal-throw macro metrics

Usage:
    python -m tools.diagnose_failures --weights training/weights/rl_rl_run4_p2/best.pt --episodes 450
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models import hand_select as HS
from training.models.io import build_policy
from training.reinforcement.utility_swap import apply_tactical_assist_batch
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroVecEnv, DECKS, HANDS, IDS, obs_layout

_CENTER = IDS["center"]
_TAG = IDS["tag"]
_TAG_NAME_BY_OBS = {int(v) + 1: k for k, v in _TAG.items()}
_JOKER_OBS = {k: int(v) + 1 for k, v in _CENTER.items() if k.startswith("j_")}
_JOKER_KEY_BY_OBS = {v: k for k, v in _JOKER_OBS.items()}
_ENH_OBS = {k: int(v) + 1 for k, v in _CENTER.items() if k.startswith("m_")}

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_PLAY_ID = ACTION_INDEX["PLAY"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_OPEN_BOOST_START = ACTION_INDEX["OPEN_0"]
_SELL_JOKER_START = ACTION_INDEX["SELL_JOKER_0"]
_PLAY_ANY_IDS = frozenset({_PLAY_ID} | {ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_")})

# Map action id -> play_preview row (0..11)
_PLAY_ACT_TO_HT = {
    ACTION_INDEX[name]: idx
    for idx, name in enumerate(
        (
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
    )
}

_SEAL_GOLD, _SEAL_RED, _SEAL_BLUE, _SEAL_PURPLE = 1, 2, 3, 4


def _blueprint_copy_target(joker_ids: list[int], bp_idx: int) -> int | None:
    """Blueprint copies the non-Blueprint joker (or Brainstorm chain) immediately to its right."""
    if bp_idx + 1 >= len(joker_ids):
        return None
    seen = {bp_idx}
    cur = bp_idx + 1
    while 0 <= cur < len(joker_ids):
        jk = _JOKER_KEY_BY_OBS.get(joker_ids[cur])
        if jk == "j_blueprint":
            nxt = cur + 1
        elif jk == "j_brainstorm":
            nxt = 0
        else:
            return joker_ids[cur]
        if nxt in seen or nxt >= len(joker_ids):
            return None
        seen.add(nxt)
        cur = nxt
    return None


def _brainstorm_copy_target(joker_ids: list[int]) -> int | None:
    """Brainstorm copies the leftmost joker (following Blueprint chains)."""
    if not joker_ids:
        return None
    seen: set[int] = set()
    cur = 0
    while 0 <= cur < len(joker_ids):
        jk = _JOKER_KEY_BY_OBS.get(joker_ids[cur])
        if jk == "j_brainstorm":
            return None if cur in seen else None
        if jk == "j_blueprint":
            if cur in seen:
                return None
            seen.add(cur)
            cur += 1
            continue
        return joker_ids[cur]
    return None


def _copy_targets_held(joker_ids: list[int]) -> set[str]:
    out: set[str] = set()
    bp_id = _JOKER_OBS["j_blueprint"]
    bs_id = _JOKER_OBS["j_brainstorm"]
    for idx, jid in enumerate(joker_ids):
        tgt = None
        if jid == bp_id:
            tgt = _blueprint_copy_target(joker_ids, idx)
        elif jid == bs_id:
            tgt = _brainstorm_copy_target(joker_ids)
        if tgt is not None:
            k = _JOKER_KEY_BY_OBS.get(tgt)
            if k is not None:
                out.add(k)
    return out


def diagnose_checkpoint(
    weights_path: str,
    *,
    episodes: int = 450,
    stake: int = 8,
    seed: int = 400_000,
    threads: int = 16,
    device_str: str = "cuda",
    stochastic: bool = False,
    tactical_assist: bool = False,
    combat_solver: bool = False,
    joker_filters: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    groups, obs_size = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    net = build_policy(
        groups,
        dev,
        weights=weights_path,
        len_buckets=4,
        joker_filters=(True if joker_filters else None),
    )
    use_jf = bool(joker_filters or getattr(net.model, "joker_filters", False))
    net.model.eval()
    amp = dev.type == "cuda"

    n_envs = min(max(len(DECKS), episodes), 240)
    # Balance exact deck quotas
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

    o, info = vec.reset()

    # Counters
    deck_stats: dict[str, dict[str, Any]] = {
        d: {"games": 0, "wins": 0, "loss_antes": [], "win_dollars": [], "loss_dollars": []} for d in DECKS
    }
    fail_ante_hist: Counter[int] = Counter()
    act_counts: Counter[str] = Counter()
    tag_offered: Counter[str] = Counter()
    tag_skipped: Counter[str] = Counter()
    m: Counter[str] = Counter()

    round_had_lethal = np.zeros(n_envs, dtype=bool)
    ep_steps = np.zeros(n_envs, dtype=np.int32)
    ep_reorders = np.zeros(n_envs, dtype=np.int32)
    ep_unneeded_reorders = np.zeros(n_envs, dtype=np.int32)
    ep_rerolls = np.zeros(n_envs, dtype=np.int32)
    ep_sells = np.zeros(n_envs, dtype=np.int32)
    ep_shops = np.zeros(n_envs, dtype=np.int32)
    prev_state_shop = np.zeros(n_envs, dtype=bool)

    sc_off = gmap["scalars"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]
    hd_off, hd_r, hd_c = gmap["hand"]
    cn_off = gmap["consumables"][0]
    bt_off = gmap["blind_tags"][0]
    rctx_off = gmap["round_ctx"][0]
    pp_off, pp_r, pp_c = gmap.get("play_preview", (0, 0, 0))
    tc_off = gmap.get("tactical_ctx", (0, 0, 0))[0]
    pm_obs_off, _, pm_obs_c = gmap.get("play_masks", (0, 0, 0))

    done_games = 0
    done_wins = 0
    total_target = sum(slot_target)
    step_i = 0

    pbar = None
    if progress:
        try:
            from tqdm import tqdm

            pbar = tqdm(total=total_target, desc=f"Diagnose (S{stake})", unit="game", dynamic_ncols=True)
        except ImportError:
            pbar = None

    try:
        while done_games < total_target and step_i < 12000:
            step_i += 1
            buf = vec.obs_buffer
            obs_t = torch.cat(
                [torch.from_numpy(buf).to(dev), torch.from_numpy(o["selection"]).to(dev)],
                dim=1,
            )
            mask_t = torch.from_numpy(info["action_mask"]).to(dev)
            spec_t = torch.from_numpy(info["sel_spec"]).to(dev).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(dev)
            if getattr(net.model, "combat_scorer", None) is not None:
                is_sh_d = np.argmax(buf[:, sc_off : sc_off + 10], axis=1) == 1
                sh_i = np.flatnonzero(is_sh_d)
                ma_i = np.flatnonzero(~is_sh_d)
                a_t = torch.zeros(n_envs, dtype=torch.long, device=dev)
                pk_t = torch.full((n_envs, 5), -1, dtype=torch.long, device=dev)
                pm_t = torch.zeros((n_envs, 5), dtype=torch.int32, device=dev)
                if len(ma_i) > 0:
                    ma_t = torch.from_numpy(ma_i.astype(np.int64)).to(dev)
                    ma_a, _, _, ma_pk, _, ma_pm = net.model.act(
                        obs_t.index_select(0, ma_t),
                        mask_t.index_select(0, ma_t),
                        spec_t.index_select(0, ma_t),
                        hctx_t.index_select(0, ma_t),
                        info["hand_ctx"][ma_i],
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=not stochastic,
                    )
                    a_t[ma_t] = ma_a
                    pk_t[ma_t] = ma_pk
                    pm_t[ma_t] = ma_pm
                if len(sh_i) > 0:
                    sh_t = torch.from_numpy(sh_i.astype(np.int64)).to(dev)
                    am_d, ad_d, aa_d, ap_d, af_d, av_d, _ = vec.write_combat_arms(sh_i)
                    ca, cpk, _, _ = net.model.act_combat_arms(
                        obs_t.index_select(0, sh_t),
                        mask_t.index_select(0, sh_t),
                        spec_t.index_select(0, sh_t),
                        hctx_t.index_select(0, sh_t),
                        info["hand_ctx"][sh_i],
                        torch.from_numpy(am_d).to(dev),
                        torch.from_numpy(ad_d).to(dev),
                        torch.from_numpy(aa_d).to(dev),
                        torch.from_numpy(ap_d).to(dev),
                        torch.from_numpy(af_d).to(dev),
                        torch.from_numpy(av_d).to(dev),
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=not stochastic,
                    )
                    a_t[sh_t] = ca
                    pk_t[sh_t] = cpk
            else:
                a_t, _, _, pk_t, _, pm_t = net.model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    info["hand_ctx"],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=not stochastic,
                )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
            pm_np = pm_t.cpu().numpy()
            if combat_solver:
                active_u8 = np.fromiter(
                    (1 if slot_done[i] < slot_target[i] else 0 for i in range(n_envs)),
                    dtype=np.uint8,
                    count=n_envs,
                )
                sw, pl, di, re = vec.apply_combat_solver(a_np, pk_np, active_u8)
                m["solver_utility_swaps"] += sw
                m["solver_plays"] += pl
                m["solver_discards"] += di
                m["solver_reorders"] += re
            elif tactical_assist:
                apply_tactical_assist_batch(buf, info["action_mask"], info["hand_ctx"], a_np, pk_np, gmap)
            pre_chosen_ht_lethal = np.zeros(n_envs, dtype=bool)

            # Pre-step observation audit on all slots still under quota
            for i in range(n_envs):
                if slot_done[i] >= slot_target[i]:
                    continue
                ep_steps[i] += 1
                aid = int(a_np[i])
                aname = ACTIONS[aid]
                if aid == _REORDER_ID:
                    act_counts["REORDER_JOKERS"] += 1
                    ep_reorders[i] += 1
                elif use_jf and aname.startswith("JOKER_FRONT_"):
                    act_counts["TRIGGER_JOKER"] += 1
                elif aid in _PLAY_ANY_IDS:
                    act_counts["PLAY*"] += 1
                elif aid == _DISCARD_ID:
                    act_counts["DISCARD"] += 1
                elif aid == _REROLL_ID:
                    act_counts["REROLL"] += 1
                    ep_rerolls[i] += 1
                elif _SELL_JOKER_START <= aid < _SELL_JOKER_START + 20:
                    act_counts["SELL_JOKER"] += 1
                    ep_sells[i] += 1
                elif aid == _SKIP_BLIND_ID:
                    act_counts["SKIP_BLIND"] += 1
                elif aid == _SELECT_BLIND_ID:
                    act_counts["SELECT_BLIND"] += 1
                else:
                    act_counts["OTHER"] += 1

                row = buf[i]
                sc = row[sc_off : sc_off + 48]
                # STATES order in obs.rs: 0 BlindSelect, 1 SelectingHand, 2 RoundEval, 3 Shop, 4..8 Pack, 9 GameOver
                st_idx = int(np.argmax(sc[:10]))
                ante = int(round(float(sc[10])))
                dollars = float(sc[12])
                hands_left = int(round(float(sc[13])))
                discards_left = int(round(float(sc[14])))
                interest_cap = float(sc[24])
                on_deck = int(round(float(sc[26])))
                hands_played = int(round(float(sc[34])))
                discards_used = int(round(float(sc[35])))
                most_played_ht = int(round(float(sc[42])))

                jokers_mat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                joker_ids = [int(round(float(r[1]))) for r in jokers_mat if r[0] > 0.5 and r[6] < 0.5]
                joker_keys = {_JOKER_KEY_BY_OBS[jid] for jid in joker_ids if jid in _JOKER_KEY_BY_OBS}
                copy_targets = _copy_targets_held(joker_ids) if ("j_blueprint" in joker_keys or "j_brainstorm" in joker_keys) else set()

                hand_mat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
                n_hand = int(sum(1 for r in hand_mat if r[0] > 0.5))
                cons_mat = row[cn_off : cn_off + 10 * 39].reshape(10, 39)
                n_cons = int(sum(1 for r in cons_mat if r[0] > 0.5))
                cons_cap = int(round(float(sc[22])))

                picks = [int(p) for p in pk_np[i] if int(p) >= 0 and int(p) < n_hand]
                pick_set = set(picks)
                held_idxs = [idx for idx in range(n_hand) if idx not in pick_set]

                if st_idx == 3:  # Shop
                    if not prev_state_shop[i]:
                        ep_shops[i] += 1
                    prev_state_shop[i] = True
                    if aid == _END_SHOP_ID:
                        m["shop_exits"] += 1
                        if ante >= 2 and dollars >= min(25.0, interest_cap):
                            m["shop_exit_ge25"] += 1
                        if "j_vagabond" in joker_keys and n_cons < cons_cap:
                            m["vagabond_shop_exits"] += 1
                            if dollars <= 4.0:
                                m["vagabond_shop_le4"] += 1
                        if "j_perkeo" in joker_keys and n_cons > 0 and ("j_blueprint" in joker_keys or "j_brainstorm" in joker_keys):
                            m["bp_perkeo_opp"] += 1
                            if "j_perkeo" in copy_targets:
                                m["bp_perkeo_hit"] += 1
                else:
                    prev_state_shop[i] = False

                if st_idx == 0:  # BlindSelect
                    bt = row[bt_off : bt_off + 3]
                    tag_obs_id = int(round(float(bt[0]))) if on_deck == 1 else (int(round(float(bt[1]))) if on_deck == 2 else 0)
                    if tag_obs_id > 0 and aid in (_SELECT_BLIND_ID, _SKIP_BLIND_ID):
                        tname = _TAG_NAME_BY_OBS.get(tag_obs_id, f"tag_{tag_obs_id}")
                        tag_offered[tname] += 1
                        if aid == _SKIP_BLIND_ID:
                            tag_skipped[tname] += 1
                    if aid == _SELECT_BLIND_ID and ("j_blueprint" in joker_keys or "j_brainstorm" in joker_keys):
                        for util_j in ("j_burglar", "j_cartomancer", "j_marble"):
                            if util_j in joker_keys:
                                m[f"bp_{util_j}_opp"] += 1
                                if util_j in copy_targets:
                                    m[f"bp_{util_j}_hit"] += 1

                elif st_idx == 1:  # SelectingHand
                    # Lethal availability from tactical_ctx[0] & RustMaskGate usage breakdown
                    is_lethal_avail = bool(tc_off > 0 and row[tc_off] > 0.5)
                    if aid in _PLAY_ANY_IDS:
                        chosen_ht = _PLAY_ACT_TO_HT[aid]
                        chosen_ht_lethal = bool(pp_off > 0 and row[pp_off + chosen_ht * pp_c + 3] > 0.5)
                        pre_chosen_ht_lethal[i] = chosen_ht_lethal
                        if pm_obs_off > 0 and row[pm_obs_off + chosen_ht * pm_obs_c : pm_obs_off + (chosen_ht + 1) * pm_obs_c].any():
                            m["rust_mask_eligible_plays"] += 1
                            used_rm = bool((int(pm_np[i, 0]) & HS.RUST_MASK_BIT) != 0)
                            if used_rm:
                                m["rust_mask_used_plays"] += 1
                            if chosen_ht_lethal:
                                m["rust_mask_lethal_opp"] += 1
                                if used_rm:
                                    m["rust_mask_lethal_used"] += 1
                            elif chosen_ht > 7 or chosen_ht == 4:
                                m["rust_mask_sub5_nonlethal_opp"] += 1
                                if used_rm:
                                    m["rust_mask_sub5_nonlethal_used"] += 1
                    if is_lethal_avail and aid in _PLAY_ANY_IDS:
                        m["lethal_avail_play_steps"] += 1
                        # Exact step clear checked below via info["blinds"]!
                    if is_lethal_avail:
                        round_had_lethal[i] = True
                        if aid not in _PLAY_ANY_IDS:
                            m["lethal_avail_but_not_play"] += 1

                    # DNA on Hand 1
                    if "j_dna" in joker_keys and hands_played == 0:
                        m["dna_opp"] += 1
                        if aid in _PLAY_ANY_IDS and len(picks) == 1:
                            m["dna_1card_hit"] += 1
                        elif aid in _PLAY_ANY_IDS:
                            m["dna_play_gt1card"] += 1
                        else:
                            m["dna_not_play"] += 1
                        if aid in _PLAY_ANY_IDS and len(picks) == 1 and ("j_blueprint" in joker_keys or "j_brainstorm" in joker_keys):
                            m["bp_j_dna_opp"] += 1
                            if "j_dna" in copy_targets:
                                m["bp_j_dna_hit"] += 1

                    # Sixth Sense on Hand 1 with un-debuffed 6
                    has_six = any(
                        int(round(float(hand_mat[hi, 2]))) == 6 and hand_mat[hi, 6] < 0.5 and hand_mat[hi, 7] < 0.5 and int(round(float(hand_mat[hi, 1]))) != _ENH_OBS["m_stone"]
                        for hi in range(n_hand)
                    )
                    if "j_sixth_sense" in joker_keys and hands_played == 0 and has_six:
                        m["sixth_sense_opp"] += 1
                        if aid in _PLAY_ANY_IDS and len(picks) == 1 and int(round(float(hand_mat[picks[0], 2]))) == 6:
                            m["sixth_sense_hit"] += 1
                        if "j_blueprint" in joker_keys or "j_brainstorm" in joker_keys:
                            m["bp_j_sixth_sense_opp"] += 1
                            if "j_sixth_sense" in copy_targets:
                                m["bp_j_sixth_sense_hit"] += 1

                    # Trading Card on Discard 1
                    if "j_trading" in joker_keys and discards_used == 0 and discards_left > 0:
                        m["trading_card_opp"] += 1
                        if aid == _DISCARD_ID and len(picks) == 1:
                            m["trading_card_1card_hit"] += 1
                        elif aid == _DISCARD_ID:
                            m["trading_card_disc_gt1"] += 1
                        else:
                            m["trading_card_not_disc"] += 1

                    # Mail-In Rebate on discard
                    if "j_mail" in joker_keys and discards_left > 0 and aid == _DISCARD_ID:
                        has_mail_in_hand = any(hand_mat[hi, 36] > 0.5 and hand_mat[hi, 6] < 0.5 for hi in range(n_hand))
                        if has_mail_in_hand:
                            m["mail_disc_opp"] += 1
                            if any(hand_mat[pi, 36] > 0.5 for pi in picks):
                                m["mail_disc_hit"] += 1
                            if "j_blueprint" in joker_keys or "j_brainstorm" in joker_keys:
                                m["bp_j_mail_opp"] += 1
                                if "j_mail" in copy_targets:
                                    m["bp_j_mail_hit"] += 1

                    # Vagabond during round
                    if "j_vagabond" in joker_keys and aid in _PLAY_ANY_IDS and n_cons < cons_cap:
                        m["vagabond_play_opp"] += 1
                        if dollars <= 4.0:
                            m["vagabond_play_le4"] += 1

                    # Green Joker discards
                    if "j_green_joker" in joker_keys:
                        m["green_joker_combat_steps"] += 1
                        if aid == _DISCARD_ID:
                            m["green_joker_discards"] += 1

                    # Square Joker 4-card hands
                    if "j_square" in joker_keys and aid in _PLAY_ANY_IDS:
                        m["square_plays"] += 1
                        if len(picks) == 4:
                            m["square_4card_hits"] += 1

                    # Ride the Bus face-card plays
                    if "j_ride_the_bus" in joker_keys and aid in _PLAY_ANY_IDS:
                        m["bus_plays"] += 1
                        played_face = any(
                            int(round(float(hand_mat[pi, 2]))) in (11, 12, 13)
                            and hand_mat[pi, 6] < 0.5
                            and int(round(float(hand_mat[pi, 1]))) != _ENH_OBS["m_stone"]
                            for pi in picks
                        )
                        if played_face:
                            m["bus_face_plays"] += 1

                    # Wee Joker playing 2s
                    if "j_wee" in joker_keys and aid in _PLAY_ANY_IDS:
                        twos_avail = sum(
                            1 for hi in range(n_hand)
                            if int(round(float(hand_mat[hi, 2]))) == 2 and hand_mat[hi, 6] < 0.5 and int(round(float(hand_mat[hi, 1]))) != _ENH_OBS["m_stone"]
                        )
                        if twos_avail > 0:
                            twos_played = sum(
                                1 for pi in picks
                                if int(round(float(hand_mat[pi, 2]))) == 2 and hand_mat[pi, 6] < 0.5 and int(round(float(hand_mat[pi, 1]))) != _ENH_OBS["m_stone"]
                            )
                            m["wee_2s_avail"] += twos_avail
                            m["wee_2s_played"] += twos_played

                    # Blackboard: held cards all spades/clubs (cols 25 spades, 27 clubs, not stone, or wild col 26/28)
                    if "j_blackboard" in joker_keys and aid in _PLAY_ANY_IDS:
                        m["blackboard_plays"] += 1
                        all_black = True
                        for hi in held_idxs:
                            # Stone (zero suit) or Hearts (col 26 > 0.5 and Spades/Clubs not satisfied? wait: wild has all 4 suits > 0.5!)
                            sp_cl = (hand_mat[hi, 25] > 0.5) or (hand_mat[hi, 27] > 0.5)
                            if not sp_cl:
                                all_black = False
                                break
                        if all_black:
                            m["blackboard_clear_hits"] += 1

                    # Baron: keeping Kings in hand
                    if "j_baron" in joker_keys and aid in _PLAY_ANY_IDS:
                        kings_held = sum(1 for hi in held_idxs if int(round(float(hand_mat[hi, 2]))) == 13 and hand_mat[hi, 6] < 0.5)
                        kings_tot = sum(1 for hi in range(n_hand) if int(round(float(hand_mat[hi, 2]))) == 13 and hand_mat[hi, 6] < 0.5)
                        if kings_tot > 0:
                            m["baron_kings_avail"] += kings_tot
                            m["baron_kings_held"] += kings_held

                    # Mime copying vs held Gold/Blue
                    if "j_mime" in joker_keys and ("j_blueprint" in joker_keys or "j_brainstorm" in joker_keys) and aid in _PLAY_ANY_IDS:
                        has_hold_val = any(
                            (int(round(float(hand_mat[hi, 1]))) == _ENH_OBS["m_gold"] or int(round(float(hand_mat[hi, 5]))) == _SEAL_BLUE)
                            for hi in held_idxs
                        )
                        if is_lethal_avail and has_hold_val:
                            m["bp_j_mime_opp"] += 1
                            if "j_mime" in copy_targets:
                                m["bp_j_mime_hit"] += 1

                    # Card Sharp: repeating same hand type if already played this round (`rctx_off + 16 + ht > 0`)
                    if "j_card_sharp" in joker_keys and aid in _PLAY_ACT_TO_HT and aid != _PLAY_ID:
                        ht = _PLAY_ACT_TO_HT[aid]
                        m["card_sharp_declared_plays"] += 1
                        if row[rctx_off + 16 + ht] > 0.5:
                            m["card_sharp_repeat_hits"] += 1

                    # Obelisk: declared play hits most_played_hand (`most_played_ht`)
                    if "j_obelisk" in joker_keys and aid in _PLAY_ACT_TO_HT and aid != _PLAY_ID and hands_left >= 1:
                        ht = _PLAY_ACT_TO_HT[aid]
                        m["obelisk_declared_plays"] += 1
                        if ht == most_played_ht:
                            m["obelisk_reset_hits"] += 1

                    # Card Enhancements & Seals (especially when LETHAL or discarding!)
                    for hi in range(n_hand):
                        if hand_mat[hi, 7] > 0.5 or hand_mat[hi, 6] > 0.5:
                            continue
                        cid = int(round(float(hand_mat[hi, 1])))
                        seal = int(round(float(hand_mat[hi, 5])))
                        played_it = hi in pick_set
                        if seal == _SEAL_BLUE:
                            m["blue_seal_hand_steps"] += 1
                            if aid in _PLAY_ANY_IDS:
                                m["blue_seal_on_play_opp"] += 1
                                if not played_it:
                                    m["blue_seal_held_on_play"] += 1
                                if is_lethal_avail:
                                    m["blue_seal_lethal_opp"] += 1
                                    if not played_it:
                                        m["blue_seal_lethal_held"] += 1
                        if seal == _SEAL_PURPLE and discards_left > 0:
                            m["purple_seal_disc_opp"] += 1
                            if aid == _DISCARD_ID and played_it:
                                m["purple_seal_discarded"] += 1
                        if cid == _ENH_OBS["m_gold"] and aid in _PLAY_ANY_IDS and is_lethal_avail:
                            m["gold_card_lethal_opp"] += 1
                            if not played_it:
                                m["gold_card_lethal_held"] += 1
                        if cid == _ENH_OBS["m_steel"] and aid in _PLAY_ANY_IDS and is_lethal_avail:
                            m["steel_card_lethal_opp"] += 1
                            if not played_it:
                                m["steel_card_lethal_held"] += 1
                        if seal == _SEAL_RED and aid in _PLAY_ANY_IDS:
                            m["red_seal_play_opp"] += 1
                            if played_it:
                                m["red_seal_played"] += 1

            # Track pre-step state / blind chips for lethal miss check
            pre_is_combat = (np.argmax(buf[:, sc_off : sc_off + 10], axis=1) == 1)
            pre_lethal = (buf[:, tc_off] > 0.5) if tc_off > 0 else np.zeros(n_envs, dtype=bool)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc

            m["illegal"] += int(info["illegal"].sum())
            m["dead_ends"] += int(info["dead_end"].sum())
            m["softlocks_avoided"] += int(info["softlocks_avoided"].sum())
            m["reorder_unneeded"] += int(info["reorder_unneeded"].sum())

            for i in range(n_envs):
                if slot_done[i] >= slot_target[i]:
                    continue
                if pre_is_combat[i] and pre_lethal[i] and int(a_np[i]) in _PLAY_ANY_IDS:
                    if int(info["blinds"][i]) == 0:
                        m["lethal_play_failed_to_clear"] += 1
                        if pre_chosen_ht_lethal[i]:
                            m["lethal_fail_chosen_ht_lethal"] += 1
                        elif int(a_np[i]) == _PLAY_ID:
                            m["lethal_fail_chose_generic_play"] += 1
                        else:
                            m["lethal_fail_chose_other_nonlethal_ht"] += 1
                    else:
                        m["lethal_play_cleared"] += 1
                if int(info["blinds"][i]) > 0:
                    round_had_lethal[i] = False

            newly_done = 0
            for i in np.flatnonzero(done):
                if slot_done[i] < slot_target[i]:
                    d = env_decks[i]
                    won = bool(info["won"][i])
                    ante = int(info["ante"][i])
                    dlrs = float(info["dollars"][i])
                    ds = deck_stats[d]
                    ds["games"] += 1
                    ds["wins"] += 1 if won else 0
                    if won:
                        ds["win_dollars"].append(dlrs)
                    else:
                        ds["loss_antes"].append(ante)
                        ds["loss_dollars"].append(dlrs)
                        fail_ante_hist[ante] += 1
                        if round_had_lethal[i]:
                            m["lethal_throw_round_losses"] += 1
                    m["total_reorders"] += int(ep_reorders[i])
                    m["total_rerolls"] += int(ep_rerolls[i])
                    m["total_sells"] += int(ep_sells[i])
                    m["total_shops"] += int(ep_shops[i])
                    slot_done[i] += 1
                    done_games += 1
                    done_wins += 1 if won else 0
                    newly_done += 1
                round_had_lethal[i] = False
                ep_steps[i] = 0
                ep_reorders[i] = 0
                ep_rerolls[i] = 0
                ep_sells[i] = 0
                ep_shops[i] = 0
            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()

    total_wins = sum(v["wins"] for v in deck_stats.values())
    total_games = sum(v["games"] for v in deck_stats.values())
    return {
        "weights": weights_path,
        "stake": stake,
        "games": total_games,
        "wins": total_wins,
        "win_rate": total_wins / max(1, total_games),
        "deck_stats": {
            d: {
                "games": v["games"],
                "wins": v["wins"],
                "win_rate": v["wins"] / max(1, v["games"]),
                "mean_loss_ante": float(np.mean(v["loss_antes"])) if v["loss_antes"] else 8.0,
                "mean_loss_dollars": float(np.mean(v["loss_dollars"])) if v["loss_dollars"] else 0.0,
            }
            for d, v in deck_stats.items()
        },
        "fail_ante_hist": dict(sorted(fail_ante_hist.items())),
        "action_counts": dict(act_counts),
        "tag_skips": {
            t: {"offered": tag_offered[t], "skipped": tag_skipped[t], "rate": tag_skipped[t] / max(1, tag_offered[t])}
            for t in sorted(tag_offered.keys())
        },
        "mechanics": dict(m),
    }


def _pct(num: int, den: int) -> str:
    return f"{(100.0 * num / den):5.1f}% ({num}/{den})" if den > 0 else "  n/a  (0/0)"


def print_report(rep: dict[str, Any]) -> None:
    m = Counter(rep["mechanics"])
    g = max(1, int(rep["games"]))
    print("=" * 78)
    print(f"DIAGNOSTIC REPORT: {rep['weights']} | Stake={rep['stake']} | Win={rep['win_rate']:.2%} ({rep['wins']}/{rep['games']})")
    print("=" * 78)

    print("\n1. Per-Deck Gold Stake Performance (sorted worst -> best):")
    for d, ds in sorted(rep["deck_stats"].items(), key=lambda kv: (kv[1]["win_rate"], kv[1]["mean_loss_ante"])):
        print(
            f"  {d:<13s}  win={ds['win_rate']:6.2%} ({ds['wins']:2d}/{ds['games']:2d})  "
            f"loss_ante={ds['mean_loss_ante']:4.2f}  loss_$={ds['mean_loss_dollars']:5.1f}"
        )
    print(f"\n  Failure Ante Histogram: {rep['fail_ante_hist']}")

    print("\n2. Conditional / Utility / Scaling Joker Mechanics:")
    print(f"  DNA (Hand 1) 1-card play:       {_pct(m['dna_1card_hit'], m['dna_opp'])}  (gt1_play={m['dna_play_gt1card']}, non_play={m['dna_not_play']})")
    print(f"  Sixth Sense (Hand 1 w/ 6):      {_pct(m['sixth_sense_hit'], m['sixth_sense_opp'])}")
    print(f"  Trading Card (Disc 1) 1-card:   {_pct(m['trading_card_1card_hit'], m['trading_card_opp'])}  (gt1_disc={m['trading_card_disc_gt1']}, non_disc={m['trading_card_not_disc']})")
    print(f"  Mail-In Rebate (Disc match):    {_pct(m['mail_disc_hit'], m['mail_disc_opp'])}")
    print(f"  Vagabond shop exit <=$4:        {_pct(m['vagabond_shop_le4'], m['vagabond_shop_exits'])} | play <=$4: {_pct(m['vagabond_play_le4'], m['vagabond_play_opp'])}")
    print(f"  Green Joker discards/steps:     {_pct(m['green_joker_discards'], m['green_joker_combat_steps'])}")
    print(f"  Square Joker exact 4-card play: {_pct(m['square_4card_hits'], m['square_plays'])}")
    print(f"  Ride the Bus played face card:  {_pct(m['bus_face_plays'], m['bus_plays'])} (lower is better)")
    print(f"  Wee Joker played avail 2s:      {_pct(m['wee_2s_played'], m['wee_2s_avail'])}")
    print(f"  Blackboard clean held black:    {_pct(m['blackboard_clear_hits'], m['blackboard_plays'])}")
    print(f"  Baron Kings held share:         {_pct(m['baron_kings_held'], m['baron_kings_avail'])}")
    print(f"  Card Sharp repeat hand hits:    {_pct(m['card_sharp_repeat_hits'], m['card_sharp_declared_plays'])}")
    print(f"  Obelisk reset (played top ht):  {_pct(m['obelisk_reset_hits'], m['obelisk_declared_plays'])} (lower is better)")

    print("\n3. Card Enhancement / Seal Retention:")
    print(f"  Blue Seal held on ALL plays:    {_pct(m['blue_seal_held_on_play'], m['blue_seal_on_play_opp'])}")
    print(f"  Blue Seal held on LETHAL play:  {_pct(m['blue_seal_lethal_held'], m['blue_seal_lethal_opp'])}")
    print(f"  Gold Card held on LETHAL play:  {_pct(m['gold_card_lethal_held'], m['gold_card_lethal_opp'])}")
    print(f"  Steel Card held on LETHAL play: {_pct(m['steel_card_lethal_held'], m['steel_card_lethal_opp'])}")
    print(f"  Purple Seal discarded:          {_pct(m['purple_seal_discarded'], m['purple_seal_disc_opp'])}")
    print(f"  Red Seal played in hand:        {_pct(m['red_seal_played'], m['red_seal_play_opp'])}")

    print("\n4. Blueprint / Brainstorm Utility Copy Positioning:")
    for uk in ("j_burglar", "j_cartomancer", "j_marble", "j_dna", "j_sixth_sense", "j_mail", "j_mime", "j_perkeo"):
        opp, hit = m[f"bp_{uk}_opp"], m[f"bp_{uk}_hit"]
        print(f"  Copy {uk:<14s}: {_pct(hit, opp)}")

    print("\n5. Macro / Shop / Skip / Errors:")
    tot_act = sum(rep["action_counts"].values())
    print(f"  Actions ({tot_act:,} total): {rep['action_counts']}")
    print(f"  $25+ interest on shop exits:    {_pct(m['shop_exit_ge25'], m['shop_exits'])}")
    print(f"  Rerolls/game={m['total_rerolls']/g:.2f} | Sells/game={m['total_sells']/g:.2f} | Reorders/game={m['total_reorders']/g:.2f}")
    print(f"  Lethal avail play failed clear: {_pct(m['lethal_play_failed_to_clear'], m['lethal_avail_play_steps'])}")
    print(
        f"    Breakdown -> chosen_ht_lethal={m['lethal_fail_chosen_ht_lethal']} | "
        f"generic_PLAY={m['lethal_fail_chose_generic_play']} | "
        f"other_nonlethal_ht={m['lethal_fail_chose_other_nonlethal_ht']}"
    )
    print(
        f"  RustMaskGate usage -> all={_pct(m['rust_mask_used_plays'], m['rust_mask_eligible_plays'])} | "
        f"lethal={_pct(m['rust_mask_lethal_used'], m['rust_mask_lethal_opp'])} | "
        f"sub5_nonlethal={_pct(m['rust_mask_sub5_nonlethal_used'], m['rust_mask_sub5_nonlethal_opp'])}"
    )
    print(f"  Lethal avail but didn't play:   {m['lethal_avail_but_not_play']} | Round losses after lethal seen: {m['lethal_throw_round_losses']}")
    if m["solver_plays"] + m["solver_discards"] + m["solver_utility_swaps"] + m["solver_reorders"] > 0:
        print(
            f"  CombatSolver actions: plays={m['solver_plays']} | discards={m['solver_discards']} | "
            f"utility_swaps={m['solver_utility_swaps']} | combat_reorders={m['solver_reorders']}"
        )
    print(f"  Illegal={m['illegal']} | DeadEnds={m['dead_ends']} | SoftlocksAvoided={m['softlocks_avoided']} | UnneededReorders={m['reorder_unneeded']}")

    print("\n6. Top Blind Skip Tags (offered vs skipped):")
    tot_off = sum(v["offered"] for v in rep["tag_skips"].values())
    tot_skp = sum(v["skipped"] for v in rep["tag_skips"].values())
    print(f"  Overall Skip Rate: {_pct(tot_skp, tot_off)}")
    for tname, td in sorted(rep["tag_skips"].items(), key=lambda kv: (-kv[1]["rate"], -kv[1]["offered"])):
        if td["skipped"] > 0 or tname in ("tag_investment", "tag_voucher", "tag_negative", "tag_orbital", "tag_coupon", "tag_d_six"):
            print(f"    {tname:<16s}: {_pct(td['skipped'], td['offered'])}")


def main() -> None:
    p = argparse.ArgumentParser(description="Empirical diagnostic of Balatro RL failure modes.")
    p.add_argument("--weights", required=True)
    p.add_argument("--episodes", type=int, default=450)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seed", type=int, default=400_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--stochastic", action="store_true", help="Sample stochastically instead of greedy argmax.")
    p.add_argument("--tactical-assist", action="store_true", help="Enable zero-peeking Phase E0 Blueprint swaps and lethal execution guard.")
    p.add_argument("--combat-solver", action="store_true", help="Enable zero-peeking Phase E1.5 Rust combat solver.")
    p.add_argument("--joker-filters", action="store_true", help="Enable zero-cost TRIGGER_JOKER play/discard filters.")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    rep = diagnose_checkpoint(
        args.weights,
        episodes=args.episodes,
        stake=args.stake,
        seed=args.seed,
        threads=args.threads,
        stochastic=args.stochastic,
        tactical_assist=args.tactical_assist,
        combat_solver=args.combat_solver,
        joker_filters=args.joker_filters,
    )
    print_report(rep)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
