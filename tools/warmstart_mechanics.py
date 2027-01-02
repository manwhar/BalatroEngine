"""Solver + BU-Guided Anchored Mechanic Warm-Start (Pre-Leg-4).

Wakes up under-triggered Gold Stake mechanics (`j_dna`, `j_trading`, `j_sixth_sense`,
`j_square`, `j_obelisk`, `j_ride_the_bus`, `j_red_card`, `j_ceremonial`, `j_wee`,
`j_hit_the_road`, `j_blueprint`/`j_brainstorm` utility swaps, and `j_luchador` active-boss
sells) cleanly on `joker_filters` v2 + `joker_filter_direct=True` while locking the
75.3% baseline policy via exact full-distribution forward KL + PickLoop/Critic anchoring
on 131k live on-policy transitions.

Usage:
    python -m tools.warmstart_mechanics \
      --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
      --out-dir training/weights/warmstart_mechanics_v1
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from game.balatro_models import ActionType, BlindName, Location
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta

from training.models import hand_select as HS
from training.models.io import build_policy, save_checkpoint
from training.models.optim import build_optimizer
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, IDS, SEL_FEATURES, obs_layout
from training.sim.state_bridge import (
    BLIND_NAME_TO_KEY,
    JOKER_NAME_TO_KEY,
    build_state_dump,
    compute_pick_masks,
    encode_step,
    hydrate_state_with_action_obs,
)

_ACT_PLAY = ACTION_INDEX["PLAY"]
_ACT_DISCARD = ACTION_INDEX["DISCARD"]
_ACT_SELECT_BLIND = ACTION_INDEX["SELECT_BLIND"]
_ACT_END_SHOP = ACTION_INDEX["END_SHOP"]
_ACT_SKIP_PACK = ACTION_INDEX["SKIP_PACK"]
_ACT_REORDER_JOKERS = ACTION_INDEX["REORDER_JOKERS"]
_ACT_SELL_JOKER_0 = ACTION_INDEX["SELL_JOKER_0"]
_ACT_JOKER_FRONT_0 = ACTION_INDEX["JOKER_FRONT_0"]
_ACT_PLAY_HAND_0 = ACTION_INDEX["PLAY_FLUSH_FIVE"]

_PLAY_ACTION_IDS: frozenset[int] = frozenset(
    {_ACT_PLAY, *(ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_"))}
)
_PICK_ACTION_IDS: frozenset[int] = frozenset(ACTION_INDEX[f"PICK_{i}"] for i in range(8))

_FILTER_JOKER_KEYS: tuple[str, ...] = (
    "j_dna",
    "j_trading",
    "j_sixth_sense",
    "j_faceless",
    "j_hit_the_road",
    "j_superposition",
    "j_obelisk",
)
_FILTER_JOKER_PRIORITY: dict[str, int] = {k: i for i, k in enumerate(_FILTER_JOKER_KEYS)}
_BP_UTIL_TARGETS: frozenset[str] = frozenset(
    {"j_perkeo", "j_marble", "j_cartomancer", "j_certificate", "j_burglar", "j_mime", "j_riff_raff"}
)
_ALL_TARGET_JOKERS: frozenset[str] = frozenset(
    {
        "j_dna",
        "j_trading",
        "j_sixth_sense",
        "j_obelisk",
        "j_red_card",
        "j_ceremonial",
        "j_wee",
        "j_hit_the_road",
        "j_faceless",
        "j_superposition",
        "j_luchador",
        "j_blueprint",
        "j_brainstorm",
    }
)
_CENTER_OBS_TO_KEY = {int(v) + 1: k for k, v in IDS["center"].items()}

# Canonical balanced training categories (step 1 filter trigger + step 2 filtered picks + direct actions)
CATEGORIES: tuple[str, ...] = (
    "dna_pos",
    "dna_neg",
    "trading_pos",
    "trading_neg",
    "sixth_pos",
    "sixth_neg",
    "square_pos",
    "square_neg",
    "obelisk_pos",
    "obelisk_neg",
    "rtb_pos",
    "faceless_pos",
    "faceless_neg",
    "todo_pos",
    "todo_neg",
    "runner_pos",
    "runner_neg",
    "htr_pos",
    "htr_neg",
    "castle_pos",
    "castle_neg",
    "superposition_pos",
    "superposition_neg",
    "red_card_skip",
    "red_card_pick",
    "ceremonial_reorder",
    "bp_utility_swap",
    "luchador_sell",
    "luchador_keep",
    "wee_play",
    "htr_disc",
)
CAT_TO_ID = {c: i for i, c in enumerate(CATEGORIES)}


def _joker_keys_from_obs_row(obs_row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> list[str]:
    off, rows, cols = gmap["jokers"]
    jmat = obs_row[off : off + rows * cols].reshape(rows, cols)
    out: list[str] = []
    for r in range(rows):
        if jmat[r, 0] > 0.5:
            cid = int(round(float(jmat[r, 1])))
            out.append(_CENTER_OBS_TO_KEY.get(cid, ""))
    return out


def _joker_keys_from_state_dict(st: dict[str, Any]) -> list[str]:
    return [str(j.get("center") or j.get("key") or j.get("kind") or "") for j in (st.get("jokers") or [])]


def _tag_rust_mask_bit(
    x_obs: np.ndarray,
    act_id: int,
    picks: list[int],
    hctx: np.ndarray,
    pm_vec: np.ndarray,
    sel_vmap: torch.Tensor,
    sel_pm_ht: torch.Tensor,
    gmap: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    """Sets `HS.RUST_MASK_BIT` on `pm_vec[0]` iff Rust `play_masks` matches `picks` identically."""
    pm = pm_vec.copy()
    if "play_masks" not in gmap:
        return pm
    vi = int(sel_vmap[act_id].item())
    if vi < 0:
        return pm
    pm_ht = int(sel_pm_ht[vi].item())
    if pm_ht < 0:
        return pm
    off, rows, cols = gmap["play_masks"]
    rm_row = x_obs[off : off + rows * cols].reshape(rows, cols)[pm_ht] > 0.5
    if not rm_row.any():
        return pm
    cards_ctx = hctx[:24].astype(np.int64)
    forced = (((cards_ctx >> 9) & 1) & ((cards_ctx >> 10) & 1)) != 0
    rust_pks = tuple(int(h) for h in range(24) if rm_row[h] and not forced[h])[:5]
    clean_pks = tuple(sorted(int(p) for p in picks if int(p) >= 0))
    if rust_pks and clean_pks == rust_pks:
        pm[0] = int(pm[0]) | HS.RUST_MASK_BIT
    return pm


def _pack_sample(
    env: BalatroEnv,
    info: dict[str, Any],
    act_id: int,
    picks: list[int],
    cat: str,
    sel_vmap: torch.Tensor,
    sel_ht: torch.Tensor,
    sel_pm_ht: torch.Tensor,
    gmap: dict[str, tuple[int, int, int]],
) -> dict[str, Any] | None:
    mask = np.asarray(info["action_mask"], dtype=bool)
    if act_id < 0 or act_id >= len(mask) or not bool(mask[act_id]):
        return None
    x = env.full_obs.astype(np.float32).copy()
    specs = np.asarray(info["sel_spec"], dtype=np.int32).copy()
    hctx = np.asarray(info["hand_ctx"], dtype=np.int32).copy()
    clean_pks = [int(p) for p in picks if int(p) >= 0][:5]
    sp_vec, pm_vec = compute_pick_masks(sel_vmap, sel_ht, act_id, clean_pks, specs, hctx)
    # Validate that pick_masks allows every chosen pick + stop (never feed -1e9 into bc_loss!)
    if int(sp_vec[0]) >= 0 and int(sp_vec[2]) >= 0:
        for k, p in enumerate(clean_pks):
            if not ((int(pm_vec[k]) >> p) & 1):
                return None
        if len(clean_pks) < 5 and not ((int(pm_vec[len(clean_pks)]) >> 24) & 1):
            return None
    pm_vec = _tag_rust_mask_bit(x, act_id, clean_pks, hctx, pm_vec, sel_vmap, sel_pm_ht, gmap)
    padded = np.full(5, -1, dtype=np.int32)
    if clean_pks:
        padded[: len(clean_pks)] = clean_pks
    return {
        "x": x,
        "mask": mask.copy(),
        "action": int(act_id),
        "action_sp": sp_vec.astype(np.int32),
        "picks": padded,
        "pick_masks": pm_vec.astype(np.int32),
        "cat_id": int(CAT_TO_ID[cat]),
    }


def _decompose_via_joker_filter(
    env: BalatroEnv,
    info: dict[str, Any],
    joker_slot: int,
    exp_act: int,
    exp_picks: list[int],
    cat: str,
    sel_vmap: torch.Tensor,
    sel_ht: torch.Tensor,
    sel_pm_ht: torch.Tensor,
    gmap: dict[str, tuple[int, int, int]],
    *,
    allow_discard_subset: bool = False,
    allow_hc_shrink: bool = False,
) -> list[dict[str, Any]] | None:
    """Decomposes `(exp_act, exp_picks)` into `[JOKER_FRONT_j, filtered_(act, picks)]` when exact."""
    jf_aid = _ACT_JOKER_FRONT_0 + int(joker_slot)
    mask0 = np.asarray(info["action_mask"], dtype=bool)
    if jf_aid >= len(mask0) or not bool(mask0[jf_aid]):
        return None
    s1 = _pack_sample(env, info, jf_aid, [], cat, sel_vmap, sel_ht, sel_pm_ht, gmap)
    if s1 is None:
        return None

    probe = env.clone_env()
    try:
        _, _, term1, _, info1 = probe.step((jf_aid, []))
        if term1 or info1.get("illegal"):
            return None
        mask1 = np.asarray(info1["action_mask"], dtype=bool)
        cand_act = int(exp_act)
        if not bool(mask1[cand_act]):
            # DNA / SixthSense / HighCard filters allow ACT_PLAY when declared PLAY_* is masked
            if cand_act in _PLAY_ACTION_IDS and bool(mask1[_ACT_PLAY]):
                cand_act = _ACT_PLAY
            else:
                return None
        cand_picks = [int(p) for p in exp_picks if int(p) >= 0]
        vi = int(sel_vmap[cand_act].item())
        if vi >= 0:
            specs1 = np.asarray(info1["sel_spec"], dtype=np.int32)
            lo, hi, elig = int(specs1[vi, 0]), int(specs1[vi, 1]), int(specs1[vi, 2])
            if allow_discard_subset and cand_act == _ACT_DISCARD:
                sub = [p for p in cand_picks if (elig >> p) & 1]
                if len(sub) < lo:
                    return None
                cand_picks = sub[:hi]
            elif (
                allow_hc_shrink
                and exp_act == _ACT_PLAY
                and cand_act == _ACT_PLAY
                and lo == 1
                and hi == 1
                and len(cand_picks) > 1
            ):
                sub = [p for p in cand_picks if (elig >> p) & 1][:1]
                if not sub:
                    return None
                cand_picks = sub
        # Verify legality of executing `(cand_act, cand_picks)` inside the filtered state
        probe2 = probe.clone_env()
        try:
            _, _, _, _, info2 = probe2.step((cand_act, cand_picks))
            if info2.get("illegal"):
                return None
        finally:
            probe2.close()
        s2 = _pack_sample(probe, info1, cand_act, cand_picks, cat, sel_vmap, sel_ht, sel_pm_ht, gmap)
        if s2 is None:
            return None
        return [s1, s2]
    finally:
        probe.close()


# ---- Worker context for parallel BU VOD extraction ----
_W_ENV: BalatroEnv | None = None
_W_VMAP: torch.Tensor | None = None
_W_HT: torch.Tensor | None = None
_W_PM_HT: torch.Tensor | None = None
_W_GMAP: dict[str, tuple[int, int, int]] | None = None


def _get_bu_worker():
    global _W_ENV, _W_VMAP, _W_HT, _W_PM_HT, _W_GMAP
    if _W_ENV is None:
        _W_ENV = BalatroEnv(reorder_mask=True, joker_filters=True, obs_hide_face_down=True, disable_softlocks=True)
        net = build_policy(_W_ENV.groups, "cpu", preset="d256", joker_filters=True, joker_filter_direct=True, embed_from="", len_buckets=1)
        _W_VMAP = net.model.sel_vmap
        _W_HT = net.model.sel_ht
        _W_PM_HT = net.model.sel_pm_ht
        _W_GMAP = dict(net.model.g)
    return _W_ENV, _W_VMAP, _W_HT, _W_PM_HT, _W_GMAP


def _extract_bu_vod_mechanics(traj_str: str) -> tuple[str, bool, list[dict[str, Any]]]:
    """Extracts clean target-joker expert transitions from one BU trajectory JSON."""
    env, sel_vmap, sel_ht, sel_pm_ht, gmap = _get_bu_worker()
    p = Path(traj_str)
    vid = p.stem.removesuffix("_trajectory")
    h_val = int(hashlib.md5(vid.encode("utf-8")).hexdigest()[:8], 16)
    is_val = (h_val % 10) == 0  # Deterministic 90/10 run-level train/val split

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        steps = data.get("steps") or []
        if len(steps) < 2:
            return vid, is_val, []
        curr = _deserialize_initial_state(data["initial_state"])
        curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
    except Exception:
        return vid, is_val, []

    out: list[dict[str, Any]] = []
    seen_bosses: dict[str, int] = {}
    last_boss_ante = -1

    for sd in steps[1:]:
        pre = curr
        try:
            delta = deserialize_delta(sd, prev_state=pre)
            act = delta.action
            curr = apply_delta(pre, delta)
        except Exception:
            break
        if pre.boss_blind is not None and int(pre.ante) != last_boss_ante:
            bkey = BLIND_NAME_TO_KEY.get(pre.boss_blind)
            if bkey:
                seen_bosses[bkey] = seen_bosses.get(bkey, 0) + 1
            last_boss_ante = int(pre.ante)
        if act is None or (act.metadata or {}).get("corrupted"):
            continue

        # Fast pre-filter: skip states that hold NONE of our target underused jokers
        pre_jkeys = []
        for j in pre.inventory.jokers:
            if not j.debuffed:
                jk = JOKER_NAME_TO_KEY.get(j.name.value, "")
                if jk:
                    pre_jkeys.append(jk)
        jk_set = set(pre_jkeys)
        if not (jk_set & _ALL_TARGET_JOKERS):
            continue

        # Only encode relevant locations / action types to keep extraction super fast
        at = act.type
        loc = pre.location
        want = False
        if loc == Location.BLIND and at in (ActionType.PLAY_HAND, ActionType.DISCARD, ActionType.SELL_CARD):
            want = True
        elif loc == Location.PACK and "j_red_card" in jk_set and at in (ActionType.SKIP_PACK, ActionType.USE_IN_PACK):
            want = True
        elif loc == Location.SELECT and at == ActionType.SELECT_BLIND and (
            "j_ceremonial" in jk_set or (bool(jk_set & {"j_blueprint", "j_brainstorm"}) and bool(jk_set & _BP_UTIL_TARGETS))
        ):
            want = True
        elif loc == Location.SHOP and at == ActionType.NEXT_ROUND and (
            "j_ceremonial" in jk_set or (bool(jk_set & {"j_blueprint", "j_brainstorm"}) and "j_perkeo" in jk_set)
        ):
            want = True
        if not want:
            continue

        items, err = encode_step(
            env,
            pre,
            act,
            post_state=curr,
            value_target=0.0,
            sel_vmap=sel_vmap,
            sel_ht=sel_ht,
            bosses_used=dict(seen_bosses),
        )
        if err is not None or not items:
            continue

        for tr in items:
            # Reload exact pre-step state? We already have tr.x, tr.mask, tr.action, tr.picks, tr.specs!
            aid = int(tr.action)
            pks = [int(c) for c in tr.picks if int(c) >= 0]
            obs_jkeys = _joker_keys_from_obs_row(tr.x, gmap)
            obs_jk_set = set(obs_jkeys)
            st_id = int(np.argmax(tr.x[:10]))

            # 1. REORDER_JOKERS (Ceremonial Dagger / BP-BS utility swaps)
            if aid == _ACT_REORDER_JOKERS:
                if st_id in (0, 3) and "j_ceremonial" in obs_jk_set:
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["ceremonial_reorder"],
                    })
                elif bool(obs_jk_set & {"j_blueprint", "j_brainstorm"}) and bool(obs_jk_set & _BP_UTIL_TARGETS):
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["bp_utility_swap"],
                    })
                continue

            # 2. Red Card Pack decisions (SKIP_PACK vs PICK_i)
            if st_id in (4, 5, 6, 7, 8) and "j_red_card" in obs_jk_set:
                if aid == _ACT_SKIP_PACK:
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["red_card_skip"],
                    })
                elif aid in _PICK_ACTION_IDS and bool(tr.mask[_ACT_SKIP_PACK]):
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["red_card_pick"],
                    })
                continue

            # 3. Luchador active Boss Blind sell vs keep contrast (scalars[18]=is_boss, scalars[19]=disabled)
            if st_id == 1 and "j_luchador" in obs_jk_set and float(tr.x[18]) > 0.5 and float(tr.x[19]) < 0.5:
                luch_slots = [i for i, k in enumerate(obs_jkeys) if k == "j_luchador"]
                if aid in (_ACT_SELL_JOKER_0 + s for s in luch_slots):
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["luchador_sell"],
                    })
                    continue
                elif any(bool(tr.mask[_ACT_SELL_JOKER_0 + s]) for s in luch_slots) and (
                    aid in _PLAY_ACTION_IDS or aid == _ACT_DISCARD
                ):
                    out.append({
                        "x": tr.x.copy(), "mask": tr.mask.copy(), "action": aid,
                        "action_sp": tr.action_vec_sp.copy(), "picks": tr.picks.copy(),
                        "pick_masks": tr.pick_masks.copy(), "cat_id": CAT_TO_ID["luchador_keep"],
                    })

            # 4. SelectingHand Play / Discard mechanics
            if st_id == 1 and (aid in _PLAY_ACTION_IDS or aid == _ACT_DISCARD):
                # Re-hydrate env at exact pre-action state (matching encode_step hydration + any preceding reorder!)
                hydrated = hydrate_state_with_action_obs(pre, act, post_state=curr)
                try:
                    _, inf_re = env.load_state_json(json.dumps(build_state_dump(hydrated, bosses_used=dict(seen_bosses))))
                    if len(items) > 1 and int(items[0].action) == _ACT_REORDER_JOKERS:
                        reord_pks = [int(c) for c in items[0].picks if int(c) >= 0]
                        _, _, _, _, inf_re = env.step((_ACT_REORDER_JOKERS, reord_pks))
                except Exception:
                    continue
                hands_played = float(tr.x[34])
                discards_used = float(tr.x[35])
                re_mask = np.asarray(inf_re["action_mask"], dtype=bool)
                decomposed = False

                # Priority 1: Hand-1 DNA (1-card play)
                if "j_dna" in obs_jk_set and hands_played < 0.5:
                    jslot = obs_jkeys.index("j_dna")
                    if aid in _PLAY_ACTION_IDS and len(pks) == 1 and bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "dna_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if pair:
                            out.extend(pair)
                            decomposed = True
                    elif bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        neg = _pack_sample(env, inf_re, aid, pks, "dna_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if neg:
                            out.append(neg)
                            decomposed = True

                # Priority 2: Hand-1 Sixth Sense (solo 6)
                if (not decomposed) and "j_sixth_sense" in obs_jk_set and hands_played < 0.5:
                    jslot = obs_jkeys.index("j_sixth_sense")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid in _PLAY_ACTION_IDS and len(pks) == 1:
                            pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "sixth_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "sixth_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 3: Disc-1 Trading Card (1-card discard)
                if (not decomposed) and "j_trading" in obs_jk_set and discards_used < 0.5:
                    jslot = obs_jkeys.index("j_trading")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid == _ACT_DISCARD and len(pks) == 1:
                            pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "trading_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        elif aid in _PLAY_ACTION_IDS or (aid == _ACT_DISCARD and len(pks) > 1):
                            neg = _pack_sample(env, inf_re, aid, pks, "trading_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 4: Discard economy / scaling filters (Faceless, Hit the Road, Castle)
                if (not decomposed) and "j_faceless" in obs_jk_set:
                    jslot = obs_jkeys.index("j_faceless")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid == _ACT_DISCARD:
                            pair = _decompose_via_joker_filter(
                                env, inf_re, jslot, aid, pks, "faceless_pos",
                                sel_vmap, sel_ht, sel_pm_ht, gmap, allow_discard_subset=True,
                            )
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "faceless_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                if (not decomposed) and "j_hit_the_road" in obs_jk_set:
                    jslot = obs_jkeys.index("j_hit_the_road")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid == _ACT_DISCARD:
                            pair = _decompose_via_joker_filter(
                                env, inf_re, jslot, aid, pks, "htr_pos",
                                sel_vmap, sel_ht, sel_pm_ht, gmap, allow_discard_subset=True,
                            )
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "htr_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                if (not decomposed) and "j_castle" in obs_jk_set:
                    jslot = obs_jkeys.index("j_castle")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid == _ACT_DISCARD:
                            pair = _decompose_via_joker_filter(
                                env, inf_re, jslot, aid, pks, "castle_pos",
                                sel_vmap, sel_ht, sel_pm_ht, gmap, allow_discard_subset=True,
                            )
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "castle_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 5: To-Do List, Superposition, Runner (exact play filters)
                if (not decomposed) and "j_todo_list" in obs_jk_set:
                    jslot = obs_jkeys.index("j_todo_list")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid in _PLAY_ACTION_IDS:
                            pair = _decompose_via_joker_filter(
                                env, inf_re, jslot, aid, pks, "todo_pos",
                                sel_vmap, sel_ht, sel_pm_ht, gmap, allow_hc_shrink=True,
                            )
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "todo_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                if (not decomposed) and "j_superposition" in obs_jk_set:
                    jslot = obs_jkeys.index("j_superposition")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid in _PLAY_ACTION_IDS:
                            pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "superposition_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "superposition_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                if (not decomposed) and "j_runner" in obs_jk_set:
                    jslot = obs_jkeys.index("j_runner")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if aid in _PLAY_ACTION_IDS:
                            pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "runner_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        if not decomposed:
                            neg = _pack_sample(env, inf_re, aid, pks, "runner_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 6: Square Joker (exact 4-card play)
                if (not decomposed) and "j_square" in obs_jk_set and aid in _PLAY_ACTION_IDS:
                    jslot = obs_jkeys.index("j_square")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        if len(pks) == 4:
                            pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "square_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if pair:
                                out.extend(pair)
                                decomposed = True
                        else:
                            neg = _pack_sample(env, inf_re, aid, pks, "square_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 7: Obelisk (non-resetting hand via filter)
                if (not decomposed) and "j_obelisk" in obs_jk_set and aid in _PLAY_ACTION_IDS:
                    jslot = obs_jkeys.index("j_obelisk")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "obelisk_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if pair:
                            out.extend(pair)
                            decomposed = True
                        else:
                            neg = _pack_sample(env, inf_re, aid, pks, "obelisk_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                            if neg:
                                out.append(neg)
                                decomposed = True

                # Priority 8: Ride the Bus (non-face play via filter — kept in cache for inspection, skipped during training)
                if (not decomposed) and "j_ride_the_bus" in obs_jk_set and aid in _PLAY_ACTION_IDS:
                    jslot = obs_jkeys.index("j_ride_the_bus")
                    if bool(re_mask[_ACT_JOKER_FRONT_0 + jslot]):
                        pair = _decompose_via_joker_filter(env, inf_re, jslot, aid, pks, "rtb_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if pair:
                            out.extend(pair)
                            decomposed = True

                # Priority 9: Wee Joker (direct play with 2s) & Hit the Road fallback (direct discard with Jacks)
                if (not decomposed) and "j_wee" in obs_jk_set and aid in _PLAY_ACTION_IDS:
                    # Check if at least one picked card is rank 2
                    h_off, h_r, h_c = gmap["hand"]
                    hmat = tr.x[h_off : h_off + h_r * h_c].reshape(h_r, h_c)
                    if any(0 <= p_i < h_r and int(round(float(hmat[p_i, 2]))) == 2 for p_i in pks):
                        s_w = _pack_sample(env, inf_re, aid, pks, "wee_play", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if s_w:
                            out.append(s_w)
                            decomposed = True
                if (not decomposed) and "j_hit_the_road" in obs_jk_set and aid == _ACT_DISCARD:
                    h_off, h_r, h_c = gmap["hand"]
                    hmat = tr.x[h_off : h_off + h_r * h_c].reshape(h_r, h_c)
                    if any(0 <= p_i < h_r and int(round(float(hmat[p_i, 2]))) == 11 for p_i in pks):
                        s_h = _pack_sample(env, inf_re, aid, pks, "htr_disc", sel_vmap, sel_ht, sel_pm_ht, gmap)
                        if s_h:
                            out.append(s_h)

    return vid, is_val, out


@torch.no_grad()
def _collect_solver_mechanic_augmentation(
    base_net,
    device: torch.device,
    pool_jsonl: Path,
    *,
    resamples_per_state: int = 8,
    max_per_bucket: int = 250,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generates thousands of diverse, resampled zero-peeking Rust solver demos on `mechanic_start_pool`."""
    model = base_net.model
    model.eval()
    sel_vmap = model.sel_vmap.cpu()
    sel_ht = model.sel_ht.cpu()
    sel_pm_ht = model.sel_pm_ht.cpu()
    gmap = dict(model.g)
    use_amp = device.type == "cuda"

    # Deduplicate pool rows by (run_id, step_idx) and group by relevant buckets
    seen_rk: set[tuple[Any, Any]] = set()
    by_bk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with pool_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rk = (row.get("run_id"), row.get("step_idx"))
            if rk in seen_rk:
                continue
            seen_rk.add(rk)
            st = json.loads(row["state_json"])
            jks = set(_joker_keys_from_state_dict(st))
            for jk in (
                "j_dna", "j_trading", "j_sixth_sense", "j_obelisk",
                "j_faceless", "j_hit_the_road", "j_superposition", "j_wee",
                "j_brainstorm", "j_certificate", "j_perkeo", "j_luchador", "j_ceremonial",
            ):
                if jk in jks:
                    by_bk[jk].append(row)

    rng = np.random.default_rng(seed)
    chosen_rows: list[tuple[str, dict[str, Any]]] = []
    for bk, rlist in sorted(by_bk.items()):
        rng.shuffle(rlist)
        take = min(max_per_bucket, len(rlist))
        for r in rlist[:take]:
            chosen_rows.append((bk, r))

    env = BalatroEnv(reorder_mask=True, joker_filters=True, obs_hide_face_down=True, disable_softlocks=True)
    samples: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()

    pbar = tqdm(chosen_rows, desc="Solver Augmentation", unit="st", dynamic_ncols=True)
    try:
        for bk, row in pbar:
            try:
                _, _ = env.load_state_json(row["state_json"], auto_advance=False)
            except Exception:
                continue
            st_name, ante, _, _, _, _, term = env.status()
            if term or ante > 8:
                continue

            # Number of resamples scaled up for rarest high-value jokers, batched into 1 GPU call per step!
            k_res = (
                resamples_per_state
                if bk not in ("j_sixth_sense", "j_dna", "j_trading", "j_superposition", "j_hit_the_road", "j_wee")
                else int(resamples_per_state * 1.5)
            )
            clones = [env.clone_env(resample_seed=int(rng.integers(1, 2**31 - 1))) for _ in range(k_res)]
            alive = [True] * k_res
            try:
                for _step_k in range(14):
                    act_idxs: list[int] = []
                    st_names: list[str] = []
                    infs: list[dict[str, Any]] = []
                    obs_list: list[np.ndarray] = []
                    mask_list: list[np.ndarray] = []
                    spec_list: list[np.ndarray] = []
                    hctx_list: list[np.ndarray] = []
                    for ci, ev in enumerate(clones):
                        if not alive[ci]:
                            continue
                        st_n, _, _, _, _, rwon, is_term = ev.status()
                        if is_term or rwon:
                            alive[ci] = False
                            continue
                        ev.write_obs()
                        m_np = ev.action_masks().copy()
                        if not m_np.any():
                            alive[ci] = False
                            continue
                        sp_np = ev.sel_specs()
                        hc_np = ev.hand_ctx()
                        act_idxs.append(ci)
                        st_names.append(st_n)
                        infs.append({"action_mask": m_np, "sel_spec": sp_np, "hand_ctx": hc_np})
                        obs_list.append(ev.full_obs.astype(np.float32, copy=True))
                        mask_list.append(m_np)
                        spec_list.append(sp_np)
                        hctx_list.append(hc_np)
                    if not act_idxs:
                        break

                    # Single batched GPU forward pass for all active clones of this state!
                    x_t = torch.from_numpy(np.stack(obs_list, axis=0)).to(device)
                    m_t = torch.from_numpy(np.stack(mask_list, axis=0)).to(device)
                    sp_t = torch.from_numpy(np.stack(spec_list, axis=0)).to(device).long()
                    hc_np_b = np.stack(hctx_list, axis=0)
                    hctx_t = torch.from_numpy(hc_np_b).to(device)
                    a_t, _, _, pk_t, _, _ = model.act(
                        x_t, m_t, sp_t, hctx_t, hc_np_b, amp=use_amp, pick_fn=base_net.pick_roll, greedy=True
                    )
                    pol_as = a_t.cpu().tolist()
                    pol_pks = pk_t.cpu().tolist()

                    for bi, ci in enumerate(act_idxs):
                        ev = clones[ci]
                        st_n = st_names[bi]
                        inf = infs[bi]
                        mask_np = inf["action_mask"]
                        pol_a = int(pol_as[bi])
                        pol_pk = [int(c) for c in pol_pks[bi] if int(c) >= 0]
                        jks = _joker_keys_from_obs_row(ev.full_obs, gmap)
                        jk_set = set(jks)

                        # A. BlindSelect / Shop BP-BS Utility Swap via exact Rust solver
                        if st_n in ("BlindSelect", "Shop") and bool(jk_set & {"j_blueprint", "j_brainstorm"}) and bool(jk_set & _BP_UTIL_TARGETS):
                            probe_a = _ACT_SELECT_BLIND if st_n == "BlindSelect" else _ACT_END_SHOP
                            sol = ev.solve_combat(probe_a, None, full_combat=False)
                            if sol is not None and sol[0] == _ACT_REORDER_JOKERS:
                                s_bp = _pack_sample(ev, inf, sol[0], list(sol[1]), "bp_utility_swap", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                if s_bp is not None:
                                    samples.append(s_bp)
                                    cat_counts["bp_utility_swap"] += 1
                                    ev.step((sol[0], list(sol[1])))
                                    continue

                        # B. SelectingHand: DNA / SixthSense / Trading / Square / Luchador
                        if st_n == "SelectingHand":
                            hands_played = float(ev.full_obs[34])
                            discards_used = float(ev.full_obs[35])

                            # Luchador active Boss Blind check (non-eternal, active boss, sell vs lethal-keep contrast)
                            if "j_luchador" in jk_set and hands_played < 0.5:
                                is_active_boss = float(ev.full_obs[18]) > 0.5 and float(ev.full_obs[19]) < 0.5
                                luch_slots = [i for i, k in enumerate(jks) if k == "j_luchador"]
                                if is_active_boss and luch_slots:
                                    sell_aid = _ACT_SELL_JOKER_0 + luch_slots[0]
                                    if bool(mask_np[sell_aid]):
                                        tc_off = gmap["tactical_ctx"][0]
                                        has_lethal = float(ev.full_obs[tc_off]) > 0.5
                                        if not has_lethal:
                                            s_l = _pack_sample(ev, inf, sell_aid, [], "luchador_sell", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                            if s_l is not None:
                                                samples.append(s_l)
                                                cat_counts["luchador_sell"] += 1
                                        elif pol_a != sell_aid and cat_counts["luchador_keep"] < 1500:
                                            s_lk = _pack_sample(ev, inf, pol_a, pol_pk, "luchador_keep", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                            if s_lk is not None:
                                                samples.append(s_lk)
                                                cat_counts["luchador_keep"] += 1

                            # DNA Hand-1
                            if "j_dna" in jk_set and hands_played < 0.5:
                                jslot = jks.index("j_dna")
                                if bool(mask_np[_ACT_JOKER_FRONT_0 + jslot]):
                                    sol = ev.solve_combat(pol_a, pol_pk, full_combat=False)
                                    if sol is not None and sol[0] in _PLAY_ACTION_IDS and len([c for c in sol[1] if c >= 0]) == 1:
                                        pair = _decompose_via_joker_filter(ev, inf, jslot, sol[0], list(sol[1]), "dna_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if pair:
                                            samples.extend(pair)
                                            cat_counts["dna_pos"] += 1
                                            alive[ci] = False
                                            continue
                                    elif pol_a in _PLAY_ACTION_IDS and cat_counts["dna_neg"] < 2000:
                                        neg = _pack_sample(ev, inf, pol_a, pol_pk, "dna_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if neg:
                                            samples.append(neg)
                                            cat_counts["dna_neg"] += 1
                                            alive[ci] = False
                                            continue

                            # Sixth Sense Hand-1
                            if "j_sixth_sense" in jk_set and hands_played < 0.5:
                                jslot = jks.index("j_sixth_sense")
                                if bool(mask_np[_ACT_JOKER_FRONT_0 + jslot]):
                                    sol = ev.solve_combat(pol_a, pol_pk, full_combat=False)
                                    if sol is not None and sol[0] in _PLAY_ACTION_IDS and len([c for c in sol[1] if c >= 0]) == 1:
                                        pair = _decompose_via_joker_filter(ev, inf, jslot, sol[0], list(sol[1]), "sixth_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if pair:
                                            samples.extend(pair)
                                            cat_counts["sixth_pos"] += 1
                                            alive[ci] = False
                                            continue
                                    elif pol_a in _PLAY_ACTION_IDS and cat_counts["sixth_neg"] < 1500:
                                        neg = _pack_sample(ev, inf, pol_a, pol_pk, "sixth_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if neg:
                                            samples.append(neg)
                                            cat_counts["sixth_neg"] += 1
                                            alive[ci] = False
                                            continue

                            # Trading Card Disc-1
                            if "j_trading" in jk_set and discards_used < 0.5:
                                jslot = jks.index("j_trading")
                                if bool(mask_np[_ACT_JOKER_FRONT_0 + jslot]):
                                    sol = ev.solve_combat(pol_a, pol_pk, full_combat=True)
                                    if sol is not None and sol[0] == _ACT_DISCARD and len([c for c in sol[1] if c >= 0]) == 1:
                                        pair = _decompose_via_joker_filter(ev, inf, jslot, sol[0], list(sol[1]), "trading_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if pair:
                                            samples.extend(pair)
                                            cat_counts["trading_pos"] += 1
                                            alive[ci] = False
                                            continue
                                    elif pol_a in _PLAY_ACTION_IDS and cat_counts["trading_neg"] < 2000:
                                        neg = _pack_sample(ev, inf, pol_a, pol_pk, "trading_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if neg:
                                            samples.append(neg)
                                            cat_counts["trading_neg"] += 1
                                            alive[ci] = False
                                            continue

                            # Square Joker 4-card play (via full_combat=True)
                            if "j_square" in jk_set and bk == "j_square":
                                jslot = jks.index("j_square")
                                if bool(mask_np[_ACT_JOKER_FRONT_0 + jslot]):
                                    sol = ev.solve_combat(pol_a, pol_pk, full_combat=True)
                                    if sol is not None and sol[0] in _PLAY_ACTION_IDS:
                                        s_pks = [c for c in sol[1] if c >= 0]
                                        if len(s_pks) == 4:
                                            pair = _decompose_via_joker_filter(ev, inf, jslot, sol[0], s_pks, "square_pos", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                            if pair:
                                                samples.extend(pair)
                                                cat_counts["square_pos"] += 1
                                                alive[ci] = False
                                                continue
                                        elif cat_counts["square_neg"] < 2000:
                                            neg = _pack_sample(ev, inf, sol[0], s_pks, "square_neg", sel_vmap, sel_ht, sel_pm_ht, gmap)
                                            if neg:
                                                samples.append(neg)
                                                cat_counts["square_neg"] += 1
                                                alive[ci] = False
                                                continue

                            # Outlier filter-joker solver augmentation (Faceless, To-Do List, Runner, Superposition, Hit the Road, Castle, Obelisk)
                            outlier_specs = (
                                ("j_faceless", "faceless_pos", "faceless_neg", True, True, False),
                                ("j_hit_the_road", "htr_pos", "htr_neg", True, True, False),
                                ("j_castle", "castle_pos", "castle_neg", True, True, False),
                                ("j_todo_list", "todo_pos", "todo_neg", False, False, True),
                                ("j_superposition", "superposition_pos", "superposition_neg", False, False, False),
                                ("j_runner", "runner_pos", "runner_neg", False, False, False),
                                ("j_obelisk", "obelisk_pos", "obelisk_neg", False, False, False),
                            )
                            handled_outlier = False
                            stepped_reorder = False
                            tc_off = gmap["tactical_ctx"][0]
                            has_lethal = float(ev.full_obs[tc_off]) > 0.5
                            for o_jk, o_pos, o_neg, o_is_disc, o_disc_sub, o_hc_shr in outlier_specs:
                                if bk != o_jk or o_jk not in jk_set:
                                    continue
                                jslot = jks.index(o_jk)
                                if not bool(mask_np[_ACT_JOKER_FRONT_0 + jslot]):
                                    continue
                                # Always record lethal-override negative if base policy has a lethal play that declines the filter
                                if has_lethal and pol_a in _PLAY_ACTION_IDS and cat_counts[o_neg] < 1800:
                                    sol_l = ev.solve_combat(pol_a, pol_pk, full_combat=True)
                                    if sol_l is not None and sol_l[0] == _ACT_REORDER_JOKERS:
                                        ev.step((int(sol_l[0]), [c for c in sol_l[1] if c >= 0]))
                                        stepped_reorder = True
                                        break
                                    if sol_l is not None and sol_l[0] in _PLAY_ACTION_IDS:
                                        s_l_pks = [c for c in sol_l[1] if c >= 0]
                                        try_f = _decompose_via_joker_filter(
                                            ev, inf, jslot, sol_l[0], s_l_pks, o_pos,
                                            sel_vmap, sel_ht, sel_pm_ht, gmap,
                                            allow_discard_subset=o_disc_sub, allow_hc_shrink=o_hc_shr,
                                        )
                                        if try_f is None:
                                            neg = _pack_sample(ev, inf, sol_l[0], s_l_pks, o_neg, sel_vmap, sel_ht, sel_pm_ht, gmap)
                                            if neg:
                                                samples.append(neg)
                                                cat_counts[o_neg] += 1
                                                handled_outlier = True
                                                break
                                        else:
                                            samples.extend(try_f)
                                            cat_counts[o_pos] += 1
                                            handled_outlier = True
                                            break
                                # Non-lethal: check solver recommendation against exact filter
                                sol_o = ev.solve_combat(pol_a, pol_pk, full_combat=True)
                                if sol_o is not None:
                                    s_a, s_pks = int(sol_o[0]), [c for c in sol_o[1] if c >= 0]
                                    if s_a == _ACT_REORDER_JOKERS:
                                        ev.step((s_a, s_pks))
                                        stepped_reorder = True
                                        break
                                    ok_kind = (s_a == _ACT_DISCARD) if o_is_disc else (s_a in _PLAY_ACTION_IDS)
                                    if ok_kind:
                                        pair = _decompose_via_joker_filter(
                                            ev, inf, jslot, s_a, s_pks, o_pos,
                                            sel_vmap, sel_ht, sel_pm_ht, gmap,
                                            allow_discard_subset=o_disc_sub, allow_hc_shrink=o_hc_shr,
                                        )
                                        if pair:
                                            samples.extend(pair)
                                            cat_counts[o_pos] += 1
                                            handled_outlier = True
                                            break
                                    if cat_counts[o_neg] < 1800:
                                        neg = _pack_sample(ev, inf, s_a, s_pks, o_neg, sel_vmap, sel_ht, sel_pm_ht, gmap)
                                        if neg:
                                            samples.append(neg)
                                            cat_counts[o_neg] += 1
                                            handled_outlier = True
                                            break
                            if stepped_reorder:
                                continue
                            if handled_outlier:
                                alive[ci] = False
                                continue
                            # Stop after checking first SelectingHand step of this resample
                            alive[ci] = False
                            continue

                        # Advance env with base policy if still in Shop/BlindSelect
                        _, _, t_step, _, i_step = ev.step((pol_a, pol_pk))
                        if t_step or i_step.get("illegal"):
                            alive[ci] = False
            finally:
                for ev in clones:
                    ev.close()
            pbar.set_postfix_str(
                f"tot={len(samples)} dna={cat_counts['dna_pos']} trd={cat_counts['trading_pos']} "
                f"six={cat_counts['sixth_pos']} sq={cat_counts['square_pos']} fc={cat_counts['faceless_pos']} "
                f"td={cat_counts['todo_pos']} rn={cat_counts['runner_pos']} htr={cat_counts['htr_pos']} cas={cat_counts['castle_pos']}",
                refresh=False,
            )
    finally:
        pbar.close()
        env.close()

    return samples


@torch.no_grad()
def _collect_anchor_buffer(
    base_net,
    device: torch.device,
    *,
    n_samples: int = 131_072,
    seed: int = 999,
    threads: int = 16,
) -> dict[str, torch.Tensor]:
    """Collects live on-policy Gold Stake anchor transitions across all 15 decks (excluding target trigger opps)."""
    t0 = time.perf_counter()
    model = base_net.model
    model.eval()
    gmap = dict(model.g)
    jk_off, jk_r, jk_c = gmap["jokers"]
    use_amp = device.type == "cuda"

    n_envs = 512
    vec = BalatroVecEnv(
        n_envs, deck=DECKS[0], stake=8, max_steps=1200, endless_ante=8,
        threads=threads, seed_start=seed, reorder_mask=True, joker_filters=True,
        obs_hide_face_down=True, disable_softlocks=True,
    )
    target_cids = {int(IDS["center"][k]) + 1 for k in _ALL_TARGET_JOKERS if k in IDS["center"]}
    target_cid_arr = np.array(sorted(target_cids), dtype=np.int32)

    obs_dim = int(vec.obs_size + len(SEL_FEATURES))
    n_act = len(ACTIONS)
    buf_x = torch.empty((n_samples, obs_dim), dtype=torch.bfloat16)
    buf_mask = torch.empty((n_samples, n_act), dtype=torch.bool)
    buf_a = torch.empty((n_samples,), dtype=torch.int16)
    buf_sp = torch.empty((n_samples, 4), dtype=torch.int32)
    buf_pk = torch.empty((n_samples, 5), dtype=torch.int8)
    buf_pm = torch.empty((n_samples, 5), dtype=torch.int32)

    filled = 0
    pbar = tqdm(total=n_samples, desc="Collect Anchor Replay", unit="st", dynamic_ncols=True)
    try:
        for i in range(n_envs):
            vec.set_deck(i, DECKS[i % len(DECKS)], 8)
        o, info = vec.reset()
        steps = 0
        while filled < n_samples and steps < 2500:
            steps += 1
            obs_np = vec.obs_buffer
            sel_np = o["selection"]
            x_t = torch.cat([torch.from_numpy(obs_np).to(device), torch.from_numpy(sel_np).to(device)], dim=1)
            m_t = torch.from_numpy(info["action_mask"]).to(device)
            sp_t = torch.from_numpy(info["sel_spec"]).to(device).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(device)

            a_s, _, _, pk_s, _, _ = model.act(x_t, m_t, sp_t, hctx_t, info["hand_ctx"], amp=use_amp, pick_fn=base_net.pick_roll, greedy=False)
            # Exclude states holding target underused jokers so anchor KL never fights mechanic expert demos!
            jmat = obs_np[:, jk_off : jk_off + jk_r * jk_c].reshape(n_envs, jk_r, jk_c)
            jcids = np.rint(jmat[:, :, 1]).astype(np.int32)
            jalive = (jmat[:, :, 0] > 0.5) & (jmat[:, :, 6] < 0.5)
            has_tgt = (jalive & np.isin(jcids, target_cid_arr)).any(axis=1)
            keep_idx = np.flatnonzero(~has_tgt)

            if keep_idx.size > 0:
                take = min(int(keep_idx.size), n_samples - filled)
                sel_i = keep_idx[:take]
                idx_t = torch.from_numpy(sel_i.astype(np.int64)).to(device)
                x_sel = x_t.index_select(0, idx_t)
                m_sel = m_t.index_select(0, idx_t)
                sp_sel = sp_t.index_select(0, idx_t)
                hc_sel = hctx_t.index_select(0, idx_t)
                hc_sel_np = np.ascontiguousarray(info["hand_ctx"][sel_i])
                ga, _, _, gpk, gsp, gpm = model.act(
                    x_sel, m_sel, sp_sel, hc_sel, hc_sel_np, amp=use_amp, pick_fn=base_net.pick_roll, greedy=True
                )
                sl = slice(filled, filled + take)
                buf_x[sl].copy_(x_sel.bfloat16().cpu())
                buf_mask[sl].copy_(m_sel.cpu())
                buf_a[sl].copy_(ga.to(torch.int16).cpu())
                buf_sp[sl].copy_(gsp.to(torch.int32).cpu())
                buf_pk[sl].copy_(gpk.to(torch.int8).cpu())
                buf_pm[sl].copy_(gpm.to(torch.int32).cpu())
                filled += take
                pbar.update(take)

            apk = torch.cat([a_s[:, None], pk_s], dim=1).cpu().numpy()
            o, _, _, _, info = vec.step(np.ascontiguousarray(apk[:, 0], dtype=np.int32), np.ascontiguousarray(apk[:, 1:], dtype=np.int32))
    finally:
        pbar.close()
        vec.close()

    print(f"[Anchor] Collected {filled:,} clean non-target anchor transitions in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "x": buf_x[:filled],
        "mask": buf_mask[:filled],
        "action": buf_a[:filled],
        "action_sp": buf_sp[:filled],
        "picks": buf_pk[:filled],
        "pick_masks": buf_pm[:filled],
    }


def _pack_sample_list(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if not items:
        return {}
    return {
        "x": torch.from_numpy(np.stack([it["x"] for it in items], axis=0)).bfloat16(),
        "mask": torch.from_numpy(np.stack([it["mask"] for it in items], axis=0)).bool(),
        "action": torch.tensor([it["action"] for it in items], dtype=torch.int32),
        "action_sp": torch.from_numpy(np.stack([it["action_sp"] for it in items], axis=0)).to(torch.int32),
        "picks": torch.from_numpy(np.stack([it["picks"] for it in items], axis=0)).to(torch.int8),
        "pick_masks": torch.from_numpy(np.stack([it["pick_masks"] for it in items], axis=0)).to(torch.int32),
        "cat_id": torch.tensor([it["cat_id"] for it in items], dtype=torch.int16),
    }


def _build_or_load_dataset(args, groups, dev: torch.device) -> dict[str, Any]:
    cache_p = Path(args.cache)
    if cache_p.exists() and not args.rebuild_cache:
        print(f"[Warmstart] Loading cached dataset from {cache_p}", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    # 1. Parallel BU VOD mechanic extraction
    traj_files = sorted(str(p) for p in Path(args.trajectories_dir).glob("*_trajectory.json"))
    bu_train: list[dict[str, Any]] = []
    bu_val: list[dict[str, Any]] = []
    print(f"[Warmstart] Extracting BU mechanic transitions from {len(traj_files)} VODs ({args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_extract_bu_vod_mechanics, tf) for tf in traj_files]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="BU VOD Mechanics", unit="vod", dynamic_ncols=True):
            _, is_val, items = fut.result()
            if is_val:
                bu_val.extend(items)
            else:
                bu_train.extend(items)

    # 2. Load base model for Rust solver augmentation + anchor replay
    base_net = build_policy(
        groups, dev, weights=args.weights, len_buckets=4,
        joker_filters=True, joker_filter_direct=True, rc_skip_gate=True, luch_sell_gate=True, compile_model=False,
    )
    base_net.model.eval()
    base_net.model.requires_grad_(False)

    solver_items = _collect_solver_mechanic_augmentation(
        base_net,
        dev,
        Path(args.pool_jsonl),
        resamples_per_state=args.resamples,
        max_per_bucket=args.max_per_bucket,
        seed=args.seed,
    )
    anchor_buf = _collect_anchor_buffer(
        base_net,
        dev,
        n_samples=args.anchor_samples,
        seed=args.seed + 9000,
        threads=args.threads,
    )
    del base_net
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    train_items = bu_train + solver_items
    tr_cnt = Counter(CATEGORIES[it["cat_id"]] for it in train_items)
    va_cnt = Counter(CATEGORIES[it["cat_id"]] for it in bu_val)
    print("\n[Warmstart] Category breakdown (Train / BU-Val):", flush=True)
    for c in CATEGORIES:
        print(f"  {c:<20s}  train={tr_cnt[c]:6d}  val={va_cnt[c]:5d}", flush=True)

    blob = {
        "weights": str(args.weights),
        "categories": CATEGORIES,
        "train": _pack_sample_list(train_items),
        "val": _pack_sample_list(bu_val),
        "anchor": anchor_buf,
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, cache_p)
    print(f"[Warmstart] Saved dataset cache ({len(train_items):,} train, {len(bu_val):,} val, {len(anchor_buf['action']):,} anchor) -> {cache_p} in {time.perf_counter()-t0:.1f}s", flush=True)
    return blob


def _slice_buf(buf: dict[str, torch.Tensor], idx: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, ...]:
    idx_c = idx.cpu()
    return (
        buf["x"][idx_c].to(dev, dtype=torch.float32, non_blocking=True),
        buf["mask"][idx_c].to(dev, non_blocking=True),
        buf["action"][idx_c].to(dev, dtype=torch.long, non_blocking=True),
        buf["action_sp"][idx_c].to(dev, dtype=torch.long, non_blocking=True),
        buf["picks"][idx_c].to(dev, dtype=torch.long, non_blocking=True),
        buf["pick_masks"][idx_c].to(dev, dtype=torch.int32, non_blocking=True),
    )


def _build_sampler_buckets(train_buf: dict[str, torch.Tensor]) -> list[tuple[str, np.ndarray, float]]:
    """Splits filter-joker `*_pos` categories into separate `*_s1` (JOKER_FRONT) and `*_s2` (filtered play/discard) buckets."""
    cids_np = train_buf["cat_id"].numpy()
    acts_np = train_buf["action"].numpy()
    is_jf = (acts_np >= _ACT_JOKER_FRONT_0) & (acts_np < _ACT_JOKER_FRONT_0 + 20)
    filter_pos_cats = {
        "dna_pos", "trading_pos", "sixth_pos", "obelisk_pos",
        "faceless_pos", "htr_pos", "superposition_pos",
    }
    neg_cats = {
        "dna_neg", "trading_neg", "sixth_neg", "obelisk_neg",
        "faceless_neg", "htr_neg", "superposition_neg",
    }
    skip_cats = {
        "rtb_pos", "square_pos", "square_neg", "todo_pos", "todo_neg",
        "runner_pos", "runner_neg", "castle_pos", "castle_neg",
    }

    s1_weights = {
        "dna_pos": 1.50,
        "trading_pos": 1.50,
        "sixth_pos": 1.70,
        "obelisk_pos": 0.45,
        "faceless_pos": 1.15,
        "htr_pos": 1.25,
        "superposition_pos": 0.90,
    }
    neg_weights = {
        "dna_neg": 0.55,
        "trading_neg": 0.55,
        "sixth_neg": 0.55,
        "obelisk_neg": 1.10,
        "faceless_neg": 0.90,
        "htr_neg": 0.85,
        "superposition_neg": 0.95,
    }

    buckets: list[tuple[str, np.ndarray, float]] = []
    for ci, cname in enumerate(CATEGORIES):
        if cname in skip_cats:
            # Skip pruned native jokers (now handled natively / via Rust discard & tactical previews)
            continue
        idxs = np.flatnonzero(cids_np == ci)
        if idxs.size == 0:
            continue
        if cname in filter_pos_cats:
            s1_idx = idxs[is_jf[idxs]]
            s2_idx = idxs[~is_jf[idxs]]
            if s1_idx.size > 0:
                buckets.append((f"{cname}_s1", s1_idx, s1_weights[cname] * min(1.0, math.sqrt(len(s1_idx) / 60.0))))
            if s2_idx.size > 0:
                buckets.append((f"{cname}_s2", s2_idx, 1.2 * min(1.0, math.sqrt(len(s2_idx) / 60.0))))
        elif cname in neg_cats:
            buckets.append((cname, idxs, neg_weights[cname] * min(1.0, math.sqrt(len(idxs) / 60.0))))
        elif cname == "red_card_skip":
            buckets.append((cname, idxs, 0.95 * min(1.0, math.sqrt(len(idxs) / 60.0))))
        elif cname == "red_card_pick":
            buckets.append((cname, idxs, 1.25 * min(1.0, math.sqrt(len(idxs) / 60.0))))
        elif cname == "luchador_keep":
            buckets.append((cname, idxs, 1.1 * min(1.0, math.sqrt(len(idxs) / 60.0))))
        else:
            buckets.append((cname, idxs, 1.0 * min(1.0, math.sqrt(len(idxs) / 60.0))))
    return buckets


def _sample_balanced_indices(
    buckets: list[tuple[str, np.ndarray, float]], batch_size: int, rng: np.random.Generator
) -> torch.Tensor:
    weights = np.array([b[2] for b in buckets], dtype=np.float64)
    probs = weights / weights.sum()
    chosen_b = rng.choice(len(buckets), size=batch_size, replace=True, p=probs)
    out = np.empty(batch_size, dtype=np.int64)
    for bi, (_, arr, _) in enumerate(buckets):
        pos = np.flatnonzero(chosen_b == bi)
        if pos.size > 0:
            out[pos] = arr[rng.integers(0, len(arr), size=pos.size)]
    return torch.from_numpy(out)


def _critic_aux_kl_loss(model, ref_model, xb: torch.Tensor, *, amp: bool) -> torch.Tensor:
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        ref_out = ref_model(xb, extra=True)
        ref_ro = ref_out[3][:, 0]
        ref_v_lg = ref_model.v_dist.forward_logits(ref_ro) if ref_model.v_dist is not None else None
        ref_aux = ref_model.aux.forward_all(ref_ro) if ref_model.aux is not None else None
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        cur_out = model(xb, extra=True)
        cur_ro = cur_out[3][:, 0]
        loss = torch.zeros((), device=xb.device, dtype=torch.float32)
        if ref_v_lg is not None and model.v_dist is not None:
            cur_v_lg = model.v_dist.forward_logits(cur_ro)
            p_ref = F.softmax(ref_v_lg.float(), dim=-1)
            lp_ref = F.log_softmax(ref_v_lg.float(), dim=-1)
            lp_cur = F.log_softmax(cur_v_lg.float(), dim=-1)
            loss = loss + (p_ref * (lp_ref - lp_cur)).sum(-1).mean()
        if ref_aux is not None and model.aux is not None:
            cur_aux = model.aux.forward_all(cur_ro)
            for ca, ra in zip(cur_aux, ref_aux):
                if ca is not None and ra is not None:
                    loss = loss + F.mse_loss(ca.float(), ra.float())
    return loss


@torch.no_grad()
def _eval_val_mechanics(model, val_buf: dict[str, torch.Tensor], dev: torch.device, *, amp: bool) -> dict[str, Any]:
    if not val_buf or len(val_buf.get("action", [])) == 0:
        return {}
    model.eval()
    n = len(val_buf["action"])
    cat_ok: Counter[str] = Counter()
    cat_full: Counter[str] = Counter()
    cat_n: Counter[str] = Counter()
    tot_t1 = tot_full = 0
    for i0 in range(0, n, 512):
        idx = torch.arange(i0, min(i0 + 512, n), dtype=torch.long)
        xb, mb, ab, spb, pkb, pmb = _slice_buf(val_buf, idx, dev)
        res = model.bc_loss(xb, mb, ab, spb, pkb, pmb, label_smoothing=0.0, pick_weight=1.0, amp=amp)
        t1 = res["top1_ok"].cpu().numpy()
        fo = res["full_ok"].cpu().numpy()
        cids = val_buf["cat_id"][idx].numpy()
        tot_t1 += int(t1.sum())
        tot_full += int(fo.sum())
        for k_i, cid in enumerate(cids):
            cname = CATEGORIES[int(cid)]
            cat_n[cname] += 1
            cat_ok[cname] += int(t1[k_i])
            cat_full[cname] += int(fo[k_i])
    return {
        "val_top1": tot_t1 / max(1, n),
        "val_full": tot_full / max(1, n),
        "by_cat": {c: (cat_ok[c] / cat_n[c], cat_full[c] / cat_n[c], cat_n[c]) for c in CATEGORIES if cat_n[c] > 0},
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Solver + BU-Guided Anchored Mechanic Warm-Start.")
    p.add_argument("--weights", default="training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt")
    p.add_argument("--out-dir", default="training/weights/warmstart_mechanics_v1")
    p.add_argument("--cache", default="training/weights/warmstart_mechanics_v1/dataset.pt")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--trajectories-dir", default="output/prod/trajectories")
    p.add_argument("--pool-jsonl", default="training/weights/mechanic_start_pool/pool_states.jsonl")
    p.add_argument("--resamples", type=int, default=8)
    p.add_argument("--max-per-bucket", type=int, default=250)
    p.add_argument("--anchor-samples", type=int, default=131_072)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--mech-batch", type=int, default=256)
    p.add_argument("--anch-batch", type=int, default=1024)
    p.add_argument("--combat-anch-batch", type=int, default=256)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--heads-only", action="store_true", help="Freeze entire 48M backbone; train ONLY verb_head[JOKER_FRONT_] row + rc_skip_gate (0.00pp non-target drift!).")
    p.add_argument("--lr", type=float, default=1.2e-5)
    p.add_argument("--lr-min", type=float, default=2e-6)
    p.add_argument("--head-lr-mult", type=float, default=8.0)
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--pick-weight", type=float, default=1.2)
    p.add_argument("--anch-kl-coef", type=float, default=40.0)
    p.add_argument("--anch-pick-coef", type=float, default=15.0)
    p.add_argument("--anch-gate-coef", type=float, default=25.0)
    p.add_argument("--critic-kl-coef", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    groups, _ = obs_layout()
    blob = _build_or_load_dataset(args, groups, dev)
    train_buf = blob["train"]
    val_buf = blob["val"]
    anch_buf = blob["anchor"]
    for bname, bdict in (("train", train_buf), ("val", val_buf), ("anchor", anch_buf)):
        if bdict and "x" in bdict and not torch.isfinite(bdict["x"]).all():
            raise RuntimeError(f"Non-finite values found in {bname}['x'] (dtype={bdict['x'].dtype})! Rebuild cache.")

    # Build per-category split s1/s2 buckets for balanced sampling
    buckets = _build_sampler_buckets(train_buf)
    print(f"[Warmstart] Built {len(buckets)} balanced sampler buckets (split s1/s2):", flush=True)
    for bname, barr, bw in buckets:
        print(f"    {bname:<24s} n={len(barr):5d}  weight={bw:.2f}", flush=True)
    n_anch = len(anch_buf["action"])
    anch_acts_np = anch_buf["action"].numpy()
    play_id_arr = np.array(sorted(_PLAY_ACTION_IDS), dtype=np.int32)
    combat_anch_idxs = np.flatnonzero((anch_acts_np == _ACT_DISCARD) | np.isin(anch_acts_np, play_id_arr))
    print(f"[Warmstart] Anchor pool: total={n_anch:,} | dedicated combat play/discard={len(combat_anch_idxs):,}", flush=True)

    # Load trainable model + identical frozen reference anchor with joker_filter_direct=True, rc_skip_gate=True & luch_sell_gate=True!
    net = build_policy(
        groups, dev, weights=args.weights, len_buckets=4,
        joker_filters=True, joker_filter_direct=True, rc_skip_gate=True, luch_sell_gate=True, compile_model=False,
    )
    ref_net = build_policy(
        groups, dev, weights=args.weights, len_buckets=4,
        joker_filters=True, joker_filter_direct=True, rc_skip_gate=True, luch_sell_gate=True, compile_model=False,
    )
    model = net.model
    ref_model = ref_net.model
    ref_model.eval()
    ref_model.requires_grad_(False)

    if args.heads_only:
        # Freeze ALL 48M backbone + PickLoop + RustMaskGate + Critic weights!
        # Train ONLY verb_head row 9 (JOKER_FRONT_), jf_joker_bias, rc_skip_gate, and luch_sell_gate -> 0.00pp drift on non-target games!
        from training.models.policy import VERBS
        jf_row = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
        jf_bias_params, other_head_params = [], []
        for pname, param in model.named_parameters():
            keep = (
                pname.startswith("verb_head.")
                or pname.startswith("jf_joker_bias.")
                or pname.startswith("rc_skip_gate.")
                or pname.startswith("luch_sell_gate.")
            )
            param.requires_grad_(keep)
            if keep:
                if pname.startswith("jf_joker_bias."):
                    jf_bias_params.append(param)
                else:
                    other_head_params.append(param)
        row_mask_w = torch.zeros_like(model.verb_head.weight)
        row_mask_w[jf_row] = 1.0
        model.verb_head.weight.register_hook(lambda g, m=row_mask_w: g * m)
        if model.verb_head.bias is not None:
            row_mask_b = torch.zeros_like(model.verb_head.bias)
            row_mask_b[jf_row] = 1.0
            model.verb_head.bias.register_hook(lambda g, m=row_mask_b: g * m)
        opt = torch.optim.AdamW(
            [
                {"params": other_head_params, "lr": args.lr, "lr_scale": 1.0, "weight_decay": 0.0},
                {"params": jf_bias_params, "lr": args.lr * 2.0, "lr_scale": 2.0, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.99),
            fused=(dev.type == "cuda"),
        )
        print(
            f"[Warmstart] HEADS-ONLY surgical mode: trainable={sum(p.numel() for p in other_head_params + jf_bias_params):,} params "
            f"(ONLY verb_head[{jf_row}] + jf_joker_bias(2x) + rc_skip_gate + luch_sell_gate, lr={args.lr:.1e})",
            flush=True,
        )
    elif args.optimizer == "adamw":
        # Only boost newly-initialized verb_head, jf_joker_bias, rc_skip_gate & luch_sell_gate; NEVER boost pick_* or rust_mask
        head_prefixes = ("verb_head", "jf_joker_bias", "rc_skip_gate", "luch_sell_gate")
        head_params, body_params = [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(pname.startswith(pref) for pref in head_prefixes):
                head_params.append(param)
            else:
                body_params.append(param)
        opt = torch.optim.AdamW(
            [
                {"params": body_params, "lr": args.lr, "lr_scale": 1.0, "weight_decay": 0.0},
                {"params": head_params, "lr": args.lr * args.head_lr_mult, "lr_scale": float(args.head_lr_mult), "weight_decay": 0.0},
            ],
            betas=(0.9, 0.99),
            fused=(dev.type == "cuda"),
        )
        print(
            f"[Warmstart] AdamW(wd=0): body={sum(p.numel() for p in body_params)/1e6:.2f}M (lr={args.lr:.1e}) | "
            f"heads={sum(p.numel() for p in head_params)/1e6:.2f}M (lr={args.lr*args.head_lr_mult:.1e})",
            flush=True,
        )
    else:
        opt, _ = build_optimizer(
            model, optimizer="muon", lr=args.lr, muon_wd=0.05, weight_decay=0.0,
            embed_adam=True, fast_opt=True, dev=dev, emb_params=net.emb_params,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + 1337)

    v0 = _eval_val_mechanics(model, val_buf, dev, amp=amp)
    print(f"[Warmstart] Step 0 BU-Val: top1={v0.get('val_top1', 0.0):.1%} full={v0.get('val_full', 0.0):.1%}", flush=True)

    best_score = -1e9
    t_tr0 = time.perf_counter()
    pbar = tqdm(range(1, args.steps + 1), desc="Anchored Warmstart", unit="step", dynamic_ncols=True)
    for step in pbar:
        # Cosine LR with linear warmup
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

        model.train()
        opt.zero_grad(set_to_none=True)

        # 1. Mechanic expert batch (balanced across all split s1/s2 categories)
        m_idx = _sample_balanced_indices(buckets, args.mech_batch, rng)
        mx, mm, ma, msp, mpk, mpm = _slice_buf(train_buf, m_idx, dev)
        m_res = model.bc_loss(
            mx, mm, ma, msp, mpk, mpm,
            label_smoothing=args.label_smoothing, pick_weight=args.pick_weight, amp=amp,
        )
        loss_mech = m_res["loss"]

        # 2. On-policy general anchor batch (full-distribution forward KL + Critic KL)
        a_idx = torch.from_numpy(rng.integers(0, n_anch, size=args.anch_batch))
        ax, am, aa, asp, apk, apm = _slice_buf(anch_buf, a_idx, dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            ref_a_out = ref_model(ax, extra=True)
            ref_lp_all, _ = ref_model.action_dist(ref_a_out[0], ref_a_out[3], am)
            ref_p_all = torch.where(am, ref_lp_all.float().exp(), torch.zeros_like(ref_lp_all.float()))

        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            cur_a_out = model(ax, extra=True)
            cur_lp_all, _ = model.action_dist(cur_a_out[0], cur_a_out[3], am)
        kl_terms = torch.where(am, ref_p_all * (ref_lp_all.float() - cur_lp_all.float()), torch.zeros_like(cur_lp_all.float()))
        anch_kl = kl_terms.sum(dim=-1).mean().clamp(min=0.0)
        anch_t1 = (cur_lp_all.argmax(dim=1) == aa).float().mean()

        # 3. Dedicated Combat Anchor batch (skip in --heads-only since PickLoop & RustMaskGate are frozen!)
        gate_mse = torch.zeros((), device=dev, dtype=torch.float32)
        anch_pick = torch.zeros((), device=dev, dtype=torch.float32)
        if not args.heads_only:
            c_idx = torch.from_numpy(combat_anch_idxs[rng.integers(0, len(combat_anch_idxs), size=args.combat_anch_batch)])
            cx, cm, ca, csp, cpk, cpm = _slice_buf(anch_buf, c_idx, dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                ref_c_out = ref_model(cx, extra=True)
                ref_mask_avail, ref_gate_z, _ = ref_model._eval_rust_mask_gate(cx, csp[:, 0], csp[:, 2], ref_c_out[2], ref_c_out[3])
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                cur_c_out = model(cx, extra=True)
                cur_mask_avail, cur_gate_z, _ = model._eval_rust_mask_gate(cx, csp[:, 0], csp[:, 2], cur_c_out[2], cur_c_out[3])
            gate_mse = (
                F.mse_loss(cur_gate_z.float()[ref_mask_avail], ref_gate_z.float()[ref_mask_avail])
                if bool(ref_mask_avail.any())
                else torch.zeros((), device=dev, dtype=torch.float32)
            )
            used_rust_c, pm_clean_c = model.strip_rust_mask_flag(cpm)
            active_ptr_c = (csp[:, 0] >= 0) & (csp[:, 2] >= 0) & ~(used_rust_c & cur_mask_avail)
            hi_pk_c = torch.where(used_rust_c & cur_mask_avail, -1, csp[:, 2])
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                _, lp_pk_c, _, _ = model.pick_cards(
                    cur_c_out[2].float(),
                    cur_c_out[3].float(),
                    csp[:, 0],
                    csp[:, 1],
                    hi_pk_c,
                    csp[:, 3],
                    picks=cpk,
                    hand_info=cur_c_out[4],
                    pmask=pm_clean_c,
                    joker_h=cur_c_out[5].float(),
                    return_match=True,
                    set_invariant=True,
                )
            anch_pick = (
                (-lp_pk_c.float()[active_ptr_c]).mean()
                if bool(active_ptr_c.any())
                else torch.zeros((), device=dev, dtype=torch.float32)
            )

        # 4. Critic + aux anchor on general anchor slice (skip in --heads-only since critic is frozen)
        loss_crit = torch.zeros((), device=dev, dtype=torch.float32)
        if (not args.heads_only) and args.critic_kl_coef > 0.0:
            loss_crit = _critic_aux_kl_loss(model, ref_model, ax[:256], amp=amp)

        # Gentle L2 penalty on ONLY verb_head[jf_row].weight in --heads-only so ||w_9|| stays compact (~0.35-0.55)
        # instead of acting as a 1.6x gradient amplifier into the Muon Transformer trunk during PPO, while
        # jf_joker_bias[center_id] cleanly carries each outlier joker's independent baseline threshold.
        loss_w9_l2 = torch.zeros((), device=dev, dtype=torch.float32)
        if args.heads_only:
            loss_w9_l2 = 0.05 * (model.verb_head.weight[jf_row].float() ** 2).sum()

        loss = (
            loss_mech
            + float(args.anch_kl_coef) * anch_kl
            + float(args.anch_pick_coef) * anch_pick
            + float(args.anch_gate_coef) * gate_mse
            + float(args.critic_kl_coef) * loss_crit
            + loss_w9_l2
        )
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {step}: mech={loss_mech.item()} "
                f"anch_kl={anch_kl.item()} anch_pick={anch_pick.item()} gate={gate_mse.item()} crit={loss_crit.item()}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            pbar.set_postfix_str(
                f"m_ace={m_res['action_ce'].item():.3f} m_pce={m_res['pick_ce'].item():.3f} "
                f"m_f={m_res['full_ok'].float().mean().item():.1%} a_kl={anch_kl.item():.4f} "
                f"a_pk={anch_pick.item():.3f} g_mse={gate_mse.item():.4f} a_t1={anch_t1.item():.1%} lr={lr_now:.1e}",
                refresh=False,
            )

        if step % 200 == 0 or step == args.steps:
            ev = _eval_val_mechanics(model, val_buf, dev, amp=amp)
            vt1 = ev.get("val_top1", 0.0)
            vfl = ev.get("val_full", 0.0)
            print(
                f"\n[Warmstart step {step:04d}/{args.steps}] "
                f"m_ace={m_res['action_ce'].item():.3f} m_pce={m_res['pick_ce'].item():.3f} "
                f"a_kl={anch_kl.item():.5f} a_pk={anch_pick.item():.3f} g_mse={gate_mse.item():.4f} a_t1={anch_t1.item():.1%} "
                f"| BU-Val top1={vt1:.1%} full={vfl:.1%}",
                flush=True,
            )
            for cname, (ct1, cfl, cn) in ev.get("by_cat", {}).items():
                print(f"    val {cname:<18s} n={cn:4d} | top1={ct1:5.1%} full={cfl:5.1%}", flush=True)

            save_checkpoint(out_dir / f"step_{step:04d}.pt", model, net.config, state={"step": step, "anch_kl": float(anch_kl.item()), "val_full": vfl})
            score = vfl - 15.0 * max(0.0, float(anch_kl.item()) - 0.004)
            if score > best_score:
                best_score = score
                save_checkpoint(out_dir / "best.pt", model, net.config, state={"step": step, "anch_kl": float(anch_kl.item()), "val_full": vfl})

    if args.heads_only:
        from training.models.policy import VERBS
        jf_row = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
        assert torch.equal(model.verb_head.weight[:jf_row], ref_model.verb_head.weight[:jf_row]), "Non-JF verb_head rows drifted!"
        if model.verb_head.bias is not None:
            assert torch.equal(model.verb_head.bias[:jf_row], ref_model.verb_head.bias[:jf_row]), "Non-JF verb_head bias drifted!"
    save_checkpoint(out_dir / "last.pt", model, net.config, state={"step": args.steps})
    print(f"[Warmstart] Finished {args.steps} steps in {time.perf_counter() - t_tr0:.1f}s -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
