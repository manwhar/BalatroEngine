"""Zero-peeking tactical assist helpers for Phase E0 (`utility_swap.py`).

Implements two strictly zero-peeking rules reading only public observation tensors:
1. Phase-aware `Blueprint` / `Brainstorm` utility swaps (`BlindSelect -> Burglar/Cartomancer/Marble`,
   `Discard -> Mail-In Rebate/Burnt Joker`, `EndShop -> Perkeo`, and restore scoring order on `Play`).
2. Guaranteed-lethal safety guard (`play_masks` execution on guaranteed-lethal declared hands,
   and last-hand / generic `ACT_PLAY` fallback prevention).
"""

from __future__ import annotations

import numpy as np

from ..models.tactical import PLAY_HAND_ACTION_NAMES
from ..sim.env import ACTION_INDEX, IDS

_CENTER = IDS["center"]

_REORDER_ID: int = ACTION_INDEX["REORDER_JOKERS"]
_PLAY_ID: int = ACTION_INDEX["PLAY"]
_DISCARD_ID: int = ACTION_INDEX["DISCARD"]
_SELECT_BLIND_ID: int = ACTION_INDEX["SELECT_BLIND"]
_END_SHOP_ID: int = ACTION_INDEX["END_SHOP"]

_PLAY_HAND_IDS: tuple[int, ...] = tuple(ACTION_INDEX[n] for n in PLAY_HAND_ACTION_NAMES)
_PLAY_ANY_IDS: frozenset[int] = frozenset(_PLAY_HAND_IDS)
_PLAY_AID_TO_HT: dict[int, int] = {aid: ht for ht, aid in enumerate(_PLAY_HAND_IDS)}

_BP_CID: int = int(_CENTER["j_blueprint"]) + 1
_BS_CID: int = int(_CENTER["j_brainstorm"]) + 1
_BURGLAR_CID: int = int(_CENTER["j_burglar"]) + 1
_CARTOMANCER_CID: int = int(_CENTER["j_cartomancer"]) + 1
_MARBLE_CID: int = int(_CENTER["j_marble"]) + 1
_MAIL_CID: int = int(_CENTER["j_mail"]) + 1
_BURNT_CID: int = int(_CENTER["j_burnt"]) + 1
_PERKEO_CID: int = int(_CENTER["j_perkeo"]) + 1
_DNA_CID: int = int(_CENTER["j_dna"]) + 1
_SIXTH_CID: int = int(_CENTER["j_sixth_sense"]) + 1
_STONE_CID: int = int(_CENTER["m_stone"]) + 1

# Non-scoring utility/econ jokers that Blueprint/Brainstorm should NOT remain stuck copying during Play.
_NON_SCORING_UTILITY_CIDS: frozenset[int] = frozenset(
    int(_CENTER[k]) + 1
    for k in (
        "j_burglar",
        "j_cartomancer",
        "j_marble",
        "j_mail",
        "j_burnt",
        "j_perkeo",
        "j_chicot",
        "j_chaos",
        "j_cloud_9",
        "j_rocket",
        "j_golden",
        "j_to_the_moon",
        "j_egg",
        "j_gift",
        "j_luchador",
        "j_diet_cola",
        "j_invisible",
        "j_ring_master",
        "j_shortcut",
        "j_four_fingers",
        "j_smeared",
        "j_pareidolia",
        "j_splash",
        "j_oops",
        "j_sixth_sense",
        "j_trading",
        "j_dna",
    )
)


def _resolve_copy_target_idx(cids: list[int], debuffed: list[bool], start: int) -> int | None:
    """Resolves the concrete joker slot copied by `Blueprint`/`Brainstorm` at `start`."""
    nj = len(cids)
    cur = start
    seen: set[int] = set()
    while 0 <= cur < nj and cur not in seen:
        seen.add(cur)
        if debuffed[cur]:
            return None
        cid = cids[cur]
        if cid == _BP_CID:
            cur += 1
        elif cid == _BS_CID:
            cur = 0
        else:
            return cur
    return None


def _all_copiers_point_to(
    cids: list[int],
    debuffed: list[bool],
    copiers: list[int],
    valid_targets: set[int],
) -> bool:
    for ci in copiers:
        tgt = _resolve_copy_target_idx(cids, debuffed, ci)
        if tgt is None or tgt not in valid_targets:
            return False
    return True


def _make_copy_order(
    nj: int,
    bp_slots: list[int],
    bs_slots: list[int],
    tgt_slot: int,
) -> np.ndarray | None:
    """Builds a 5-element `REORDER_JOKERS` pick array placing copiers on `tgt_slot` without breaking +Mult->xMult order."""
    k = min(nj, 5)
    if k < 2:
        return None
    if not bs_slots and bp_slots:
        # Insert Blueprint(s) directly before `tgt_slot` while preserving all other jokers' relative order
        bp_set = set(bp_slots)
        order = [idx for idx in range(nj) if idx not in bp_set and idx != tgt_slot]
        t_pos = sum(1 for idx in order if idx < tgt_slot)
        order = order[:t_pos] + list(bp_slots) + [tgt_slot] + order[t_pos:]
        # Ensure k-length prefix contains bp_slots and tgt_slot
        if tgt_slot in order[:k] and all(bi in order[:k] for bi in bp_slots):
            order = order[:k]
        else:
            front = list(bp_slots[: min(len(bp_slots), k - 1)]) + [tgt_slot]
            order = front + [idx for idx in order if idx not in front]
            order = order[:k]
    else:
        front: list[int] = []
        if bp_slots:
            for bs_i in bp_slots[: min(len(bp_slots), k - 1)]:
                if bs_i not in front:
                    front.append(bs_i)
        if tgt_slot not in front:
            if len(front) >= k:
                return None
            front.append(tgt_slot)
        order = list(front)
        for idx in range(nj):
            if len(order) >= k:
                break
            if idx not in order:
                order.append(idx)
    if len(order) != k or order == list(range(k)):
        return None
    out = np.full(5, -1, dtype=np.int32)
    out[:k] = np.asarray(order, dtype=np.int32)
    return out


def _pick_best_scoring_slot(
    jmat: np.ndarray,
    cids: list[int],
    debuffed: list[bool],
) -> int | None:
    """Chooses the best un-debuffed scoring joker slot (prefers Polychrome/xMult > Holo/+Mult > other)."""
    best: tuple[int, int] | None = None  # (tier_score, slot_idx)
    for i, (cid, deb) in enumerate(zip(cids, debuffed)):
        if deb or cid == _BP_CID or cid == _BS_CID or cid in _NON_SCORING_UTILITY_CIDS:
            continue
        edition = int(round(float(jmat[i, 4])))
        mult_val = float(jmat[i, 14])
        xmult_val = float(jmat[i, 15])
        score = 10
        if xmult_val > 1.01 or edition == 3:  # xMult or Polychrome
            score = 30
        elif mult_val > 0.5 or edition == 2:  # +Mult or Holo
            score = 20
        # Tie-break rightmost (`i`) so xMult stays rightmost
        cand = (score, i)
        if best is None or cand > best:
            best = cand
    return best[1] if best is not None else None


def _has_hand1_dna_sixth_conflict(row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> bool:
    if "scalars" not in gmap or "jokers" not in gmap:
        return False
    sc_off = gmap["scalars"][0]
    if float(row[sc_off + 34]) > 0.5:
        return False
    jk_off, jk_r, jk_c = gmap["jokers"]
    jmat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
    active_cids = {int(round(float(r[1]))) for r in jmat if r[0] > 0.5 and r[6] < 0.5}
    if _DNA_CID in active_cids:
        return True
    if _SIXTH_CID in active_cids and "hand" in gmap:
        hd_off, hd_r, hd_c = gmap["hand"]
        hmat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
        for hr in hmat:
            if (
                hr[0] > 0.5
                and hr[6] < 0.5
                and hr[7] < 0.5
                and int(round(float(hr[1]))) != _STONE_CID
                and int(round(float(hr[2]))) == 6
            ):
                return True
    return False


def apply_blueprint_utility_swap_batch(
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    a_np: np.ndarray,
    pk_np: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
) -> int:
    """Applies zero-peeking phase-aware `Blueprint`/`Brainstorm` utility swaps in-place."""
    if "jokers" not in gmap or "scalars" not in gmap:
        return 0
    jk_off, jk_r, jk_c = gmap["jokers"]
    sc_off = gmap["scalars"][0]
    hd_info = gmap.get("hand")
    cn_info = gmap.get("consumables")
    swaps = 0

    for i in range(len(a_np)):
        if not bool(mask_np[i, _REORDER_ID]):
            continue
        aid = int(a_np[i])
        if aid == _REORDER_ID:
            continue
        if aid not in (_SELECT_BLIND_ID, _DISCARD_ID, _END_SHOP_ID) and aid not in _PLAY_ANY_IDS:
            continue

        row = obs_np[i]
        jmat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
        present = jmat[:, 0] > 0.5
        nj = int(present.sum())
        if nj < 2:
            continue
        jmat = jmat[:nj]
        # Zero-peeking hygiene: never act when any joker is face-down.
        if (jmat[:, 7] > 0.5).any():
            continue

        cids = [int(round(float(r[1]))) for r in jmat]
        debuffed = [bool(r[6] > 0.5) for r in jmat]
        bp_slots = [idx for idx, (cid, deb) in enumerate(zip(cids, debuffed)) if cid == _BP_CID and not deb]
        bs_slots = [idx for idx, (cid, deb) in enumerate(zip(cids, debuffed)) if cid == _BS_CID and not deb]
        copiers = bp_slots + bs_slots
        if not copiers:
            continue

        tgt_slot: int | None = None
        if aid == _SELECT_BLIND_ID:
            cons_free = True
            if cn_info is not None:
                cn_off, cn_r, cn_c = cn_info
                n_cons = int((row[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)[:, 0] > 0.5).sum())
                cons_cap = int(round(float(row[sc_off + 22])))
                cons_free = n_cons < max(1, cons_cap)
            prio = (_BURGLAR_CID, _CARTOMANCER_CID, _MARBLE_CID) if cons_free else (_BURGLAR_CID, _MARBLE_CID)
            for want_cid in prio:
                slots = [idx for idx, (c, d) in enumerate(zip(cids, debuffed)) if c == want_cid and not d]
                if slots:
                    if not _all_copiers_point_to(cids, debuffed, copiers, set(slots)):
                        tgt_slot = slots[0]
                    break

        elif aid == _DISCARD_ID:
            mail_slots = [idx for idx, (c, d) in enumerate(zip(cids, debuffed)) if c == _MAIL_CID and not d]
            burnt_slots = [idx for idx, (c, d) in enumerate(zip(cids, debuffed)) if c == _BURNT_CID and not d]
            mail_match = False
            if mail_slots and hd_info is not None:
                hd_off, hd_r, hd_c = hd_info
                hmat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
                for p in pk_np[i]:
                    pi = int(p)
                    if 0 <= pi < hd_r and hmat[pi, 0] > 0.5 and hmat[pi, 6] < 0.5 and hmat[pi, 36] > 0.5:
                        mail_match = True
                        break
            if mail_match and mail_slots:
                if not _all_copiers_point_to(cids, debuffed, copiers, set(mail_slots)):
                    tgt_slot = mail_slots[0]
            elif burnt_slots and float(row[sc_off + 35]) < 0.5:
                if not _all_copiers_point_to(cids, debuffed, copiers, set(burnt_slots)):
                    tgt_slot = burnt_slots[0]

        elif aid == _END_SHOP_ID and cn_info is not None:
            perkeo_slots = [idx for idx, (c, d) in enumerate(zip(cids, debuffed)) if c == _PERKEO_CID and not d]
            if perkeo_slots:
                cn_off, cn_r, cn_c = cn_info
                n_cons = int((row[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)[:, 0] > 0.5).sum())
                if n_cons > 0 and not _all_copiers_point_to(cids, debuffed, copiers, set(perkeo_slots)):
                    tgt_slot = perkeo_slots[0]

        elif aid in _PLAY_ANY_IDS:
            # Restore scoring target whenever a copier currently hits a non-scoring utility joker or nothing.
            needs_restore = False
            for ci in copiers:
                cur_t = _resolve_copy_target_idx(cids, debuffed, ci)
                if cur_t is None or cids[cur_t] in _NON_SCORING_UTILITY_CIDS:
                    needs_restore = True
                    break
            if needs_restore:
                tgt_slot = _pick_best_scoring_slot(jmat, cids, debuffed)

        if tgt_slot is None:
            continue
        new_order = _make_copy_order(nj, bp_slots, bs_slots, tgt_slot)
        if new_order is not None:
            a_np[i] = _REORDER_ID
            pk_np[i] = new_order
            swaps += 1

    return swaps


def apply_lethal_execution_guard_batch(
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    hctx_np: np.ndarray,
    a_np: np.ndarray,
    pk_np: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
) -> dict[str, int]:
    """Enforces Rust's guaranteed-lethal `play_masks` on lethal plays & prevents last-hand throws."""
    stats = {"mask_fixes": 0, "verb_fixes": 0}
    if "tactical_ctx" not in gmap or "play_preview" not in gmap or "play_masks" not in gmap or "scalars" not in gmap:
        return stats

    tc_off = gmap["tactical_ctx"][0]
    pp_off, pp_r, pp_c = gmap["play_preview"]
    pm_off, pm_r, pm_c = gmap["play_masks"]
    sc_off = gmap["scalars"][0]

    for i in range(len(a_np)):
        row = obs_np[i]
        # SelectingHand is state index 1 in scalars[:10]
        if int(np.argmax(row[sc_off : sc_off + 10])) != 1:
            continue
        if float(row[tc_off]) <= 0.5:
            continue

        pp = row[pp_off : pp_off + pp_r * pp_c].reshape(pp_r, pp_c)
        pm = row[pm_off : pm_off + pm_r * pm_c].reshape(pm_r, pm_c)
        forced = {h for h in range(24) if (((int(hctx_np[i, h]) >> 9) & 1) & ((int(hctx_np[i, h]) >> 10) & 1)) != 0}
        aid = int(a_np[i])
        # Only guard actual PLAY_* / PLAY (High Card) commits; never overwrite DISCARD, USE_CONS, SELL, or REORDER.
        if aid not in _PLAY_AID_TO_HT:
            continue

        # Never interfere when the chosen hand type (including High Card via ACT_PLAY) is already guaranteed lethal.
        chosen_ht = _PLAY_AID_TO_HT[aid]
        if pp[chosen_ht, 3] > 0.5:
            continue

        # Only override non-lethal play commits on the last hand (preserve scaling/econ plays when hands_left > 1).
        hands_left = float(row[sc_off + 13])
        if hands_left > 1.5:
            continue
        if _has_hand1_dna_sixth_conflict(row, gmap):
            continue

        best_ht = int(round(float(row[tc_off + 6]) * 12.0)) - 1
        cand_hts: list[int] = []
        if 0 <= best_ht < 12:
            cand_hts.append(best_ht)
        for ht in range(12):
            if ht != best_ht and pp[ht, 3] > 0.5:
                cand_hts.append(ht)

        for ht in cand_hts:
            if pp[ht, 3] <= 0.5:
                continue
            cand_aid = _PLAY_HAND_IDS[ht]
            if not bool(mask_np[i, cand_aid]):
                continue
            row_m = pm[ht]
            if not (row_m > 0.5).any():
                continue
            picks = [h for h in range(24) if row_m[h] > 0.5 and h not in forced]
            new_pk = np.full(5, -1, dtype=np.int32)
            for k_p, pv in enumerate(picks[:5]):
                new_pk[k_p] = pv
            a_np[i] = cand_aid
            pk_np[i] = new_pk
            stats["verb_fixes"] += 1
            break

    return stats


def apply_tactical_assist_batch(
    obs_np: np.ndarray,
    mask_np: np.ndarray,
    hctx_np: np.ndarray,
    a_np: np.ndarray,
    pk_np: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
    *,
    enable_utility_swaps: bool = True,
    enable_lethal_guard: bool = True,
) -> dict[str, int]:
    """Applies zero-peeking Phase E0 tactical assists (Blueprint swaps + lethal execution guard)."""
    out = {"utility_swaps": 0, "mask_fixes": 0, "verb_fixes": 0}
    if enable_utility_swaps:
        out["utility_swaps"] = apply_blueprint_utility_swap_batch(obs_np, mask_np, a_np, pk_np, gmap)
    if enable_lethal_guard:
        lg = apply_lethal_execution_guard_batch(obs_np, mask_np, hctx_np, a_np, pk_np, gmap)
        out["mask_fixes"] = lg["mask_fixes"]
        out["verb_fixes"] = lg["verb_fixes"]
    return out
