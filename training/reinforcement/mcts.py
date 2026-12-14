"""Pure Gumbel AlphaZero operators and Balatro macro-action selection (`mcts.py`).

Separated from environment execution loops in `search.py` so the Gumbel Top-K
Sequential Halving math, completed-Q policy improvement operator `sigma(Q)`, and
Balatro round macro-action deduplication can be unit-tested independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ..models import hand_select as HS
from ..sim.env import ACTION_INDEX, ACTIONS, IDS

_CENTER = IDS["center"]
_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_PLAY_ID = ACTION_INDEX["PLAY"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_REROLL_BOSS_ID = ACTION_INDEX["REROLL_BOSS"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]
_HIGH_PRIORITY_SHOP_IDS: frozenset[int] = frozenset(
    ACTION_INDEX[a]
    for a in ACTIONS
    if a.startswith(("BUY_", "REDEEM_", "OPEN_", "USE_CONS_", "PICK_"))
    or a in ("END_SHOP", "REROLL", "SKIP_PACK")
)
_UNORDERED_PICKS = frozenset({_PLAY_ID, _DISCARD_ID} | {
    ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_")
})

# Pre-resolved center IDs (+1 matching `obs.rs` encoding) for symbolic macro-candidate generation
_CID = {k: int(v) + 1 for k, v in _CENTER.items()}
_BP_CID = _CID.get("j_blueprint", -1)
_BS_CID = _CID.get("j_brainstorm", -1)
_BLIND_START_UTIL_CIDS = frozenset(
    _CID[k] for k in ("j_burglar", "j_cartomancer", "j_marble", "j_riff_raff") if k in _CID
)
_ENH_HIGH_CIDS = frozenset(
    _CID[k] for k in ("m_glass", "m_steel", "m_gold", "m_lucky", "m_mult", "m_bonus", "m_wild") if k in _CID
)
_M_GOLD_CID = _CID.get("m_gold", -1)
_M_STEEL_CID = _CID.get("m_steel", -1)
_M_STONE_CID = _CID.get("m_stone", -1)
_J_DNA = _CID.get("j_dna", -1)
_J_SIXTH = _CID.get("j_sixth_sense", -1)
_J_TRADING = _CID.get("j_trading", -1)
_J_MAIL = _CID.get("j_mail", -1)
_J_MIME = _CID.get("j_mime", -1)
_J_BARON = _CID.get("j_baron", -1)
_J_STM = _CID.get("j_shoot_the_moon", -1)
_J_SQUARE = _CID.get("j_square", -1)
_J_WEE = _CID.get("j_wee", -1)
_J_BUS = _CID.get("j_ride_the_bus", -1)
_J_OBELISK = _CID.get("j_obelisk", -1)
_J_PERKEO = _CID.get("j_perkeo", -1)

_SEAL_GOLD, _SEAL_RED, _SEAL_BLUE, _SEAL_PURPLE = 1, 2, 3, 4

PLAY_HAND_BY_TYPE: tuple[int, ...] = tuple(
    ACTION_INDEX[name]
    for name in (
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
_PLAY_ID_TO_HT: dict[int, int] = {aid: ht for ht, aid in enumerate(PLAY_HAND_BY_TYPE)}


@dataclass(frozen=True, slots=True)
class MacroCandidate:
    """One deduplicated root macro-action `(action, picks)` eligible for search rollouts."""

    action: int
    picks: tuple[int, ...]
    sel_spec: tuple[int, int, int, int] = (-1, 0, -1, 0)
    pick_masks: tuple[int, ...] = (0, 0, 0, 0, 0)


@torch.no_grad()
def decode_greedy_picks_batch(
    model,
    a_t: torch.Tensor,
    spec_t: torch.Tensor,
    hctx_t: torch.Tensor,
    hctx_np: np.ndarray,
    hand_h: torch.Tensor,
    glob_h: torch.Tensor,
    hand_info: tuple[torch.Tensor, ...],
    joker_h: torch.Tensor,
    *,
    obs_t: torch.Tensor | None = None,
    pick_fn=None,
    amp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decodes greedy `(picks, sel_spec, pick_masks)` for a batch of `(action_id, state)`."""
    if obs_t is not None and hasattr(model, "decode_action_picks"):
        pk_t, _, sp_t, pm_t = model.decode_action_picks(
            obs_t,
            a_t,
            spec_t,
            hctx_t,
            hctx_np,
            hand_h,
            glob_h,
            hand_info,
            joker_h,
            amp=amp,
            pick_fn=pick_fn,
            greedy=True,
            record=True,
        )
        return pk_t, sp_t, pm_t
    dev = a_t.device
    vi_t = model.sel_vmap[a_t]
    sp_raw = spec_t.gather(1, vi_t.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1)
    lo_t, hi_raw, el_t = sp_raw.unbind(1)
    hi_t = torch.where(vi_t >= 0, hi_raw, torch.full_like(hi_raw, -1))
    sp_t = torch.stack([vi_t, lo_t, hi_t, el_t], dim=1)
    tgt_t = torch.where((vi_t >= 0) & (hi_t >= 0), model.sel_ht[vi_t.clamp(min=0)], -1)
    msk = HS.HandMasker(hctx_t, tgt_t, boss=True, ctx_host=hctx_np) if bool((tgt_t >= 0).any().item()) else None
    with torch.autocast("cuda", torch.bfloat16, enabled=bool(amp and dev.type == "cuda")):
        pk_t, _, _, pm_t = (pick_fn or model.pick_cards)(
            hand_h.float(),
            glob_h.float(),
            vi_t,
            lo_t,
            hi_t,
            el_t,
            hand_info=hand_info,
            masker=msk,
            record=True,
            joker_h=joker_h.float(),
            greedy=True,
        )
    return pk_t, sp_t, pm_t


def gumbel_noise(shape: tuple[int, ...] | int, rng: np.random.Generator) -> np.ndarray:
    """Draws i.i.d. `Gumbel(0, 1)` variates safely bounded away from 0/1 singularities."""
    u = np.clip(rng.uniform(size=shape), 1e-7, 1.0 - 1e-7)
    return (-np.log(-np.log(u))).astype(np.float64)


def gumbel_top_k_indices(
    log_probs: np.ndarray,
    legal_mask: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    gumbels: np.ndarray | None = None,
    pinned_action: int | None = None,
) -> tuple[list[int], np.ndarray]:
    """Samples up to `k` distinct legal actions via Gumbel Top-K without replacement.

    Returns `(selected_action_ids, gumbel_noise_array)`.
    """
    legal = np.flatnonzero(legal_mask)
    if len(legal) == 0:
        raise ValueError("Cannot select Gumbel Top-K over empty legal_mask")
    g = gumbels if gumbels is not None else gumbel_noise(log_probs.shape[0], rng)
    scores = np.asarray(log_probs, dtype=np.float64) + g
    order = legal[np.argsort(-scores[legal], kind="stable")]
    chosen = [int(i) for i in order[: max(1, int(k))]]
    if pinned_action is not None and legal_mask[int(pinned_action)] and int(pinned_action) not in chosen:
        if len(chosen) >= max(1, int(k)):
            chosen[-1] = int(pinned_action)
        else:
            chosen.append(int(pinned_action))
    return chosen, g


def sequential_halving_stages(
    n_cands: int,
    total_sims: int,
    *,
    min_worlds: int = 2,
    max_final_worlds: int = 32,
) -> list[tuple[int, int]]:
    """Computes `[(n_active, delta_worlds), ...]` for Sequential Halving within `total_sims`.

    Returns pairs where stage `s` keeps the top `n_active` surviving candidates from
    previous stage and evaluates `delta_worlds` fresh independent worlds on each of them.
    """
    n = int(n_cands)
    if n <= 1:
        return []
    rounds = max(1, math_ceil_log2(n))
    budget = max(n * max(1, int(min_worlds)), int(total_sims))
    per_round_budget = max(1, budget // rounds)

    stages: list[tuple[int, int]] = []
    cur = n
    cum_w = 0
    min_w = max(1, int(min_worlds))
    for r in range(rounds):
        is_last = (r == rounds - 1) or (cur <= 2)
        rem_stages = 0
        if not is_last:
            c_sim = cur
            for _ in range(r + 1, rounds):
                c_sim = max(2, (c_sim + 1) // 2)
                rem_stages += 1
                if c_sim <= 2:
                    break
        w = max(min_w, per_round_budget // max(1, cur))
        # Reserve `min_w` per remaining halving round so late stages aren't starved below `min_worlds`
        max_allow = max_final_worlds - cum_w - (min_w * rem_stages)
        if w > min_w and max_allow < w:
            w = max(min_w, max_allow)
        if cum_w + w > max_final_worlds:
            w = max(1, max_final_worlds - cum_w)
        stages.append((cur, w))
        cum_w += w
        if is_last or cur <= 2 or cum_w >= max_final_worlds:
            break
        cur = max(2, (cur + 1) // 2)
    return stages


def math_ceil_log2(x: int) -> int:
    k = 0
    p = 1
    while p < x:
        p <<= 1
        k += 1
    return max(1, k)


def smooth_log_prior(
    log_prior: np.ndarray,
    legal_mask: np.ndarray,
    prior_mix: float = 0.0,
) -> np.ndarray:
    """Mixes a small uniform exploration floor into `prior` so collapsed PPO priors remain overridable."""
    mask = np.asarray(legal_mask, dtype=bool)
    lp = np.asarray(log_prior, dtype=np.float64)
    if prior_mix <= 0.0 or not mask.any():
        return lp
    mix = float(min(0.5, max(0.0, prior_mix)))
    out = np.full_like(lp, -1e9, dtype=np.float64)
    shifted = lp[mask] - np.max(lp[mask])
    ex = np.exp(shifted)
    p = ex / max(1e-12, float(ex.sum()))
    n_leg = float(mask.sum())
    p_mix = (1.0 - mix) * p + (mix / n_leg)
    out[mask] = np.log(np.maximum(1e-12, p_mix))
    return out


def sigma_transform(
    q_values: np.ndarray,
    max_visit: int,
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
) -> np.ndarray:
    """Monotonic transformation `(c_visit + max_visit) * c_scale * q` from Danihelka et al. (2022)."""
    return (float(c_visit) + float(max(0, max_visit))) * float(c_scale) * np.asarray(q_values, dtype=np.float64)


def improved_policy_from_q(
    log_prior: np.ndarray,
    legal_mask: np.ndarray,
    v_prior: float,
    cand_actions: Sequence[int],
    cand_q: Sequence[float],
    cand_visits: Sequence[int],
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    prior_mix: float = 0.0,
    q_span_floor: float = 0.0,
) -> np.ndarray:
    """Computes exact Gumbel AlphaZero improved policy `pi_improved` over all legal actions.

    Uses completed Q-values: visited actions keep their aggregate mean Q-value while
    unvisited legal actions receive the prior-weighted mixed value approximation `v_mix`.
    Optional `prior_mix` and `q_span_floor` prevent collapsed near-zero PPO priors from
    blocking genuine `P(win)` search discoveries during Cycle-1 Expert Iteration.
    """
    n_actions = log_prior.shape[0]
    mask = np.asarray(legal_mask, dtype=bool)
    lp = smooth_log_prior(log_prior, mask, prior_mix=prior_mix)
    prior_probs = np.zeros(n_actions, dtype=np.float64)
    if mask.any():
        shifted = lp[mask] - np.max(lp[mask])
        ex = np.exp(shifted)
        prior_probs[mask] = ex / max(1e-12, float(ex.sum()))

    # Aggregate best Q and max visits when multiple macro-picks share one action id
    best_q: dict[int, float] = {}
    best_n: dict[int, int] = {}
    for a, q, n in zip(cand_actions, cand_q, cand_visits):
        ai = int(a)
        if not mask[ai] or int(n) <= 0:
            continue
        qv = float(q)
        nv = int(n)
        if ai not in best_q or qv > best_q[ai]:
            best_q[ai] = qv
            best_n[ai] = nv
        elif qv == best_q[ai] and nv > best_n[ai]:
            best_n[ai] = nv

    if not best_q:
        return prior_probs.astype(np.float32)

    visited_ids = list(best_q.keys())
    pi_vis = sum(prior_probs[a] for a in visited_ids)
    total_n = sum(best_n[a] for a in visited_ids)
    max_n = max(best_n[a] for a in visited_ids)

    if pi_vis > 1e-8:
        avg_q_vis = sum(prior_probs[a] * best_q[a] for a in visited_ids) / pi_vis
    else:
        avg_q_vis = float(np.mean([best_q[a] for a in visited_ids]))

    v_mix = (float(v_prior) + float(total_n) * avg_q_vis) / (1.0 + float(total_n))
    q_comp = np.full(n_actions, v_mix, dtype=np.float64)
    for a in visited_ids:
        q_comp[a] = best_q[a]

    # Center around v_mix and optionally rescale by floored root Q span
    adv = q_comp - v_mix
    if q_span_floor > 0.0 and visited_ids:
        q_vals_vis = np.array([best_q[a] for a in visited_ids], dtype=np.float64)
        span = max(float(q_span_floor), float(q_vals_vis.max() - q_vals_vis.min()))
        adv = adv / span
    logits_imp = np.full(n_actions, -1e9, dtype=np.float64)
    logits_imp[mask] = lp[mask] + sigma_transform(adv[mask], max_n, c_visit=c_visit, c_scale=c_scale)
    logits_imp[mask] -= np.max(logits_imp[mask])
    ex_imp = np.zeros(n_actions, dtype=np.float64)
    ex_imp[mask] = np.exp(logits_imp[mask])
    z = float(ex_imp.sum())
    if z <= 0.0 or not np.isfinite(z):
        return prior_probs.astype(np.float32)
    return (ex_imp / z).astype(np.float32)


def _canonical_cand_key(aid: int, pks: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    clean = [int(p) for p in pks if int(p) >= 0]
    if aid in _UNORDERED_PICKS:
        clean.sort()
    return (int(aid), tuple(clean))


def _copy_targets_cids(joker_cids: Sequence[int]) -> set[int]:
    """Returns active non-copy joker center IDs currently copied by Blueprint / Brainstorm."""
    targets: set[int] = set()
    n = len(joker_cids)
    for start_idx, cid in enumerate(joker_cids):
        if cid not in (_BP_CID, _BS_CID):
            continue
        cur = (start_idx + 1) if cid == _BP_CID else 0
        seen = {start_idx}
        while 0 <= cur < n:
            tcid = joker_cids[cur]
            if tcid == _BP_CID:
                nxt = cur + 1
            elif tcid == _BS_CID:
                nxt = 0
            else:
                targets.add(tcid)
                break
            if nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
    return targets


def _make_copy_perm(joker_cids: Sequence[int], target_idx: int) -> tuple[int, ...] | None:
    """Builds a valid `REORDER_JOKERS` index tuple so Blueprint / Brainstorm copies `target_idx`."""
    n = len(joker_cids)
    k = min(n, 5)
    if k < 2 or target_idx < 0 or target_idx >= n:
        return None
    bp_idxs = [j for j, c in enumerate(joker_cids) if c == _BP_CID]
    bs_idxs = [j for j, c in enumerate(joker_cids) if c == _BS_CID]
    if bp_idxs:
        front = [bp_idxs[0], target_idx]
    elif bs_idxs:
        front = [target_idx]
    else:
        return None
    used = set(front)
    rest = front + [j for j in range(n) if j not in used]
    perm = tuple(rest[:k])
    if perm == tuple(range(k)):
        return None
    return perm


def _extract_joker_info(
    obs_row: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
) -> tuple[list[int], list[bool], bool]:
    """Returns `(joker_cids_by_slot, joker_active_mask, any_face_down)` from an obs vector."""
    jk_off, jk_r, jk_c = gmap["jokers"]
    jmat = obs_row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
    cids: list[int] = []
    active: list[bool] = []
    hidden = False
    for j in range(jk_r):
        if jmat[j, 0] > 0.5:
            is_fd = jmat[j, 7] > 0.5
            if is_fd:
                hidden = True
            cid = int(round(float(jmat[j, 1])))
            cids.append(cid)
            active.append(not is_fd and jmat[j, 6] < 0.5)
    return cids, active, hidden


def _card_hold_value(row: np.ndarray, has_baron: bool, has_stm: bool, has_wee: bool) -> float:
    """Heuristic retention value for keeping a card in hand rather than spending/destroying it."""
    if row[7] > 0.5 or row[6] > 0.5:
        return 0.0
    cid = int(round(float(row[1])))
    rank = int(round(float(row[2])))
    edit = int(round(float(row[4])))
    seal = int(round(float(row[5])))
    val = 0.0
    if seal == _SEAL_BLUE or cid == _M_GOLD_CID:
        val += 10.0
    if cid == _M_STEEL_CID or (has_baron and rank == 13):
        val += 6.0
    if has_stm and rank == 12:
        val += 3.5
    if seal == _SEAL_RED:
        val += 4.0
    if seal == _SEAL_PURPLE:
        val += 3.0
    if seal == _SEAL_GOLD:
        val += 3.0
    if edit > 0:
        val += 4.0 if edit == 4 else 2.5
    if cid in _ENH_HIGH_CIDS and cid not in (_M_GOLD_CID, _M_STEEL_CID):
        val += 2.0
    if has_wee and rank == 2 and cid != _M_STONE_CID:
        val += 3.0
    return val


def _utility_reorder_perms(
    obs_row: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
) -> list[tuple[int, ...]]:
    """Proposes targeted `REORDER_JOKERS` copy permutations when high-EV utility synergies apply."""
    if "scalars" not in gmap or "jokers" not in gmap or "hand" not in gmap or "consumables" not in gmap:
        return []
    joker_cids, joker_active, hidden = _extract_joker_info(obs_row, gmap)
    if hidden or len(joker_cids) < 2:
        return []
    if _BP_CID not in joker_cids and _BS_CID not in joker_cids:
        return []

    sc_off = gmap["scalars"][0]
    sc = obs_row[sc_off : sc_off + 48]
    st_idx = int(np.argmax(sc[:10]))
    copied = _copy_targets_cids(joker_cids)
    desired_cids: list[int] = []
    currently_copying_util = False

    if st_idx == 0:  # BlindSelect
        for ucid in _BLIND_START_UTIL_CIDS:
            if any(c == ucid and act for c, act in zip(joker_cids, joker_active)):
                if ucid in copied:
                    currently_copying_util = True
                else:
                    desired_cids.append(ucid)
    elif st_idx == 3:  # Shop
        cn_off, cn_r, cn_c = gmap["consumables"]
        cmat = obs_row[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)
        n_cons = int((cmat[:, 0] > 0.5).sum())
        if n_cons > 0 and any(c == _J_PERKEO and act for c, act in zip(joker_cids, joker_active)):
            if _J_PERKEO in copied:
                currently_copying_util = True
            else:
                desired_cids.append(_J_PERKEO)
    elif st_idx == 1:  # SelectingHand
        hands_played = int(round(float(sc[34])))
        discards_left = int(round(float(sc[14])))
        hd_off, hd_r, hd_c = gmap["hand"]
        hmat = obs_row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
        active_cids = {c for c, act in zip(joker_cids, joker_active) if act}
        combat_utils = {_J_DNA, _J_SIXTH, _J_MAIL, _J_MIME}
        if any(c in copied for c in combat_utils):
            currently_copying_util = True

        if _J_DNA in active_cids and hands_played == 0 and _J_DNA not in copied:
            desired_cids.append(_J_DNA)
        if _J_SIXTH in active_cids and hands_played == 0 and _J_SIXTH not in copied:
            has_six = any(
                hmat[h, 0] > 0.5
                and hmat[h, 6] < 0.5
                and hmat[h, 7] < 0.5
                and int(round(float(hmat[h, 1]))) != _M_STONE_CID
                and int(round(float(hmat[h, 2]))) == 6
                for h in range(hd_r)
            )
            if has_six:
                desired_cids.append(_J_SIXTH)
        if _J_MAIL in active_cids and discards_left > 0 and _J_MAIL not in copied:
            has_mail = any(
                hmat[h, 0] > 0.5 and hmat[h, 6] < 0.5 and hmat[h, 7] < 0.5 and hmat[h, 36] > 0.5
                for h in range(hd_r)
            )
            if has_mail:
                desired_cids.append(_J_MAIL)
        if _J_MIME in active_cids and _J_MIME not in copied:
            has_baron = _J_BARON in active_cids
            has_stm = _J_STM in active_cids
            has_hold = any(
                hmat[h, 0] > 0.5
                and hmat[h, 6] < 0.5
                and hmat[h, 7] < 0.5
                and (
                    int(round(float(hmat[h, 1]))) in (_M_GOLD_CID, _M_STEEL_CID)
                    or int(round(float(hmat[h, 5]))) == _SEAL_BLUE
                    or (has_baron and int(round(float(hmat[h, 2]))) == 13)
                    or (has_stm and int(round(float(hmat[h, 2]))) == 12)
                )
                for h in range(hd_r)
            )
            if has_hold:
                desired_cids.append(_J_MIME)

    # Also propose a non-utility target or rightmost-Blueprint un-copy when currently copying a utility joker
    if currently_copying_util:
        excl = _BLIND_START_UTIL_CIDS | {_BP_CID, _BS_CID, _J_DNA, _J_SIXTH, _J_MAIL, _J_MIME, _J_PERKEO}
        for c, act in zip(joker_cids, joker_active):
            if act and c not in excl and c not in desired_cids:
                desired_cids.append(c)

    perms: list[tuple[int, ...]] = []
    for target_cid in desired_cids:
        t_idx = next(
            (idx for idx, (c, act) in enumerate(zip(joker_cids, joker_active)) if c == target_cid and act),
            -1,
        )
        perm = _make_copy_perm(joker_cids, t_idx)
        if perm is not None and perm not in perms:
            perms.append(perm)
    if currently_copying_util and _BP_CID in joker_cids and _BS_CID not in joker_cids:
        k_lim = min(5, len(joker_cids))
        non_bp = [j for j, c in enumerate(joker_cids) if c != _BP_CID]
        bp_idxs = [j for j, c in enumerate(joker_cids) if c == _BP_CID]
        uncopy_perm = tuple((non_bp + bp_idxs)[:k_lim])
        if uncopy_perm != tuple(range(k_lim)) and uncopy_perm not in perms:
            perms.append(uncopy_perm)
    return perms


def has_utility_reorder_opp(obs_row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> bool:
    """Fast check for whether an active Blueprint/Brainstorm utility reorder exists in `obs_row`."""
    return bool(_utility_reorder_perms(obs_row, gmap))


def should_hold_risk_gate(
    obs_row: np.ndarray,
    greedy_action: int,
    greedy_picks: Sequence[int],
    gmap: dict[str, tuple[int, int, int]],
) -> bool:
    """True when greedy combat play risks wasting a utility/seal/scaling opp MCTS must check."""
    if greedy_action == _REORDER_ID:
        return True
    if has_utility_reorder_opp(obs_row, gmap):
        return True
    if "scalars" not in gmap or "jokers" not in gmap or "hand" not in gmap:
        return False
    sc = obs_row[gmap["scalars"][0] : gmap["scalars"][0] + 48]
    jcids, jact, _ = _extract_joker_info(obs_row, gmap)
    active = {c for c, a in zip(jcids, jact) if a}
    hands_played = int(round(float(sc[34])))
    discards_used = int(round(float(sc[35])))
    discards_left = int(round(float(sc[14])))
    n_p = len(greedy_picks)
    if _J_DNA in active and hands_played == 0 and n_p != 1:
        return True
    if _J_SIXTH in active and hands_played == 0 and n_p != 1:
        return True
    if _J_TRADING in active and discards_used == 0 and discards_left > 0:
        return True
    if _J_SQUARE in active and n_p != 4:
        return True

    hd_off, hd_r, hd_c = gmap["hand"]
    hmat = obs_row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
    for h in greedy_picks:
        if 0 <= h < hd_r and hmat[h, 0] > 0.5 and hmat[h, 7] < 0.5 and hmat[h, 6] < 0.5:
            if int(round(float(hmat[h, 5]))) == _SEAL_BLUE or int(round(float(hmat[h, 1]))) == _M_GOLD_CID:
                return True
    return False


def _combat_symbolic_proposals(
    obs_row: np.ndarray,
    m_orig: np.ndarray,
    spec_row: np.ndarray,
    sel_vmap_np: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
    tc_row: np.ndarray | None,
    pm_rows: np.ndarray | None = None,
) -> list[tuple[int, tuple[int, ...]]]:
    """Generates clean, game-state-aware combat `(action, picks)` covering pointer blind spots."""
    if "scalars" not in gmap or "hand" not in gmap or "jokers" not in gmap:
        return []
    sc = obs_row[gmap["scalars"][0] : gmap["scalars"][0] + 48]
    if sc[1] < 0.5:
        return []

    hd_off, hd_r, hd_c = gmap["hand"]
    hmat = obs_row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
    present_idx = [h for h in range(hd_r) if hmat[h, 0] > 0.5]
    if not present_idx:
        return []
    forced_set = {h for h in present_idx if hmat[h, 30] > 0.5}
    unforced = [h for h in present_idx if h not in forced_set]
    n_forced = len(forced_set)

    joker_cids, joker_active, _ = _extract_joker_info(obs_row, gmap)
    active_cids = {c for c, act in zip(joker_cids, joker_active) if act}
    has_baron = _J_BARON in active_cids
    has_stm = _J_STM in active_cids
    has_wee = _J_WEE in active_cids

    hands_played = int(round(float(sc[34])))
    discards_used = int(round(float(sc[35])))
    discards_left = int(round(float(sc[14])))
    most_played_ht = int(round(float(sc[42])))

    proposals: list[tuple[int, tuple[int, ...]]] = []

    def spec_bounds(aid: int) -> tuple[int, int]:
        vi = int(sel_vmap_np[aid]) if aid < len(sel_vmap_np) else -1
        if vi < 0:
            return (0, -1)
        return (int(spec_row[vi, 0]), min(5, int(spec_row[vi, 1])))

    # 1. Exact Rust tactical oracle `best.mask` + per-HandType `play_masks`
    tc_picks: tuple[int, ...] = ()
    best_ht = -1
    if tc_row is not None:
        tc_picks = tuple(h for h in unforced if h < 24 and tc_row[8 + h] > 0.5)
        best_ht = int(round(float(tc_row[6]) * 12.0)) - 1
        if 0 <= best_ht < len(PLAY_HAND_BY_TYPE):
            aid_best = PLAY_HAND_BY_TYPE[best_ht]
            if m_orig[aid_best]:
                proposals.append((aid_best, tc_picks))
            elif m_orig[_PLAY_ID]:
                proposals.append((_PLAY_ID, tc_picks))
    if pm_rows is not None:
        for ht_idx, aid_ht in enumerate(PLAY_HAND_BY_TYPE):
            if aid_ht < len(m_orig) and m_orig[aid_ht] and pm_rows[ht_idx].any():
                proposals.append((aid_ht, tuple(h for h in unforced if h < 24 and pm_rows[ht_idx, h] > 0.5)))

    # Helpers for PLAY & DISCARD bounds
    lo_play, hi_play = spec_bounds(_PLAY_ID) if m_orig[_PLAY_ID] else (0, -1)
    lo_disc, hi_disc = spec_bounds(_DISCARD_ID) if (_DISCARD_ID < len(m_orig) and m_orig[_DISCARD_ID]) else (0, -1)
    hold_scores = {h: _card_hold_value(hmat[h], has_baron, has_stm, has_wee) for h in unforced}

    # 2. DNA on Hand 1: 1-card play of best enhancement/seal/rank card
    if _J_DNA in active_cids and hands_played == 0 and n_forced <= 1 and hi_play >= 0:
        need_p = 1 - n_forced
        if lo_play <= need_p <= hi_play:
            if need_p == 0:
                proposals.append((_PLAY_ID, ()))
            else:
                def dna_score(h: int) -> float:
                    r = hmat[h]
                    if r[7] > 0.5:
                        return -10.0
                    cid = int(round(float(r[1])))
                    rank = int(round(float(r[2])))
                    edit = int(round(float(r[4])))
                    seal = int(round(float(r[5])))
                    return (
                        (8.0 if seal > 0 else 0.0)
                        + (6.0 if edit > 0 else 0.0)
                        + (5.0 if cid in _ENH_HIGH_CIDS else 0.0)
                        + (2.0 if (has_wee and rank == 2) or (has_baron and rank == 13) else 0.0)
                        + (rank / 14.0 if cid != _M_STONE_CID else -0.5)
                    )

                ranked_dna = sorted(unforced, key=dna_score, reverse=True)
                if ranked_dna:
                    proposals.append((_PLAY_ID, (ranked_dna[0],)))
                    if len(ranked_dna) > 1 and dna_score(ranked_dna[1]) >= 4.0:
                        proposals.append((_PLAY_ID, (ranked_dna[1],)))

    # 3. Sixth Sense on Hand 1: solo un-debuffed 6
    if _J_SIXTH in active_cids and hands_played == 0 and n_forced == 0 and lo_play <= 1 <= hi_play:
        sixes = [
            h for h in unforced
            if hmat[h, 6] < 0.5
            and hmat[h, 7] < 0.5
            and int(round(float(hmat[h, 1]))) != _M_STONE_CID
            and int(round(float(hmat[h, 2]))) == 6
        ]
        if sixes:
            sixes.sort(key=lambda h: hold_scores[h])
            proposals.append((_PLAY_ID, (sixes[0],)))

    # 4. Trading Card on Discard 1: exact 1-card discard of weakest disposable card
    if _J_TRADING in active_cids and discards_used == 0 and discards_left > 0 and n_forced <= 1 and hi_disc >= 0:
        need_d = 1 - n_forced
        if lo_disc <= need_d <= hi_disc:
            if need_d == 0:
                proposals.append((_DISCARD_ID, ()))
            elif unforced:
                weak_sorted = sorted(
                    unforced,
                    key=lambda h: (0.0 if hmat[h, 7] > 0.5 else hold_scores[h], hmat[h, 2] if hmat[h, 7] < 0.5 else 0.0),
                )
                proposals.append((_DISCARD_ID, (weak_sorted[0],)))

    # 5. Square Joker: exact 4-card play (+4 Chips scaling)
    if _J_SQUARE in active_cids and n_forced <= 4 and hi_play >= 0:
        need_sq = 4 - n_forced
        if lo_play <= need_sq <= hi_play and len(unforced) >= need_sq:
            base = [h for h in tc_picks] if len(tc_picks) <= need_sq else []
            if len(base) < need_sq:
                if not base:
                    # Top highest-rank cards (excluding high-value holds when fillers needed)
                    base = sorted(
                        unforced,
                        key=lambda h: (
                            0.0 if hmat[h, 7] > 0.5 else float(hmat[h, 2]),
                            -hold_scores[h],
                        ),
                        reverse=True,
                    )[:need_sq]
                else:
                    fillers = [h for h in sorted(unforced, key=lambda h: hold_scores[h]) if h not in base]
                    base = (base + fillers)[:need_sq]
            if len(base) == need_sq:
                proposals.append((_PLAY_ID, tuple(base)))

    # 6. Wee Joker: play un-debuffed 2s
    if has_wee and hi_play >= 1:
        twos = [
            h for h in unforced
            if hmat[h, 6] < 0.5
            and hmat[h, 7] < 0.5
            and int(round(float(hmat[h, 1]))) != _M_STONE_CID
            and int(round(float(hmat[h, 2]))) == 2
        ]
        if twos and not all(t in tc_picks for t in twos):
            chosen_twos = twos[:hi_play]
            if len(chosen_twos) < lo_play:
                fillers = [h for h in sorted(unforced, key=lambda h: hold_scores[h]) if h not in chosen_twos]
                chosen_twos.extend(fillers[: lo_play - len(chosen_twos)])
            if lo_play <= len(chosen_twos) <= hi_play:
                proposals.append((_PLAY_ID, tuple(chosen_twos)))

    # 7. Smart Discard: hit Purple Seals & Mail-In Rebate while protecting Blue/Gold/Steel/Baron
    if discards_left > 0 and hi_disc >= 1 and unforced:
        purp = [
            h for h in unforced
            if hmat[h, 6] < 0.5 and hmat[h, 7] < 0.5 and int(round(float(hmat[h, 5]))) == _SEAL_PURPLE
        ]
        mail = (
            [h for h in unforced if hmat[h, 6] < 0.5 and hmat[h, 7] < 0.5 and hmat[h, 36] > 0.5 and h not in purp]
            if _J_MAIL in active_cids
            else []
        )
        priority_disc = purp + mail
        if priority_disc:
            junk = [
                h for h in sorted(unforced, key=lambda h: hold_scores[h])
                if h not in priority_disc and hold_scores[h] < 3.0
            ]
            disc_list = (priority_disc + junk)[:hi_disc]
            if lo_disc <= len(disc_list) <= hi_disc:
                proposals.append((_DISCARD_ID, tuple(disc_list)))

    # 8. Ride the Bus: non-face save if best play contains face card
    if _J_BUS in active_cids and hi_play >= 1 and tc_picks and any(hmat[h, 24] > 0.5 for h in tc_picks):
        non_faces = [
            h for h in unforced
            if hmat[h, 7] < 0.5 and hmat[h, 24] < 0.5
        ]
        if len(non_faces) >= max(1, lo_play):
            non_faces.sort(key=lambda h: (hmat[h, 2], -hold_scores[h]), reverse=True)
            nf_picks = tuple(non_faces[: min(hi_play, len(non_faces))])
            proposals.append((_PLAY_ID, nf_picks))

    return proposals


@torch.no_grad()
def _validate_and_pack_symbolic(
    model,
    spec_t: torch.Tensor,
    hctx_t: torch.Tensor,
    hctx_np: np.ndarray,
    items: Sequence[tuple[int, int, tuple[int, ...]]],
) -> list[tuple[int, MacroCandidate]]:
    """Validates injected `(gi, action, picks)` against exact `HandMasker` rules and packs `pick_masks`."""
    if not items:
        return []
    dev = spec_t.device
    spec_np = spec_t.long().cpu().numpy()
    sel_vmap_np = model.sel_vmap.cpu().numpy()
    sel_ht_np = model.sel_ht.cpu().numpy()

    out: list[tuple[int, MacroCandidate]] = []
    need_mask: list[tuple[int, int, tuple[int, ...], int, int, int, int, int]] = []

    for gi, aid, picks in items:
        vi = int(sel_vmap_np[aid]) if aid < len(sel_vmap_np) else -1
        if vi < 0:
            out.append((gi, MacroCandidate(action=aid, picks=(), sel_spec=(-1, 0, -1, 0), pick_masks=(0, 0, 0, 0, 0))))
            continue
        lo = int(spec_np[gi, vi, 0])
        hi = int(spec_np[gi, vi, 1])
        elig_raw = int(spec_np[gi, vi, 2])
        if hi < 0:
            out.append((gi, MacroCandidate(action=aid, picks=(), sel_spec=(vi, lo, hi, elig_raw), pick_masks=(0, 0, 0, 0, 0))))
            continue
        if not (lo <= len(picks) <= min(5, hi)) or len(set(picks)) != len(picks):
            continue
        if any(p < 0 or p >= HS.MAX_HAND for p in picks):
            continue
        tgt = int(sel_ht_np[vi]) if hi >= 0 else -1
        need_mask.append((gi, aid, tuple(int(p) for p in picks), vi, lo, hi, elig_raw, tgt))

    if not need_mask:
        return out

    gi_arr = np.array([x[0] for x in need_mask], dtype=np.int64)
    gi_t = torch.from_numpy(gi_arr).to(dev)
    tgt_t = torch.tensor([x[7] for x in need_mask], device=dev, dtype=torch.long)
    lo_t = torch.tensor([x[4] for x in need_mask], device=dev, dtype=torch.long)
    hi_t = torch.tensor([x[5] for x in need_mask], device=dev, dtype=torch.long)
    el_t = torch.tensor([x[6] for x in need_mask], device=dev, dtype=torch.long)

    msk = HS.HandMasker(hctx_t.index_select(0, gi_t), tgt_t, boss=True, ctx_host=hctx_np[gi_arr])
    bsz_k = len(need_mask)
    c_shifts = torch.arange(HS.MAX_HAND, device=dev, dtype=torch.long)
    ok = ((el_t[:, None] >> c_shifts[None, :]) & 1).bool()
    chosen = torch.zeros(bsz_k, HS.MAX_HAND, dtype=torch.bool, device=dev)
    count = torch.zeros(bsz_k, dtype=torch.long, device=dev)
    done = torch.zeros(bsz_k, dtype=torch.bool, device=dev)
    valid = torch.ones(bsz_k, dtype=torch.bool, device=dev)

    pk_steps = torch.full((bsz_k, 5), HS.MAX_HAND, device=dev, dtype=torch.long)
    for row_i, item in enumerate(need_mask):
        for s_k, pv in enumerate(item[2]):
            pk_steps[row_i, s_k] = pv

    rec: list[torch.Tensor] = []
    for k in range(5):
        allow = torch.cat([ok & ~chosen & (count < hi_t)[:, None], (count >= lo_t)[:, None]], dim=1)
        if msk.active.any():
            c_ok, s_ok = msk.card_stop(chosen)
            allow = torch.where(msk.active[:, None], torch.cat([c_ok, s_ok[:, None]], dim=1), allow)
        allow[:, HS.MAX_HAND] |= done | ~allow[:, : HS.MAX_HAND].any(1)
        rec.append(HS.pack_allow(allow))

        c_k = pk_steps[:, k]
        valid &= allow.gather(1, c_k[:, None]).squeeze(1)
        is_card = c_k < HS.MAX_HAND
        cc = c_k.clamp(max=HS.MAX_HAND - 1)
        chosen = chosen | (torch.nn.functional.one_hot(cc, HS.MAX_HAND).bool() & is_card[:, None])
        count = count + is_card.long()
        done = done | ~is_card

    pm_mat = torch.stack(rec, dim=1).cpu().tolist()
    valid_list = valid.cpu().tolist()
    for is_ok, item, pm_row in zip(valid_list, need_mask, pm_mat):
        if is_ok:
            gi, aid, picks, vi, lo, hi, elig_raw, _ = item
            out.append(
                (
                    gi,
                    MacroCandidate(
                        action=int(aid),
                        picks=picks,
                        sel_spec=(vi, lo, hi, elig_raw),
                        pick_masks=tuple(int(v) for v in pm_row),
                    ),
                )
            )
    return out


@torch.no_grad()
def build_macro_candidates_batch(
    model,
    obs_t: torch.Tensor,
    mask_t: torch.Tensor,
    spec_t: torch.Tensor,
    hctx_t: torch.Tensor,
    hctx_np: np.ndarray,
    log_probs: torch.Tensor,
    hand_h: torch.Tensor,
    glob_h: torch.Tensor,
    hand_info: tuple[torch.Tensor, ...],
    joker_h: torch.Tensor,
    *,
    is_combat: Sequence[bool],
    top_m: int = 16,
    samples_per_state: int = 6,
    rng: np.random.Generator,
    gmap: dict[str, tuple[int, int, int]] | None = None,
    extra_proposals: Sequence[Sequence[tuple[int, tuple[int, ...]]]] | None = None,
    amp: bool = False,
    pick_fn=None,
    use_gumbel_noise: bool = True,
) -> tuple[list[list[MacroCandidate]], list[np.ndarray]]:
    """Builds deduplicated macro-action candidates `(action, picks)` for a batch of games.

    Combines greedy policy (slot 0), exact validated symbolic tactical/utility macro-lines
    (`best.mask`, 1-card `DNA`/`Sixth Sense`/`Trading Card`, 4-card `Square`, `Wee`, smart
    `Purple Seal`+`Mail` discards, `Bus` saves, and `Blueprint`/`Brainstorm` utility copy
    permutations), uncrowded Shop/BlindSelect actions, and stochastic policy pick samples.
    """
    bsz = obs_t.shape[0]
    dev = obs_t.device
    lp_np = log_probs.float().cpu().numpy()
    mask_np = mask_t.bool().cpu().numpy()
    obs_np = obs_t.float().cpu().numpy()
    spec_np = spec_t.long().cpu().numpy()
    sel_vmap_np = model.sel_vmap.cpu().numpy()

    tc_arr: np.ndarray | None = None
    pp_arr: np.ndarray | None = None
    pm_arr: np.ndarray | None = None
    if gmap is not None and "tactical_ctx" in gmap and "play_preview" in gmap:
        p_off, p_r, p_c = gmap["play_preview"]
        t_off, t_r, t_c = gmap["tactical_ctx"]
        pp_arr = obs_np[:, p_off : p_off + p_r * p_c].reshape(bsz, p_r, p_c)
        tc_arr = obs_np[:, t_off : t_off + t_r * t_c].reshape(bsz, t_c)
    if gmap is not None and "play_masks" in gmap:
        m_off, m_r, m_c = gmap["play_masks"]
        pm_arr = obs_np[:, m_off : m_off + m_r * m_c].reshape(bsz, m_r, m_c)

    selected_acts_batch: list[list[int]] = []
    gumbels_batch: list[np.ndarray] = []
    sym_raw: list[tuple[int, int, tuple[int, ...]]] = []

    for i in range(bsz):
        m_i = mask_np[i]
        greedy_a = int(np.argmax(np.where(m_i, lp_np[i], -1e9)))

        if extra_proposals is not None and i < len(extra_proposals):
            for aid_e, pks_e in extra_proposals[i]:
                if 0 <= int(aid_e) < m_i.shape[0] and m_i[int(aid_e)]:
                    sym_raw.append((i, int(aid_e), tuple(int(p) for p in pks_e)))

        util_perms = _utility_reorder_perms(obs_np[i], gmap) if (gmap is not None and m_i[_REORDER_ID]) else []
        for perm in util_perms:
            sym_raw.append((i, _REORDER_ID, perm))

        # Collect priority actions that must not be crowded out in combat or shop
        forced_acts: list[int] = [greedy_a]
        if is_combat[i]:
            if pp_arr is not None:
                for ht_idx, aid in enumerate(PLAY_HAND_BY_TYPE):
                    if aid < m_i.shape[0] and m_i[aid] and pp_arr[i, ht_idx, 0] > 0.5:
                        if pp_arr[i, ht_idx, 3] > 0.5 or pp_arr[i, ht_idx, 4] > 0.5:
                            forced_acts.append(aid)
                # Propose highest scoring non-reset hand verb when Obelisk risks reset
                if gmap is not None and "jokers" in gmap and "scalars" in gmap:
                    jcids, jact, _ = _extract_joker_info(obs_np[i], gmap)
                    if any(c == _J_OBELISK and act for c, act in zip(jcids, jact)):
                        most_ht = int(round(float(obs_np[i, gmap["scalars"][0] + 42])))
                        best_non_reset = max(
                            (
                                (float(pp_arr[i, ht, 1]), PLAY_HAND_BY_TYPE[ht])
                                for ht in range(len(PLAY_HAND_BY_TYPE))
                                if ht != most_ht
                                and PLAY_HAND_BY_TYPE[ht] < m_i.shape[0]
                                and m_i[PLAY_HAND_BY_TYPE[ht]]
                                and pp_arr[i, ht, 0] > 0.5
                            ),
                            default=None,
                        )
                        if best_non_reset is not None:
                            forced_acts.append(best_non_reset[1])
            if gmap is not None:
                tc_row = tc_arr[i] if tc_arr is not None else None
                pm_rows_i = pm_arr[i] if pm_arr is not None else None
                for aid_s, pks_s in _combat_symbolic_proposals(
                    obs_np[i], m_i, spec_np[i], sel_vmap_np, gmap, tc_row, pm_rows_i
                ):
                    sym_raw.append((i, aid_s, pks_s))
        else:
            # In BlindSelect / Shop / Pack, shield STOP/exit, SELECT/SKIP, REROLL & active Shop actions from crowding
            for aid in (_END_SHOP_ID, _SKIP_PACK_ID, _SELECT_BLIND_ID, _SKIP_BLIND_ID, _REROLL_BOSS_ID, _REROLL_ID):
                if aid < m_i.shape[0] and m_i[aid]:
                    forced_acts.append(aid)
            if util_perms and m_i[_REORDER_ID]:
                forced_acts.append(_REORDER_ID)
            for aid in _HIGH_PRIORITY_SHOP_IDS:
                if aid < m_i.shape[0] and m_i[aid]:
                    forced_acts.append(aid)

        sel_ids, g = gumbel_top_k_indices(
            lp_np[i],
            m_i,
            k=max(1, int(top_m)),
            rng=rng,
            gumbels=None if use_gumbel_noise else np.zeros(lp_np.shape[1], dtype=np.float64),
            pinned_action=greedy_a,
        )
        merged: list[int] = []
        for aid in forced_acts:
            if m_i[aid] and aid not in merged:
                merged.append(aid)
        for aid in sel_ids:
            if m_i[aid] and aid not in merged:
                merged.append(aid)
        selected_acts_batch.append(merged[: max(1, int(top_m))])
        gumbels_batch.append(g)

    # Batch-decode greedy card picks for selected action verbs, keeping slot 0 strictly for `greedy_a`
    greedy_only_gi = list(range(bsz))
    greedy_only_a = [acts[0] for acts in selected_acts_batch]
    rest_gi: list[int] = []
    rest_a: list[int] = []
    for i, acts in enumerate(selected_acts_batch):
        for a in acts[1:]:
            rest_gi.append(i)
            rest_a.append(a)

    all_gi = greedy_only_gi + rest_gi
    all_a = greedy_only_a + rest_a
    cands_out: list[list[MacroCandidate]] = [[] for _ in range(bsz)]
    seen_out: list[set[tuple[int, tuple[int, ...]]]] = [set() for _ in range(bsz)]

    has_rust_gate = getattr(model, "rust_mask", None) is not None and pm_arr is not None
    forced_masks = [
        {h for h in range(24) if ((int(hctx_np[gi, h]) >> 9) & 1) != 0}
        for gi in range(bsz)
    ]

    def _tag_rust_mask(gi: int, cand: MacroCandidate) -> MacroCandidate:
        if not has_rust_gate or pm_arr is None or not is_combat[gi]:
            return cand
        ht_idx = _PLAY_ID_TO_HT.get(cand.action, -1)
        if ht_idx < 0:
            return cand
        row = pm_arr[gi, ht_idx]
        if not row.any():
            return cand
        rust_pks = tuple(h for h in range(24) if row[h] > 0.5 and h not in forced_masks[gi])
        if tuple(sorted(cand.picks)) == rust_pks and (int(cand.pick_masks[0]) & HS.RUST_MASK_BIT) == 0:
            return MacroCandidate(
                action=cand.action,
                picks=cand.picks,
                sel_spec=cand.sel_spec,
                pick_masks=(int(cand.pick_masks[0]) | HS.RUST_MASK_BIT, *cand.pick_masks[1:]),
            )
        return cand

    def add_macro(gi: int, cand: MacroCandidate) -> None:
        if len(cands_out[gi]) >= int(top_m):
            return
        key = _canonical_cand_key(cand.action, cand.picks)
        if key not in seen_out[gi]:
            seen_out[gi].add(key)
            cands_out[gi].append(_tag_rust_mask(gi, cand))

    decoded_by_game: list[list[MacroCandidate]] = [[] for _ in range(bsz)]
    if all_gi:
        gi_t = torch.tensor(all_gi, device=dev, dtype=torch.long)
        a_t = torch.tensor(all_a, device=dev, dtype=torch.long)
        pk_t, sp_t, pm_t = decode_greedy_picks_batch(
            model,
            a_t,
            spec_t.index_select(0, gi_t),
            hctx_t.index_select(0, gi_t),
            hctx_np[np.asarray(all_gi, dtype=np.int64)],
            hand_h.index_select(0, gi_t),
            glob_h.index_select(0, gi_t),
            tuple(t.index_select(0, gi_t) for t in hand_info),
            joker_h.index_select(0, gi_t),
            obs_t=obs_t.index_select(0, gi_t),
            pick_fn=pick_fn,
            amp=amp,
        )
        pk_l, sp_l, pm_l = pk_t.tolist(), sp_t.tolist(), pm_t.tolist()
        # First `bsz` entries correspond 1:1 to `greedy_a`
        for gi in range(bsz):
            add_macro(
                gi,
                MacroCandidate(
                    action=int(all_a[gi]),
                    picks=tuple(int(p) for p in pk_l[gi] if int(p) >= 0),
                    sel_spec=tuple(int(v) for v in sp_l[gi]),  # type: ignore[arg-type]
                    pick_masks=tuple(int(v) for v in pm_l[gi]),
                ),
            )
        for pos in range(bsz, len(all_gi)):
            gi = all_gi[pos]
            decoded_by_game[gi].append(
                MacroCandidate(
                    action=int(all_a[pos]),
                    picks=tuple(int(p) for p in pk_l[pos] if int(p) >= 0),
                    sel_spec=tuple(int(v) for v in sp_l[pos]),  # type: ignore[arg-type]
                    pick_masks=tuple(int(v) for v in pm_l[pos]),
                )
            )

    # Validate & insert symbolic macro-candidates right after slot 0 so they are never crowded out
    if sym_raw:
        packed_sym = _validate_and_pack_symbolic(model, spec_t, hctx_t, hctx_np, sym_raw)
        for gi, cand in packed_sym:
            add_macro(gi, cand)

    # Fill remaining candidate slots from other decoded legal action verbs
    for gi in range(bsz):
        for cand in decoded_by_game[gi]:
            if len(cands_out[gi]) >= int(top_m):
                break
            add_macro(gi, cand)

    # Fill any leftover candidate slots with stochastic sample picks (distinct discard/consumable/pick/reorder lines)
    if samples_per_state > 0:
        ns = int(samples_per_state)
        s_gi = [i for i in range(bsz) for _ in range(ns)]
        gi_s = torch.tensor(s_gi, device=dev, dtype=torch.long)
        x_s = obs_t.index_select(0, gi_s)
        mask_s = mask_t.index_select(0, gi_s)
        a_s, _, _, pk_s, sp_s, pm_s = model.act(
            x_s,
            mask_s,
            spec_t.index_select(0, gi_s),
            hctx_t.index_select(0, gi_s),
            hctx_np[np.asarray(s_gi, dtype=np.int64)],
            amp=bool(amp and dev.type == "cuda"),
            pick_fn=pick_fn or model.pick_cards,
            greedy=False,
        )
        for gi, aid, pk_r, sp_r, pm_r in zip(s_gi, a_s.tolist(), pk_s.tolist(), sp_s.tolist(), pm_s.tolist()):
            add_macro(
                gi,
                MacroCandidate(
                    action=int(aid),
                    picks=tuple(int(p) for p in pk_r if int(p) >= 0),
                    sel_spec=tuple(int(v) for v in sp_r),  # type: ignore[arg-type]
                    pick_masks=tuple(int(v) for v in pm_r),
                ),
            )

    return cands_out, gumbels_batch
