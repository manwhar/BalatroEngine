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
from ..sim.env import ACTION_INDEX, ACTIONS

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_UNORDERED_PICKS = frozenset({ACTION_INDEX["PLAY"], _DISCARD_ID} | {
    ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_")
})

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
    amp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decodes greedy `(picks, sel_spec, pick_masks)` for a batch of `(action_id, state)`."""
    dev = a_t.device
    vi_t = model.sel_vmap[a_t]
    sp_raw = spec_t.gather(1, vi_t.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1)
    lo_t, hi_raw, el_t = sp_raw.unbind(1)
    hi_t = torch.where(vi_t >= 0, hi_raw, torch.full_like(hi_raw, -1))
    sp_t = torch.stack([vi_t, lo_t, hi_t, el_t], dim=1)
    tgt_t = torch.where((vi_t >= 0) & (hi_t >= 0), model.sel_ht[vi_t.clamp(min=0)], -1)
    msk = HS.HandMasker(hctx_t, tgt_t, boss=True, ctx_host=hctx_np)
    with torch.autocast("cuda", torch.bfloat16, enabled=bool(amp and dev.type == "cuda")):
        pk_t, _, _, pm_t = model.pick_cards(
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
    for r in range(rounds):
        is_last = (r == rounds - 1) or (cur <= 2)
        w = max(int(min_worlds), per_round_budget // max(1, cur))
        if cum_w + w > max_final_worlds:
            w = max(1, max_final_worlds - cum_w)
        stages.append((cur, w))
        cum_w += w
        if is_last or cur <= 2:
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
) -> np.ndarray:
    """Computes exact Gumbel AlphaZero improved policy `pi_improved` over all legal actions.

    Uses completed Q-values: visited actions keep their aggregate mean Q-value while
    unvisited legal actions receive the prior-weighted mixed value approximation `v_mix`.
    """
    n_actions = log_prior.shape[0]
    mask = np.asarray(legal_mask, dtype=bool)
    lp = np.asarray(log_prior, dtype=np.float64)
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

    # Center around v_mix for numerical stability before softmax
    adv = q_comp - v_mix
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
    amp: bool = False,
    pick_fn=None,
) -> tuple[list[list[MacroCandidate]], list[np.ndarray]]:
    """Builds deduplicated macro-action candidates `(action, picks)` for a batch of games.

    - During combat (`SelectingHand`): avoids raw pick permutations by combining
      greedy `policy`, top Gumbel-sampled legal `PLAY_*`/`DISCARD`/`USE_CONS_*` verbs
      decoded with greedy picks, Phase-2 Rust tactical oracle plays (when `play_preview`
      exists), and diverse stochastic policy rollouts.
    - During Shop / Pack / BlindSelect: includes all legal non-reorder actions up to `top_m`
      (ranked by Gumbel Top-K when > `top_m` legal actions exist) decoded with greedy picks
      plus sampled target picks for multi-target consumables/pack picks.
    """
    bsz = obs_t.shape[0]
    dev = obs_t.device
    lp_np = log_probs.float().cpu().numpy()
    mask_np = mask_t.bool().cpu().numpy()

    # Optional tactical context offsets for gating beneficial REORDER_JOKERS in combat
    tc_arr: np.ndarray | None = None
    pp_arr: np.ndarray | None = None
    if gmap is not None and "tactical_ctx" in gmap and "play_preview" in gmap:
        p_off, p_r, p_c = gmap["play_preview"]
        t_off, t_r, t_c = gmap["tactical_ctx"]
        pp_arr = obs_t[:, p_off : p_off + p_r * p_c].float().cpu().numpy().reshape(bsz, p_r, p_c)
        tc_arr = obs_t[:, t_off : t_off + t_r * t_c].float().cpu().numpy().reshape(bsz, t_c)

    selected_acts_batch: list[list[int]] = []
    gumbels_batch: list[np.ndarray] = []

    for i in range(bsz):
        m_i = mask_np[i].copy()
        greedy_a = int(np.argmax(np.where(m_i, lp_np[i], -1e9)))

        # Gate non-beneficial REORDER_JOKERS unless it's the greedy choice or tactical oracle flags gain
        if _REORDER_ID < m_i.shape[0] and m_i[_REORDER_ID] and m_i.sum() > 1:
            allow_reorder = (greedy_a == _REORDER_ID)
            if tc_arr is not None and not allow_reorder:
                allow_reorder = bool(tc_arr[i, 3] > 0.5 or (tc_arr[i, 4] > 0.02 and tc_arr[i, 5] < 0.5))
            if not allow_reorder:
                m_i[_REORDER_ID] = False

        # In combat, inject tactical oracle's top legal PLAY_* verbs so strong guaranteed clears are searched
        forced_oracle: list[int] = []
        if is_combat[i] and pp_arr is not None:
            for ht_idx, aid in enumerate(PLAY_HAND_BY_TYPE):
                if aid < m_i.shape[0] and m_i[aid] and pp_arr[i, ht_idx, 0] > 0.5:
                    if pp_arr[i, ht_idx, 3] > 0.5 or pp_arr[i, ht_idx, 4] > 0.5:
                        forced_oracle.append(aid)

        sel_ids, g = gumbel_top_k_indices(
            lp_np[i],
            m_i,
            k=max(1, int(top_m)),
            rng=rng,
            pinned_action=greedy_a,
        )
        for aid in forced_oracle:
            if aid not in sel_ids and len(sel_ids) < max(1, int(top_m)):
                sel_ids.append(aid)

        # Keep greedy action at index 0 for consistent tie-breaking and gate checks
        if greedy_a in sel_ids and sel_ids[0] != greedy_a:
            sel_ids.remove(greedy_a)
            sel_ids.insert(0, greedy_a)
        selected_acts_batch.append(sel_ids)
        gumbels_batch.append(g)

    # Batch-decode greedy card picks across ALL (game_i, action_id) pairs in one GPU pass
    flat_gi: list[int] = []
    flat_a: list[int] = []
    for i, acts in enumerate(selected_acts_batch):
        for a in acts:
            flat_gi.append(i)
            flat_a.append(a)

    cands_out: list[list[MacroCandidate]] = [[] for _ in range(bsz)]
    seen_out: list[set[tuple[int, tuple[int, ...]]]] = [set() for _ in range(bsz)]

    def add_macro(
        gi: int,
        aid: int,
        pks: Sequence[int],
        sp_row: Sequence[int],
        pm_row: Sequence[int],
    ) -> None:
        key = _canonical_cand_key(aid, pks)
        if key not in seen_out[gi]:
            seen_out[gi].add(key)
            cands_out[gi].append(
                MacroCandidate(
                    action=int(aid),
                    picks=tuple(int(p) for p in pks if int(p) >= 0),
                    sel_spec=tuple(int(v) for v in sp_row),  # type: ignore[arg-type]
                    pick_masks=tuple(int(v) for v in pm_row),
                )
            )

    if flat_gi:
        gi_t = torch.tensor(flat_gi, device=dev, dtype=torch.long)
        a_t = torch.tensor(flat_a, device=dev, dtype=torch.long)
        pk_t, sp_t, pm_t = decode_greedy_picks_batch(
            model,
            a_t,
            spec_t.index_select(0, gi_t),
            hctx_t.index_select(0, gi_t),
            hctx_np[np.asarray(flat_gi, dtype=np.int64)],
            hand_h.index_select(0, gi_t),
            glob_h.index_select(0, gi_t),
            tuple(t.index_select(0, gi_t) for t in hand_info),
            joker_h.index_select(0, gi_t),
            amp=amp,
        )
        for gi, aid, pk_r, sp_r, pm_r in zip(flat_gi, flat_a, pk_t.tolist(), sp_t.tolist(), pm_t.tolist()):
            add_macro(gi, aid, pk_r, sp_r, pm_r)

    # Optionally decode stochastic sample picks (adds distinct discard/consumable/pick lines capped at `top_m`)
    if samples_per_state > 0:
        ns = int(samples_per_state)
        s_gi = [i for i in range(bsz) for _ in range(ns)]
        gi_s = torch.tensor(s_gi, device=dev, dtype=torch.long)
        x_s = obs_t.index_select(0, gi_s)
        mask_s = mask_t.index_select(0, gi_s).clone()
        if _REORDER_ID < mask_s.shape[1]:
            mask_s[:, _REORDER_ID] = False
        # Avoid crash on forced-reorder states
        no_other = ~mask_s.any(dim=1)
        if no_other.any():
            mask_s[no_other] = mask_t.index_select(0, gi_s)[no_other]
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
            if len(cands_out[gi]) < int(top_m) and aid != _REORDER_ID:
                add_macro(gi, aid, pk_r, sp_r, pm_r)

    return cands_out, gumbels_batch
