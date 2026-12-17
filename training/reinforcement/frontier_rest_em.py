"""Step 3B: Frontier ReST-EM with 2-Stage Paired CRN Divergence Verification (`frontier_rest_em.py`).

Targets the ~39% Gold Stake frontier where deterministic greedy fails by:
1. Scanning balanced + hard-deck-emphasized seeds greedily (`Greedy-Won` -> `actor_mask=True`
   anchor replay; `Greedy-Lost` -> `actor_mask=False` value calibration + frontier queue).
2. Mining winning lines on greedy-lost frontier seeds via `Pass@K` (`macro_temp`, `combat_temp`)
   and optional Step 3A multi-step Shop sequence rescue on `0/K` seeds.
3. Replaying winning trajectories against greedy to snapshot divergences (`SelectingHand`
   early antes + `Shop`/`Pack`/`BlindSelect`) and verifying each divergence over 2-stage
   paired CRN full-run (`H=0`) greedy rollouts (`W1 -> W`) to reject lucky-RNG noise.
4. Distilling verified positive `ΔP(win)` targets (`distill_batch_loss`) with adaptive
   override exposure capping, anchor-KL regularization, and rollback protection.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..metrics.logger import MetricsLogger
from ..models import hand_select as HS
from ..models.io import PRESETS, build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, obs_layout
from .anchor import AnchorPolicy
from .config import TRAINING_DIR
from .eval import evaluate_policy
from .mcts import PLAY_HAND_BY_TYPE, _validate_and_pack_symbolic
from .replay import SearchReplayDataset
from .search import BatchedSearchEngine, detect_critic_is_pwin, extract_pwin

_PLAY_AID_TO_HT: dict[int, int] = {aid: ht for ht, aid in enumerate(PLAY_HAND_BY_TYPE)}
_REORDER_ID: int = ACTION_INDEX["REORDER_JOKERS"]

DEFAULT_FRONTIER_WEIGHTS: dict[str, float] = {
    "b_black": 2.2,
    "b_nebula": 1.6,
    "b_plasma": 1.4,
    "b_anaglyph": 1.4,
}


@dataclass
class FrontierConfig:
    name: str = "frontier_rest_em_v1"
    weights: str = ""
    resume: bool = False
    preset: str = "d512"
    seed: int = 400_000
    stake: int = 8
    cycles: int = 12

    # Phase 1: Greedy frontier scan & unbiased anchor cohort
    scan_games: int = 450
    max_frontier_seeds: int = 0
    anchor_per_deck_cap: int = 12
    env_threads: int = 16
    max_steps: int = 2500

    # Phase 2: Pass@K mining & optional Step 3A rescue
    k_rollouts: int = 16
    macro_temp: float = 1.15
    combat_temp: float = 1.0
    step3a_rescue: bool = False
    rescue_max_seeds: int = 48
    rescue_arms: int = 5
    rescue_stage1_worlds: int = 8
    rescue_worlds: int = 24
    rescue_horizon_antes: int = 1

    # Phase 3: Divergence extraction & multi-stage CRN H=0 verification
    max_div_ante_macro: int = 6
    max_div_ante_combat: int = 3
    max_macro_divs_per_traj: int = 6
    max_combat_divs_per_traj: int = 4
    verify_stage1_worlds: int = 6
    verify_stage2_worlds: int = 16
    verify_worlds: int = 32
    verify_min_margin: float = 0.09
    verify_se_mult: float = 1.75
    verify_cap: int = 1024

    # Phase 4: Stratified anchored distillation
    replay_capacity: int = 300_000
    replay_alpha: float = 0.3
    replay_beta: float = 0.4
    min_ov_to_distill: int = 40
    override_frac: float = 0.25
    max_ov_epochs: float = 6.0
    distill_steps: int = 25
    batch_size: int = 256
    microbatch_size: int = 256
    lr: float = 8.0e-6
    lr_floor: float = 3.0e-6
    muon_wd: float = 0.05
    pick_weight: float = 1.0
    value_weight: float = 0.20
    aux_coef: float = 0.10
    ent_reg: float = 0.0005
    distill_anchor_kl: float = 1.50
    distill_rollback_drop: float = 0.03
    muon_max_grad_norm: float = 2.0
    adam_max_grad_norm: float = 1.0

    # Eval & hardware
    eval_every: int = 1
    eval_episodes: int = 300
    eval_seed: int = 200_000
    reorder_mask: bool = True
    bf16: bool = True
    device: str = "cuda"


def _symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(float(x))), float(x))


def _allocate_scan_counts(total_games: int, decks: Sequence[str] = DECKS) -> dict[str, int]:
    """Allocates `total_games` across all decks with hard-deck weighting while covering every deck."""
    weights = np.array([DEFAULT_FRONTIER_WEIGHTS.get(d, 1.0) for d in decks], dtype=np.float64)
    weights /= weights.sum()
    raw = weights * max(len(decks), int(total_games))
    counts = np.maximum(1, np.floor(raw).astype(int))
    diff = int(total_games) - int(counts.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    if diff > 0:
        for i in range(diff):
            counts[order[i % len(decks)]] += 1
    elif diff < 0:
        dec_order = np.argsort(raw - np.floor(raw))
        rem = -diff
        for idx in dec_order:
            while counts[idx] > 1 and rem > 0:
                counts[idx] -= 1
                rem -= 1
    return {str(d): int(c) for d, c in zip(decks, counts)}


def _build_slot_queues(
    deck_tasks: dict[str, list[int]],
    max_envs: int,
) -> tuple[list[str], list[list[int]]]:
    """Assigns fixed decks to slots and interleaves exact seed queues across slots."""
    total = sum(len(v) for v in deck_tasks.values())
    if total == 0:
        return [], []
    n_envs = min(max_envs, max(sum(1 for v in deck_tasks.values() if v), total))
    env_decks: list[str] = []
    for deck, seeds in deck_tasks.items():
        if not seeds:
            continue
        k = max(1, round(n_envs * len(seeds) / max(1, total)))
        env_decks.extend([deck] * k)
    env_decks = env_decks[:n_envs]
    active_decks = [d for d, s in deck_tasks.items() if s]
    while len(env_decks) < n_envs:
        env_decks.append(active_decks[len(env_decks) % len(active_decks)])

    deck_slots: dict[str, list[int]] = defaultdict(list)
    for si, d in enumerate(env_decks):
        deck_slots[d].append(si)

    slot_queues: list[list[int]] = [[] for _ in range(n_envs)]
    for deck, seeds in deck_tasks.items():
        slots = deck_slots[deck]
        for idx, sd in enumerate(seeds):
            slot_queues[slots[idx % len(slots)]].append(int(sd))
    return env_decks, slot_queues


def _tag_rust_mask_bit(
    model,
    raw_row: np.ndarray,
    hctx_row: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
    action: int,
    picks: tuple[int, ...],
    pick_masks: tuple[int, ...],
) -> tuple[int, ...]:
    """Sets `HS.RUST_MASK_BIT` on `pick_masks[0]` iff `picks` matches Rust's exact `play_masks` target."""
    if getattr(model, "rust_mask", None) is None or "play_masks" not in gmap:
        return pick_masks
    ht_idx = _PLAY_AID_TO_HT.get(int(action), -1)
    if ht_idx < 0:
        return pick_masks
    m_off, m_r, m_c = gmap["play_masks"]
    pm_arr = raw_row[m_off : m_off + m_r * m_c].reshape(m_r, m_c)
    if not pm_arr[ht_idx].any():
        return pick_masks
    forced = {h for h in range(24) if ((int(hctx_row[h]) >> 9) & 1) != 0}
    rust_pks = tuple(h for h in range(24) if pm_arr[ht_idx, h] > 0.5 and h not in forced)
    if tuple(sorted(picks)) == rust_pks and (int(pick_masks[0]) & HS.RUST_MASK_BIT) == 0:
        return (int(pick_masks[0]) | HS.RUST_MASK_BIT, *pick_masks[1:])
    return pick_masks


def _flush_traj_to_replay(
    tr: list[dict[str, Any]],
    dlr_hist: list[float],
    *,
    won: bool,
    actor_mask: bool,
    replay: SearchReplayDataset,
) -> int:
    """Backfills MC outcomes (`z_win`, `z_ante`, `z_dlr`) for one trajectory into `replay`."""
    ep_len = len(tr)
    if ep_len == 0:
        return 0
    z_out = 1.0 if won else 0.0
    z_win_arr = np.full(ep_len, z_out, dtype=np.float32)
    z_ante_arr = np.zeros(ep_len, dtype=np.float32)
    cur_a = 1.0 if won else 0.0
    for t in range(ep_len - 1, -1, -1):
        if tr[t]["ante_up"]:
            cur_a = 1.0
        elif t == ep_len - 1 and not won:
            cur_a = 0.0
        z_ante_arr[t] = cur_a
    z_dlr_arr = np.array([dlr_hist[min(ep_len - 1, t + 8)] for t in range(ep_len)], dtype=np.float32)
    dlr_mask_arr = np.ones(ep_len, dtype=np.float32)

    obs_b = np.stack([x["obs"] for x in tr], axis=0)
    mask_b = np.stack([x["mask"] for x in tr], axis=0)
    pi_b = np.stack([x["pi"] for x in tr], axis=0)
    act_b = np.array([x["action"] for x in tr], dtype=np.int32)
    spec_b = np.stack([x["spec"] for x in tr], axis=0)
    pk_b = np.stack([x["picks"] for x in tr], axis=0)
    pm_b = np.stack([x["pms"] for x in tr], axis=0)
    v_b = np.array([x["v"] for x in tr], dtype=np.float32)
    kl_b = np.zeros(ep_len, dtype=np.float32)
    ov_b = np.zeros(ep_len, dtype=bool)
    am_b = np.full(ep_len, bool(actor_mask), dtype=bool)
    seed_b = np.array([x["ep_seed"] for x in tr], dtype=np.int64)
    prio = replay.compute_priorities(z_win_arr, v_b, kl_b + 0.25 * np.abs(z_win_arr - v_b), ov_b)
    return replay.add_batch(
        obs=obs_b,
        mask=mask_b,
        pi_search=pi_b,
        action=act_b,
        sel_spec=spec_b,
        picks=pk_b,
        pick_masks=pm_b,
        z_win=z_win_arr,
        z_ante=z_ante_arr,
        z_dlr=z_dlr_arr,
        dlr_mask=dlr_mask_arr,
        q_search=z_win_arr,
        v_prior=v_b,
        overrode=ov_b,
        priorities=prio,
        actor_mask=am_b,
        ep_seed=seed_b,
    )


@torch.no_grad()
def _scan_frontier_and_anchors(
    net,
    device: torch.device,
    cfg: FrontierConfig,
    seed_base: int,
    replay: SearchReplayDataset,
    critic_is_pwin: bool,
) -> tuple[dict[str, list[int]], dict[str, float]]:
    """Phase 1: Runs greedy across `scan_games` seeds, storing anchor trajectories and lost seeds."""
    deck_counts = _allocate_scan_counts(cfg.scan_games)
    deck_tasks: dict[str, list[int]] = {}
    cur_sd = int(seed_base)
    for d, cnt in deck_counts.items():
        deck_tasks[d] = list(range(cur_sd, cur_sd + cnt))
        cur_sd += cnt

    env_decks, slot_queues = _build_slot_queues(deck_tasks, max_envs=256)
    n_envs = len(env_decks)
    total_games = sum(len(q) for q in slot_queues)
    amp = bool(cfg.bf16 and device.type == "cuda")
    model = net.model
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()
    if hasattr(model, "len_buckets"):
        model.len_buckets = 1

    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=cfg.stake,
        max_steps=cfg.max_steps,
        endless_ante=8,
        threads=min(cfg.env_threads, n_envs),
        seed_start=seed_base,
        reorder_mask=cfg.reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, cfg.stake)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] if q else seed_base for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)

    trajs: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    dlr_hist: list[list[float]] = [[] for _ in range(n_envs)]
    ante_before = np.ones(n_envs, dtype=np.int32)
    last_act = np.full(n_envs, -1, dtype=np.int32)
    lost_seeds: dict[str, list[int]] = defaultdict(list)
    wins = 0
    done_games = 0
    deck_stored: Counter[str] = Counter()
    anchor_steps = 0

    try:
        pbar = tqdm(total=total_games, desc="Phase1 GreedyScan", unit="game", dynamic_ncols=True, leave=False)
        step_i = 0
        while done_games < total_games and step_i < cfg.max_steps * 2:
            step_i += 1
            raw_np = vec.obs_buffer.copy()
            sel_np = o["selection"].copy()
            obs_t = torch.cat([torch.from_numpy(raw_np).to(device), torch.from_numpy(sel_np).to(device)], dim=1)
            mask_np = info["action_mask"].astype(bool).copy()
            ro_blk = (last_act == _REORDER_ID) & (mask_np.sum(axis=1) > 1)
            if ro_blk.any():
                mask_np[ro_blk, _REORDER_ID] = False
            mask_t = torch.from_numpy(mask_np).to(device)
            spec_t = torch.from_numpy(info["sel_spec"]).to(device).long()
            hctx_np = info["hand_ctx"]
            hctx_t = torch.from_numpy(hctx_np).to(device)

            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = model(obs_t, extra=True)
                logits, val_t, hand_h, glob_h, hand_info, joker_h = out[:6]
                lp_a, _ = model.action_dist(logits, glob_h, mask_t)
                a_t = lp_a.argmax(dim=-1)
                pk_t, _, sp_t, pm_t = model.decode_action_picks(
                    obs_t, a_t, spec_t, hctx_t, hctx_np,
                    hand_h, glob_h, hand_info, joker_h,
                    amp=amp, pick_fn=net.pick_roll, greedy=True, record=True,
                )
                pv_t = extract_pwin(model, glob_h[:, 0], val_t, critic_is_pwin=critic_is_pwin)

            probs_np = lp_a.exp().float().cpu().numpy()
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
            last_act[:] = a_np
            sp_np = np.ascontiguousarray(sp_t.cpu().numpy(), dtype=np.int32)
            pm_np = np.ascontiguousarray(pm_t.cpu().numpy(), dtype=np.int32)
            pv_np = pv_t.float().cpu().numpy()

            next_seeds = np.array(
                [slot_queues[i][slot_ptr[i] + 1] if slot_ptr[i] + 1 < len(slot_queues[i]) else (seed_base + i + 1) for i in range(n_envs)],
                dtype=np.uint64,
            )
            o_n, _, term, trunc, info_n = vec.step(a_np, pk_np, reset_seeds=next_seeds)
            done = term | trunc

            for i in range(n_envs):
                if slot_ptr[i] >= len(slot_queues[i]):
                    continue
                sd_now = int(slot_queues[i][slot_ptr[i]])
                d_done = bool(done[i])
                won_i = bool(info_n["won"][i])
                ante_now = int(info_n["ante"][i]) if not d_done else int(ante_before[i])
                ante_up = (not d_done and ante_now > int(ante_before[i])) or won_i
                ante_before[i] = 1 if d_done else ante_now

                keep_anchor = deck_stored[env_decks[i]] < cfg.anchor_per_deck_cap
                if keep_anchor:
                    full_obs = np.concatenate([raw_np[i], sel_np[i]], axis=0)
                    p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                    ps = float(p_vec.sum())
                    if ps > 0.0:
                        p_vec /= ps
                    pk5 = np.full(5, -1, dtype=np.int8)
                    valid_pk = [int(p) for p in pk_np[i] if int(p) >= 0]
                    for j_p, pv in enumerate(valid_pk[:5]):
                        pk5[j_p] = pv
                    dlr_hist[i].append(_symlog(float(info_n["dollars"][i]) if "dollars" in info_n else 0.0))
                    trajs[i].append(
                        {
                            "obs": full_obs,
                            "mask": mask_np[i],
                            "pi": p_vec,
                            "action": int(a_np[i]),
                            "spec": sp_np[i],
                            "picks": pk5,
                            "pms": pm_np[i],
                            "v": float(pv_np[i]),
                            "ep_seed": sd_now,
                            "ante_up": ante_up,
                        }
                    )

                if d_done:
                    done_games += 1
                    pbar.update(1)
                    if won_i:
                        wins += 1
                    else:
                        lost_seeds[env_decks[i]].append(sd_now)
                    if deck_stored[env_decks[i]] < cfg.anchor_per_deck_cap and trajs[i]:
                        # Unbiased Type-B anchor trajectories: actor_mask=False so won/lost do NOT bias policy KL,
                        # while anchor_kl locks baseline behavior and value head calibrates on true {0, 1} returns.
                        anchor_steps += _flush_traj_to_replay(trajs[i], dlr_hist[i], won=won_i, actor_mask=False, replay=replay)
                        deck_stored[env_decks[i]] += 1
                    trajs[i].clear()
                    dlr_hist[i].clear()
                    last_act[i] = -1
                    slot_ptr[i] += 1
                    pbar.set_postfix(win=f"{wins / max(1, done_games):.1%}", lost=sum(len(v) for v in lost_seeds.values()), refresh=False)

            o, info = o_n, info_n
        pbar.close()
    finally:
        if hasattr(model, "len_buckets"):
            model.len_buckets = prev_buckets
        vec.close()

    if cfg.max_frontier_seeds > 0:
        cur_tot = sum(len(v) for v in lost_seeds.values())
        if cur_tot > cfg.max_frontier_seeds:
            ratio = cfg.max_frontier_seeds / cur_tot
            lost_seeds = {d: sds[: max(1, int(round(len(sds) * ratio)))] for d, sds in lost_seeds.items() if sds}

    return dict(lost_seeds), {
        "scan_games": float(done_games),
        "scan_win": float(wins / max(1, done_games)),
        "frontier_lost": float(sum(len(v) for v in lost_seeds.values())),
        "anchor_steps": float(anchor_steps),
    }


@torch.no_grad()
def _mine_pass_at_k_wins(
    net,
    device: torch.device,
    target_seeds: dict[str, list[int]],
    cfg: FrontierConfig,
) -> tuple[dict[tuple[str, int], tuple[list[tuple[int, tuple[int, ...]]], list[float]]], dict[str, list[int]]]:
    """Phase 2: Runs `K` stochastic rollouts per frontier seed and returns solved trajectories + remaining 0/K seeds."""
    if not any(target_seeds.values()):
        return {}, {}
    gmap = dict(getattr(net.model, "g", {}))
    sc_off = gmap["scalars"][0]
    expanded = {d: [int(sd) for sd in sds for _ in range(cfg.k_rollouts)] for d, sds in target_seeds.items() if sds}
    env_decks, slot_queues = _build_slot_queues(expanded, max_envs=256)
    n_envs = len(env_decks)
    total_games = sum(len(q) for q in slot_queues)
    amp = bool(cfg.bf16 and device.type == "cuda")
    model = net.model
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()
    if hasattr(model, "len_buckets"):
        model.len_buckets = 1

    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=cfg.stake,
        max_steps=cfg.max_steps,
        endless_ante=8,
        threads=min(cfg.env_threads, n_envs),
        seed_start=1,
        reorder_mask=cfg.reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, cfg.stake)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] if q else 1 for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)

    slot_hist: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_envs)]
    slot_dlr: list[list[float]] = [[] for _ in range(n_envs)]
    last_act = np.full(n_envs, -1, dtype=np.int32)
    won_trajs: dict[tuple[str, int], tuple[list[tuple[int, tuple[int, ...]]], list[float]]] = {}
    done_games = 0
    step_i = 0

    try:
        pbar = tqdm(total=total_games, desc=f"Phase2 Pass@{cfg.k_rollouts}", unit="game", dynamic_ncols=True, leave=False)
        while done_games < total_games and step_i < cfg.max_steps * 3:
            step_i += 1
            buf = vec.obs_buffer
            obs_t = torch.cat([torch.from_numpy(buf).to(device), torch.from_numpy(o["selection"]).to(device)], dim=1)
            is_macro = (
                (buf[:, sc_off + 0] > 0.5)
                | (buf[:, sc_off + 3] > 0.5)
                | (buf[:, sc_off + 4 : sc_off + 9].max(axis=1) > 0.5)
            )
            temp_t = torch.where(torch.from_numpy(is_macro).to(device), float(cfg.macro_temp), float(cfg.combat_temp))
            mask_k_np = info["action_mask"].astype(bool).copy()
            ro_blk_k = (last_act == _REORDER_ID) & (mask_k_np.sum(axis=1) > 1)
            if ro_blk_k.any():
                mask_k_np[ro_blk_k, _REORDER_ID] = False
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                a_t, _, _, pk_t, _, _ = model.act(
                    obs_t,
                    torch.from_numpy(mask_k_np).to(device),
                    torch.from_numpy(info["sel_spec"]).to(device).long(),
                    torch.from_numpy(info["hand_ctx"]).to(device),
                    info["hand_ctx"],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=False,
                    action_temp=temp_t,
                )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
            last_act[:] = a_np
            next_seeds = np.array(
                [slot_queues[i][slot_ptr[i] + 1] if slot_ptr[i] + 1 < len(slot_queues[i]) else (i + 1) for i in range(n_envs)],
                dtype=np.uint64,
            )
            o_n, _, term, trunc, info_n = vec.step(a_np, pk_np, reset_seeds=next_seeds)
            for i in range(n_envs):
                if slot_ptr[i] >= len(slot_queues[i]):
                    continue
                pks = tuple(int(p) for p in pk_np[i] if int(p) >= 0)
                slot_hist[i].append((int(a_np[i]), pks))
                slot_dlr[i].append(_symlog(float(info_n["dollars"][i]) if "dollars" in info_n else 0.0))
                if term[i] or trunc[i]:
                    d = env_decks[i]
                    sd = int(slot_queues[i][slot_ptr[i]])
                    if bool(info_n["won"][i]) and (d, sd) not in won_trajs:
                        won_trajs[(d, sd)] = (list(slot_hist[i]), list(slot_dlr[i]))
                    slot_hist[i].clear()
                    slot_dlr[i].clear()
                    last_act[i] = -1
                    slot_ptr[i] += 1
                    done_games += 1
                    pbar.update(1)
                    pbar.set_postfix(solved=len(won_trajs), refresh=False)
            o, info = o_n, info_n
        pbar.close()
    finally:
        if hasattr(model, "len_buckets"):
            model.len_buckets = prev_buckets
        vec.close()

    unsolved: dict[str, list[int]] = defaultdict(list)
    for d, sds in target_seeds.items():
        for sd in sds:
            if (d, int(sd)) not in won_trajs:
                unsolved[d].append(int(sd))
    return won_trajs, dict(unsolved)


@torch.no_grad()
def _rescue_step3a_wins(
    net,
    device: torch.device,
    unsolved_seeds: dict[str, list[int]],
    cfg: FrontierConfig,
) -> dict[tuple[str, int], tuple[list[tuple[int, tuple[int, ...]]], list[float]]]:
    """Optional Phase 2b: Runs Step 3A multi-step Shop sequence search on `0/K` seeds to rescue multi-step shop wins."""
    prioritized: list[tuple[str, int]] = []
    if "b_black" in unsolved_seeds:
        for sd in unsolved_seeds["b_black"]:
            prioritized.append(("b_black", int(sd)))
    other = [(d, int(sd)) for d, sds in unsolved_seeds.items() if d != "b_black" for sd in sds]
    tasks = (prioritized + other)[: max(0, int(cfg.rescue_max_seeds))]
    if not tasks:
        return {}

    eng = BatchedSearchEngine(
        net,
        device,
        max_workers=2048,
        threads=cfg.env_threads,
        amp=bool(cfg.bf16 and device.type == "cuda"),
        reorder_mask=cfg.reorder_mask,
        search_rounds=False,
        search_shops=False,
        macro_vine_search=True,
        macro_search_max_ante=5,
        macro_search_arms=cfg.rescue_arms,
        macro_search_stage1_worlds=cfg.rescue_stage1_worlds,
        macro_search_worlds=cfg.rescue_worlds,
        macro_search_horizon_antes=cfg.rescue_horizon_antes,
        macro_search_ent_thresh=0.60,
        macro_search_min_margin=0.03,
        macro_search_se_mult=1.0,
        macro_search_max_per_game=14,
        macro_shop_seq=True,
        macro_seq_depth=3,
        macro_early_blind_ante=2,
    )
    n_conc = min(64, len(tasks))
    envs: list[BalatroEnv] = []
    infos: list[dict[str, Any]] = []
    gids: list[int] = []
    dids: list[int] = []
    slot_deck: list[str] = []
    slot_seed: list[int] = []
    slot_hist: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_conc)]
    slot_dlr: list[list[float]] = [[] for _ in range(n_conc)]
    won_trajs: dict[tuple[str, int], tuple[list[tuple[int, tuple[int, ...]]], list[float]]] = {}
    next_idx = 0

    for s in range(n_conc):
        dk, sd = tasks[next_idx]
        ev = BalatroEnv(deck=dk, stake=cfg.stake, max_steps=cfg.max_steps, endless_ante=8, reorder_mask=cfg.reorder_mask, obs_hide_face_down=True, disable_softlocks=True)
        _, inf = ev.reset(seed=sd)
        envs.append(ev)
        infos.append(inf)
        gids.append(next_idx)
        dids.append(0)
        slot_deck.append(dk)
        slot_seed.append(sd)
        next_idx += 1

    running = list(range(n_conc))
    parked: list[int] = []
    pool_cap = eng.macro_vine_pool_cap()

    def _adv(s: int, dec) -> bool:
        nonlocal next_idx
        pks = tuple(int(p) for p in dec.picks if int(p) >= 0)
        slot_hist[s].append((int(dec.action), pks))
        dids[s] += 1
        _, _, term, trunc, inf = envs[s].step((dec.action, dec.picks))
        slot_dlr[s].append(_symlog(float(inf.get("dollars", 0.0))))
        infos[s] = inf
        if term or trunc:
            if bool(inf.get("won", False)):
                won_trajs[(slot_deck[s], slot_seed[s])] = (list(slot_hist[s]), list(slot_dlr[s]))
            slot_hist[s].clear()
            slot_dlr[s].clear()
            if next_idx < len(tasks):
                dk2, sd2 = tasks[next_idx]
                envs[s].set_deck(dk2, cfg.stake)
                _, inf2 = envs[s].reset(seed=sd2)
                infos[s] = inf2
                gids[s] = next_idx
                dids[s] = 0
                slot_deck[s] = dk2
                slot_seed[s] = sd2
                next_idx += 1
                return True
            return False
        return True

    try:
        while running or parked or eng.has_pending_macro_vine():
            if running:
                decs = eng.search_batch(
                    [envs[s] for s in running],
                    [infos[s] for s in running],
                    [gids[s] for s in running],
                    [dids[s] for s in running],
                    defer_macro_vine=True,
                )
                still_r: list[int] = []
                sub_s: list[int] = []
                for s, d_res in zip(running, decs):
                    if d_res.action < 0:
                        sub_s.append(s)
                    elif _adv(s, d_res):
                        still_r.append(s)
                running = still_r
                if sub_s:
                    imm = eng.submit_macro_vine_batch(sub_s, [envs[s] for s in sub_s], [infos[s] for s in sub_s], [gids[s] for s in sub_s], [dids[s] for s in sub_s])
                    imm_set = set()
                    for s_i, d_i in imm:
                        imm_set.add(s_i)
                        if _adv(s_i, d_i):
                            running.append(s_i)
                    for s_i in sub_s:
                        if s_i not in imm_set:
                            parked.append(s_i)
            if eng.has_pending_macro_vine() and (not running or eng.macro_vine_load() >= pool_cap):
                for s_i, d_f in eng.step_macro_vine_pool(max_steps=32 if not running else 16):
                    if s_i in parked:
                        parked.remove(s_i)
                    if _adv(s_i, d_f):
                        running.append(s_i)
    finally:
        for ev in envs:
            ev.close()
        eng.close()
    return won_trajs


@torch.no_grad()
def _extract_divergences(
    net,
    device: torch.device,
    won_trajs: dict[tuple[str, int], tuple[list[tuple[int, tuple[int, ...]]], list[float]]],
    cfg: FrontierConfig,
    critic_is_pwin: bool,
) -> list[dict[str, Any]]:
    """Phase 3a: Replays solved trajectories vs deterministic greedy and snapshots early divergences."""
    if not won_trajs:
        return []
    model = net.model
    amp = bool(cfg.bf16 and device.type == "cuda")
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()
    if hasattr(model, "len_buckets"):
        model.len_buckets = 1

    divs: list[dict[str, Any]] = []
    items = sorted(won_trajs.items())
    try:
        for b0 in range(0, len(items), 64):
            chunk = items[b0 : b0 + 64]
            envs_r: list[BalatroEnv] = []
            infos_r: list[dict[str, Any]] = []
            macro_cnt_chunk = [0] * len(chunk)
            combat_cnt_chunk = [0] * len(chunk)
            last_ga = [-1] * len(chunk)
            for (dk, sd), _ in chunk:
                ev = BalatroEnv(deck=dk, stake=cfg.stake, max_steps=cfg.max_steps, endless_ante=8, reorder_mask=cfg.reorder_mask, obs_hide_face_down=True, disable_softlocks=True)
                _, inf = ev.reset(seed=sd)
                envs_r.append(ev)
                infos_r.append(inf)
            max_len = max(len(tr) for _, (tr, _) in chunk)
            for t_step in range(max_len):
                act_idx = [
                    k
                    for k, (_, (tr, _)) in enumerate(chunk)
                    if t_step < len(tr)
                    and (macro_cnt_chunk[k] < cfg.max_macro_divs_per_traj or combat_cnt_chunk[k] < cfg.max_combat_divs_per_traj)
                ]
                if not act_idx:
                    break
                raw_r = np.stack([envs_r[k].obs_buffer for k in act_idx], axis=0)
                sel_r = np.stack([envs_r[k]._selbuf for k in act_idx], axis=0)
                obs_r = torch.cat([torch.from_numpy(raw_r).to(device), torch.from_numpy(sel_r).to(device)], dim=1)
                mask_r_np = np.stack([infos_r[k]["action_mask"] for k in act_idx], axis=0).astype(bool)
                for loc_m, k_m in enumerate(act_idx):
                    if last_ga[k_m] == _REORDER_ID and int(mask_r_np[loc_m].sum()) > 1:
                        mask_r_np[loc_m, _REORDER_ID] = False
                m_r = torch.from_numpy(mask_r_np).to(device)
                sp_np = np.stack([infos_r[k]["sel_spec"] for k in act_idx], axis=0)
                sp_r = torch.from_numpy(sp_np).to(device).long()
                hc_np = np.stack([infos_r[k]["hand_ctx"] for k in act_idx], axis=0)
                hc_r = torch.from_numpy(hc_np).to(device)

                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out_r = model(obs_r, extra=True)
                    logits_r, val_r, hand_h, glob_h, hand_info, joker_h = out_r[:6]
                    lp_r, _ = model.action_dist(logits_r, glob_h, m_r)
                    ga_t = lp_r.argmax(dim=-1)
                    gpk_t, _, _, _ = model.decode_action_picks(
                        obs_r, ga_t, sp_r, hc_r, hc_np,
                        hand_h, glob_h, hand_info, joker_h,
                        amp=amp, pick_fn=net.pick_roll, greedy=True, record=True,
                    )
                    pv_t = extract_pwin(model, glob_h[:, 0], val_r, critic_is_pwin=critic_is_pwin)

                probs_r = lp_r.exp().float().cpu().numpy()
                ga_np = ga_t.cpu().numpy()
                gpk_np = gpk_t.cpu().numpy()
                pv_np = pv_t.float().cpu().numpy()

                for loc, k in enumerate(act_idx):
                    (dk, sd), (tr, dlr_tr) = chunk[k]
                    wa, wp = tr[t_step]
                    ga = int(ga_np[loc])
                    last_ga[k] = ga
                    gp = tuple(int(p) for p in gpk_np[loc] if int(p) >= 0)
                    st_name, ante_now, _, _, _, _, is_term = envs_r[k].status()
                    if not is_term and (wa != ga or wp != gp):
                        is_macro = st_name in ("Shop", "Pack", "BlindSelect")
                        # In SelectingHand, prioritize action-verb switches (wa != ga); allow at most 1 same-verb pick tweak per traj
                        is_pick_only = (not is_macro) and (wa == ga)
                        can_macro = is_macro and ante_now <= cfg.max_div_ante_macro and macro_cnt_chunk[k] < cfg.max_macro_divs_per_traj
                        can_combat = (
                            st_name == "SelectingHand"
                            and ante_now <= cfg.max_div_ante_combat
                            and combat_cnt_chunk[k] < (max(1, cfg.max_combat_divs_per_traj - 2) if is_pick_only else cfg.max_combat_divs_per_traj)
                        )
                        if can_macro or can_combat:
                            if is_macro:
                                macro_cnt_chunk[k] += 1
                            else:
                                combat_cnt_chunk[k] += 1
                            z_dlr = dlr_tr[min(len(dlr_tr) - 1, t_step + 8)] if dlr_tr else 0.0
                            divs.append(
                                {
                                    "deck": dk,
                                    "seed": int(sd),
                                    "ante": int(ante_now),
                                    "state": str(st_name),
                                    "env": envs_r[k].clone_env(),
                                    "raw_obs": raw_r[loc].copy(),
                                    "sel_obs": sel_r[loc].copy(),
                                    "mask": mask_r_np[loc].copy(),
                                    "spec": sp_np[loc].copy(),
                                    "hctx": hc_np[loc].copy(),
                                    "probs": probs_r[loc].copy(),
                                    "v_prior": float(pv_np[loc]),
                                    "z_dlr": float(z_dlr),
                                    "ga": ga,
                                    "gp": gp,
                                    "wa": int(wa),
                                    "wp": tuple(int(x) for x in wp),
                                }
                            )
                    _, _, _, _, inf_n = envs_r[k].step((wa, list(wp)))
                    infos_r[k] = inf_n
            for ev in envs_r:
                ev.close()
    finally:
        if hasattr(model, "len_buckets"):
            model.len_buckets = prev_buckets
    return divs


@torch.no_grad()
def _verify_divergences_crn(
    net,
    device: torch.device,
    divs: list[dict[str, Any]],
    cfg: FrontierConfig,
) -> list[dict[str, Any]]:
    """Phase 3b: Verifies candidate divergences via 3-stage paired CRN full-run (`H=0`) rollouts (`6 -> 16 -> 32`)."""
    if not divs:
        return []
    cap = int(cfg.verify_cap)
    w1 = max(2, min(int(cfg.verify_stage1_worlds), int(cfg.verify_worlds)))
    w2 = max(w1, min(int(cfg.verify_stage2_worlds), int(cfg.verify_worlds)))
    w_tot = max(w2, int(cfg.verify_worlds))
    amp = bool(cfg.bf16 and device.type == "cuda")
    model = net.model
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()

    mv = BalatroVecEnv(
        cap,
        deck="b_red",
        stake=cfg.stake,
        max_steps=cfg.max_steps,
        endless_ante=8,
        threads=cfg.env_threads,
        seed_start=1,
        reorder_mask=cfg.reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    free_slots = list(range(cap - 1, -1, -1))
    slot_meta: list[list[Any] | None] = [None] * cap
    last_act = np.full(cap, -1, dtype=np.int32)
    q_res: list[list[dict[int, float]]] = [[{}, {}] for _ in range(len(divs))]
    pending_cnt = [2 * w1 for _ in range(len(divs))]
    stage = [1] * len(divs)
    queue: list[tuple[int, int, int, int]] = [
        (di, arm, w, 900_000 + di * 64 + w)
        for di in range(len(divs))
        for arm in (0, 1)
        for w in range(w1)
    ]
    q_ptr = 0
    done_rollouts = 0
    total_rollouts = len(queue)
    pbar = tqdm(total=total_rollouts, desc=f"Phase3b CRNVerify({len(divs)})", unit="ro", dynamic_ncols=True, leave=False)

    try:
        while q_ptr < len(queue) or any(m is not None for m in slot_meta):
            if free_slots and q_ptr < len(queue):
                l_idx: list[int] = []
                l_envs: list[BalatroEnv] = []
                l_seeds: list[int] = []
                while free_slots and q_ptr < len(queue):
                    di, arm, w, ws = queue[q_ptr]
                    q_ptr += 1
                    s_i = free_slots.pop()
                    dv = divs[di]
                    act_0, pks_0 = (dv["ga"], dv["gp"]) if arm == 0 else (dv["wa"], dv["wp"])
                    slot_meta[s_i] = [di, arm, w, True, act_0, pks_0]
                    last_act[s_i] = -1
                    l_idx.append(s_i)
                    l_envs.append(dv["env"])
                    l_seeds.append(ws)
                mv.load_slots(l_idx, l_envs, l_seeds)

            active = [i for i, m in enumerate(slot_meta) if m is not None]
            if not active:
                break
            a_np = np.zeros(cap, dtype=np.int32)
            pk_np = np.full((cap, 5), -1, dtype=np.int32)
            first_s = [i for i in active if slot_meta[i][3]]  # type: ignore[index]
            cont_s = [i for i in active if not slot_meta[i][3]]  # type: ignore[index]

            if cont_s:
                use_full = len(cont_s) >= (cap // 2)
                if hasattr(model, "len_buckets"):
                    model.len_buckets = 4 if len(cont_s) >= 256 else 1
                vec_masks = mv._masks.view(bool)
                if use_full:
                    mask_c = vec_masks.copy()
                    ro_blk_c = (last_act == _REORDER_ID) & (mask_c.sum(axis=1) > 1)
                    if ro_blk_c.any():
                        mask_c[ro_blk_c, _REORDER_ID] = False
                    obs_c = torch.cat(
                        [torch.from_numpy(mv.obs_buffer).to(device, non_blocking=True), torch.from_numpy(mv._sel).to(device, non_blocking=True)],
                        dim=1,
                    )
                    m_c_t = torch.from_numpy(mask_c).to(device, non_blocking=True)
                    sp_c_t = torch.from_numpy(mv._specs).to(device, non_blocking=True).long()
                    hc_c_np = mv._hctx
                    hc_c_t = torch.from_numpy(hc_c_np).to(device, non_blocking=True)
                else:
                    c_arr = np.asarray(cont_s, dtype=np.int64)
                    mask_c = vec_masks[c_arr].copy()
                    ro_blk_c = (last_act[c_arr] == _REORDER_ID) & (mask_c.sum(axis=1) > 1)
                    if ro_blk_c.any():
                        mask_c[ro_blk_c, _REORDER_ID] = False
                    obs_c = torch.cat(
                        [torch.from_numpy(mv.obs_buffer[c_arr]).to(device), torch.from_numpy(mv._sel[c_arr]).to(device)],
                        dim=1,
                    )
                    m_c_t = torch.from_numpy(mask_c).to(device)
                    sp_c_t = torch.from_numpy(mv._specs[c_arr]).to(device).long()
                    hc_c_np = mv._hctx[c_arr]
                    hc_c_t = torch.from_numpy(hc_c_np).to(device)

                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    acts_c, _, _, pks_c, _, _ = model.act(
                        obs_c,
                        m_c_t,
                        sp_c_t,
                        hc_c_t,
                        hc_c_np,
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=True,
                    )
                acts_c_np = acts_c.cpu().numpy()
                pks_c_np = pks_c.cpu().numpy()
                if use_full:
                    a_np[:] = acts_c_np
                    pk_np[:] = pks_c_np
                    last_act[:] = acts_c_np
                else:
                    for loc, s_i in enumerate(cont_s):
                        a_np[s_i] = int(acts_c_np[loc])
                        pk_np[s_i] = pks_c_np[loc]
                        last_act[s_i] = int(acts_c_np[loc])

            for s_i in first_s:
                sm = slot_meta[s_i]
                assert sm is not None
                a_np[s_i] = int(sm[4])
                for kp, pv in enumerate(sm[5][:5]):
                    pk_np[s_i, kp] = int(pv)
                last_act[s_i] = int(sm[4])
                sm[3] = False

            _, _, term, trunc, info = mv.step(a_np, pk_np)
            newly_done = 0
            for s_i in active:
                if term[s_i] or trunc[s_i]:
                    sm = slot_meta[s_i]
                    assert sm is not None
                    di, arm, w = int(sm[0]), int(sm[1]), int(sm[2])
                    q_res[di][arm][w] = 1.0 if bool(info["won"][s_i]) else 0.0
                    slot_meta[s_i] = None
                    last_act[s_i] = -1
                    free_slots.append(s_i)
                    pending_cnt[di] -= 1
                    newly_done += 1
                    if pending_cnt[di] == 0:
                        if stage[di] == 1 and w2 > w1:
                            qg1 = sum(q_res[di][0][k] for k in range(w1)) / w1
                            qw1 = sum(q_res[di][1][k] for k in range(w1)) / w1
                            if (qw1 - qg1) >= (1.0 / w1 - 1e-6):
                                stage[di] = 2
                                add_n = 2 * (w2 - w1)
                                pending_cnt[di] = add_n
                                pbar.total += add_n
                                for wk in range(w1, w2):
                                    ws2 = 900_000 + di * 64 + wk
                                    queue.append((di, 0, wk, ws2))
                                    queue.append((di, 1, wk, ws2))
                        elif (stage[di] == 2 or (stage[di] == 1 and w2 == w1)) and w_tot > w2:
                            n_cur = len(q_res[di][0])
                            qgc = sum(q_res[di][0].values()) / max(1, n_cur)
                            qwc = sum(q_res[di][1].values()) / max(1, n_cur)
                            if (qwc - qgc) >= 0.05:
                                stage[di] = 3
                                add_n = 2 * (w_tot - n_cur)
                                pending_cnt[di] = add_n
                                pbar.total += add_n
                                for wk in range(n_cur, w_tot):
                                    ws3 = 900_000 + di * 64 + wk
                                    queue.append((di, 0, wk, ws3))
                                    queue.append((di, 1, wk, ws3))
            if newly_done > 0:
                done_rollouts += newly_done
                pbar.update(newly_done)
        pbar.close()
    finally:
        if hasattr(model, "len_buckets"):
            model.len_buckets = prev_buckets
        mv.close()
        for dv in divs:
            dv["env"].close()

    verified: list[dict[str, Any]] = []
    for di, dv in enumerate(divs):
        qg = q_res[di][0]
        qw = q_res[di][1]
        ws = sorted(set(qg.keys()) & set(qw.keys()))
        if len(ws) < 2:
            continue
        diffs = np.array([qw[w] - qg[w] for w in ws], dtype=np.float64)
        mean_d = float(diffs.mean())
        se_d = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
        req = max(float(cfg.verify_min_margin), float(cfg.verify_se_mult) * se_d)
        if mean_d >= req:
            dv["q_g"] = float(np.mean(list(qg.values())))
            dv["q_w"] = float(np.mean(list(qw.values())))
            dv["diff"] = mean_d
            dv["se"] = se_d
            verified.append(dv)
    return verified


def _add_verified_divs_to_replay(
    net,
    device: torch.device,
    verified_divs: list[dict[str, Any]],
    replay: SearchReplayDataset,
) -> int:
    """Validates/packs CRN-verified divergences and inserts them as `overrode=True` targets."""
    if not verified_divs:
        return 0
    model = net.model
    gmap = dict(getattr(model, "g", {}))
    spec_t = torch.from_numpy(np.stack([d["spec"] for d in verified_divs], axis=0)).to(device).long()
    hctx_np = np.stack([d["hctx"] for d in verified_divs], axis=0)
    hctx_t = torch.from_numpy(hctx_np).to(device)
    items = [(i, int(d["wa"]), tuple(d["wp"])) for i, d in enumerate(verified_divs)]
    packed = _validate_and_pack_symbolic(model, spec_t, hctx_t, hctx_np, items)
    if not packed:
        return 0

    obs_l, mask_l, pi_l, act_l, sp_l, pk_l, pm_l, zw_l, za_l, zd_l, dm_l, q_l, vp_l, seed_l, prio_l = (
        [] for _ in range(15)
    )
    for gi, cand in packed:
        d = verified_divs[gi]
        mask_r = d["mask"]
        p_prior = np.where(mask_r, d["probs"], 0.0).astype(np.float32)
        ps = float(p_prior.sum())
        if ps > 0.0:
            p_prior /= ps
        else:
            p_prior = mask_r.astype(np.float32) / max(1, int(mask_r.sum()))
        pi_imp = (0.15 * p_prior).astype(np.float32)
        pi_imp[int(cand.action)] += 0.85
        pi_imp /= max(1e-8, float(pi_imp.sum()))

        pms = _tag_rust_mask_bit(model, d["raw_obs"], d["hctx"], gmap, cand.action, cand.picks, cand.pick_masks)
        pk5 = np.full(5, -1, dtype=np.int8)
        for j_p, pv in enumerate(cand.picks[:5]):
            pk5[j_p] = int(pv)

        obs_l.append(np.concatenate([d["raw_obs"], d["sel_obs"]], axis=0))
        mask_l.append(mask_r)
        pi_l.append(pi_imp)
        act_l.append(int(cand.action))
        sp_l.append(np.asarray(cand.sel_spec, dtype=np.int32))
        pk_l.append(pk5)
        pm_l.append(np.asarray(pms, dtype=np.int32))
        zw_l.append(float(d["q_w"]))
        za_l.append(1.0)
        zd_l.append(float(d["z_dlr"]))
        dm_l.append(1.0)
        q_l.append(float(d["q_w"]))
        vp_l.append(float(d["v_prior"]))
        seed_l.append(int(d["seed"]))
        prio_l.append(float(max(1.5, 2.0 + 4.0 * d["diff"])))

    return replay.add_batch(
        obs=np.stack(obs_l, axis=0),
        mask=np.stack(mask_l, axis=0),
        pi_search=np.stack(pi_l, axis=0),
        action=np.array(act_l, dtype=np.int32),
        sel_spec=np.stack(sp_l, axis=0),
        picks=np.stack(pk_l, axis=0),
        pick_masks=np.stack(pm_l, axis=0),
        z_win=np.array(zw_l, dtype=np.float32),
        z_ante=np.array(za_l, dtype=np.float32),
        z_dlr=np.array(zd_l, dtype=np.float32),
        dlr_mask=np.array(dm_l, dtype=np.float32),
        q_search=np.array(q_l, dtype=np.float32),
        v_prior=np.array(vp_l, dtype=np.float32),
        overrode=np.ones(len(act_l), dtype=bool),
        priorities=np.array(prio_l, dtype=np.float64),
        actor_mask=np.ones(len(act_l), dtype=bool),
        ep_seed=np.array(seed_l, dtype=np.int64),
    )


def frontier_batch_loss(
    model,
    batch: dict[str, torch.Tensor],
    *,
    pick_weight: float = 1.0,
    value_weight: float = 0.20,
    aux_coef: float = 0.10,
    ent_reg: float = 0.0005,
    anchor: AnchorPolicy | None = None,
    anchor_kl_coef: float = 1.50,
    amp: bool = False,
    pick_fn=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes Type-A verified divergence distillation + Type-B unbiased anchor KL + unbiased critic loss."""
    pick_fn = pick_fn or model.pick_cards
    xb = batch["obs"]
    mb_mask = batch["mask"]
    mb_pi = batch["pi_search"]
    mb_sp = batch["sel_spec"]
    mb_pk = batch["picks"]
    mb_pm = batch["pick_masks"]
    mb_z_win = batch["z_win"]
    mb_z_ante = batch["z_ante"]
    mb_z_dlr = batch["z_dlr"]
    mb_dlr_mask = batch["dlr_mask"]
    mb_ep_seed = batch.get("ep_seed")
    w = batch["weights"].float()
    ov_b = batch["overrode"].bool()
    w_ov = w * ov_b.float()
    w_anch = w * (~ov_b).float()
    w_sum = w.sum().clamp(min=1e-6)
    w_ov_sum = w_ov.sum().clamp(min=1e-6)
    w_anch_sum = w_anch.sum().clamp(min=1e-6)
    has_ov = bool(ov_b.any().item())
    has_anch = bool((~ov_b).any().item())

    use_amp = bool(amp and xb.device.type == "cuda")
    use_folds = getattr(model, "critic_folds", None) is not None
    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        out = model(xb, extra=True, return_folds=True) if use_folds else model(xb, extra=True)
        logits, v_pred, hand_h, glob_h, hand_info, joker_h = out[:6]
        fold_logits = out[6] if (use_folds and len(out) > 6) else None
        ro = glob_h[:, 0]
        lp_all, ent_a = model.action_dist(logits, ro, mb_mask)
        v_logits = model.v_dist.forward_logits(ro) if model.v_dist is not None else None
        aux_preds = model.aux(ro) if model.aux is not None else None

    # 1. Forward KL(pi_verified || pi_theta) strictly on CRN-verified Type-A rows (`overrode == True`)
    if has_ov:
        pi_s = mb_pi.float().clamp(min=0.0) * mb_mask.float()
        pi_sum = pi_s.sum(dim=1, keepdim=True)
        uniform_fb = mb_mask.float() / mb_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pi_s = torch.where(pi_sum > 1e-8, pi_s / pi_sum.clamp(min=1e-8), uniform_fb)
        pos = (pi_s > 1e-12) & mb_mask
        kl_terms = torch.where(pos, pi_s * (pi_s.clamp(min=1e-12).log() - lp_all.float().clamp(min=-30.0)), 0.0)
        loss_kl = (kl_terms.sum(dim=1) * w_ov).sum() / w_ov_sum
    else:
        loss_kl = torch.zeros((), device=xb.device, dtype=torch.float32)

    # 2. Pick pointer CE + RustMaskGate BCE (needed for both Type-A loss & Type-B anchor KL)
    if model.training and hasattr(model, "augment_discard_picks"):
        pk_in, pm_in = model.augment_discard_picks(mb_sp, mb_pk, mb_pm)
    else:
        pk_in, pm_in = mb_pk, mb_pm

    used_rust, pm_clean = model.strip_rust_mask_flag(pm_in)
    mask_avail, gate_z, _ = model._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], hand_h, glob_h)
    used_rust_valid = used_rust & mask_avail
    hi_pk = torch.where(used_rust_valid, -1, mb_sp[:, 2])

    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        _, lp_pk, _, pick_match = pick_fn(
            hand_h.float(),
            glob_h.float(),
            mb_sp[:, 0],
            mb_sp[:, 1],
            hi_pk,
            mb_sp[:, 3],
            picks=pk_in,
            hand_info=hand_info,
            pmask=pm_clean,
            joker_h=joker_h.float(),
            return_match=True,
            set_invariant=True,
        )

    active_pick = (mb_sp[:, 0] >= 0) & (mb_sp[:, 2] >= 0)
    active_ptr = active_pick & ~used_rust_valid
    gate_nll = F.binary_cross_entropy_with_logits(gate_z, used_rust_valid.float(), reduction="none")
    ptr_nll = (-lp_pk.float()).clamp(max=10.0)
    joint_pk_nll = torch.where(mask_avail, gate_nll, 0.0) + torch.where(active_ptr, ptr_nll, 0.0)
    if has_ov and bool((active_pick & ov_b).any().item()):
        pk_w = w_ov * active_pick.float()
        loss_pick = (joint_pk_nll * pk_w).sum() / pk_w.sum().clamp(min=1e-6)
        gate_ok = torch.where(mask_avail, (gate_z >= 0.0) == used_rust_valid, torch.ones_like(active_pick))
        ptr_ok = torch.where(active_ptr, pick_match, torch.ones_like(active_pick))
        act_cnt = (ov_b & active_pick).float().sum().item()
        pick_acc = float(((gate_ok & ptr_ok) & active_pick & ov_b).float().sum().item() / max(1.0, act_cnt))
    else:
        loss_pick = torch.zeros((), device=xb.device, dtype=torch.float32)
        pick_acc = 1.0

    # 3. Value head + aux calibration across ALL rows (Type-A + unbiased Type-B win/loss)
    if model.v_dist is not None and v_logits is not None:
        loss_val = model.v_dist.loss(v_logits, mb_z_win, weights=w)
    else:
        loss_val = (0.5 * ((v_pred.float() - mb_z_win.float()) ** 2) * w).sum() / w_sum
    if getattr(model, "critic_folds", None) is not None and fold_logits is not None:
        sf = mb_ep_seed if mb_ep_seed is not None else torch.full((xb.shape[0],), -1, device=xb.device, dtype=torch.long)
        loss_folds, _ = model.critic_folds.loss(fold_logits, mb_z_win, sf, weights=w)
        loss_val = 0.5 * (loss_val + loss_folds)

    if model.aux is not None and aux_preds is not None and aux_coef > 0.0:
        loss_aux, _ = model.aux.loss(aux_preds, mb_z_win, mb_z_ante, mb_z_dlr, mb_dlr_mask, weights=w)
    else:
        loss_aux = torch.zeros((), device=xb.device, dtype=torch.float32)

    # 4. Frozen-baseline preservation KL on unbiased Type-B states (~overrode)
    if anchor is not None and float(anchor_kl_coef) > 0.0 and has_anch:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            ref_out = anchor.model(xb, extra=True)
            ref_logits, _, ref_hand_h, ref_glob_h, ref_hand_info, ref_joker_h = ref_out[:6]
            ref_lp_all, _ = anchor.model.action_dist(ref_logits, ref_glob_h, mb_mask)
        ref_p_a = torch.where(mb_mask, ref_lp_all.float().exp(), 0.0)
        ref_pos_a = (ref_p_a > 1e-12) & mb_mask
        act_kl = torch.where(ref_pos_a, ref_p_a * (ref_lp_all.float().clamp(min=-30.0) - lp_all.float().clamp(min=-30.0)), 0.0)
        loss_anch = (act_kl.sum(dim=1) * w_anch).sum() / w_anch_sum

        if getattr(anchor.model, "rust_mask", None) is not None and bool((mask_avail & ~ov_b).any().item()):
            with torch.no_grad():
                _, ref_gz, _ = anchor.model._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], ref_hand_h, ref_glob_h)
            ref_p = torch.sigmoid(ref_gz)
            kl_g = ref_p * (F.logsigmoid(ref_gz) - F.logsigmoid(gate_z)) + (1.0 - ref_p) * (F.logsigmoid(-ref_gz) - F.logsigmoid(-gate_z))
            gw_a = w_anch * mask_avail.float()
            loss_anch = loss_anch + 0.5 * ((kl_g * gw_a).sum() / gw_a.sum().clamp(min=1e-6))

        if bool((active_ptr & ~ov_b).any().item()):
            hi_ref = torch.where(used_rust_valid, -1, mb_sp[:, 2])
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                ref_pick_fn = anchor.pick_fn or anchor.model.pick_cards
                _, ref_lp_pk, _ = ref_pick_fn(
                    ref_hand_h.float(), ref_glob_h.float(), mb_sp[:, 0], mb_sp[:, 1], hi_ref, mb_sp[:, 3],
                    picks=pk_in, hand_info=ref_hand_info, pmask=pm_clean, joker_h=ref_joker_h.float(), set_invariant=True,
                )
            delta_pk = (ref_lp_pk.float() - lp_pk.float()).clamp(-3.0, 3.0)
            kl_pk = delta_pk.exp() - 1.0 - delta_pk
            pw_a = w_anch * active_ptr.float()
            loss_anch = loss_anch + 0.5 * ((kl_pk * pw_a).sum() / pw_a.sum().clamp(min=1e-6))
        anchor_kl_val = float(loss_anch.detach().item())
    else:
        loss_anch = torch.zeros((), device=xb.device, dtype=torch.float32)
        anchor_kl_val = 0.0

    mean_ent = (ent_a.float() * w_ov).sum() / w_ov_sum if has_ov else (ent_a.float() * w).sum() / w_sum
    total = (
        loss_kl
        + float(pick_weight) * loss_pick
        + float(value_weight) * loss_val
        + float(aux_coef) * loss_aux
        + float(anchor_kl_coef) * loss_anch
        - float(ent_reg) * mean_ent
    )
    with torch.no_grad():
        pred_a = lp_all.argmax(dim=1)
        tgt_a = mb_pi.argmax(dim=1)
        top1_agree = float(((pred_a == tgt_a) & ov_b).float().sum().item() / max(1, int(ov_b.sum().item()))) if has_ov else 1.0
    return total, {
        "loss": float(total.detach().item()),
        "policy_kl": float(loss_kl.detach().item()),
        "pick_ce": float(loss_pick.detach().item()),
        "val_loss": float(loss_val.detach().item()),
        "anchor_kl": anchor_kl_val,
        "top1_agree": top1_agree,
        "pick_acc": pick_acc,
    }


def run_frontier_rest_em(cfg: FrontierConfig) -> dict[str, Any]:
    """Executes multi-cycle Step 3B Frontier ReST-EM distillation with CRN verification."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp = bool(cfg.bf16 and device.type == "cuda")
    groups, obs_dim = obs_layout()
    from ..sim.env import SEL_FEATURES
    full_obs_dim = obs_dim + len(SEL_FEATURES)

    weights_dir = TRAINING_DIR / "weights" / cfg.name
    metrics_dir = TRAINING_DIR / "metrics" / cfg.name
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    load_path = cfg.weights
    resumed_payload = None
    if cfg.resume and (weights_dir / "ckpt.pt").exists():
        load_path = str(weights_dir / "ckpt.pt")
        resumed_payload = torch.load(load_path, map_location=device, weights_only=False)
    critic_is_pwin = detect_critic_is_pwin(load_path) if load_path else True
    net = build_policy(groups, device, preset=cfg.preset, weights=load_path, len_buckets=4)
    opt, _ = build_optimizer(
        net.model,
        optimizer="muon",
        lr=cfg.lr,
        weight_decay=0.0,
        muon_wd=cfg.muon_wd,
        embed_adam=True,
        fast_opt=True,
        dev=device,
        emb_params=net.emb_params,
        shop_preview_lr_mult=1.0,
    )
    pick_fn = net.pick_train or net.model.pick_cards
    replay = SearchReplayDataset(cfg.replay_capacity, full_obs_dim, len(ACTIONS), alpha=cfg.replay_alpha, beta=cfg.replay_beta)

    start_cycle = 0
    best_eval_win = -1.0
    best_eval_ante = 0.0
    if resumed_payload is not None:
        if "opt" in resumed_payload:
            opt.load_state_dict(resumed_payload["opt"])
        xm = resumed_payload.get("state", {})
        start_cycle = int(xm.get("cycle", 0))
        best_eval_win = float(xm.get("best_win", -1.0))
        best_eval_ante = float(xm.get("best_ante", 0.0))
        if (weights_dir / "replay.pt").exists():
            replay.load(weights_dir / "replay.pt")

    logger = MetricsLogger(metrics_dir, resume=(resumed_payload is not None), resume_step=start_cycle if resumed_payload else None)
    rng = np.random.default_rng(cfg.seed + start_cycle * 997)

    # Frozen initial baseline anchor prevents forgetting 61.36% baseline across unbiased 15-deck states
    baseline_anchor = None
    if cfg.distill_anchor_kl > 0.0:
        anchor_src = cfg.weights if cfg.weights else load_path
        if anchor_src:
            anc_net = build_policy(groups, device, preset=cfg.preset, weights=anchor_src, len_buckets=4)
            baseline_anchor = AnchorPolicy.from_model(anc_net.model)
            del anc_net
        else:
            baseline_anchor = AnchorPolicy.from_model(net.model)

    if best_eval_win < 0.0 and cfg.eval_episodes > 0:
        ev0 = evaluate_policy(
            net,
            device,
            episodes=cfg.eval_episodes,
            stake=cfg.stake,
            threads=cfg.env_threads,
            seed=cfg.eval_seed,
            amp=amp,
            reorder_mask=cfg.reorder_mask,
            include_sampled=False,
        )
        best_eval_win = float(ev0["greedy_win"])
        best_eval_ante = float(ev0["greedy_ante"])
        save_checkpoint(
            weights_dir / "best.pt",
            net.model,
            net.config,
            opt=opt,
            state={"cycle": start_cycle, "best_win": best_eval_win, "best_ante": best_eval_ante},
            extra={"pwin_mode": critic_is_pwin},
        )
        bb0 = ev0["greedy_per_deck"].get("b_black", {}).get("win_rate", 0.0)
        print(f"[Frontier:{cfg.name}] Cycle 0 baseline: eval={best_eval_win:.2%} (b_black={bb0:.2%}, ante={best_eval_ante:.2f})", flush=True)

    last_res: dict[str, Any] = {"eval_greedy_win": best_eval_win}
    for cycle in range(start_cycle + 1, cfg.cycles + 1):
        t0 = time.perf_counter()
        lost_seeds, scan_stats = _scan_frontier_and_anchors(
            net, device, cfg, seed_base=cfg.seed + cycle * 10_000, replay=replay, critic_is_pwin=critic_is_pwin
        )
        won_trajs, unsolved = _mine_pass_at_k_wins(net, device, lost_seeds, cfg)
        rescued = _rescue_step3a_wins(net, device, unsolved, cfg) if cfg.step3a_rescue else {}
        if rescued:
            won_trajs.update(rescued)

        divs = _extract_divergences(net, device, won_trajs, cfg, critic_is_pwin=critic_is_pwin)
        verified = _verify_divergences_crn(net, device, divs, cfg)
        ov_added = _add_verified_divs_to_replay(net, device, verified, replay)

        st_counts = Counter(d["state"] for d in verified)
        # Distillation phase with adaptive override epoch cap to avoid overfitting few verified states
        distill_mean: dict[str, float] = {}
        n_ov_buf = int(replay.overrode[: len(replay)].sum().item()) if len(replay) > 0 else 0
        eff_ov_frac = 0.0
        if len(replay) >= min(2048, cfg.batch_size) and n_ov_buf >= min(cfg.min_ov_to_distill, max(1, n_ov_buf) if cycle == cfg.cycles else cfg.min_ov_to_distill):
            max_frac_by_epochs = (cfg.max_ov_epochs * n_ov_buf) / max(1, cfg.batch_size * cfg.distill_steps)
            eff_ov_frac = min(float(cfg.override_frac), max_frac_by_epochs)

            frac = min(1.0, float(cycle - 1) / max(1, cfg.cycles - 1)) if cfg.cycles > 1 else 0.0
            lr_now = cfg.lr_floor + (cfg.lr - cfg.lr_floor) * (1.0 - frac)
            for gp in opt.param_groups:
                gp["lr"] = lr_now * float(gp.get("lr_mult", 1.0))

            net.model.train()
            mb_size = min(cfg.batch_size, cfg.microbatch_size) if cfg.microbatch_size > 0 else cfg.batch_size
            accum: dict[str, list[float]] = {}
            for _ in range(cfg.distill_steps):
                batch_full = replay.sample(cfg.batch_size, rng, device, override_frac=eff_ov_frac)
                opt.zero_grad(set_to_none=True)
                bs_tot = int(batch_full["obs"].shape[0])
                step_m: dict[str, float] = {}
                for s0 in range(0, bs_tot, mb_size):
                    sub = {k: v[s0 : s0 + mb_size] for k, v in batch_full.items()}
                    scale = float(sub["obs"].shape[0]) / float(bs_tot)
                    loss_sub, m_sub = frontier_batch_loss(
                        net.model,
                        sub,
                        pick_weight=cfg.pick_weight,
                        value_weight=cfg.value_weight,
                        aux_coef=cfg.aux_coef,
                        ent_reg=cfg.ent_reg,
                        anchor=baseline_anchor,
                        anchor_kl_coef=cfg.distill_anchor_kl,
                        amp=amp,
                        pick_fn=pick_fn,
                    )
                    (loss_sub * scale).backward()
                    for mk, mv in m_sub.items():
                        step_m[mk] = step_m.get(mk, 0.0) + mv * scale
                opts = getattr(opt, "opts", None)
                if opts is not None and len(opts) >= 2:
                    m_ps = [p for g in opts[0].param_groups for p in g["params"] if p.grad is not None]
                    a_ps = [p for o in opts[1:] for g in o.param_groups for p in g["params"] if p.grad is not None]
                    if m_ps:
                        nn.utils.clip_grad_norm_(m_ps, cfg.muon_max_grad_norm)
                    if a_ps:
                        nn.utils.clip_grad_norm_(a_ps, cfg.adam_max_grad_norm)
                else:
                    nn.utils.clip_grad_norm_(net.model.parameters(), cfg.adam_max_grad_norm)
                opt.step()
                for mk, mv in step_m.items():
                    accum.setdefault(mk, []).append(mv)
            distill_mean = {k: float(sum(v) / len(v)) for k, v in accum.items() if v}

        ev_win = best_eval_win
        ev_ante = best_eval_ante
        ev_bb = 0.0
        rolled_back = False
        if cfg.eval_episodes > 0 and (cycle % cfg.eval_every == 0 or cycle == cfg.cycles):
            ev = evaluate_policy(
                net,
                device,
                episodes=cfg.eval_episodes,
                stake=cfg.stake,
                threads=cfg.env_threads,
                seed=cfg.eval_seed,
                amp=amp,
                reorder_mask=cfg.reorder_mask,
                include_sampled=False,
            )
            ev_win = float(ev["greedy_win"])
            ev_ante = float(ev["greedy_ante"])
            ev_bb = float(ev["greedy_per_deck"].get("b_black", {}).get("win_rate", 0.0))
            if (best_eval_win - ev_win) > cfg.distill_rollback_drop and (weights_dir / "best.pt").exists():
                rolled_back = True
                print(
                    f"[Frontier:{cfg.name}] WARNING: eval={ev_win:.2%} dropped >{cfg.distill_rollback_drop:.0%} "
                    f"below best={best_eval_win:.2%}; rolling back",
                    flush=True,
                )
                blob = torch.load(weights_dir / "best.pt", map_location=device, weights_only=False)
                net.model.load_state_dict(blob["model"])
                if "opt" in blob:
                    opt.load_state_dict(blob["opt"])
                ev_win = best_eval_win
                ev_ante = best_eval_ante
            elif ev_win > best_eval_win or (ev_win == best_eval_win and ev_ante >= best_eval_ante):
                best_eval_win = ev_win
                best_eval_ante = ev_ante
                save_checkpoint(
                    weights_dir / "best.pt",
                    net.model,
                    net.config,
                    opt=opt,
                    state={"cycle": cycle, "best_win": best_eval_win, "best_ante": best_eval_ante},
                    extra={"pwin_mode": critic_is_pwin},
                )

        save_checkpoint(
            weights_dir / "ckpt.pt",
            net.model,
            net.config,
            opt=opt,
            state={"cycle": cycle, "best_win": best_eval_win, "best_ante": best_eval_ante},
            extra={"pwin_mode": critic_is_pwin},
        )
        replay.save(weights_dir / "replay.pt")

        dt = time.perf_counter() - t0
        row = {
            "step": cycle,
            "cycle": cycle,
            "scan_win": scan_stats["scan_win"],
            "frontier_lost": scan_stats["frontier_lost"],
            "pass_solved": float(len(won_trajs)),
            "rescued_step3a": float(len(rescued)),
            "divs_total": float(len(divs)),
            "verified_divs": float(len(verified)),
            "ov_added": float(ov_added),
            "ov_buf": float(n_ov_buf),
            "eff_ov_frac": eff_ov_frac,
            "ver_combat": float(st_counts.get("SelectingHand", 0)),
            "ver_shop": float(st_counts.get("Shop", 0)),
            "ver_pack": float(st_counts.get("Pack", 0)),
            "ver_blind": float(st_counts.get("BlindSelect", 0)),
            "policy_kl": distill_mean.get("policy_kl", 0.0),
            "pick_ce": distill_mean.get("pick_ce", 0.0),
            "anchor_kl": distill_mean.get("anchor_kl", 0.0),
            "eval_greedy_win": ev_win,
            "eval_greedy_ante": ev_ante,
            "eval_b_black": ev_bb,
            "rolled_back": float(rolled_back),
            "cycle_sec": dt,
        }
        logger.log(row)
        last_res = row
        print(
            f"[Frontier:{cfg.name}] cyc {cycle:02d}/{cfg.cycles} | scan={scan_stats['scan_win']:.1%} "
            f"solved={len(won_trajs)}/{int(scan_stats['frontier_lost'])} ver={len(verified)}/{len(divs)} "
            f"(cmbt={st_counts.get('SelectingHand',0)},sh={st_counts.get('Shop',0)},pk={st_counts.get('Pack',0)}) "
            f"kl={row['policy_kl']:.3f} anch={row['anchor_kl']:.4f} eval={ev_win:.2%} (bb={ev_bb:.1%}) [{dt:.0f}s]",
            flush=True,
        )

    summary = {"config": asdict(cfg), "best_eval_win": best_eval_win, "best_eval_ante": best_eval_ante, "last": last_res}
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> FrontierConfig:
    d = FrontierConfig()
    p = argparse.ArgumentParser(description="Step 3B Frontier ReST-EM with CRN H=0 Divergence Verification.")
    p.add_argument("--name", default=d.name)
    p.add_argument("--weights", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=d.preset)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--stake", type=int, default=d.stake)
    p.add_argument("--cycles", type=int, default=d.cycles)
    p.add_argument("--scan-games", type=int, default=d.scan_games)
    p.add_argument("--max-frontier-seeds", type=int, default=d.max_frontier_seeds)
    p.add_argument("--anchor-per-deck-cap", type=int, default=d.anchor_per_deck_cap)
    p.add_argument("--env-threads", type=int, default=d.env_threads)
    p.add_argument("--k-rollouts", type=int, default=d.k_rollouts)
    p.add_argument("--macro-temp", type=float, default=d.macro_temp)
    p.add_argument("--combat-temp", type=float, default=d.combat_temp)
    p.add_argument("--step3a-rescue", action="store_true")
    p.add_argument("--rescue-max-seeds", type=int, default=d.rescue_max_seeds)
    p.add_argument("--max-div-ante-macro", type=int, default=d.max_div_ante_macro)
    p.add_argument("--max-div-ante-combat", type=int, default=d.max_div_ante_combat)
    p.add_argument("--max-macro-divs-per-traj", type=int, default=d.max_macro_divs_per_traj)
    p.add_argument("--max-combat-divs-per-traj", type=int, default=d.max_combat_divs_per_traj)
    p.add_argument("--verify-stage1-worlds", type=int, default=d.verify_stage1_worlds)
    p.add_argument("--verify-stage2-worlds", type=int, default=d.verify_stage2_worlds)
    p.add_argument("--verify-worlds", type=int, default=d.verify_worlds)
    p.add_argument("--verify-min-margin", type=float, default=d.verify_min_margin)
    p.add_argument("--verify-se-mult", type=float, default=d.verify_se_mult)
    p.add_argument("--min-ov-to-distill", type=int, default=d.min_ov_to_distill)
    p.add_argument("--override-frac", type=float, default=d.override_frac)
    p.add_argument("--max-ov-epochs", type=float, default=d.max_ov_epochs)
    p.add_argument("--distill-steps", type=int, default=d.distill_steps)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--microbatch-size", type=int, default=d.microbatch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--lr-floor", type=float, default=d.lr_floor)
    p.add_argument("--distill-anchor-kl", type=float, default=d.distill_anchor_kl)
    p.add_argument("--distill-rollback-drop", type=float, default=d.distill_rollback_drop)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    p.add_argument("--eval-seed", type=int, default=d.eval_seed)
    p.add_argument("--no-reorder-mask", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--device", default=d.device)
    ns = p.parse_args(argv)
    return FrontierConfig(
        name=ns.name,
        weights=ns.weights,
        resume=bool(ns.resume),
        preset=ns.preset,
        seed=int(ns.seed),
        stake=int(ns.stake),
        cycles=int(ns.cycles),
        scan_games=int(ns.scan_games),
        max_frontier_seeds=int(ns.max_frontier_seeds),
        anchor_per_deck_cap=int(ns.anchor_per_deck_cap),
        env_threads=int(ns.env_threads),
        k_rollouts=int(ns.k_rollouts),
        macro_temp=float(ns.macro_temp),
        combat_temp=float(ns.combat_temp),
        step3a_rescue=bool(ns.step3a_rescue),
        rescue_max_seeds=int(ns.rescue_max_seeds),
        max_div_ante_macro=int(ns.max_div_ante_macro),
        max_div_ante_combat=int(ns.max_div_ante_combat),
        max_macro_divs_per_traj=int(ns.max_macro_divs_per_traj),
        max_combat_divs_per_traj=int(ns.max_combat_divs_per_traj),
        verify_stage1_worlds=int(ns.verify_stage1_worlds),
        verify_stage2_worlds=int(ns.verify_stage2_worlds),
        verify_worlds=int(ns.verify_worlds),
        verify_min_margin=float(ns.verify_min_margin),
        verify_se_mult=float(ns.verify_se_mult),
        min_ov_to_distill=int(ns.min_ov_to_distill),
        override_frac=float(ns.override_frac),
        max_ov_epochs=float(ns.max_ov_epochs),
        distill_steps=int(ns.distill_steps),
        batch_size=int(ns.batch_size),
        microbatch_size=int(ns.microbatch_size),
        lr=float(ns.lr),
        lr_floor=float(ns.lr_floor),
        distill_anchor_kl=float(ns.distill_anchor_kl),
        distill_rollback_drop=float(ns.distill_rollback_drop),
        eval_every=int(ns.eval_every),
        eval_episodes=int(ns.eval_episodes),
        eval_seed=int(ns.eval_seed),
        reorder_mask=not ns.no_reorder_mask,
        bf16=not ns.no_bf16,
        device=str(ns.device),
    )


def main(argv: list[str] | None = None) -> None:
    run_frontier_rest_em(parse_args(argv))


if __name__ == "__main__":
    main()
