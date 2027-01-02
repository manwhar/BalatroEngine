"""Trains a standalone E-fold LayerNorm+SiLU HL-Gauss DetachedEnsembleCritic.

Data sources (cached as fp16 `(ro, ctx)` features so re-training sweeps take <1 min):
  1. Exact-Sim MuZero Reanalyze: K=16 CRN full-game rollouts from `scraped_start_pool/pool_states.jsonl`
     (oversampling `b_black`, `b_nebula`, `SHOP`, `BLIND_SELECT`).
  2. On-policy + off-policy (`T=1.0` macro) full-game MC outcomes across all 15 decks.
  3. Counterfactual sibling `(arm_1, arm_2)` CRN pairs for StED pairwise ranking hinge loss.

Usage:
    python -m tools.train_detached_critic \
      --weights training/weights/rl_mgt_dapo_v1/best.pt \
      --out training/weights/critic_detached_v1/best.pt \
      --cache training/weights/critic_detached_v1/cache.pt \
      --n-bu 2500 --bu-worlds 16 --n-games 2400 --n-pairs 600
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from training.models.critic import (
    DetachedEnsembleCritic,
    extract_ctx_slices,
    save_detached_critic,
)
from training.models.io import build_policy
from training.sim.env import BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout


def _extract_ro_ctx_batched(
    model: Any,
    critic_proto: DetachedEnsembleCritic,
    obs_np: np.ndarray,
    dev: torch.device,
    *,
    batch_size: int = 512,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    n = obs_np.shape[0]
    ro_out = np.empty((n, critic_proto.d_ro), dtype=np.float16)
    ctx_out = np.empty((n, critic_proto.d_ctx), dtype=np.float16)
    with torch.inference_mode():
        for i0 in range(0, n, batch_size):
            xb = torch.from_numpy(obs_np[i0 : i0 + batch_size]).to(dev, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                ro_t = model(xb, extra=True)[3][:, 0].float()
            ctx_t = critic_proto.extract_ctx(xb).float()
            ro_out[i0 : i0 + batch_size] = ro_t.half().cpu().numpy()
            ctx_out[i0 : i0 + batch_size] = ctx_t.half().cpu().numpy()
    return ro_out, ctx_out


def _batched_rollout_outcomes(
    snapshots: list[BalatroEnv],
    seeds: list[int],
    net: Any,
    dev: torch.device,
    *,
    batch_size: int = 1024,
    threads: int = 16,
    max_ep_steps: int = 650,
    amp: bool = True,
    greedy: bool = True,
    combat_solver: bool = False,
    desc: str = "CRN Rollouts",
) -> np.ndarray:
    total = len(snapshots)
    outcomes = np.zeros(total, dtype=np.float32)
    if total == 0:
        return outcomes

    cap = min(max(1, batch_size), total)
    use_jf = bool(getattr(net.model, "joker_filters", False))
    vec = BalatroVecEnv(cap, stake=8, threads=threads, reorder_mask=True, joker_filters=use_jf, endless_ante=8)
    pbar = tqdm(total=total, desc=desc, unit="ro", dynamic_ncols=True)
    try:
        model = net.model
        model.eval()
        pending = deque(range(total))
        slot_job = [-1] * cap
        slot_steps = np.zeros(cap, dtype=np.int32)
        slot_won = np.zeros(cap, dtype=bool)

        init_indices = [pending.popleft() for _ in range(min(cap, len(pending)))]
        o, info = vec.load_from_envs(
            [snapshots[j] for j in init_indices],
            [seeds[j] for j in init_indices],
        )
        for s_i, j_idx in enumerate(init_indices):
            slot_job[s_i] = j_idx
        active = np.array([1 if j >= 0 else 0 for j in slot_job], dtype=np.uint8)
        done_cnt = 0

        while any(j >= 0 for j in slot_job):
            x = torch.cat(
                [
                    torch.from_numpy(vec.obs_buffer).to(dev, non_blocking=True),
                    torch.from_numpy(o["selection"]).to(dev, non_blocking=True),
                ],
                dim=1,
            )
            m = torch.from_numpy(info["action_mask"]).to(dev, non_blocking=True)
            sp = torch.from_numpy(vec._specs).to(dev, non_blocking=True)
            hctx_np = vec._hctx
            hctx_t = torch.from_numpy(hctx_np).to(dev, non_blocking=True)
            with torch.inference_mode():
                a, _, _, pk, _, _ = model.act(
                    x, m, sp, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=greedy
                )
            a_np = a.cpu().numpy().astype(np.int32)
            pk_np = pk.cpu().numpy().astype(np.int32)
            if combat_solver:
                vec.apply_combat_solver(a_np, pk_np, active, full_combat=False, fast_guard=True)
            o, _, term, trunc, info = vec.step(a_np, pk_np)
            slot_steps += 1
            slot_won |= info["won"].astype(bool) | (info["ante"] > 8)

            done = (term | trunc | (slot_steps >= max_ep_steps)) & (active > 0)
            done_idx = np.flatnonzero(done)
            if len(done_idx):
                refill_slots: list[int] = []
                refill_envs: list[BalatroEnv] = []
                refill_seeds: list[int] = []
                for s_i in done_idx:
                    si = int(s_i)
                    outcomes[slot_job[si]] = 1.0 if bool(slot_won[si]) else 0.0
                    done_cnt += 1
                    if pending:
                        nxt = pending.popleft()
                        slot_job[si] = nxt
                        slot_steps[si] = 0
                        slot_won[si] = False
                        refill_slots.append(si)
                        refill_envs.append(snapshots[nxt])
                        refill_seeds.append(seeds[nxt])
                    else:
                        slot_job[si] = -1
                        active[si] = 0
                if refill_slots:
                    o, info = vec.load_slots(refill_slots, refill_envs, refill_seeds)
                pbar.update(len(done_idx))
        return outcomes
    finally:
        pbar.close()
        vec.close()


def _sample_bu_pool_states(
    pool_path: Path, n_bu: int, rng: np.random.Generator, *, joker_filters: bool = False
) -> tuple[list[BalatroEnv], np.ndarray, np.ndarray]:
    rows: list[dict[str, Any]] = []
    with pool_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows or n_bu <= 0:
        return [], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)

    weights = np.ones(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        loc = str(r.get("location", ""))
        dk = str(r.get("deck", ""))
        if loc in ("SHOP", "BLIND_SELECT"):
            weights[i] *= 2.5
        if dk in ("b_black", "b_nebula", "b_anaglyph", "b_plasma"):
            weights[i] *= 1.8
    probs = weights / weights.sum()
    n_pick = min(int(n_bu * 1.25), len(rows))
    chosen_idx = rng.choice(len(rows), size=n_pick, replace=False, p=probs)

    envs: list[BalatroEnv] = []
    obs_list: list[np.ndarray] = []
    fold_ids: list[int] = []
    probe = BalatroEnv(reorder_mask=True, joker_filters=bool(joker_filters), obs_hide_face_down=True, disable_softlocks=True)
    try:
        for idx in tqdm(chosen_idx, desc="Load BU Pool", unit="st", dynamic_ncols=True):
            if len(envs) >= n_bu:
                break
            r = rows[int(idx)]
            try:
                probe.load_state_json(r["state_json"], auto_advance=False)
                st_name, ante, _, _, _, rwon, term = probe.status()
                if term or rwon or int(ante) > 8:
                    continue
                if int(probe.action_masks().sum()) < 1:
                    continue
                probe.write_obs()
                obs_list.append(probe.full_obs.astype(np.float32).copy())
                envs.append(probe.clone_env())
                fold_ids.append(abs(hash(str(r.get("run_id", idx)))) % 1_000_000)
            except Exception:
                continue
    finally:
        probe.close()
    if not envs:
        return [], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    return envs, np.stack(obs_list, axis=0), np.asarray(fold_ids, dtype=np.int64)


def _collect_mc_and_pairs(
    net: Any,
    critic_proto: DetachedEnsembleCritic,
    dev: torch.device,
    *,
    n_games: int,
    n_pairs: int,
    pair_worlds: int,
    seed: int,
    threads: int,
    batch_games: int = 256,
    amp: bool = True,
    greedy: bool = True,
    combat_solver: bool = False,
    mc_cache_path: Path | None = None,
    cache_meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collects MC `(ro, ctx)` trajectories in fp16 + counterfactual sibling CRN pairs.

    Extracts `(ro, ctx)` directly into fp16 per step instead of buffering raw 9.5k-float
    observations in RAM (~27x smaller: ~0.75 GB vs ~41 GB peak on 2,400 games).
    """
    rng = np.random.default_rng(seed + 4242)
    cap = min(max(32, batch_games), max(32, n_games))
    decks_cycle = list(DECKS) + ["b_black", "b_nebula", "b_anaglyph", "b_plasma"]
    use_jf = bool(getattr(net.model, "joker_filters", False))
    vec = BalatroVecEnv(cap, stake=8, threads=threads, reorder_mask=True, joker_filters=use_jf, endless_ante=8)
    model = net.model
    model.eval()

    ro_chunks: list[np.ndarray] = []
    ctx_chunks: list[np.ndarray] = []
    y_rows: list[float] = []
    sf_rows: list[int] = []
    wt_rows: list[float] = []
    n_mc_rows = 0
    cf_pairs: list[tuple[BalatroEnv, np.ndarray, BalatroEnv, np.ndarray, int]] = []

    ep_ro: list[list[np.ndarray]] = [[] for _ in range(cap)]
    ep_ctx: list[list[np.ndarray]] = [[] for _ in range(cap)]
    ep_wt: list[list[float]] = [[] for _ in range(cap)]
    ep_gid: list[int] = list(range(cap))
    ep_steps = np.zeros(cap, dtype=np.int32)
    ep_won = np.zeros(cap, dtype=bool)
    next_gid = cap
    done_games = 0
    wins = 0

    try:
        for s_i in range(cap):
            vec.set_deck(s_i, decks_cycle[s_i % len(decks_cycle)], 8)
        o, info = vec.reset(seeds=np.arange(seed, seed + cap, dtype=np.uint64))
        pbar = tqdm(total=n_games, desc="Collect MC+Pairs", unit="game", dynamic_ncols=True)
        sc_off = 0
        try:
            while done_games < n_games:
                obs_raw = vec.obs_buffer
                sel_raw = o["selection"]
                full_obs = np.concatenate([obs_raw, sel_raw], axis=1)
                masks = info["action_mask"]
                st_ids = np.argmax(obs_raw[:, sc_off : sc_off + 10], axis=1)
                antes = np.rint(obs_raw[:, sc_off + 10]).astype(np.int32)
                is_macro = np.isin(st_ids, (0, 3, 4, 5, 6, 7, 8))  # BlindSelect, Shop, Pack

                # Select macro states (100%) and subsampled combat (15%) for fp16 feature extraction
                rec_slots: list[int] = []
                rec_wt: list[float] = []
                for s_i in range(cap):
                    if ep_gid[s_i] >= n_games:
                        continue
                    if is_macro[s_i]:
                        rec_slots.append(s_i)
                        rec_wt.append(1.0)
                    elif float(rng.random()) < 0.15:
                        rec_slots.append(s_i)
                        rec_wt.append(0.5)

                # Harvest counterfactual sibling pairs on Ante 1-6 Shop/BlindSelect
                if len(cf_pairs) < n_pairs:
                    for s_i in range(cap):
                        if len(cf_pairs) >= n_pairs:
                            break
                        if st_ids[s_i] not in (0, 3) or not (1 <= int(antes[s_i]) <= 6):
                            continue
                        if float(rng.random()) > 0.03:
                            continue
                        legal = np.flatnonzero(masks[s_i])
                        no_pick = [
                            int(ai)
                            for ai in legal
                            if int(model.sel_vmap[ai].item()) < 0
                            or int(vec._specs[s_i, int(model.sel_vmap[ai].item()), 1]) < 0
                        ]
                        if len(no_pick) < 2:
                            continue
                        a1, a2 = rng.choice(no_pick, size=2, replace=False)
                        snap = vec.snapshot_slot(s_i)
                        e1 = snap.clone_env()
                        _, _, t1, _, i1 = e1.step(int(a1))
                        e2 = snap.clone_env()
                        _, _, t2, _, i2 = e2.step(int(a2))
                        snap.close()
                        if (not t1 and not i1.get("illegal")) and (not t2 and not i2.get("illegal")):
                            e1.write_obs()
                            e2.write_obs()
                            cf_pairs.append(
                                (
                                    e1,
                                    e1.full_obs.astype(np.float32).copy(),
                                    e2,
                                    e2.full_obs.astype(np.float32).copy(),
                                    int(seed + ep_gid[s_i]),
                                )
                            )
                        else:
                            e1.close()
                            e2.close()

                x_t = torch.from_numpy(full_obs).to(dev, non_blocking=True)
                m_t = torch.from_numpy(masks).to(dev, non_blocking=True)
                sp_t = torch.from_numpy(vec._specs).to(dev, non_blocking=True)
                hctx_np = vec._hctx
                hctx_t = torch.from_numpy(hctx_np).to(dev, non_blocking=True)
                with torch.inference_mode():
                    if rec_slots:
                        r_idx = torch.tensor(rec_slots, dtype=torch.long, device=dev)
                        x_rec = x_t.index_select(0, r_idx)
                        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                            ro_rec = model(x_rec, extra=True)[3][:, 0].float()
                        ctx_rec = critic_proto.extract_ctx(x_rec).float()
                        ro_rec_np = ro_rec.half().cpu().numpy()
                        ctx_rec_np = ctx_rec.half().cpu().numpy()
                        for k, s_i in enumerate(rec_slots):
                            ep_ro[s_i].append(ro_rec_np[k])
                            ep_ctx[s_i].append(ctx_rec_np[k])
                            ep_wt[s_i].append(rec_wt[k])
                    a_t, _, _, pk_t, _, _ = model.act(
                        x_t, m_t, sp_t, hctx_t, hctx_np,
                        amp=amp, pick_fn=net.pick_roll, greedy=greedy,
                        action_temp=1.0,
                    )
                a_np = a_t.cpu().numpy().astype(np.int32)
                pk_np = pk_t.cpu().numpy().astype(np.int32)
                if combat_solver:
                    vec.apply_combat_solver(a_np, pk_np, None, full_combat=False, fast_guard=True)

                o, _, term, trunc, info = vec.step(a_np, pk_np)
                ep_steps += 1
                ep_won |= info["won"].astype(bool) | (info["ante"] > 8)
                done = term | trunc | (ep_steps >= 650)
                refill_idxs: list[int] = []
                refill_envs: list[BalatroEnv] = []
                refill_seeds: list[int] = []
                for s_i in np.flatnonzero(done):
                    si = int(s_i)
                    gid = ep_gid[si]
                    if gid < n_games and ep_ro[si]:
                        y_val = 1.0 if bool(ep_won[si]) else 0.0
                        if y_val > 0.5:
                            wins += 1
                        k_len = len(ep_ro[si])
                        ro_chunks.append(np.stack(ep_ro[si], axis=0))
                        ctx_chunks.append(np.stack(ep_ctx[si], axis=0))
                        y_rows.extend([y_val] * k_len)
                        sf_rows.extend([int(seed + gid)] * k_len)
                        wt_rows.extend(ep_wt[si])
                        n_mc_rows += k_len
                        done_games += 1
                        pbar.update(1)
                        pbar.set_postfix_str(f"wr={wins / max(1, done_games):.1%} st={n_mc_rows} pr={len(cf_pairs)}", refresh=False)
                    ep_ro[si].clear()
                    ep_ctx[si].clear()
                    ep_wt[si].clear()
                    ep_steps[si] = 0
                    ep_won[si] = False
                    ep_gid[si] = next_gid
                    ndk = decks_cycle[next_gid % len(decks_cycle)]
                    vec.set_deck(si, ndk, 8)
                    ev_r = BalatroEnv(deck=ndk, stake=8, max_steps=650, endless_ante=8, reorder_mask=True, joker_filters=use_jf, obs_hide_face_down=True, disable_softlocks=True)
                    ev_r.reset(seed=int(seed + next_gid))
                    refill_idxs.append(si)
                    refill_envs.append(ev_r)
                    refill_seeds.append(int(seed + next_gid))
                    next_gid += 1
                if refill_idxs:
                    o, info = vec.load_slots(refill_idxs, refill_envs, refill_seeds)
                    for ev_r in refill_envs:
                        ev_r.close()
        finally:
            pbar.close()
    finally:
        vec.close()

    if ro_chunks:
        mc_ro = np.concatenate(ro_chunks, axis=0)
        mc_ctx = np.concatenate(ctx_chunks, axis=0)
        ro_chunks.clear()
        ctx_chunks.clear()
    else:
        mc_ro = np.empty((0, critic_proto.d_ro), dtype=np.float16)
        mc_ctx = np.empty((0, critic_proto.d_ctx), dtype=np.float16)
    mc_y = np.asarray(y_rows, dtype=np.float32)
    mc_sf = np.asarray(sf_rows, dtype=np.int64)
    mc_wt = np.asarray(wt_rows, dtype=np.float32)

    if mc_cache_path is not None:
        mc_cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(cache_meta or {})
        payload.update(
            {
                "mc_ro": torch.from_numpy(mc_ro),
                "mc_ctx": torch.from_numpy(mc_ctx),
                "mc_y": torch.from_numpy(mc_y),
                "mc_sf": torch.from_numpy(mc_sf),
                "mc_wt": torch.from_numpy(mc_wt),
            }
        )
        torch.save(payload, mc_cache_path)
        print(f"[DetachedCritic] Checkpointed MC features ({len(mc_y)} rows) -> {mc_cache_path}", flush=True)

    # Roll out counterfactual pairs with shared CRN worlds
    p_envs: list[BalatroEnv] = []
    p_seeds: list[int] = []
    for e1, _, e2, _, _ in cf_pairs:
        w_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(pair_worlds)]
        for ev in (e1, e2):
            for ws in w_seeds:
                p_envs.append(ev)
                p_seeds.append(ws)
    if p_envs:
        p_out = _batched_rollout_outcomes(
            p_envs,
            p_seeds,
            net,
            dev,
            batch_size=min(1024, len(p_envs)),
            threads=threads,
            amp=amp,
            greedy=greedy,
            combat_solver=combat_solver,
            desc="Pair CRN Rollouts",
        ).reshape(len(cf_pairs), 2, pair_worlds)
        p_q = p_out.mean(axis=2)
        p_o1 = np.stack([c[1] for c in cf_pairs], axis=0)
        p_o2 = np.stack([c[3] for c in cf_pairs], axis=0)
        p_sf = np.array([c[4] for c in cf_pairs], dtype=np.int64)
        for e1, _, e2, _, _ in cf_pairs:
            e1.close()
            e2.close()
        p_ro1, p_ctx1 = _extract_ro_ctx_batched(net.model, critic_proto, p_o1, dev, amp=amp)
        p_ro2, p_ctx2 = _extract_ro_ctx_batched(net.model, critic_proto, p_o2, dev, amp=amp)
    else:
        p_ro1 = np.empty((0, critic_proto.d_ro), dtype=np.float16)
        p_ctx1 = np.empty((0, critic_proto.d_ctx), dtype=np.float16)
        p_ro2 = np.empty((0, critic_proto.d_ro), dtype=np.float16)
        p_ctx2 = np.empty((0, critic_proto.d_ctx), dtype=np.float16)
        p_q = np.empty((0, 2), dtype=np.float32)
        p_sf = np.empty(0, dtype=np.int64)

    return mc_ro, mc_ctx, mc_y, mc_sf, mc_wt, p_ro1, p_ctx1, p_ro2, p_ctx2, p_q, p_sf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train standalone DetachedEnsembleCritic with BU Reanalyze + StED.")
    p.add_argument("--weights", required=True, help="Frozen policy backbone checkpoint.")
    p.add_argument("--out", required=True, help="Output DetachedEnsembleCritic .pt path.")
    p.add_argument("--cache", default="", help="Optional cache .pt path to reuse collected (ro, ctx) features.")
    p.add_argument("--pool-jsonl", default="training/weights/scraped_start_pool/pool_states.jsonl")
    p.add_argument("--n-bu", type=int, default=2500)
    p.add_argument("--bu-worlds", type=int, default=16)
    p.add_argument("--bu-weight", type=float, default=3.0)
    p.add_argument("--n-games", type=int, default=2400)
    p.add_argument("--n-pairs", type=int, default=600)
    p.add_argument("--pair-worlds", type=int, default=16)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--lambda-rank", type=float, default=0.35)
    p.add_argument("--rank-margin", type=float, default=0.02)
    p.add_argument("--cal-ql-alpha", type=float, default=0.0, help="Optional conservative offset penalty on BU states (<=0.10).")
    p.add_argument("--combat-solver", action="store_true", help="Enable Rust combat solver during MC/CRN rollouts (default off to match raw greedy).")
    p.add_argument("--no-greedy", action="store_true", help="Use sampled rollouts instead of greedy rollouts for CRN target estimation.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    groups, _ = obs_layout()
    ctx_slices = extract_ctx_slices(groups)
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=False)
    net.model.eval()
    net.model.requires_grad_(False)
    d_ro = int(net.config.get("d_model", 512))

    critic = DetachedEnsembleCritic(
        d_ro=d_ro,
        ctx_slices=ctx_slices,
        n_folds=args.n_folds,
        hidden=args.hidden,
        dropout=args.dropout,
        critic_type="hl_gauss_pwin",
    ).to(dev)

    cache_p = Path(args.cache) if args.cache else None
    req_greedy = not bool(args.no_greedy)
    req_solver = bool(args.combat_solver)
    if cache_p is not None and cache_p.exists():
        print(f"[DetachedCritic] Loading cached features from {cache_p}", flush=True)
        cache = torch.load(cache_p, map_location="cpu", weights_only=False)
        c_greedy = cache.get("greedy")
        c_solver = cache.get("combat_solver")
        if (c_greedy is not None and bool(c_greedy) != req_greedy) or (c_solver is not None and bool(c_solver) != req_solver):
            raise ValueError(
                f"Cached features at {cache_p} have greedy={c_greedy}, combat_solver={c_solver}, "
                f"which mismatches CLI greedy={req_greedy}, combat_solver={req_solver}. Delete cache or pass a new --cache path."
            )
    else:
        rng = np.random.default_rng(args.seed)
        print(f"[DetachedCritic] Collecting BU Reanalyze ({args.n_bu} x K={args.bu_worlds}) + MC ({args.n_games}g) + Pairs ({args.n_pairs} x K={args.pair_worlds})...", flush=True)
        use_jf = bool(getattr(net.model, "joker_filters", False))
        cache_meta = {"weights": str(args.weights), "greedy": req_greedy, "combat_solver": req_solver}
        bu_cache_p = cache_p.with_suffix(".bu.pt") if cache_p is not None else None
        mc_cache_p = cache_p.with_suffix(".mc.pt") if cache_p is not None else None

        bu_loaded = False
        if bu_cache_p is not None and bu_cache_p.exists():
            bu_ck = torch.load(bu_cache_p, map_location="cpu", weights_only=False)
            if (
                str(bu_ck.get("weights", "")) == str(args.weights)
                and bool(bu_ck.get("greedy", req_greedy)) == req_greedy
                and bool(bu_ck.get("combat_solver", req_solver)) == req_solver
            ):
                bu_ro = bu_ck["bu_ro"].numpy()
                bu_ctx = bu_ck["bu_ctx"].numpy()
                bu_y = bu_ck["bu_y"].numpy()
                bu_sf = bu_ck["bu_sf"].numpy()
                bu_loaded = True
                print(f"[DetachedCritic] Resumed cached BU features ({len(bu_y)} rows) from {bu_cache_p}", flush=True)

        if not bu_loaded:
            bu_envs, bu_obs, bu_sf = _sample_bu_pool_states(Path(args.pool_jsonl), args.n_bu, rng, joker_filters=use_jf)
            bu_roll_envs: list[BalatroEnv] = []
            bu_roll_seeds: list[int] = []
            for ev in bu_envs:
                for w in range(args.bu_worlds):
                    bu_roll_envs.append(ev)
                    bu_roll_seeds.append(int(rng.integers(1, 2**31 - 1)))
            if bu_roll_envs:
                bu_out = _batched_rollout_outcomes(
                    bu_roll_envs,
                    bu_roll_seeds,
                    net,
                    dev,
                    batch_size=min(1024, len(bu_roll_envs)),
                    threads=args.threads,
                    amp=amp,
                    greedy=not args.no_greedy,
                    combat_solver=bool(args.combat_solver),
                    desc="BU Reanalyze",
                ).reshape(len(bu_envs), args.bu_worlds)
                bu_y = bu_out.mean(axis=1).astype(np.float32)
                for ev in bu_envs:
                    ev.close()
                bu_ro, bu_ctx = _extract_ro_ctx_batched(net.model, critic, bu_obs, dev, amp=amp)
                del bu_obs
            else:
                bu_ro = np.empty((0, critic.d_ro), dtype=np.float16)
                bu_ctx = np.empty((0, critic.d_ctx), dtype=np.float16)
                bu_y = np.empty(0, dtype=np.float32)
            if bu_cache_p is not None:
                bu_cache_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        **cache_meta,
                        "bu_ro": torch.from_numpy(bu_ro),
                        "bu_ctx": torch.from_numpy(bu_ctx),
                        "bu_y": torch.from_numpy(bu_y),
                        "bu_sf": torch.from_numpy(bu_sf),
                    },
                    bu_cache_p,
                )
                print(f"[DetachedCritic] Checkpointed BU features ({len(bu_y)} rows) -> {bu_cache_p}", flush=True)

        mc_ro, mc_ctx, mc_y, mc_sf, mc_wt, p_ro1, p_ctx1, p_ro2, p_ctx2, p_q, p_sf = _collect_mc_and_pairs(
            net,
            critic,
            dev,
            n_games=args.n_games,
            n_pairs=args.n_pairs,
            pair_worlds=args.pair_worlds,
            seed=args.seed,
            threads=args.threads,
            amp=amp,
            greedy=not args.no_greedy,
            combat_solver=bool(args.combat_solver),
            mc_cache_path=mc_cache_p,
            cache_meta=cache_meta,
        )

        cache = {
            **cache_meta,
            "bu_ro": torch.from_numpy(bu_ro),
            "bu_ctx": torch.from_numpy(bu_ctx),
            "bu_y": torch.from_numpy(bu_y),
            "bu_sf": torch.from_numpy(bu_sf),
            "mc_ro": torch.from_numpy(mc_ro),
            "mc_ctx": torch.from_numpy(mc_ctx),
            "mc_y": torch.from_numpy(mc_y),
            "mc_sf": torch.from_numpy(mc_sf),
            "mc_wt": torch.from_numpy(mc_wt),
            "p_ro1": torch.from_numpy(p_ro1),
            "p_ctx1": torch.from_numpy(p_ctx1),
            "p_ro2": torch.from_numpy(p_ro2),
            "p_ctx2": torch.from_numpy(p_ctx2),
            "p_q": torch.from_numpy(p_q),
            "p_sf": torch.from_numpy(p_sf),
        }
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, cache_p)
            for tmp_p in (bu_cache_p, mc_cache_p):
                if tmp_p is not None and tmp_p.exists():
                    tmp_p.unlink()
            print(f"[DetachedCritic] Saved cache to {cache_p} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Assemble combined training tensors (keep on GPU since fp16 features are tiny: ~300-700 MB!)
    mc_ro = cache["mc_ro"]
    mc_ctx = cache["mc_ctx"]
    mc_y = cache["mc_y"]
    mc_sf = cache["mc_sf"]
    mc_wt = cache["mc_wt"]
    bu_ro = cache["bu_ro"]
    bu_ctx = cache["bu_ctx"]
    bu_y = cache["bu_y"]
    bu_sf = cache["bu_sf"]
    is_bu = torch.zeros(len(mc_y), dtype=torch.bool)
    if len(bu_y) > 0:
        # Optional Cal-QL conservative shift only on BU states
        bu_y_adj = (bu_y - float(args.cal_ql_alpha)).clamp(0.0, 1.0) if args.cal_ql_alpha > 0.0 else bu_y
        all_ro = torch.cat([mc_ro, bu_ro], dim=0).to(dev)
        all_ctx = torch.cat([mc_ctx, bu_ctx], dim=0).to(dev)
        all_y = torch.cat([mc_y, bu_y_adj], dim=0).to(dev)
        all_sf = torch.cat([mc_sf, bu_sf], dim=0).to(dev)
        all_wt = torch.cat([mc_wt, torch.full((len(bu_y),), float(args.bu_weight))], dim=0).to(dev)
        is_bu = torch.cat([is_bu, torch.ones(len(bu_y), dtype=torch.bool)], dim=0).to(dev)
    else:
        all_ro = mc_ro.to(dev)
        all_ctx = mc_ctx.to(dev)
        all_y = mc_y.to(dev)
        all_sf = mc_sf.to(dev)
        all_wt = mc_wt.to(dev)
        is_bu = is_bu.to(dev)

    # Keep a clean held-out 10% BU validation check + StED ranking pairs
    p_ro1 = cache["p_ro1"].to(dev)
    p_ctx1 = cache["p_ctx1"].to(dev)
    p_ro2 = cache["p_ro2"].to(dev)
    p_ctx2 = cache["p_ctx2"].to(dev)
    p_q = cache["p_q"].to(dev)
    p_sf = cache["p_sf"].to(dev)
    if len(p_q) > 0:
        p_dq = p_q[:, 0] - p_q[:, 1]
        p_keep = p_dq.abs() >= 0.05
        p_ro1, p_ctx1, p_ro2, p_ctx2, p_q, p_sf, p_dq = (
            p_ro1[p_keep], p_ctx1[p_keep], p_ro2[p_keep], p_ctx2[p_keep], p_q[p_keep], p_sf[p_keep], p_dq[p_keep]
        )

    n_tot = all_ro.shape[0]
    print(f"[DetachedCritic] Training {args.n_folds} folds on n={n_tot} (MC={len(mc_y)}, BU={len(bu_y)}, sig_pairs={len(p_q)})", flush=True)

    opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    best_score = float("inf")
    best_state = None
    best_metrics: dict[str, float] = {}
    bsz = min(args.batch_size, n_tot)

    for ep in range(1, args.epochs + 1):
        critic.train()
        perm = torch.randperm(n_tot, device=dev)
        loss_sum = 0.0
        brier_sum = 0.0
        rank_sum = 0.0
        steps = 0
        for i0 in range(0, n_tot, bsz):
            idx = perm[i0 : i0 + bsz]
            logits = critic.forward_fold_logits(all_ro[idx].float(), ctx=all_ctx[idx].float())
            loss_ce, brier = critic.loss_hl_gauss(logits, all_y[idx], all_sf[idx], weights=all_wt[idx])
            loss = loss_ce

            r_val = 0.0
            if args.lambda_rank > 0.0 and len(p_q) >= 8:
                pb = torch.randint(0, len(p_q), (min(256, len(p_q)),), device=dev)
                l1 = critic.forward_fold_logits(p_ro1[pb].float(), ctx=p_ctx1[pb].float())
                l2 = critic.forward_fold_logits(p_ro2[pb].float(), ctx=p_ctx2[pb].float())
                v1 = critic.values_from_logits(l1)
                v2 = critic.values_from_logits(l2)
                oof_p = critic._oof_mask(len(pb), dev, p_sf[pb])
                dq = p_dq[pb]
                sgn = torch.sign(dq)[:, None]
                pw = (dq.abs() / 0.15).clamp(0.5, 2.0)[:, None]
                hinge = F.relu(float(args.rank_margin) - sgn * (v1 - v2))
                loss_r = (hinge * oof_p * pw).sum() / (oof_p * pw).sum().clamp(min=1.0)
                loss = loss + float(args.lambda_rank) * loss_r
                r_val = float(loss_r.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss_ce.item())
            brier_sum += brier
            rank_sum += r_val
            steps += 1
        sched.step()

        critic.eval()
        with torch.no_grad():
            # STRICT held-out OOF evaluation: fold e == seed % E NEVER saw seed during training!
            def _eval_strict_oof_rmse(ro_t: torch.Tensor, ctx_t: torch.Tensor, y_t: torch.Tensor, sf_t: torch.Tensor) -> float:
                if len(y_t) == 0:
                    return float("nan")
                preds = []
                for j0 in range(0, len(y_t), 4096):
                    lg = critic.forward_fold_logits(ro_t[j0 : j0 + 4096].float(), ctx=ctx_t[j0 : j0 + 4096].float())
                    vv = critic.values_from_logits(lg)
                    fidx = (sf_t[j0 : j0 + 4096] % critic.n_folds).long()
                    preds.append(vv.gather(1, fidx[:, None]).squeeze(1))
                pv = torch.cat(preds, dim=0)
                return float(((pv - y_t.float()) ** 2).mean().sqrt().item())

            bu_rmse = _eval_strict_oof_rmse(bu_ro.to(dev), bu_ctx.to(dev), bu_y.to(dev), bu_sf.to(dev))
            mc_idx = torch.arange(0, len(mc_y), max(1, len(mc_y) // 20000))
            mc_rmse = _eval_strict_oof_rmse(mc_ro[mc_idx].to(dev), mc_ctx[mc_idx].to(dev), mc_y[mc_idx].to(dev), mc_sf[mc_idx].to(dev))
            pair_acc = float("nan")
            if len(p_q) > 0:
                fidx_p = (p_sf % critic.n_folds).long()
                vv1 = critic.values_from_logits(critic.forward_fold_logits(p_ro1.float(), ctx=p_ctx1.float()))
                vv2 = critic.values_from_logits(critic.forward_fold_logits(p_ro2.float(), ctx=p_ctx2.float()))
                pv1 = vv1.gather(1, fidx_p[:, None]).squeeze(1)
                pv2 = vv2.gather(1, fidx_p[:, None]).squeeze(1)
                pair_acc = float((torch.sign(pv1 - pv2) == torch.sign(p_dq)).float().mean().item())

        score = (bu_rmse if math.isfinite(bu_rmse) else mc_rmse) + 0.5 * mc_rmse
        if score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
            best_metrics = {"ep": float(ep), "bu_oof_rmse": bu_rmse, "mc_oof_rmse": mc_rmse, "pair_oof_acc": pair_acc}
        print(
            f"[ep {ep:02d}/{args.epochs}] ce={loss_sum/max(1,steps):.4f} rk={rank_sum/max(1,steps):.4f} "
            f"brier={brier_sum/max(1,steps):.4f} | bu_oof_rmse={bu_rmse:.4f} mc_oof_rmse={mc_rmse:.4f} pair_acc={pair_acc:.1%} "
            f"lr={opt.param_groups[0]['lr']:.2e}",
            flush=True,
        )

    if best_state is not None:
        critic.load_state_dict(best_state)
    save_detached_critic(
        args.out,
        critic,
        meta={"weights": str(args.weights), "best_metrics": best_metrics, "n_bu": len(bu_y), "n_mc": len(mc_y), "n_pairs": len(p_q)},
    )
    print(f"[DetachedCritic] Saved best critic (ep={int(best_metrics.get('ep', 0))}, bu_oof_rmse={best_metrics.get('bu_oof_rmse', float('nan')):.4f}, pair_acc={best_metrics.get('pair_oof_acc', float('nan')):.1%}) -> {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
