"""Vectorized Gold-Stake evaluation across all 15 Balatro decks via `antezero_sim`.

Can be imported by Behavior Cloning / Critic Warmup / PPO loops (`evaluate_policy`) or run
standalone:
    python -m training.reinforcement.eval --weights training/weights/bc_run1/best.pt --episodes 300
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..models.io import build_policy
from ..sim.env import BalatroVecEnv, DECKS, obs_layout
from .combat_weights import CombatWeightsEstimator
from .utility_swap import apply_tactical_assist_batch


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Returns `(rate, low, high)` 95% Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True, slots=True)
class EvalResult:
    episodes: int
    wins: int
    win_rate: float
    ci_low: float
    ci_high: float
    mean_ante: float
    mean_blinds: float
    elapsed_sec: float
    per_deck: dict[str, dict[str, float]]
    ante_hist: dict[str, list[int]] = field(default_factory=dict)
    loss_ante_hist: dict[str, list[int]] = field(default_factory=dict)
    solver_stats: dict[str, int] = field(default_factory=dict)


@torch.no_grad()
def run_eval_episodes(
    net,
    device: torch.device,
    *,
    episodes: int = 120,
    greedy: bool = True,
    stake: int = 8,
    decks: list[str] | tuple[str, ...] = DECKS,
    num_envs: int | None = None,
    threads: int = 16,
    max_steps: int = 2000,
    seed: int = 100_000,
    amp: bool = True,
    reorder_mask: bool = False,
    joker_filters: bool | None = None,
    tactical_assist: bool = False,
    combat_solver: bool = False,
    full_combat: bool = False,
    fast_guard: bool = False,
    combat_weights: bool = False,
    combat_net: Any | None = None,
    combat_ante_max: int = 0,
    deck_nets: dict[str, Any] | None = None,
    progress: bool = True,
) -> EvalResult:
    """Runs `episodes` complete games across `decks` at `stake` in parallel `BalatroVecEnv`."""
    t0 = time.perf_counter()
    if isinstance(decks, str):
        decks_list = [d.strip() for d in decks.split(",") if d.strip()] or list(DECKS)
    else:
        decks_list = list(decks)
    n_envs = int(num_envs if num_envs is not None else min(max(len(decks_list), episodes), 256))
    use_jf = bool(getattr(net.model, "joker_filters", False) if joker_filters is None else joker_filters)
    if deck_nets and joker_filters is None:
        for dk_k, dn in deck_nets.items():
            if dk_k in decks_list and bool(getattr(dn.model, "joker_filters", False)) != use_jf:
                raise ValueError(
                    f"Deck specialist {dk_k!r} has joker_filters={getattr(dn.model, 'joker_filters', False)} "
                    f"which mismatches default model joker_filters={use_jf}; pass --joker-filters explicitly or align checkpoints."
                )
    vec = BalatroVecEnv(
        n_envs,
        deck=decks_list[0],
        stake=stake,
        max_steps=max_steps,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=seed,
        reorder_mask=reorder_mask,
        joker_filters=use_jf,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )

    # Assign fixed deck per slot once before reset (never reassign mid-loop, since step_all auto-resets before set_deck)
    env_decks = [decks_list[i % len(decks_list)] for i in range(n_envs)]
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    o, info = vec.reset()
    model = net.model
    was_training = model.training
    model.eval()
    # Precompute deck-routed slot groups when specialist models are supplied (`--deck-weights`).
    routed_groups: list[tuple[Any, np.ndarray, torch.Tensor]] = []
    routed_was_training: list[tuple[Any, bool]] = []
    if deck_nets:
        by_id: dict[int, tuple[Any, list[int]]] = {}
        for i, d in enumerate(env_decks):
            snet = deck_nets.get(d, net)
            sid = id(snet)
            if sid not in by_id:
                by_id[sid] = (snet, [])
            by_id[sid][1].append(i)
        if len(by_id) > 1 or next(iter(by_id.values()))[0] is not net:
            for snet, idxs in by_id.values():
                if snet is not net:
                    routed_was_training.append((snet.model, snet.model.training))
                    snet.model.eval()
                idx_np = np.asarray(idxs, dtype=np.int64)
                routed_groups.append((snet, idx_np, torch.from_numpy(idx_np).to(device)))
    gmap = dict(getattr(model, "g", {}))
    use_amp = bool(amp and device.type == "cuda")

    base_ep, rem_ep = divmod(int(episodes), len(decks_list))
    deck_target: dict[str, int] = {
        d: base_ep + (1 if idx < rem_ep else 0) for idx, d in enumerate(decks_list)
    }
    # Assign exact per-slot quotas up front so fast-losing slots cannot steal
    # quota from slower winning runs in other slots of the same deck.
    deck_slots: dict[str, list[int]] = {d: [] for d in decks_list}
    for i, d in enumerate(env_decks):
        deck_slots[d].append(i)
    slot_target = [0] * n_envs
    for d, slots in deck_slots.items():
        q_base, q_rem = divmod(deck_target[d], len(slots))
        for rank, s_idx in enumerate(slots):
            slot_target[s_idx] = q_base + (1 if rank < q_rem else 0)
    slot_done = [0] * n_envs
    total_target = sum(slot_target)

    deck_stats: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in decks_list
    }
    ante_hist: dict[str, list[int]] = {d: [0] * 8 for d in decks_list}
    loss_ante_hist: dict[str, list[int]] = {d: [0] * 8 for d in decks_list}
    ep_blinds = np.zeros(n_envs, dtype=np.int32)
    prev_round = np.zeros(n_envs, dtype=np.int32)
    done_games = 0
    done_wins = 0
    step_i = 0
    max_slot_games = max(slot_target, default=1)
    max_loop_steps = max_slot_games * max_steps * 2

    pbar = None
    if progress:
        try:
            from tqdm import tqdm

            mode = "Greedy" if greedy else "Sampled"
            pbar = tqdm(total=total_target, desc=f"Eval {mode} (S{stake})", unit="game", dynamic_ncols=True)
        except ImportError:
            pbar = None

    solver_counts = [0, 0, 0, 0]
    w_est = (
        CombatWeightsEstimator(
            model,
            device,
            n_envs,
            critic_is_pwin=(getattr(model, "critic_type", "") == "hl_gauss_pwin"),
            amp=use_amp,
        )
        if (combat_solver and combat_weights)
        else None
    )
    try:
        while done_games < total_target and step_i < max_loop_steps:
            step_i += 1
            obs_t = torch.cat(
                [
                    torch.from_numpy(vec.obs_buffer).to(device),
                    torch.from_numpy(o["selection"]).to(device),
                ],
                dim=1,
            )
            mask_t = torch.from_numpy(info["action_mask"]).to(device)
            spec_t = torch.from_numpy(info["sel_spec"]).to(device).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(device)

            cm_target = combat_net if combat_net is not None else (net if getattr(model, "combat_scorer", None) is not None else None)
            if routed_groups:
                bsz_ev = obs_t.shape[0]
                a = torch.zeros(bsz_ev, dtype=torch.long, device=device)
                pk = torch.full((bsz_ev, 5), -1, dtype=torch.long, device=device)
                for snet, idx_np, idx_t in routed_groups:
                    s_a, _, _, s_pk, _, _ = snet.model.act(
                        obs_t.index_select(0, idx_t),
                        mask_t.index_select(0, idx_t),
                        spec_t.index_select(0, idx_t),
                        hctx_t.index_select(0, idx_t),
                        info["hand_ctx"][idx_np],
                        amp=use_amp,
                        pick_fn=snet.pick_roll,
                        greedy=greedy,
                    )
                    a[idx_t] = s_a
                    pk[idx_t] = s_pk
            elif cm_target is not None and "scalars" in gmap:
                sc_off_ev = gmap["scalars"][0]
                is_sh_ev = np.argmax(vec.obs_buffer[:, sc_off_ev : sc_off_ev + 10], axis=1) == 1
                if combat_ante_max > 0:
                    ante_ev = np.rint(vec.obs_buffer[:, sc_off_ev + 10]).astype(np.int32)
                    is_sh_ev = is_sh_ev & (ante_ev <= int(combat_ante_max))
                sh_i = np.flatnonzero(is_sh_ev)
                ma_i = np.flatnonzero(~is_sh_ev)
                bsz_ev = obs_t.shape[0]
                a = torch.zeros(bsz_ev, dtype=torch.long, device=device)
                pk = torch.full((bsz_ev, 5), -1, dtype=torch.long, device=device)
                if len(ma_i) > 0:
                    ma_t = torch.from_numpy(ma_i.astype(np.int64)).to(device)
                    ma_a, _, _, ma_pk, _, _ = model.act(
                        obs_t.index_select(0, ma_t),
                        mask_t.index_select(0, ma_t),
                        spec_t.index_select(0, ma_t),
                        hctx_t.index_select(0, ma_t),
                        info["hand_ctx"][ma_i],
                        amp=use_amp,
                        pick_fn=net.pick_roll,
                        greedy=greedy,
                    )
                    a[ma_t] = ma_a
                    pk[ma_t] = ma_pk
                if len(sh_i) > 0:
                    cm = cm_target.model
                    cm.eval()
                    sh_t = torch.from_numpy(sh_i.astype(np.int64)).to(device)
                    if getattr(cm, "combat_scorer", None) is not None:
                        am_ev, ad_ev, aa_ev, ap_ev, af_ev, av_ev, _ = vec.write_combat_arms(sh_i)
                        ca, cpk, _, _ = cm.act_combat_arms(
                            obs_t.index_select(0, sh_t),
                            mask_t.index_select(0, sh_t),
                            spec_t.index_select(0, sh_t),
                            hctx_t.index_select(0, sh_t),
                            info["hand_ctx"][sh_i],
                            torch.from_numpy(am_ev).to(device),
                            torch.from_numpy(ad_ev).to(device),
                            torch.from_numpy(aa_ev).to(device),
                            torch.from_numpy(ap_ev).to(device),
                            torch.from_numpy(af_ev).to(device),
                            torch.from_numpy(av_ev).to(device),
                            amp=use_amp,
                            pick_fn=cm_target.pick_roll,
                            greedy=greedy,
                        )
                    else:
                        ca, _, _, cpk, _, _ = cm.act(
                            obs_t.index_select(0, sh_t),
                            mask_t.index_select(0, sh_t),
                            spec_t.index_select(0, sh_t),
                            hctx_t.index_select(0, sh_t),
                            info["hand_ctx"][sh_i],
                            amp=use_amp,
                            pick_fn=cm_target.pick_roll,
                            greedy=greedy,
                        )
                    a[sh_t] = ca
                    pk[sh_t] = cpk
            else:
                a, _, _, pk, _, _ = model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    info["hand_ctx"],
                    amp=use_amp,
                    pick_fn=net.pick_roll,
                    greedy=greedy,
                )
            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            if combat_solver:
                active_u8 = np.fromiter(
                    (1 if slot_done[i] < slot_target[i] else 0 for i in range(n_envs)),
                    dtype=np.uint8,
                    count=n_envs,
                )
                w_np = (
                    w_est.get_weights(vec.obs_buffer, o["selection"], obs_t, active_mask=(active_u8 > 0))
                    if w_est is not None
                    else None
                )
                c_sw, c_pl, c_di, c_re = vec.apply_combat_solver(
                    a_np, pk_np, active_u8, full_combat=full_combat, weights=w_np, fast_guard=fast_guard
                )
                solver_counts[0] += c_sw
                solver_counts[1] += c_pl
                solver_counts[2] += c_di
                solver_counts[3] += c_re
            elif tactical_assist:
                apply_tactical_assist_batch(vec.obs_buffer, info["action_mask"], info["hand_ctx"], a_np, pk_np, gmap)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc
            if w_est is not None and done.any():
                w_est.invalidate(done)
            ep_blinds += np.maximum(0, info["round"] - prev_round)
            prev_round = np.where(done, 0, info["round"])

            newly_done = 0
            for i in np.flatnonzero(done):
                if slot_done[i] < slot_target[i]:
                    d = env_decks[i]
                    ds = deck_stats[d]
                    won = bool(info["won"][i])
                    ante = int(info["ante"][i])
                    bl = int(ep_blinds[i])
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if won else 0.0
                    ds["ante_sum"] += float(ante)
                    ds["blinds_sum"] += float(bl)
                    a_idx = max(0, min(7, ante - 1))
                    ante_hist[d][a_idx] += 1
                    if not won:
                        loss_ante_hist[d][a_idx] += 1
                    slot_done[i] += 1
                    done_games += 1
                    done_wins += 1 if won else 0
                    newly_done += 1
                ep_blinds[i] = 0
            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()
        if was_training:
            model.train()
        for r_mod, r_was in routed_was_training:
            if r_was:
                r_mod.train()

    wins = int(sum(v["wins"] for v in deck_stats.values()))
    games = int(sum(v["games"] for v in deck_stats.values()))
    ante_sum = sum(v["ante_sum"] for v in deck_stats.values())
    blinds_sum = sum(v["blinds_sum"] for v in deck_stats.values())
    wr, lo, hi = wilson_ci(wins, games)

    per_deck: dict[str, dict[str, float]] = {}
    for d, v in deck_stats.items():
        g = max(1.0, v["games"])
        per_deck[d] = {
            "games": v["games"],
            "wins": v["wins"],
            "win_rate": (v["wins"] / g) if v["games"] > 0 else 0.0,
            "mean_ante": (v["ante_sum"] / g) if v["games"] > 0 else 0.0,
            "mean_blinds": (v["blinds_sum"] / g) if v["games"] > 0 else 0.0,
        }

    solver_stats = (
        {
            "utility_swaps": solver_counts[0],
            "plays": solver_counts[1],
            "discards": solver_counts[2],
            "combat_reorders": solver_counts[3],
        }
        if combat_solver
        else {}
    )
    return EvalResult(
        episodes=games,
        wins=wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        mean_ante=ante_sum / max(1, games),
        mean_blinds=blinds_sum / max(1, games),
        elapsed_sec=time.perf_counter() - t0,
        per_deck=per_deck,
        ante_hist=ante_hist,
        loss_ante_hist=loss_ante_hist,
        solver_stats=solver_stats,
    )


def evaluate_policy(
    net,
    device: torch.device,
    *,
    episodes: int = 120,
    stake: int = 8,
    decks: list[str] | tuple[str, ...] = DECKS,
    threads: int = 16,
    seed: int = 100_000,
    amp: bool = True,
    reorder_mask: bool = False,
    joker_filters: bool | None = None,
    tactical_assist: bool = False,
    combat_solver: bool = False,
    full_combat: bool = False,
    fast_guard: bool = False,
    combat_weights: bool = False,
    combat_net: Any | None = None,
    combat_ante_max: int = 0,
    deck_nets: dict[str, Any] | None = None,
    include_sampled: bool = True,
) -> dict[str, Any]:
    """Evaluates greedy (and optionally sampled) Gold-Stake performance across `decks`."""
    greedy_res = run_eval_episodes(
        net,
        device,
        episodes=episodes,
        greedy=True,
        stake=stake,
        decks=decks,
        threads=threads,
        seed=seed,
        amp=amp,
        reorder_mask=reorder_mask,
        joker_filters=joker_filters,
        tactical_assist=tactical_assist,
        combat_solver=combat_solver,
        full_combat=full_combat,
        fast_guard=fast_guard,
        combat_weights=combat_weights,
        combat_net=combat_net,
        combat_ante_max=combat_ante_max,
        deck_nets=deck_nets,
    )
    out: dict[str, Any] = {
        "greedy_win": greedy_res.win_rate,
        "greedy_ci": (greedy_res.ci_low, greedy_res.ci_high),
        "greedy_ante": greedy_res.mean_ante,
        "greedy_blinds": greedy_res.mean_blinds,
        "greedy_games": greedy_res.episodes,
        "greedy_per_deck": greedy_res.per_deck,
        "greedy_ante_hist": greedy_res.ante_hist,
        "greedy_loss_ante_hist": greedy_res.loss_ante_hist,
        "eval_sec": greedy_res.elapsed_sec,
    }
    if greedy_res.solver_stats:
        out["greedy_solver_stats"] = greedy_res.solver_stats
    if include_sampled:
        samp_res = run_eval_episodes(
            net,
            device,
            episodes=episodes,
            greedy=False,
            stake=stake,
            decks=decks,
            threads=threads,
            seed=seed + 50_000,
            amp=amp,
            reorder_mask=reorder_mask,
            joker_filters=joker_filters,
            tactical_assist=tactical_assist,
            combat_solver=combat_solver,
            full_combat=full_combat,
            fast_guard=fast_guard,
            combat_weights=combat_weights,
            combat_net=combat_net,
            combat_ante_max=combat_ante_max,
            deck_nets=deck_nets,
        )
        out["sampled_win"] = samp_res.win_rate
        out["sampled_ci"] = (samp_res.ci_low, samp_res.ci_high)
        out["sampled_ante"] = samp_res.mean_ante
        out["sampled_blinds"] = samp_res.mean_blinds
        out["eval_sec"] += samp_res.elapsed_sec
    return out


STAKE_LABELS: tuple[str, ...] = ("White", "Red", "Green", "Black", "Blue", "Purple", "Orange", "Gold")


@torch.no_grad()
def evaluate_all_stakes(
    net,
    device: torch.device,
    *,
    episodes_per_stake: int = 150,
    threads: int = 16,
    seed: int = 200_000,
    amp: bool = True,
    reorder_mask: bool = True,
    joker_filters: bool | None = None,
    tactical_assist: bool = False,
    combat_solver: bool = False,
    full_combat: bool = False,
    fast_guard: bool = False,
    combat_weights: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Evaluates greedy win rate across all 8 Balatro stakes in a single batched `BalatroVecEnv`."""
    t0 = time.perf_counter()
    combos = [(d, s) for s in range(1, 9) for d in DECKS]  # 120 (deck, stake) combos
    base_ep, rem_ep = divmod(int(episodes_per_stake), len(DECKS))
    combo_target: dict[tuple[str, int], int] = {
        (d, s): base_ep + (1 if d_idx < rem_ep else 0)
        for s in range(1, 9)
        for d_idx, d in enumerate(DECKS)
    }
    total_target = sum(combo_target.values())
    max_per_combo = max(combo_target.values(), default=1)
    slots_per_combo = 2 if max_per_combo >= 2 else 1
    n_envs = len(combos) * slots_per_combo
    use_jf = bool(getattr(net.model, "joker_filters", False) if joker_filters is None else joker_filters)
    vec = BalatroVecEnv(
        n_envs,
        deck=DECKS[0],
        stake=1,
        max_steps=2000,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=seed,
        reorder_mask=reorder_mask,
        joker_filters=use_jf,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )

    # Fixed (deck, stake) per slot for the entire eval — never reassign mid-loop
    env_combo: list[tuple[str, int]] = [combos[i % len(combos)] for i in range(n_envs)]
    for i, (dk, st) in enumerate(env_combo):
        vec.set_deck(i, dk, st)

    o, info = vec.reset()
    model = net.model
    was_training = model.training
    model.eval()
    gmap = dict(getattr(model, "g", {}))
    use_amp = bool(amp and device.type == "cuda")

    stats: dict[int, dict[str, dict[str, float]]] = {
        s: {d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in DECKS}
        for s in range(1, 9)
    }
    ep_blinds = np.zeros(n_envs, dtype=np.int32)
    prev_round = np.zeros(n_envs, dtype=np.int32)
    done_games = 0
    done_wins = 0
    step_i = 0
    max_slot_games = max(1, (max_per_combo + slots_per_combo - 1) // slots_per_combo)
    max_loop_steps = max_slot_games * 2000

    pbar = None
    if progress:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=total_target, desc="All-Stakes Eval", unit="game", dynamic_ncols=True)
        except ImportError:
            pbar = None

    w_est = (
        CombatWeightsEstimator(
            model,
            device,
            n_envs,
            critic_is_pwin=(getattr(model, "critic_type", "") == "hl_gauss_pwin"),
            amp=use_amp,
        )
        if (combat_solver and combat_weights)
        else None
    )
    try:
        while done_games < total_target and step_i < max_loop_steps:
            step_i += 1
            obs_t = torch.cat(
                [
                    torch.from_numpy(vec.obs_buffer).to(device),
                    torch.from_numpy(o["selection"]).to(device),
                ],
                dim=1,
            )
            a, _, _, pk, _, _ = model.act(
                obs_t,
                torch.from_numpy(info["action_mask"]).to(device),
                torch.from_numpy(info["sel_spec"]).to(device).long(),
                torch.from_numpy(info["hand_ctx"]).to(device),
                info["hand_ctx"],
                amp=use_amp,
                pick_fn=net.pick_roll,
                greedy=True,
            )
            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            if combat_solver:
                w_np = w_est.get_weights(vec.obs_buffer, o["selection"], obs_t) if w_est is not None else None
                vec.apply_combat_solver(a_np, pk_np, None, full_combat=full_combat, weights=w_np, fast_guard=fast_guard)
            elif tactical_assist:
                apply_tactical_assist_batch(vec.obs_buffer, info["action_mask"], info["hand_ctx"], a_np, pk_np, gmap)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc
            if w_est is not None and done.any():
                w_est.invalidate(done)
            ep_blinds += np.maximum(0, info["round"] - prev_round)
            prev_round = np.where(done, 0, info["round"])

            newly_done = 0
            for i in np.flatnonzero(done):
                dk, st = env_combo[i]
                ds = stats[st][dk]
                if ds["games"] < combo_target[(dk, st)]:
                    won_i = bool(info["won"][i])
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if won_i else 0.0
                    ds["ante_sum"] += float(info["ante"][i])
                    ds["blinds_sum"] += float(ep_blinds[i])
                    done_games += 1
                    done_wins += 1 if won_i else 0
                    newly_done += 1
                ep_blinds[i] = 0
            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()
        if was_training:
            model.train()

    by_stake: dict[str, dict[str, Any]] = {}
    total_wins = 0
    total_games = 0
    for s_idx, label in enumerate(STAKE_LABELS, 1):
        per_deck: dict[str, dict[str, float]] = {}
        sw = sg = 0
        sa = sb = 0.0
        for d, v in stats[s_idx].items():
            g = max(1.0, v["games"])
            sw += int(v["wins"])
            sg += int(v["games"])
            sa += v["ante_sum"]
            sb += v["blinds_sum"]
            per_deck[d] = {
                "games": v["games"],
                "wins": v["wins"],
                "win_rate": v["wins"] / g if v["games"] > 0 else 0.0,
                "mean_ante": v["ante_sum"] / g if v["games"] > 0 else 0.0,
                "mean_blinds": v["blinds_sum"] / g if v["games"] > 0 else 0.0,
            }
        total_wins += sw
        total_games += sg
        wr, slo, shi = wilson_ci(sw, sg)
        by_stake[label] = {
            "stake": s_idx,
            "games": sg,
            "wins": sw,
            "win_rate": wr,
            "ci": (slo, shi),
            "mean_ante": sa / max(1, sg),
            "mean_blinds": sb / max(1, sg),
            "per_deck": per_deck,
        }
    overall_wr, lo, hi = wilson_ci(total_wins, total_games)
    return {
        "overall_win": overall_wr,
        "overall_ci": (lo, hi),
        "total_games": total_games,
        "by_stake": by_stake,
        "elapsed_sec": time.perf_counter() - t0,
    }


def _win_rate_color(wr: float) -> tuple[float, float, float]:
    """Maps win rate in [0, 1] to a dark-UI-friendly red -> orange -> olive -> emerald RGB tuple."""
    t = max(0.0, min(1.0, float(wr)))
    stops = [
        (0.00, (0.76, 0.27, 0.16)),  # muted red
        (0.25, (0.80, 0.44, 0.16)),  # orange
        (0.45, (0.58, 0.56, 0.21)),  # olive/amber
        (0.70, (0.20, 0.62, 0.42)),  # green
        (1.00, (0.10, 0.72, 0.55)),  # bright emerald
    ]
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            return tuple(c0[k] + u * (c1[k] - c0[k]) for k in range(3))
    return stops[-1][1]


def render_all_stakes_image(
    ares: dict[str, Any],
    out_path: str | Path,
    *,
    title: str | None = None,
    baseline: dict[str, Any] | None = None,
) -> Path:
    """Renders a dark-themed deck x stake win-rate heatmap table to PNG, with optional baseline deltas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    by_stake = ares["by_stake"]
    base_by_stake = baseline["by_stake"] if baseline is not None else None
    gold_decks = by_stake["Gold"]["per_deck"]
    sorted_decks = sorted(
        DECKS,
        key=lambda d: (gold_decks[d]["win_rate"], gold_decks[d]["mean_ante"]),
        reverse=True,
    )

    n_rows = len(sorted_decks)
    n_stakes = len(STAKE_LABELS)
    fig_w = 15.0 if baseline is not None else 14.5
    fig_h = 0.70 * n_rows + 1.8 if baseline is not None else 0.65 * n_rows + 1.8
    bg_color = "#161922"
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    ax.set_xlim(0, 12.2 if baseline is not None else 12.0)
    ax.set_ylim(0, n_rows + 1.8)
    ax.axis("off")

    lo, hi = ares["overall_ci"]
    delta_hdr = ""
    if baseline is not None:
        d_all = (ares["overall_win"] - baseline["overall_win"]) * 100.0
        sign = "+" if d_all >= 0 else ""
        delta_hdr = f" ({sign}{d_all:.1f}%)"
    hdr = title or (
        f"All-Stakes Greedy Evaluation  |  Overall: {ares['overall_win']:.1%}{delta_hdr} "
        f"[{lo:.1%}..{hi:.1%}]  (n={ares['total_games']})"
    )
    ax.text(
        0.2, n_rows + 1.35, hdr,
        color="#e2e8f0", fontsize=12, fontweight="bold", va="center", ha="left",
    )

    col_x = [2.2 + i * 1.05 for i in range(n_stakes)]
    ante_x = 2.2 + n_stakes * 1.05 + 0.15
    ax.text(0.2, n_rows + 0.65, "Deck", color="#94a3b8", fontsize=10, fontweight="bold", va="center", ha="left")
    for i, label in enumerate(STAKE_LABELS):
        ax.text(
            col_x[i] + 0.45, n_rows + 0.65, f"{label} ({i + 1})",
            color="#94a3b8", fontsize=9.5, fontweight="bold", va="center", ha="center",
        )
    ax.text(ante_x + 0.55, n_rows + 0.65, "Gold Ante", color="#94a3b8", fontsize=9.5, fontweight="bold", va="center", ha="center")

    for r_idx, deck in enumerate(sorted_decks):
        y = n_rows - 1 - r_idx
        pretty_deck = deck.removeprefix("b_").replace("_", " ").title()
        ax.text(0.2, y + 0.42, f"{pretty_deck} Deck", color="#e2e8f0", fontsize=10, va="center", ha="left")
        for s_idx, label in enumerate(STAKE_LABELS):
            wr = by_stake[label]["per_deck"][deck]["win_rate"]
            box = FancyBboxPatch(
                (col_x[s_idx], y + 0.08),
                0.90, 0.68,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=_win_rate_color(wr),
                edgecolor="none",
            )
            ax.add_patch(box)
            if base_by_stake is not None:
                b_wr = base_by_stake[label]["per_deck"][deck]["win_rate"]
                d_pp = round((wr - b_wr) * 100.0)
                ax.text(
                    col_x[s_idx] + 0.45, y + 0.50, f"{wr:.0%}",
                    color="#f8fafc", fontsize=10, fontweight="bold", va="center", ha="center",
                )
                if d_pp > 0:
                    d_txt, d_col = f"+{d_pp}%", "#a7f3d0"
                elif d_pp < 0:
                    d_txt, d_col = f"{d_pp}%", "#fecaca"
                else:
                    d_txt, d_col = "0%", "#cbd5e1"
                ax.text(
                    col_x[s_idx] + 0.45, y + 0.22, d_txt,
                    color=d_col, fontsize=7.5, fontweight="bold", va="center", ha="center",
                )
            else:
                ax.text(
                    col_x[s_idx] + 0.45, y + 0.42, f"{wr:.0%}",
                    color="#f8fafc", fontsize=10, fontweight="bold", va="center", ha="center",
                )
        gold_ante = gold_decks[deck]["mean_ante"]
        if base_by_stake is not None:
            b_ante = base_by_stake["Gold"]["per_deck"][deck]["mean_ante"]
            da = gold_ante - b_ante
            da_col = "#6ee7b7" if da >= 0.05 else ("#fca5a5" if da <= -0.05 else "#94a3b8")
            ax.text(
                ante_x + 0.35, y + 0.42, f"{gold_ante:.2f}",
                color="#f59e0b", fontsize=10, fontweight="bold", va="center", ha="center",
            )
            ax.text(
                ante_x + 0.85, y + 0.42, f"({da:+.2f})",
                color=da_col, fontsize=8, fontweight="bold", va="center", ha="center",
            )
        else:
            ax.text(
                ante_x + 0.55, y + 0.42, f"{gold_ante:.2f}",
                color="#f59e0b", fontsize=10, fontweight="bold", va="center", ha="center",
            )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight", pad_inches=0.25, facecolor=bg_color)
    plt.close(fig)
    return out_p


_DECK_COLORS: tuple[str, ...] = (
    "#ef4444", "#3b82f6", "#eab308", "#22c55e", "#94a3b8",
    "#a855f7", "#06b6d4", "#ec4899", "#f97316", "#84cc16",
    "#14b8a6", "#6366f1", "#f43f5e", "#d946ef", "#38bdf8",
)


def render_ante_histograms_image(
    res: dict[str, Any],
    out_path: str | Path,
    *,
    stake: int = 8,
    title: str | None = None,
) -> Path:
    """Renders overall colored-by-deck stacked ante histogram plus 15 per-deck ante histograms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    per_deck = res["greedy_per_deck"]
    loss_hists = res["greedy_loss_ante_hist"]
    sorted_decks = sorted(
        per_deck.keys(),
        key=lambda d: (per_deck[d]["win_rate"], per_deck[d]["mean_ante"]),
        reverse=True,
    )
    deck_colors = {d: _DECK_COLORS[i % len(_DECK_COLORS)] for i, d in enumerate(sorted_decks)}
    x_labels = [f"A{i}" for i in range(1, 8)] + ["A8\nLoss", "Win"]
    x_pos = np.arange(len(x_labels))

    bg_color = "#161922"
    panel_bg = "#1e222d"
    fig = plt.figure(figsize=(18, 13.5), dpi=180)
    fig.patch.set_facecolor(bg_color)
    gs = GridSpec(4, 5, figure=fig, height_ratios=[1.45, 1.0, 1.0, 1.0], hspace=0.45, wspace=0.28)

    # Top panel: stacked histogram across all runs, colored by deck
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor(panel_bg)
    bottoms = np.zeros(len(x_labels), dtype=np.float64)
    for d in sorted_decks:
        lh = list(loss_hists.get(d, [0] * 8))
        wins = int(round(per_deck[d]["wins"]))
        vals = np.array(lh[:8] + [wins], dtype=np.float64)
        label = f"{d.removeprefix('b_')} ({per_deck[d]['win_rate']:.1%})"
        ax_top.bar(
            x_pos,
            vals,
            bottom=bottoms,
            width=0.72,
            color=deck_colors[d],
            edgecolor="#0f1117",
            linewidth=0.4,
            label=label,
        )
        bottoms += vals

    tot_n = max(1, int(res["greedy_games"]))
    for xi, tot_val in enumerate(bottoms):
        pct = 100.0 * tot_val / tot_n
        ax_top.text(
            xi,
            tot_val + max(1.0, bottoms.max() * 0.015),
            f"{int(tot_val)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            color="#e2e8f0",
            fontsize=8.5,
            fontweight="bold",
        )

    lo, hi = res["greedy_ci"]
    stake_lbl = STAKE_LABELS[stake - 1] if 1 <= stake <= len(STAKE_LABELS) else f"S{stake}"
    hdr = title or (
        f"{stake_lbl} Stake Greedy Ante Distribution by Deck  |  "
        f"Win: {res['greedy_win']:.2%} [{lo:.2%}..{hi:.2%}]  |  "
        f"Mean Ante: {res['greedy_ante']:.2f}  (n={res['greedy_games']})"
    )
    ax_top.set_title(hdr, color="#e2e8f0", fontsize=12.5, fontweight="bold", pad=12)
    ax_top.set_xticks(x_pos)
    ax_top.set_xticklabels(x_labels, color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax_top.tick_params(axis="y", colors="#94a3b8", labelsize=9)
    ax_top.set_ylabel("Games", color="#94a3b8", fontsize=10)
    ax_top.set_ylim(0, bottoms.max() * 1.18 if bottoms.max() > 0 else 1.0)
    ax_top.grid(axis="y", color="#2d3343", linestyle="--", linewidth=0.6, alpha=0.7)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color("#334155")
    ax_top.spines["bottom"].set_color("#334155")
    ax_top.legend(
        loc="upper left",
        bbox_to_anchor=(1.005, 1.02),
        frameon=True,
        facecolor=panel_bg,
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8.0,
        ncol=1,
    )

    # Bottom 3x5 grid: individual per-deck ante histograms
    short_x = [f"{i}" for i in range(1, 8)] + ["8L", "W"]
    for idx, d in enumerate(sorted_decks[:15]):
        row_i = 1 + (idx // 5)
        col_i = idx % 5
        ax = fig.add_subplot(gs[row_i, col_i])
        ax.set_facecolor(panel_bg)
        lh = list(loss_hists.get(d, [0] * 8))
        wins = int(round(per_deck[d]["wins"]))
        vals = np.array(lh[:8] + [wins], dtype=np.float64)
        bar_cols = [deck_colors[d]] * 8 + ["#22c55e"]
        ax.bar(x_pos, vals, width=0.74, color=bar_cols, edgecolor="#0f1117", linewidth=0.35)
        ax.set_title(
            f"{d.removeprefix('b_')}  |  {per_deck[d]['win_rate']:.1%}  (A={per_deck[d]['mean_ante']:.2f})",
            color="#e2e8f0",
            fontsize=9.5,
            fontweight="bold",
            pad=5,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_x, color="#94a3b8", fontsize=8)
        ax.tick_params(axis="y", colors="#94a3b8", labelsize=7.5)
        ymax = float(vals.max()) if vals.size else 1.0
        ax.set_ylim(0, max(1.0, ymax * 1.15))
        ax.grid(axis="y", color="#2d3343", linestyle="--", linewidth=0.5, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight", pad_inches=0.25, facecolor=bg_color)
    plt.close(fig)
    return out_p


def _load_or_eval_baseline(
    compare_path: str,
    groups,
    dev: torch.device,
    *,
    episodes: int,
    threads: int,
    seed: int,
    reorder_mask: bool,
) -> dict[str, Any]:
    """Loads saved `all_stakes_eval.json` or evaluates a baseline checkpoint on matching seeds."""
    p = Path(compare_path)
    if p.suffix.lower() == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.is_dir():
        json_cand = p / "all_stakes_eval.json"
        if json_cand.exists():
            return json.loads(json_cand.read_text(encoding="utf-8"))
    else:
        json_cand = p.parent / "all_stakes_eval.json"
        if json_cand.exists():
            return json.loads(json_cand.read_text(encoding="utf-8"))

    print(f"[Compare] No JSON found at {p}; evaluating baseline checkpoint ({episodes}/stake)...", flush=True)
    base_net = build_policy(groups, dev, weights=str(p), len_buckets=4)
    bres = evaluate_all_stakes(
        base_net,
        dev,
        episodes_per_stake=episodes,
        threads=threads,
        seed=seed,
        amp=(dev.type == "cuda"),
        reorder_mask=reorder_mask,
    )
    cache_dir = p if p.is_dir() else p.parent
    (cache_dir / "all_stakes_eval.json").write_text(json.dumps(bres, indent=2), encoding="utf-8")
    return bres


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on Gold Stake (or all 8 stakes) across all 15 decks.")
    p.add_argument("--weights", required=True, help="Path to checkpoint `.pt` or run directory.")
    p.add_argument("--episodes", type=int, default=300, help="Episodes per mode (or per stake with --all-stakes).")
    p.add_argument("--stake", type=int, default=8, help="Balatro stake 1..8 (8 = Gold).")
    p.add_argument("--decks", default="", help="Optional comma-separated deck filter (e.g. b_black,b_nebula).")
    p.add_argument("--deck-weights", default="", help="Optional deck-routed specialist map: 'b_black=path1.pt,b_plasma=path2.pt'.")
    p.add_argument("--all-stakes", action="store_true", help="Evaluate greedy performance across all 8 stakes (White..Gold).")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=200_000)
    p.add_argument("--greedy-only", action="store_true")
    p.add_argument("--reorder-mask", action="store_true", help="Mask provably neutral joker reorders.")
    p.add_argument("--joker-filters", action="store_true", help="Enable zero-cost TRIGGER_JOKER play/discard filters.")
    p.add_argument("--tactical-assist", action="store_true", help="Enable zero-peeking Phase E0 Blueprint swaps and lethal execution guard.")
    p.add_argument("--combat-solver", action="store_true", help="Enable zero-peeking Phase E1.5 Rust combat solver.")
    p.add_argument("--fast-guard", action="store_true", help="Skip Ante <= 2 CRN-24 discard-hedging solver overrides (keeps utility swaps, DNA/Sixth, h==1 lethal/rescue, Trading Disc-1).")
    p.add_argument("--rollout-combat-solver", action="store_true", help="Also run Rust combat solver inside Macro-Vine rollout worlds (slower).")
    p.add_argument("--full-combat", action="store_true", help="Use full Regime A+B Rust combat oracle (Phase E2).")
    p.add_argument("--combat-weights", action="store_true", help="Feed batched critic finite-difference CombatEconWeights into Rust combat solver.")
    p.add_argument("--search", action="store_true", help="Also benchmark Run95RoundSearch lookahead.")
    p.add_argument("--search-gate", type=int, default=16)
    p.add_argument("--search-final", type=int, default=32)
    p.add_argument("--search-samples", type=int, default=12)
    p.add_argument("--search-endgame", action="store_true")
    p.add_argument("--search-shop", action="store_true", help="Enable Phase 4 value-bootstrapped Gumbel shop search.")
    p.add_argument("--shop-beam", action="store_true", help="Enable Stage D selective depth 2-3 intra-shop beam search.")
    p.add_argument("--shop-beam-width", type=int, default=6, help="Beam width B for intra-shop beam search.")
    p.add_argument("--shop-beam-depth", type=int, default=2, help="Search depth (2-3) for intra-shop beam search.")
    p.add_argument("--shop-beam-worlds", type=int, default=4, help="Resampled worlds W for stochastic shop actions.")
    p.add_argument("--shop-beam-verify-finalists", type=int, default=0, help="Stage-2 finalists verified by 1-2 blind rollouts (0 disables; recommended until V(s) is off-policy calibrated).")
    p.add_argument("--shop-beam-verify-worlds", type=int, default=6, help="Resampled worlds per Stage-2 finalist.")
    p.add_argument("--shop-beam-verify-blinds", type=int, default=1, help="Rollout horizon in blinds for Shop Stage-2 verification.")
    p.add_argument("--no-lethal-verb-guard", action="store_true", help="Disable tactical guaranteed-lethal declared-verb guard.")
    p.add_argument("--no-search-rounds", action="store_true", help="Disable round search during --search-shop (uses combat solver/greedy on combat).")
    p.add_argument("--no-beam-round-search", action="store_true", help="Disable targeted round lookahead during --shop-beam.")
    p.add_argument("--search-shop-horizon", type=int, default=1, help="Shop search lookahead horizon in blinds (default 1 = POST_NEXT_BLIND_CASHOUT).")
    p.add_argument("--shop-kl-tau", type=float, default=0.08, help="KL temperature tau for interior shop rollouts (0 disables).")
    p.add_argument("--shop-kl-top-k", type=int, default=3, help="Top-K interior shop actions probed via probe_children.")
    p.add_argument("--shop-kl-depth", type=int, default=1, help="Max interior shop steps with KL probe lookahead.")
    p.add_argument("--shop-conf-thresh", type=float, default=0.80, help="Policy confidence threshold below which Shop/Pack triggers search.")
    p.add_argument("--search-min-worlds", type=int, default=4, help="Minimum paired CRN worlds per stage.")
    p.add_argument("--search-max-worlds", type=int, default=8, help="Maximum paired CRN worlds for finalists (M_crn=8..16).")
    p.add_argument("--search-c-scale", type=float, default=2.0, help="Gumbel sigma Q-value scale factor.")
    p.add_argument("--search-prior-mix", type=float, default=0.005, help="Uniform smoothing floor mixed into prior log-probs during search.")
    p.add_argument("--no-risk-gate", action="store_true", help="Disable unanimous-clear risk gate on round search.")
    p.add_argument("--critic-fold-weights", default="", help="Optional comma-separated cross-fitted fold checkpoints.")
    p.add_argument("--critic-weights", default="", help="Optional standalone DetachedEnsembleCritic checkpoint (.pt) for search leaf evaluation.")
    p.add_argument("--critic-blend", type=float, default=1.0, help="Blend weight on DetachedEnsembleCritic vs backbone critic (1.0 = pure detached, 0.5 = 50/50 blend).")
    p.add_argument("--critic-lcb-beta", type=float, default=0.0, help="LCB beta (mu - beta * std) for ensemble/fold critics.")
    p.add_argument("--combat-weights-path", default="", help="Optional decoupled frozen combat model checkpoint for SelectingHand.")
    p.add_argument("--combat-ante-max", type=int, default=0, help="When >0 with --combat-weights-path, route SelectingHand to combat model only on Ante <= N.")
    p.add_argument("--search-m", type=int, default=16, help="Gumbel Top-K macro-action budget per state.")
    p.add_argument("--macro-vine-search", action="store_true", help="Enable Step E +H-Ante / Full-Run CRN Macro Search on pivotal Ante <= max_ante macro steps.")
    p.add_argument("--macro-search-max-ante", type=int, default=5)
    p.add_argument("--macro-search-full-ante", type=int, default=0, help="When >0, force H=0 full win/loss rollouts for Macro-Vine jobs starting at Ante >= N.")
    p.add_argument("--macro-search-arms", type=int, default=4)
    p.add_argument("--macro-search-stage1-worlds", type=int, default=8, help="Stage 1 CRN worlds before Sequential Halving pruning.")
    p.add_argument("--macro-search-worlds", type=int, default=24, help="Total CRN worlds per surviving finalist (Stage 1 + Stage 2).")
    p.add_argument("--macro-search-horizon-antes", type=int, default=1, help="0 = full-run to win/loss; >0 = +H Antes leaf critic bootstrap.")
    p.add_argument("--macro-search-ent-thresh", type=float, default=1.05)
    p.add_argument("--macro-search-min-margin", type=float, default=0.06, help="Minimum Q-advantage margin over greedy before overriding.")
    p.add_argument("--macro-search-se-mult", type=float, default=1.5, help="Paired CRN standard-error multiplier for SE-gated overrides.")
    p.add_argument("--macro-search-max-per-game", type=int, default=4, help="Optional cap on macro vine searches per game (0 = unlimited).")
    p.add_argument("--macro-search-shop-dollars", type=float, default=0.0, help="Trigger macro vine search on Shop states with dollars >= threshold (0 disables).")
    p.add_argument("--macro-shop-seq", action="store_true", help="Step 3A: expand multi-step deterministic Shop/Pack sequences (SELL->BUY->END_SHOP, BUY->END_SHOP) and cache winning suffix plans.")
    p.add_argument("--macro-seq-depth", type=int, default=3, help="Max intra-shop lookahead sequence depth when --macro-shop-seq is enabled (1..4).")
    p.add_argument("--macro-early-blind-ante", type=int, default=0, help="When >0, also trigger macro search on Ante <= N early shops/BlindSelect skips even below ent_thresh.")
    p.add_argument("--proposer-weights", default="", help="Optional BU-aligned policy checkpoint to propose top-2 macro candidate arms.")
    p.add_argument("--combat-vine-search", action="store_true", help="Enable selectively gated CombatVine CRN round search inside batched eval.")
    p.add_argument("--combat-vine-max-ante", type=int, default=3)
    p.add_argument("--combat-vine-worlds", type=int, default=16)
    p.add_argument("--combat-vine-only-hard", action="store_true", help="Restrict CombatVine to hands_left<=2 or hard decks (b_black, b_nebula).")
    p.add_argument("--combat-vine-min-margin", type=float, default=0.025)
    p.add_argument("--combat-vine-se-mult", type=float, default=1.5)
    p.add_argument("--compile", action="store_true", help="Compile policy trunk/pick heads with torch.compile (recommended for 300g+ search runs).")
    p.add_argument("--search-batched", action="store_true", help="Multiplex games concurrently via BatchedSearchEngine.")
    p.add_argument("--search-batch-games", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="", help="Optional JSON output path for deck metrics.")
    p.add_argument("--out-image", default="", help="Optional PNG output path (all-stakes heatmap or single-stake ante histogram).")
    p.add_argument("--compare", default="", help="Optional previous all-stakes JSON, run dir, or `.pt` to show per-cell deltas.")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    groups, _ = obs_layout()
    net = build_policy(
        groups,
        dev,
        weights=args.weights,
        len_buckets=4,
        joker_filters=(True if args.joker_filters else None),
        compile_model=bool(args.compile),
    )
    combat_net = (
        build_policy(groups, dev, weights=args.combat_weights_path, len_buckets=4, compile_model=bool(args.compile))
        if args.combat_weights_path
        else None
    )
    deck_nets: dict[str, Any] | None = None
    if str(args.deck_weights).strip():
        deck_nets = {}
        loaded_by_path: dict[str, Any] = {}
        for item in str(args.deck_weights).split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Expected 'deck=path' in --deck-weights, got {item!r}")
            dk_name, dk_path = (x.strip() for x in item.split("=", 1))
            if dk_name not in DECKS:
                raise ValueError(f"Unknown deck {dk_name!r} in --deck-weights")
            if dk_path not in loaded_by_path:
                loaded_by_path[dk_path] = build_policy(
                    groups,
                    dev,
                    weights=dk_path,
                    len_buckets=4,
                    joker_filters=(True if args.joker_filters else None),
                    compile_model=bool(args.compile),
                )
            deck_nets[dk_name] = loaded_by_path[dk_path]
        if args.all_stakes:
            raise ValueError("--deck-weights is not supported with --all-stakes.")
        if args.combat_weights_path:
            raise ValueError("--deck-weights cannot be combined with --combat-weights-path.")
        if args.search or args.search_shop or args.shop_beam or args.search_batched or args.macro_vine_search or args.combat_vine_search:
            raise ValueError("--deck-weights is only supported for greedy/sampled policy eval (not search).")
        if args.combat_weights:
            print("[Eval WARNING] --combat-weights uses the base model's critic for CombatEconWeights across all slots.", flush=True)
        print(f"[Eval] Deck-routed specialists active: {sorted(deck_nets.keys())}", flush=True)
    if args.all_stakes:
        ares = evaluate_all_stakes(
            net,
            dev,
            episodes_per_stake=args.episodes,
            threads=args.threads,
            seed=args.seed,
            amp=(dev.type == "cuda"),
            reorder_mask=args.reorder_mask,
            tactical_assist=args.tactical_assist,
            combat_solver=args.combat_solver or args.full_combat,
            full_combat=args.full_combat,
            fast_guard=args.fast_guard,
            combat_weights=args.combat_weights,
        )
        lo, hi = ares["overall_ci"]
        print(
            f"All-Stakes Greedy (n={ares['total_games']}, {args.episodes}/stake): "
            f"overall={ares['overall_win']:.2%} [95% CI {lo:.2%}..{hi:.2%}] ({ares['elapsed_sec']:.1f}s)"
        )
        for label in STAKE_LABELS:
            st = ares["by_stake"][label]
            slo, shi = st["ci"]
            print(
                f"  {label:<7s} (S{st['stake']}): win={st['win_rate']:6.2%} "
                f"[{slo:5.1%}..{shi:5.1%}]  ante={st['mean_ante']:4.2f}  blinds={st['mean_blinds']:5.2f}"
            )
        weights_dir = Path(args.weights) if Path(args.weights).is_dir() else Path(args.weights).parent
        default_json = weights_dir / "all_stakes_eval.json"
        default_json.write_text(json.dumps(ares, indent=2), encoding="utf-8")
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(ares, indent=2), encoding="utf-8")
        baseline = None
        if args.compare:
            baseline = _load_or_eval_baseline(
                args.compare,
                groups,
                dev,
                episodes=args.episodes,
                threads=args.threads,
                seed=args.seed,
                reorder_mask=args.reorder_mask,
            )
        img_path = args.out_image or str(weights_dir / "all_stakes_eval.png")
        saved_img = render_all_stakes_image(ares, img_path, baseline=baseline)
        print(f"Saved all-stakes heatmap: {saved_img}")
        return
    eval_decks = (
        tuple(d.strip() for d in str(args.decks).split(",") if d.strip())
        if str(args.decks).strip()
        else DECKS
    )
    res = evaluate_policy(
        net,
        dev,
        episodes=args.episodes,
        stake=args.stake,
        decks=eval_decks,
        threads=args.threads,
        seed=args.seed,
        amp=(dev.type == "cuda"),
        reorder_mask=args.reorder_mask,
        tactical_assist=args.tactical_assist,
        combat_solver=args.combat_solver or args.full_combat,
        full_combat=args.full_combat,
        fast_guard=args.fast_guard,
        combat_weights=args.combat_weights,
        combat_net=combat_net,
        combat_ante_max=int(args.combat_ante_max),
        deck_nets=deck_nets,
        include_sampled=not args.greedy_only,
    )
    lo, hi = res["greedy_ci"]
    print(
        f"Greedy  (n={res['greedy_games']}, stake={args.stake}): "
        f"win={res['greedy_win']:.2%} [95% CI {lo:.2%}..{hi:.2%}] "
        f"mean_ante={res['greedy_ante']:.2f} blinds={res['greedy_blinds']:.2f}"
    )
    if "greedy_solver_stats" in res:
        ss = res["greedy_solver_stats"]
        mode_tag = "E2-Full" if args.full_combat else "E1.5"
        print(
            f"Solver  ({mode_tag}): plays={ss['plays']} | discards={ss['discards']} | "
            f"utility_swaps={ss['utility_swaps']} | combat_reorders={ss['combat_reorders']}"
        )
    if "sampled_win" in res:
        slo, shi = res["sampled_ci"]
        print(
            f"Sampled (n={res['greedy_games']}, stake={args.stake}): "
            f"win={res['sampled_win']:.2%} [95% CI {slo:.2%}..{shi:.2%}] "
            f"mean_ante={res['sampled_ante']:.2f} blinds={res['sampled_blinds']:.2f}"
        )
    if args.search or args.search_shop or args.shop_beam or args.search_batched or args.macro_vine_search or args.combat_vine_search:
        from .search import detect_critic_is_pwin, evaluate_with_search

        fold_models: list[Any] | None = None
        if args.critic_fold_weights:
            fold_paths = [fp.strip() for fp in args.critic_fold_weights.split(",") if fp.strip()]
            if fold_paths:
                fold_models = []
                for fp in fold_paths:
                    fm = build_policy(groups, dev, weights=fp, len_buckets=4).model
                    fm.eval()
                    fold_models.append(fm)

        if args.critic_weights:
            from training.models.critic import load_detached_critic
            dc = load_detached_critic(args.critic_weights, device=dev)
            net.model._detached_critic = dc
            net.model._detached_critic_blend = float(args.critic_blend)
            net.model._detached_critic_lcb_beta = float(args.critic_lcb_beta)
            print(f"[Critic] Loaded DetachedEnsembleCritic ({dc.n_folds} folds, h={dc.hidden}, d_ctx={dc.d_ctx}, blend={args.critic_blend:.2f}) from {args.critic_weights}", flush=True)

        proposer_model = None
        if args.proposer_weights:
            proposer_model = build_policy(groups, dev, weights=args.proposer_weights, len_buckets=4).model
            proposer_model.eval()
            proposer_model.requires_grad_(False)

        sres = evaluate_with_search(
            net,
            dev,
            episodes=args.episodes,
            stake=args.stake,
            decks=eval_decks,
            seed=args.seed,
            gate=args.search_gate,
            final=args.search_final,
            samples=args.search_samples,
            endgame=args.search_endgame,
            shop_search=args.search_shop,
            shop_beam=args.shop_beam,
            shop_beam_width=args.shop_beam_width,
            shop_beam_depth=args.shop_beam_depth,
            shop_beam_worlds=args.shop_beam_worlds,
            shop_beam_rounds=not args.no_beam_round_search,
            shop_beam_verify_finalists=args.shop_beam_verify_finalists,
            shop_beam_verify_worlds=args.shop_beam_verify_worlds,
            shop_beam_verify_blinds=args.shop_beam_verify_blinds,
            lethal_verb_guard=not args.no_lethal_verb_guard,
            shop_horizon_blinds=args.search_shop_horizon,
            shop_kl_tau=args.shop_kl_tau,
            shop_kl_top_k=args.shop_kl_top_k,
            shop_kl_depth=args.shop_kl_depth,
            shop_conf_thresh=args.shop_conf_thresh,
            min_worlds=args.search_min_worlds,
            max_final_worlds=args.search_max_worlds,
            c_scale=args.search_c_scale,
            lp_prior_mix=args.search_prior_mix,
            risk_gate=not args.no_risk_gate,
            search_rounds=not args.no_search_rounds,
            gumbel_m=args.search_m,
            batched=args.search_batched or args.shop_beam or args.search_shop or args.macro_vine_search or args.combat_vine_search,
            batch_games=args.search_batch_games,
            reorder_mask=args.reorder_mask,
            threads=args.threads,
            amp=(dev.type == "cuda"),
            critic_is_pwin=detect_critic_is_pwin(args.weights),
            critic_fold_models=fold_models,
            critic_lcb_beta=float(args.critic_lcb_beta),
            combat_solver=bool(args.combat_solver or args.full_combat),
            rollout_combat_solver=bool(args.rollout_combat_solver),
            full_combat=bool(args.full_combat),
            combat_weights=bool(args.combat_weights),
            combat_model=(combat_net.model if combat_net is not None else None),
            macro_vine_search=bool(args.macro_vine_search),
            macro_search_max_ante=int(args.macro_search_max_ante),
            macro_search_full_ante=int(args.macro_search_full_ante),
            macro_search_arms=int(args.macro_search_arms),
            macro_search_stage1_worlds=int(args.macro_search_stage1_worlds),
            macro_search_worlds=int(args.macro_search_worlds),
            macro_search_horizon_antes=int(args.macro_search_horizon_antes),
            macro_search_ent_thresh=float(args.macro_search_ent_thresh),
            macro_search_min_margin=float(args.macro_search_min_margin),
            macro_search_se_mult=float(args.macro_search_se_mult),
            macro_search_max_per_game=int(args.macro_search_max_per_game),
            macro_search_shop_dollars=float(args.macro_search_shop_dollars),
            macro_shop_seq=bool(args.macro_shop_seq),
            macro_seq_depth=int(args.macro_seq_depth),
            macro_early_blind_ante=int(args.macro_early_blind_ante),
            proposer_model=proposer_model,
            combat_vine_search=bool(args.combat_vine_search),
            combat_vine_max_ante=int(args.combat_vine_max_ante),
            combat_vine_worlds=int(args.combat_vine_worlds),
            combat_vine_only_hard=bool(args.combat_vine_only_hard),
            combat_vine_min_margin=float(args.combat_vine_min_margin),
            combat_vine_se_mult=float(args.combat_vine_se_mult),
        )
        slo2, shi2 = sres["search_ci"]
        spg = sres["elapsed_sec"] / max(1, sres["search_games"])
        label = "Beam    " if args.shop_beam else "Search  "
        print(
            f"{label}(n={sres['search_games']}, stake={args.stake}): "
            f"win={sres['search_win']:.2%} [95% CI {slo2:.2%}..{shi2:.2%}] "
            f"mean_ante={sres['search_ante']:.2f} blinds={sres['search_blinds']:.2f} "
            f"| shop={sres.get('searches_shop', 0)} verify={sres.get('shop_beam_verifications', 0)} "
            f"round={sres['searches_round']} overrides={sres['overrides_round']} "
            f"leth_fix={sres.get('lethal_guard_fixes', 0)} gen_play_miss={sres.get('generic_play_lethal_misses', 0)} "
            f"skip={sres.get('skip_blinds', 0)}/{sres.get('skip_opps', 0)} ({sres.get('skip_rate', 0.0):.1%}) "
            f"rerolls/g={sres.get('rerolls_per_game', 0.0):.1f} ({sres['elapsed_sec']:.1f}s, {spg:.2f}s/game)"
        )
        res["search"] = sres
    print("\nPer-deck greedy breakdown:")
    for d, ds in sorted(res["greedy_per_deck"].items()):
        print(
            f"  {d:<13s}  games={int(ds['games']):4d}  wins={int(ds['wins']):4d} "
            f"({ds['win_rate']:6.2%})  ante={ds['mean_ante']:4.2f}  blinds={ds['mean_blinds']:5.2f}"
        )
    overall_loss_h = [sum(res["greedy_loss_ante_hist"][d][i] for d in res["greedy_loss_ante_hist"]) for i in range(8)]
    total_wins = int(round(sum(ds["wins"] for ds in res["greedy_per_deck"].values())))
    tot_n = max(1, int(res["greedy_games"]))
    hist_parts = [f"A{i + 1}={overall_loss_h[i]}({100.0 * overall_loss_h[i] / tot_n:.1f}%)" for i in range(7)]
    hist_parts.append(f"A8L={overall_loss_h[7]}({100.0 * overall_loss_h[7] / tot_n:.1f}%)")
    hist_parts.append(f"Win={total_wins}({100.0 * total_wins / tot_n:.1f}%)")
    print("\nOverall ante distribution:", " ".join(hist_parts))
    weights_dir = Path(args.weights) if Path(args.weights).is_dir() else Path(args.weights).parent
    hist_img_path = args.out_image or str(weights_dir / f"ante_hist_stake{args.stake}.png")
    saved_hist = render_ante_histograms_image(res, hist_img_path, stake=args.stake)
    print(f"Saved ante histograms: {saved_hist}")
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
