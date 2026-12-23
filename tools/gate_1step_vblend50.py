"""Pre-flight falsification gate for Option C1: 1-step V_blend50 macro reranking.

Tests whether evaluating V_blend50(step(s, a)) over top-3 RL + bc_bu_macro_v2 top-1
macro actions (BlindSelect, Shop, *_Pack, Antes 1-8) with paired CRN sampling on
stochastic actions beats Greedy cleanly (>= +3.0pp) without Goodharting.

Usage:
    python -m tools.gate_1step_vblend50 --episodes 300 --seed 300000
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from training.models.critic import load_detached_critic
from training.models.io import build_policy
from training.reinforcement.combat_weights import predict_pwin_tensor
from training.sim.env import ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, obs_layout


def _is_macro_state(st_name: str) -> bool:
    return st_name in ("BlindSelect", "Shop") or ("Pack" in st_name)


def _is_stochastic_action(name: str) -> bool:
    return (
        name in ("REROLL", "SKIP_BLIND", "SELECT_BLIND")
        or name.startswith("OPEN_")
        or name.startswith("USE_CONS_")
        or name.startswith("PICK_")
    )


def _action_family(name: str) -> str:
    if name in ("SKIP_BLIND", "SELECT_BLIND", "END_SHOP", "REROLL", "CASH_OUT", "REORDER_JOKERS"):
        return name
    for prefix in ("BUY_", "SELL_JOKER_", "SELL_CONS_", "SELL_", "OPEN_PACK_", "PICK_", "REDEEM_", "USE_CONS_"):
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return name


def _make_pairs(episodes: int, seed: int) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    n_decks = len(DECKS)
    base_per = episodes // n_decks
    rem = episodes % n_decks
    cursor = int(seed)
    for di, dk in enumerate(DECKS):
        cnt = base_per + (1 if di < rem else 0)
        for _ in range(cnt):
            pairs.append((dk, cursor))
            cursor += 1
    return pairs


def _run_greedy(
    net: Any,
    pairs: list[tuple[str, int]],
    dev: torch.device,
    *,
    batch_games: int,
    stake: int,
    max_steps: int,
    threads: int,
    amp: bool,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    cap = min(batch_games, len(pairs))
    vec = BalatroVecEnv(cap, stake=stake, max_steps=max_steps, endless_ante=8, threads=threads, reorder_mask=True, obs_hide_face_down=True)
    pbar = tqdm(total=len(pairs), desc="Greedy (S8)", unit="game", dynamic_ncols=True)
    try:
        next_i = 0
        slot_idx: list[int] = [-1] * cap
        slot_deck: list[str] = [""] * cap
        slot_steps = np.zeros(cap, dtype=np.int32)
        active = np.zeros(cap, dtype=bool)
        wins = 0

        def _spawn(si: int) -> None:
            nonlocal next_i
            if next_i >= len(pairs):
                active[si] = False
                slot_idx[si] = -1
                return
            dk, sd = pairs[next_i]
            slot_idx[si] = next_i
            slot_deck[si] = dk
            slot_steps[si] = 0
            active[si] = True
            next_i += 1
            vec.set_deck(si, dk, stake)
            ev = BalatroEnv(deck=dk, stake=stake, max_steps=max_steps, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
            ev.reset(seed=sd)
            vec.load_slots([si], [ev], [sd])
            ev.close()

        # Init batch
        init_idxs, init_envs, init_seeds = [], [], []
        for si in range(cap):
            if next_i >= len(pairs):
                break
            dk, sd = pairs[next_i]
            slot_idx[si] = next_i
            slot_deck[si] = dk
            slot_steps[si] = 0
            active[si] = True
            next_i += 1
            vec.set_deck(si, dk, stake)
            ev = BalatroEnv(deck=dk, stake=stake, max_steps=max_steps, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
            ev.reset(seed=sd)
            init_idxs.append(si)
            init_envs.append(ev)
            init_seeds.append(sd)
        if init_idxs:
            vec.load_slots(init_idxs, init_envs, init_seeds)
            for ev in init_envs:
                ev.close()

        while active.any():
            x_t = torch.cat(
                [torch.from_numpy(vec.obs_buffer).to(dev, non_blocking=True), torch.from_numpy(vec._sel).to(dev, non_blocking=True)],
                dim=1,
            )
            m_t = torch.from_numpy(vec._masks.view(bool)).to(dev, non_blocking=True)
            sp_t = torch.from_numpy(vec._specs).to(dev, non_blocking=True)
            hctx_np = vec._hctx
            hctx_t = torch.from_numpy(hctx_np).to(dev, non_blocking=True)
            with torch.inference_mode():
                a_t, _, _, pk_t, _, _ = net.model.act(
                    x_t, m_t, sp_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=True
                )
            a_np = a_t.cpu().numpy().astype(np.int32)
            pk_np = pk_t.cpu().numpy().astype(np.int32)
            _, _, term, trunc, info = vec.step(a_np, pk_np)
            slot_steps += active.astype(np.int32)

            ref_idxs, ref_envs, ref_seeds = [], [], []
            for si in range(cap):
                if not active[si]:
                    continue
                if bool(term[si] or trunc[si] or slot_steps[si] >= max_steps):
                    ante_f = int(info["ante"][si])
                    won_f = bool(info["won"][si] or ante_f > 8)
                    blinds_f = int(info["blinds"][si])
                    results.append({"idx": slot_idx[si], "deck": slot_deck[si], "won": int(won_f), "ante": min(8, ante_f), "blinds": blinds_f})
                    wins += int(won_f)
                    pbar.update(1)
                    pbar.set_postfix(win=f"{wins / len(results):.1%}")
                    if next_i < len(pairs):
                        dk, sd = pairs[next_i]
                        slot_idx[si] = next_i
                        slot_deck[si] = dk
                        slot_steps[si] = 0
                        next_i += 1
                        vec.set_deck(si, dk, stake)
                        ev = BalatroEnv(deck=dk, stake=stake, max_steps=max_steps, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
                        ev.reset(seed=sd)
                        ref_idxs.append(si)
                        ref_envs.append(ev)
                        ref_seeds.append(sd)
                    else:
                        active[si] = False
                        slot_idx[si] = -1
            if ref_idxs:
                vec.load_slots(ref_idxs, ref_envs, ref_seeds)
                for ev in ref_envs:
                    ev.close()
    finally:
        pbar.close()
        vec.close()
    results.sort(key=lambda r: r["idx"])
    return results, time.perf_counter() - t0


def _run_1step_rerank(
    net: Any,
    prop_net: Any,
    pairs: list[tuple[str, int]],
    dev: torch.device,
    *,
    batch_games: int,
    stake: int,
    max_steps: int,
    k_stoch: int,
    min_margin: float,
    lcb_beta: float,
    amp: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    ov_pairs: Counter[str] = Counter()
    macro_states = 0
    total_overrides = 0
    child_evals = 0

    cap = min(batch_games, len(pairs))
    envs: list[BalatroEnv | None] = [None] * cap
    slot_idx: list[int] = [-1] * cap
    slot_deck: list[str] = [""] * cap
    slot_seed: list[int] = [0] * cap
    slot_steps: list[int] = [0] * cap
    slot_blinds: list[int] = [0] * cap
    next_i = 0
    wins = 0

    def _spawn(si: int) -> None:
        nonlocal next_i
        if envs[si] is not None:
            envs[si].close()
            envs[si] = None
        if next_i >= len(pairs):
            slot_idx[si] = -1
            return
        dk, sd = pairs[next_i]
        ev = BalatroEnv(deck=dk, stake=stake, max_steps=max_steps, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
        ev.reset(seed=sd)
        envs[si] = ev
        slot_idx[si] = next_i
        slot_deck[si] = dk
        slot_seed[si] = sd
        slot_steps[si] = 0
        slot_blinds[si] = 0
        next_i += 1

    for si in range(cap):
        _spawn(si)

    pbar = tqdm(total=len(pairs), desc="1-Step V_blend50", unit="game", dynamic_ncols=True)
    try:
        while any(e is not None for e in envs):
            live_slots = [si for si, e in enumerate(envs) if e is not None]
            obs_list, mask_list, spec_list, hctx_list, st_list = [], [], [], [], []
            for si in live_slots:
                ev = envs[si]
                assert ev is not None
                ev.write_obs()
                st_name, _, _, _, _, _, term_now = ev.status()
                if term_now or slot_steps[si] >= max_steps:
                    _, ante_f, _, _, _, _, _ = ev.status()
                    won_f = bool(int(ante_f) > 8)
                    results.append({"idx": slot_idx[si], "deck": slot_deck[si], "won": int(won_f), "ante": min(8, int(ante_f)), "blinds": slot_blinds[si]})
                    wins += int(won_f)
                    pbar.update(1)
                    pbar.set_postfix(win=f"{wins / len(results):.1%}", ov=total_overrides)
                    _spawn(si)
                    continue
                obs_list.append(ev.full_obs.astype(np.float32))
                mask_list.append(ev.action_masks().astype(bool))
                spec_list.append(ev._specs.astype(np.int32))
                hctx_list.append(np.asarray(ev.hand_ctx()))
                st_list.append((si, st_name))

            if not st_list:
                continue

            x_b = torch.from_numpy(np.stack(obs_list)).to(dev)
            m_b = torch.from_numpy(np.stack(mask_list)).to(dev)
            sp_b = torch.from_numpy(np.stack(spec_list)).to(dev)
            hctx_np = np.stack(hctx_list)
            hctx_b = torch.from_numpy(hctx_np).to(dev)

            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = net.model(x_b, extra=True)
                lp_a, _ = net.model.action_dist(out[0], out[3], m_b)
                ga_t = lp_a.argmax(dim=-1)
                gpk_t, _, _, _ = net.model.decode_action_picks(
                    x_b, ga_t, sp_b, hctx_b, hctx_np, out[2], out[3], out[4], out[5], amp=amp, pick_fn=net.pick_roll, greedy=True, record=False
                )
            lp_np = lp_a.float().cpu().numpy()
            ga_np = ga_t.cpu().numpy()
            gpk_np = gpk_t.cpu().numpy()

            # Compute proposer action on macro states in one batch
            macro_pos = [bi for bi, (_, stn) in enumerate(st_list) if _is_macro_state(stn) and int(mask_list[bi].sum()) > 1]
            bu_a_map: dict[int, int] = {}
            if macro_pos:
                mx_b = x_b[macro_pos]
                mm_b = m_b[macro_pos]
                with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    p_out = prop_net.model(mx_b, extra=True)
                    p_lp, _ = prop_net.model.action_dist(p_out[0], p_out[3], mm_b)
                    p_ga = p_lp.argmax(dim=-1).cpu().numpy()
                for bi, pa in zip(macro_pos, p_ga):
                    bu_a_map[bi] = int(pa)

            # Build candidate arms & clone children for all macro states
            pending_obs: list[np.ndarray] = []
            # Map pending_obs index -> (bi, arm_i, world_i)
            pending_loc: list[tuple[int, int, int]] = []
            # Need picks for non-greedy arms that require card/joker selection
            pick_requests: list[tuple[int, int]] = []  # (bi, aid)
            macro_arms: dict[int, list[int]] = {}
            for bi in macro_pos:
                mask_row = mask_list[bi]
                ga_i = int(ga_np[bi])
                probs = np.exp(np.clip(lp_np[bi], -30.0, 0.0))
                order = np.argsort(-lp_np[bi])
                arms: list[int] = [ga_i]
                for cand in order:
                    cid = int(cand)
                    if cid == ga_i or not mask_row[cid]:
                        continue
                    if probs[cid] >= 0.02:
                        arms.append(cid)
                    if len(arms) >= 3:
                        break
                bu_i = bu_a_map.get(bi, -1)
                if bu_i >= 0 and mask_row[bu_i] and bu_i not in arms and len(arms) < 4:
                    arms.append(bu_i)
                macro_arms[bi] = arms
                for aid in arms:
                    if aid != ga_i and int(net.model.sel_vmap[aid].item()) >= 0:
                        pick_requests.append((bi, aid))

            # Batch-decode greedy picks for any candidate arms that need them
            arm_picks: dict[tuple[int, int], tuple[int, ...]] = {}
            if pick_requests:
                pr_bi = [bi for bi, _ in pick_requests]
                pr_ai = torch.tensor([aid for _, aid in pick_requests], device=dev, dtype=torch.long)
                with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    pr_pk, _, _, _ = net.model.decode_action_picks(
                        x_b[pr_bi],
                        pr_ai,
                        sp_b[pr_bi],
                        hctx_b[pr_bi],
                        hctx_np[pr_bi],
                        out[2][pr_bi],
                        out[3][pr_bi],
                        (out[4][0][pr_bi], out[4][1][pr_bi]),
                        out[5][pr_bi],
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=True,
                        record=False,
                    )
                pr_pk_np = pr_pk.cpu().numpy()
                for (bi, aid), pks in zip(pick_requests, pr_pk_np):
                    arm_picks[(bi, aid)] = tuple(int(p) for p in pks if int(p) >= 0)

            arm_vals: dict[int, list[list[float]]] = {}
            for bi in macro_pos:
                si, st_name = st_list[bi]
                ev = envs[si]
                assert ev is not None
                arms = macro_arms[bi]
                if len(arms) <= 1:
                    continue
                macro_states += 1
                ga_i = int(ga_np[bi])
                base_rs = (slot_seed[si] * 1000003 + slot_steps[si] * 9176) & 0x7FFFFFFF
                vals_b: list[list[float]] = []
                for ai_idx, aid in enumerate(arms):
                    aname = ACTIONS[aid]
                    pks = tuple(int(p) for p in gpk_np[bi] if int(p) >= 0) if aid == ga_i else arm_picks.get((bi, aid), ())
                    n_w = k_stoch if _is_stochastic_action(aname) else 1
                    w_vals = [0.0] * n_w
                    for wi in range(n_w):
                        c_ev = ev.clone_env(resample_seed=(base_rs + wi)) if _is_stochastic_action(aname) else ev.clone_env()
                        try:
                            _, _, t_c, tr_c, inf_c = c_ev.step((aid, pks))
                            if inf_c.get("illegal"):
                                w_vals[wi] = -1.0
                            elif t_c or tr_c:
                                won_c = bool(inf_c.get("won", False) or int(inf_c.get("ante", 1)) > 8)
                                w_vals[wi] = 1.0 if won_c else 0.0
                            else:
                                c_ev.write_obs()
                                pending_obs.append(c_ev.full_obs.astype(np.float32).copy())
                                pending_loc.append((bi, ai_idx, wi))
                        finally:
                            c_ev.close()
                    vals_b.append(w_vals)
                arm_vals[bi] = vals_b

            # Single batched GPU V_blend50 evaluation for all children
            if pending_obs:
                child_evals += len(pending_obs)
                for i0 in range(0, len(pending_obs), 512):
                    bx = torch.from_numpy(np.stack(pending_obs[i0 : i0 + 512])).to(dev)
                    with torch.inference_mode():
                        pv = predict_pwin_tensor(net.model, bx, amp=amp, lcb_beta=lcb_beta).float().clamp(0.0, 1.0).cpu().numpy()
                    for j, vv in enumerate(pv):
                        bi, ai_idx, wi = pending_loc[i0 + j]
                        arm_vals[bi][ai_idx][wi] = float(vv)

            # Decide and step all live real environments
            for bi, (si, st_name) in enumerate(st_list):
                ev = envs[si]
                assert ev is not None
                ga_i = int(ga_np[bi])
                chosen_a = ga_i
                chosen_pks = tuple(int(p) for p in gpk_np[bi] if int(p) >= 0)
                if bi in arm_vals:
                    arms = macro_arms[bi]
                    means = [float(np.mean(vs)) for vs in arm_vals[bi]]
                    best_idx = int(np.argmax(means))
                    if best_idx != 0 and (means[best_idx] - means[0]) >= min_margin:
                        chosen_a = arms[best_idx]
                        chosen_pks = arm_picks.get((bi, chosen_a), ())
                        total_overrides += 1
                        ov_pairs[f"{_action_family(ACTIONS[ga_i])} -> {_action_family(ACTIONS[chosen_a])}"] += 1

                _, _, term, trunc, info = ev.step((chosen_a, chosen_pks))
                slot_steps[si] += 1
                slot_blinds[si] = max(slot_blinds[si], int(info.get("blinds", slot_blinds[si])))
                if term or trunc or slot_steps[si] >= max_steps:
                    ante_f = int(info.get("ante", ev.status()[1]))
                    won_f = bool(info.get("won", False) or ante_f > 8)
                    results.append({"idx": slot_idx[si], "deck": slot_deck[si], "won": int(won_f), "ante": min(8, ante_f), "blinds": slot_blinds[si]})
                    wins += int(won_f)
                    pbar.update(1)
                    pbar.set_postfix(win=f"{wins / len(results):.1%}", ov=total_overrides)
                    _spawn(si)
    finally:
        pbar.close()
        for e in envs:
            if e is not None:
                e.close()

    results.sort(key=lambda r: r["idx"])
    stats = {
        "macro_states": macro_states,
        "overrides": total_overrides,
        "override_rate": total_overrides / max(1, macro_states),
        "child_evals": child_evals,
        "top_overrides": dict(ov_pairs.most_common(25)),
    }
    return results, stats, time.perf_counter() - t0


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    win = float(np.mean([r["won"] for r in rows])) if n else 0.0
    ante = float(np.mean([r["ante"] for r in rows])) if n else 0.0
    blinds = float(np.mean([r["blinds"] for r in rows])) if n else 0.0
    by_deck: dict[str, dict[str, float]] = {}
    for dk in DECKS:
        dr = [r for r in rows if r["deck"] == dk]
        if dr:
            by_deck[dk] = {
                "games": float(len(dr)),
                "wins": float(sum(r["won"] for r in dr)),
                "win_rate": float(np.mean([r["won"] for r in dr])),
                "mean_ante": float(np.mean([r["ante"] for r in dr])),
            }
    return {"games": n, "win_rate": win, "mean_ante": ante, "mean_blinds": blinds, "per_deck": by_deck}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="5-min pre-flight gate: 1-step V_blend50 macro reranking.")
    p.add_argument("--weights", default="training/weights/rl_mgt_dapo_v1/best.pt")
    p.add_argument("--proposer-weights", default="training/weights/bc_bu_macro_v2/best.pt")
    p.add_argument("--critic-weights", default="training/weights/critic_detached_v3/best.pt")
    p.add_argument("--critic-blend", type=float, default=0.5)
    p.add_argument("--critic-lcb-beta", type=float, default=0.5)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=300000)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--k-stoch", type=int, default=4)
    p.add_argument("--min-margin", type=float, default=0.015)
    p.add_argument("--batch-games", type=int, default=64)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out-json", default="tools/gate_1step_vblend50_300_zpeek.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=False)
    net.model.eval()
    dc = load_detached_critic(args.critic_weights, device=dev)
    net.model._detached_critic = dc
    net.model._detached_critic_blend = float(args.critic_blend)
    net.model._detached_critic_lcb_beta = float(args.critic_lcb_beta)
    prop_net = build_policy(groups, dev, weights=args.proposer_weights, len_buckets=4, compile_model=False)
    prop_net.model.eval()

    pairs = _make_pairs(args.episodes, args.seed)
    g_rows, g_sec = _run_greedy(net, pairs, dev, batch_games=args.batch_games, stake=args.stake, max_steps=args.max_steps, threads=args.threads, amp=amp)
    r_rows, r_stats, r_sec = _run_1step_rerank(
        net,
        prop_net,
        pairs,
        dev,
        batch_games=args.batch_games,
        stake=args.stake,
        max_steps=args.max_steps,
        k_stoch=args.k_stoch,
        min_margin=args.min_margin,
        lcb_beta=args.critic_lcb_beta,
        amp=amp,
    )

    g_sum = _summarize(g_rows)
    r_sum = _summarize(r_rows)
    delta = r_sum["win_rate"] - g_sum["win_rate"]
    bb_g = g_sum["per_deck"].get("b_black", {}).get("win_rate", 0.0)
    bb_r = r_sum["per_deck"].get("b_black", {}).get("win_rate", 0.0)

    out = {
        "config": vars(args),
        "greedy_win": g_sum["win_rate"],
        "rerank_win": r_sum["win_rate"],
        "delta": delta,
        "greedy_ante": g_sum["mean_ante"],
        "rerank_ante": r_sum["mean_ante"],
        "greedy_blinds": g_sum["mean_blinds"],
        "rerank_blinds": r_sum["mean_blinds"],
        "greedy_b_black": bb_g,
        "rerank_b_black": bb_r,
        "greedy_sec": g_sec,
        "rerank_sec": r_sec,
        "rerank_sec_per_game": r_sec / max(1, len(pairs)),
        "stats": r_stats,
        "greedy_per_deck": g_sum["per_deck"],
        "rerank_per_deck": r_sum["per_deck"],
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"Greedy  (n={args.episodes}, S{args.stake}): win={g_sum['win_rate']:.2%} ante={g_sum['mean_ante']:.3f} blinds={g_sum['mean_blinds']:.2f} b_black={bb_g:.1%} ({g_sec:.1f}s)")
    print(f"1-Step  (n={args.episodes}, S{args.stake}): win={r_sum['win_rate']:.2%} ante={r_sum['mean_ante']:.3f} blinds={r_sum['mean_blinds']:.2f} b_black={bb_r:.1%} ({r_sec:.1f}s, {r_sec/max(1,len(pairs)):.2f}s/g)")
    print(f"Delta: {delta:+.2%} | macro={r_stats['macro_states']} ov={r_stats['overrides']} ({r_stats['override_rate']:.1%}) child_evals={r_stats['child_evals']}")
    print("Top overrides:")
    for k, v in list(r_stats["top_overrides"].items())[:15]:
        print(f"  {k:34s} {v}")
    print("Per-deck (greedy -> 1-step):")
    for dk in DECKS:
        gw = g_sum["per_deck"][dk]["win_rate"]
        rw = r_sum["per_deck"][dk]["win_rate"]
        print(f"  {dk:12s} {gw:.1%} -> {rw:.1%} ({rw-gw:+.1%})")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
