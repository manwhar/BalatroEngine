"""Fast Diagnostic Probe:
1. Solvability of `0/16` `b_black` frontier seeds under elevated `SelectingHand` + `Shop` temperature
   (`T_combat=1.35, T_macro=1.35`, `Pass@32`) + death forensics.
2. Single-Click CRN Verification vs Visible-Cluster Macro CRN Verification yield on `Pass@16` solved seeds.

Usage:
    python -m tools.probe_prefix_and_black0 \
      --weights training/weights/vine_vine_stage2_h0_v1/last.pt \
      --seeds-json tools/frontier_193_seeds.json \
      --out-json tools/probe_prefix_black0.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.frontier_rest_em import _build_slot_queues
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, HS_CTX, IDS, obs_layout

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_REROLL_BOSS_ID = ACTION_INDEX["REROLL_BOSS"]
_OPEN_START = ACTION_INDEX["OPEN_0"]
_OPEN_END = ACTION_INDEX["OPEN_3"]
_PICK_START = ACTION_INDEX["PICK_0"]
_PICK_END = ACTION_INDEX["PICK_7"]

_STATE_NAMES = {
    0: "BlindSelect",
    1: "SelectingHand",
    2: "RoundEval",
    3: "Shop",
    4: "TarotPack",
    5: "PlanetPack",
    6: "SpectralPack",
    7: "StandardPack",
    8: "BuffoonPack",
    9: "GameOver",
}
_MACRO_STATES = frozenset({0, 3, 4, 5, 6, 7, 8})
_COMBAT_STATE = 1


def _obs_state_idx(buf: np.ndarray, sc_off: int) -> int:
    return int(np.argmax(buf[sc_off : sc_off + 10]))


def _is_rng_macro_action(aid: int) -> bool:
    """Returns True if executing `aid` draws unseen future shop/pack/boss RNG."""
    return (
        aid == _REROLL_ID
        or aid == _END_SHOP_ID
        or aid == _SELECT_BLIND_ID
        or aid == _SKIP_BLIND_ID
        or aid == _REROLL_BOSS_ID
        or (_OPEN_START <= aid <= _OPEN_END)
        or (_PICK_START <= aid <= _PICK_END)
    )


@torch.no_grad()
def _run_pass_k(
    net,
    device: torch.device,
    target_seeds: dict[str, list[int]],
    *,
    k_rollouts: int,
    macro_temp: float,
    combat_temp: float,
    stake: int = 8,
    threads: int = 16,
) -> tuple[dict[tuple[str, int], list[tuple[int, tuple[int, ...]]]], dict[str, list[int]]]:
    if not any(target_seeds.values()):
        return {}, {}
    gmap = dict(getattr(net.model, "g", {}))
    sc_off = gmap["scalars"][0]
    expanded = {d: [int(sd) for sd in sds for _ in range(k_rollouts)] for d, sds in target_seeds.items() if sds}
    env_decks, slot_queues = _build_slot_queues(expanded, max_envs=256)
    n_envs = len(env_decks)
    total_games = sum(len(q) for q in slot_queues)
    amp = device.type == "cuda"
    model = net.model
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()
    if hasattr(model, "len_buckets"):
        model.len_buckets = 1

    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=1,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] if q else 1 for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)

    slot_hist: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_envs)]
    last_act = np.full(n_envs, -1, dtype=np.int32)
    won_trajs: dict[tuple[str, int], list[tuple[int, tuple[int, ...]]]] = {}
    done_games = 0
    step_i = 0

    try:
        while done_games < total_games and step_i < 7500:
            step_i += 1
            buf = vec.obs_buffer
            obs_t = torch.cat([torch.from_numpy(buf).to(device), torch.from_numpy(o["selection"]).to(device)], dim=1)
            is_macro = (
                (buf[:, sc_off + 0] > 0.5)
                | (buf[:, sc_off + 3] > 0.5)
                | (buf[:, sc_off + 4 : sc_off + 9].max(axis=1) > 0.5)
            )
            temp_t = torch.where(torch.from_numpy(is_macro).to(device), float(macro_temp), float(combat_temp))
            mask_np = info["action_mask"].astype(bool).copy()
            ro_blk = (last_act == _REORDER_ID) & (mask_np.sum(axis=1) > 1)
            if ro_blk.any():
                mask_np[ro_blk, _REORDER_ID] = False
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                a_t, _, _, pk_t, _, _ = model.act(
                    obs_t,
                    torch.from_numpy(mask_np).to(device),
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
                if term[i] or trunc[i]:
                    d = env_decks[i]
                    sd = int(slot_queues[i][slot_ptr[i]])
                    if bool(info_n["won"][i]) and (d, sd) not in won_trajs:
                        won_trajs[(d, sd)] = list(slot_hist[i])
                    slot_hist[i].clear()
                    last_act[i] = -1
                    slot_ptr[i] += 1
                    done_games += 1
            o, info = o_n, info_n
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
def _collect_greedy_death_forensics(
    net,
    device: torch.device,
    deck: str,
    seeds: list[int],
    *,
    stake: int = 8,
) -> dict[str, Any]:
    if not seeds:
        return {}
    gmap = dict(getattr(net.model, "g", {}))
    sc_off = gmap["scalars"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]
    model = net.model
    amp = device.type == "cuda"
    ante_hist: Counter[int] = Counter()
    round_hist: Counter[int] = Counter()
    joker_count_hist: Counter[int] = Counter()
    ratio_buckets: Counter[str] = Counter()
    dollars_list: list[float] = []

    ev = BalatroEnv(deck=deck, stake=stake, max_steps=2500, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
    try:
        for sd in seeds:
            o, inf = ev.reset(seed=int(sd))
            last_act = -1
            done = False
            best_ratio = 0.0
            last_ante = 1
            last_round = 1
            last_dollars = 0.0
            last_nj = 0
            while not done:
                buf = ev.obs_buffer
                sc = buf[sc_off : sc_off + 48]
                st_idx = _obs_state_idx(buf, sc_off)
                ante = int(round(float(sc[10])))
                rnd = int(round(float(sc[11])))
                last_ante = ante
                last_round = rnd
                last_dollars = float(sc[12])
                jmat = buf[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                last_nj = int((jmat[:, 0] > 0.5).sum())
                if st_idx == _COMBAT_STATE:
                    bc = max(1.0, float(sc[16]))
                    best_ratio = max(best_ratio, float(sc[15]) / bc)
                mask = inf["action_mask"].astype(bool).copy()
                if last_act == _REORDER_ID and mask.sum() > 1:
                    mask[_REORDER_ID] = False
                obs_t = torch.cat([torch.from_numpy(buf), torch.from_numpy(o["selection"])]).unsqueeze(0).to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    a_t, _, _, pk_t, _, _ = model.act(
                        obs_t,
                        torch.from_numpy(mask).unsqueeze(0).to(device),
                        torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(device).long(),
                        torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(device),
                        inf["hand_ctx"][None, :],
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=True,
                    )
                aid = int(a_t.item())
                pks = tuple(int(p) for p in pk_t[0].tolist() if int(p) >= 0)
                last_act = aid
                o, _, term, trunc, inf = ev.step((aid, pks))
                if st_idx == _COMBAT_STATE:
                    sc2 = ev.obs_buffer[sc_off : sc_off + 48]
                    bc2 = max(1.0, float(sc2[16]))
                    best_ratio = max(best_ratio, float(sc2[15]) / bc2)
                done = term or trunc
            if not bool(inf.get("won", False)):
                ante_hist[last_ante] += 1
                round_hist[last_round] += 1
                joker_count_hist[last_nj] += 1
                dollars_list.append(last_dollars)
                if best_ratio < 0.5:
                    ratio_buckets["<0.50"] += 1
                elif best_ratio < 0.80:
                    ratio_buckets["0.50-0.80"] += 1
                elif best_ratio < 1.0:
                    ratio_buckets["0.80-0.99"] += 1
                else:
                    ratio_buckets[">=1.00"] += 1
    finally:
        ev.close()

    return {
        "n_lost": len(dollars_list),
        "ante_hist": dict(sorted(ante_hist.items())),
        "round_hist": dict(sorted(round_hist.items())),
        "joker_count_at_death": dict(sorted(joker_count_hist.items())),
        "score_ratio_buckets": dict(ratio_buckets),
        "mean_dollars_at_death": float(np.mean(dollars_list)) if dollars_list else 0.0,
    }


@torch.no_grad()
def _eval_paired_snaps_crn(
    net,
    device: torch.device,
    jobs: list[tuple[BalatroEnv, list[tuple[int, tuple[int, ...]]], tuple[int, tuple[int, ...]], int, dict[str, Any]]],
    *,
    worlds: int = 16,
    stake: int = 8,
    threads: int = 16,
) -> list[dict[str, Any]]:
    """Evaluates `(pass_script, greedy_step)` from exact pre-divergence `base_snap` over `worlds` paired CRN seeds (zero hindsight leak)."""
    if not jobs:
        return []
    model = net.model
    amp = device.type == "cuda"
    prev_buckets = getattr(model, "len_buckets", 1)
    model.eval()
    if hasattr(model, "len_buckets"):
        model.len_buckets = 1

    # 2 slots per (job, world): even = pass_script, odd = greedy_step, BOTH starting at base_snap with identical w_seed!
    flat_snaps: list[BalatroEnv] = []
    flat_seeds: list[int] = []
    flat_scripts: list[list[tuple[int, tuple[int, ...]]]] = []
    for ji, (base_snap, pass_script, greedy_step, _, _) in enumerate(jobs):
        for wi in range(worlds):
            w_seed = 900001 + ji * 1009 + wi * 37
            flat_snaps.append(base_snap)
            flat_seeds.append(w_seed)
            flat_scripts.append(pass_script)
            flat_snaps.append(base_snap)
            flat_seeds.append(w_seed)
            flat_scripts.append([greedy_step])

    total_slots = len(flat_snaps)
    n_envs = min(256, total_slots)
    vec = BalatroVecEnv(
        n_envs,
        deck="b_red",
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=1,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    outcomes = np.zeros(total_slots, dtype=np.float32)
    try:
        for start in range(0, total_slots, n_envs):
            end = min(total_slots, start + n_envs)
            chunk = end - start
            slot_ids = list(range(chunk))
            o, info = vec.load_slots(slot_ids, flat_snaps[start:end], flat_seeds[start:end])
            active = np.ones(n_envs, dtype=bool)
            active[chunk:] = False
            script_ptr = np.zeros(n_envs, dtype=np.int32)
            last_act = np.full(n_envs, -1, dtype=np.int32)
            steps = 0
            while active.any() and steps < 2200:
                steps += 1
                buf = vec.obs_buffer
                obs_t = torch.cat([torch.from_numpy(buf).to(device), torch.from_numpy(o["selection"]).to(device)], dim=1)
                mask_np = info["action_mask"].astype(bool).copy()
                ro_blk = (last_act == _REORDER_ID) & (mask_np.sum(axis=1) > 1)
                if ro_blk.any():
                    mask_np[ro_blk, _REORDER_ID] = False
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    a_t, _, _, pk_t, _, _ = model.act(
                        obs_t,
                        torch.from_numpy(mask_np).to(device),
                        torch.from_numpy(info["sel_spec"]).to(device).long(),
                        torch.from_numpy(info["hand_ctx"]).to(device),
                        info["hand_ctx"],
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=True,
                    )
                a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
                pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
                for si in range(chunk):
                    if not active[si]:
                        continue
                    sc_list = flat_scripts[start + si]
                    sp = int(script_ptr[si])
                    if sp < len(sc_list):
                        sa, spk = sc_list[sp]
                        if bool(info["action_mask"][si, sa]):
                            a_np[si] = sa
                            pk_np[si] = -1
                            for k, pv in enumerate(spk[: pk_np.shape[1]]):
                                pk_np[si, k] = int(pv)
                            script_ptr[si] += 1
                        else:
                            script_ptr[si] = len(sc_list)
                last_act[:] = a_np
                o, _, term, trunc, info = vec.step(a_np, pk_np)
                done_now = active & (term | trunc)
                if done_now.any():
                    for si in np.where(done_now)[0]:
                        outcomes[start + int(si)] = 1.0 if bool(info["won"][si]) else 0.0
                        active[si] = False
    finally:
        if hasattr(model, "len_buckets"):
            model.len_buckets = prev_buckets
        vec.close()

    results: list[dict[str, Any]] = []
    for ji, (_, _, _, ante, meta) in enumerate(jobs):
        base = ji * worlds * 2
        p_wins = outcomes[base : base + worlds * 2 : 2]
        g_wins = outcomes[base + 1 : base + worlds * 2 : 2]
        diffs = p_wins - g_wins
        q_p = float(p_wins.mean())
        q_g = float(g_wins.mean())
        margin = float(diffs.mean())
        se = float(diffs.std(ddof=1) / np.sqrt(max(1, worlds))) if worlds > 1 else 0.0
        results.append(
            {
                **meta,
                "ante": int(ante),
                "q_pass": q_p,
                "q_greedy": q_g,
                "margin": margin,
                "se": se,
                "passed_se175": bool(margin >= max(0.09, 1.75 * se)),
                "passed_se100": bool(margin >= max(0.05, 1.00 * se)),
            }
        )
    return results


@torch.no_grad()
def _compare_single_vs_cluster_verification(
    net,
    device: torch.device,
    won_trajs: dict[tuple[str, int], list[tuple[int, tuple[int, ...]]]],
    *,
    max_trajs: int = 30,
    worlds: int = 16,
    stake: int = 8,
    threads: int = 16,
) -> dict[str, Any]:
    gmap = dict(getattr(net.model, "g", {}))
    sc_off = gmap["scalars"][0]
    model = net.model
    amp = device.type == "cuda"
    items = list(won_trajs.items())[:max_trajs]

    single_jobs: list[tuple[BalatroEnv, list[tuple[int, tuple[int, ...]]], tuple[int, tuple[int, ...]], int, dict[str, Any]]] = []
    cluster_jobs: list[tuple[BalatroEnv, list[tuple[int, tuple[int, ...]]], tuple[int, tuple[int, ...]], int, dict[str, Any]]] = []

    for (deck, seed), traj in items:
        ev = BalatroEnv(deck=deck, stake=stake, max_steps=2500, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
        try:
            o, inf = ev.reset(seed=int(seed))
            greedy_actions: list[tuple[int, tuple[int, ...], int, int]] = []
            snaps_needed: dict[int, BalatroEnv] = {}
            last_g = -1
            done = False
            for t, (a_pass, p_pass) in enumerate(traj):
                if done:
                    break
                buf = ev.obs_buffer
                st_idx = _obs_state_idx(buf, sc_off)
                ante = int(round(float(buf[sc_off + 10])))
                mask = inf["action_mask"].astype(bool).copy()
                if last_g == _REORDER_ID and mask.sum() > 1:
                    mask[_REORDER_ID] = False
                obs_t = torch.cat([torch.from_numpy(buf), torch.from_numpy(o["selection"])]).unsqueeze(0).to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    a_t, _, _, pk_t, _, _ = model.act(
                        obs_t,
                        torch.from_numpy(mask).unsqueeze(0).to(device),
                        torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(device).long(),
                        torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(device),
                        inf["hand_ctx"][None, :],
                        amp=amp,
                        pick_fn=net.pick_roll,
                        greedy=True,
                    )
                ag = int(a_t.item())
                pg = tuple(int(p) for p in pk_t[0].tolist() if int(p) >= 0)
                greedy_actions.append((ag, pg, st_idx, ante))
                div = (a_pass != ag) or (p_pass != pg)
                if div and ante <= 5 and st_idx in _MACRO_STATES:
                    snaps_needed[t] = ev.clone_env()
                last_g = a_pass
                o, _, term, trunc, inf = ev.step((a_pass, p_pass))
                done = term or trunc

            t = 0
            per_traj_clusters = 0
            while t < len(greedy_actions) and per_traj_clusters < 6:
                ag, pg, st_idx, ante = greedy_actions[t]
                ap, pp = traj[t]
                if t in snaps_needed and ((ap != ag) or (pp != pg)):
                    base_snap = snaps_needed[t]
                    single_jobs.append(
                        (
                            base_snap,
                            [(ap, pp)],
                            (ag, pg),
                            ante,
                            {"deck": deck, "seed": seed, "state": _STATE_NAMES.get(st_idx, "?"), "cluster_len": 1},
                        )
                    )
                    pass_script: list[tuple[int, tuple[int, ...]]] = []
                    c_divs = 0
                    t_cur = t
                    while t_cur < len(greedy_actions) and len(pass_script) < 8:
                        ap_k, pp_k = traj[t_cur]
                        ag_k, pg_k, st_k, _ = greedy_actions[t_cur]
                        if st_k not in _MACRO_STATES:
                            break
                        pass_script.append((ap_k, pp_k))
                        if (ap_k != ag_k) or (pp_k != pg_k):
                            c_divs += 1
                        t_cur += 1
                        if _is_rng_macro_action(ap_k):
                            break
                    cluster_jobs.append(
                        (
                            base_snap,
                            pass_script,
                            (ag, pg),
                            ante,
                            {
                                "deck": deck,
                                "seed": seed,
                                "state": _STATE_NAMES.get(st_idx, "?"),
                                "cluster_len": len(pass_script),
                                "cluster_divs": c_divs,
                            },
                        )
                    )
                    per_traj_clusters += 1
                    t = max(t + 1, t_cur)
                else:
                    t += 1
        finally:
            ev.close()

    single_jobs = single_jobs[:96]
    cluster_jobs = cluster_jobs[:96]
    s_res = _eval_paired_snaps_crn(net, device, single_jobs, worlds=worlds, stake=stake, threads=threads)
    c_res = _eval_paired_snaps_crn(net, device, cluster_jobs, worlds=worlds, stake=stake, threads=threads)

    def _summ(res: list[dict[str, Any]]) -> dict[str, Any]:
        if not res:
            return {"tested": 0}
        n_se175 = sum(1 for r in res if r["passed_se175"])
        n_se100 = sum(1 for r in res if r["passed_se100"])
        divs_se175 = sum(int(r.get("cluster_divs", 1)) for r in res if r["passed_se175"])
        return {
            "tested": len(res),
            "passed_se175": n_se175,
            "pass_rate_se175": n_se175 / len(res),
            "verified_divs_se175": divs_se175,
            "passed_se100": n_se100,
            "pass_rate_se100": n_se100 / len(res),
            "mean_margin": float(np.mean([r["margin"] for r in res])),
            "mean_q_pass": float(np.mean([r["q_pass"] for r in res])),
            "mean_q_greedy": float(np.mean([r["q_greedy"] for r in res])),
        }

    return {
        "n_trajs": len(items),
        "single_click": _summ(s_res),
        "visible_cluster": _summ(c_res),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Probe 0/16 b_black Solvability & Cluster CRN Yield")
    p.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    p.add_argument("--seeds-json", default="tools/frontier_193_seeds.json")
    p.add_argument("--out-json", default="tools/probe_prefix_black0.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--worlds", type=int, default=16)
    args = p.parse_args(argv)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, preset="d512", len_buckets=1, compile_model=False)
    seeds_all = json.loads(Path(args.seeds_json).read_text(encoding="utf-8"))

    # Subset non_black to 45 seeds + all 97 b_black seeds for fast probe
    probe_seeds: dict[str, list[int]] = {}
    if "b_black" in seeds_all:
        probe_seeds["b_black"] = [int(x) for x in seeds_all["b_black"]]
    for d in ("b_nebula", "b_anaglyph", "b_plasma"):
        if d in seeds_all:
            probe_seeds[d] = [int(x) for x in seeds_all[d][:15]]

    print(f"[Probe] Running Pass@16 baseline (T_macro=1.15, T_combat=1.00) on {sum(len(v) for v in probe_seeds.values())} frontier seeds...", flush=True)
    won_base, unsolved_base = _run_pass_k(net, dev, probe_seeds, k_rollouts=16, macro_temp=1.15, combat_temp=1.0, threads=args.threads)
    bb_total = len(probe_seeds.get("b_black", []))
    bb_unsolved = unsolved_base.get("b_black", [])
    bb_solved = bb_total - len(bb_unsolved)
    print(f"[Probe] Baseline Pass@16: total_solved={len(won_base)} | b_black={bb_solved}/{bb_total} solved, {len(bb_unsolved)} unsolved (0/16)", flush=True)

    hot_res: dict[str, Any] = {}
    if bb_unsolved:
        print(f"[Probe] Running Pass@32 hot-combat probe (T_macro=1.35, T_combat=1.35) on {len(bb_unsolved)} 0/16 b_black seeds...", flush=True)
        won_hot, still_unsolved = _run_pass_k(
            net,
            dev,
            {"b_black": bb_unsolved},
            k_rollouts=32,
            macro_temp=1.35,
            combat_temp=1.35,
            threads=args.threads,
        )
        rem = still_unsolved.get("b_black", [])
        hot_res = {
            "tested_0_16_seeds": len(bb_unsolved),
            "solved_pass32_hot": len(won_hot),
            "solve_rate_hot": len(won_hot) / max(1, len(bb_unsolved)),
            "still_unsolved": len(rem),
        }
        print(f"[Probe] Hot Pass@32 rescued {len(won_hot)}/{len(bb_unsolved)} ({hot_res['solve_rate_hot']:.1%}) 0/16 b_black seeds!", flush=True)
        forensics_0_32 = _collect_greedy_death_forensics(net, dev, "b_black", rem[:40])
        forensics_hot_won = _collect_greedy_death_forensics(net, dev, "b_black", [sd for (_, sd) in list(won_hot.keys())[:40]])
        hot_res["forensics_still_0_32"] = forensics_0_32
        hot_res["forensics_rescued_by_hot"] = forensics_hot_won
        print(f"[Probe] 0/32 forensics: {forensics_0_32}", flush=True)
        print(f"[Probe] Hot-rescued forensics: {forensics_hot_won}", flush=True)
        won_base.update(won_hot)

    print(f"[Probe] Comparing Single-Click vs Visible-Macro-Cluster CRN verification (M={args.worlds})...", flush=True)
    crn_comp = _compare_single_vs_cluster_verification(net, dev, won_base, max_trajs=30, worlds=args.worlds, threads=args.threads)
    print(f"[Probe] Single-Click:  {crn_comp['single_click']}", flush=True)
    print(f"[Probe] Macro-Cluster: {crn_comp['visible_cluster']}", flush=True)

    out = {
        "weights": args.weights,
        "baseline_pass16": {
            "b_black_solved": bb_solved,
            "b_black_total": bb_total,
            "total_solved": len(won_base),
        },
        "hot_combat_probe": hot_res,
        "crn_single_vs_cluster": crn_comp,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Probe] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
