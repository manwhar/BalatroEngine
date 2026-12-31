"""Step A Multi-Rollout Critic Calibration & Pairwise Action-Ranking Benchmark.

Single-draw `{0, 1}` metrics (`mc_r2 ~ 0.52`, `shop_rmse ~ 0.270`) compress a ~9pp critic error
against an irreducible Bayes noise floor (`~0.255`). This benchmark collects 200 diverse Ante 1-6
macro states (on-policy, counterfactual off-policy, and legal BU mid-run states), runs M=16..32
paired CRN full-run rollouts per state/arm pair, and measures:
- Multi-rollout `RMSE(V_hat, R_bar_M)`, `MAE`, `R^2` (both main `v_dist` and OOF `critic_folds`)
- Pairwise `Delta V` sign accuracy on counterfactual `(arm_1, arm_2)` branches (`|Delta R_bar| >= 0.03`)

Usage:
    python -m tools.bench_critic_mc \
      --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
      --num-states 200 --worlds 16 --out-json tools/critic_mc_bench.json
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES

_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]


def _batched_full_rollout_crn(
    snapshots: list[BalatroEnv],
    seeds: list[int],
    net,
    dev: torch.device,
    *,
    batch_size: int = 1024,
    threads: int = 16,
    combat_solver: bool = False,
    fast_guard: bool = True,
    greedy: bool = True,
    max_ep_steps: int = 750,
    amp: bool = True,
) -> np.ndarray:
    """Evaluates `(len(snapshots),)` full-run outcomes `{0.0, 1.0}` using persistent FIFO `BalatroVecEnv`."""
    total = len(snapshots)
    outcomes = np.zeros(total, dtype=np.float32)
    if total == 0:
        return outcomes

    cap = min(max(1, batch_size), total)
    use_jf = bool(getattr(net.model, "joker_filters", False))
    vec = BalatroVecEnv(cap, stake=8, threads=threads, reorder_mask=True, joker_filters=use_jf, endless_ante=8)
    try:
        model = net.model
        model.eval()
        pending = deque(range(total))
        slot_job = [-1] * cap
        slot_steps = np.zeros(cap, dtype=np.int32)
        slot_won = np.zeros(cap, dtype=bool)

        init_indices = [pending.popleft() for _ in range(min(cap, len(pending)))]
        init_envs = [snapshots[j] for j in init_indices]
        init_seeds = [seeds[j] for j in init_indices]
        o, info = vec.load_from_envs(init_envs, init_seeds)
        for s_i, j_idx in enumerate(init_indices):
            slot_job[s_i] = j_idx

        active_slots = np.array([1 if j >= 0 else 0 for j in slot_job], dtype=np.uint8)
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
                a, _, _, pk, _, _ = model.act(x, m, sp, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=greedy)
            a_np = a.cpu().numpy().astype(np.int32)
            pk_np = pk.cpu().numpy().astype(np.int32)
            if combat_solver:
                vec.apply_combat_solver(a_np, pk_np, active_slots, full_combat=False, fast_guard=fast_guard)
            o, _, term, trunc, info = vec.step(a_np, pk_np)
            slot_steps += 1
            won_now = info["won"].astype(bool) | (info["ante"] > 8)
            slot_won |= won_now

            done = term | trunc | (slot_steps >= max_ep_steps)
            refill_slots: list[int] = []
            refill_envs: list[BalatroEnv] = []
            refill_seeds: list[int] = []
            for s_i in np.flatnonzero(done & (active_slots > 0)):
                j_done = slot_job[int(s_i)]
                outcomes[j_done] = 1.0 if bool(slot_won[int(s_i)]) else 0.0
                if pending:
                    nxt = pending.popleft()
                    slot_job[int(s_i)] = nxt
                    slot_steps[int(s_i)] = 0
                    slot_won[int(s_i)] = False
                    refill_slots.append(int(s_i))
                    refill_envs.append(snapshots[nxt])
                    refill_seeds.append(seeds[nxt])
                else:
                    slot_job[int(s_i)] = -1
                    active_slots[int(s_i)] = 0
            if refill_slots:
                o, info = vec.load_slots(refill_slots, refill_envs, refill_seeds)
        return outcomes
    finally:
        vec.close()


def _load_bu_legal_macro_snapshots(limit: int, seed: int, *, joker_filters: bool = False) -> list[dict[str, Any]]:
    """Attempts to harvest up to `limit` clean Ante 1-4 macro snapshots from scraped BU trajectories."""
    tdir = Path("output/prod/trajectories")
    if limit <= 0 or not tdir.exists():
        return []
    try:
        from game.balatro_models import ActionType, Location
        from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta
        from training.sim.state_bridge import build_state_dump
    except Exception:
        return []

    rng = np.random.default_rng(seed + 909)
    files = sorted(tdir.glob("*_trajectory.json"))
    if not files:
        return []
    pick_files = rng.choice(len(files), size=min(len(files), limit * 2), replace=False)
    out: list[dict[str, Any]] = []
    probe_env = BalatroEnv(reorder_mask=True, joker_filters=bool(joker_filters))
    try:
        for fi in pick_files:
            if len(out) >= limit:
                break
            try:
                data = json.loads(files[int(fi)].read_text(encoding="utf-8"))
                steps = data.get("steps") or []
                curr = _deserialize_initial_state(data["initial_state"])
                cands = []
                for sd in steps[1:]:
                    delta = deserialize_delta(sd, prev_state=curr)
                    curr = apply_delta(curr, delta)
                    if 1 <= int(curr.ante) <= 4 and curr.location in (Location.SHOP, Location.SELECT):
                        cands.append(curr)
                if not cands:
                    continue
                chosen = cands[int(rng.integers(len(cands)))]
                dump = build_state_dump(chosen)
                probe_env.load_state_json(json.dumps(dump), auto_advance=False)
                st_name, ante, _, _, _, _, term = probe_env.status()
                if term or st_name not in ("Shop", "BlindSelect"):
                    continue
                mask = probe_env.action_masks()
                legal = np.flatnonzero(mask)
                if len(legal) < 2:
                    continue
                out.append({"env": probe_env.clone_env(), "source": "bu_pool_b", "ante": int(ante)})
            except Exception:
                continue
    finally:
        probe_env.close()
    return out


def run_benchmark(
    *,
    weights: str,
    critic_weights: str = "",
    compare_base: bool = False,
    lcb_beta: float = 0.5,
    num_states: int = 200,
    worlds: int = 16,
    seed: int = 77_000,
    threads: int = 16,
    combat_solver: bool = False,
    fast_guard: bool = True,
    greedy: bool = True,
    include_bu: bool = True,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    out_json: str = "",
) -> dict[str, Any]:
    dev = torch.device(device_str)
    amp = bool(dev.type == "cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    base_env = BalatroEnv(reorder_mask=True)
    groups = base_env.groups
    obs_dim = int(base_env.obs_size + len(SEL_FEATURES))
    base_env.close()

    net = build_policy(groups, dev, weights=weights, len_buckets=4, compile_model=False)
    model = net.model
    model.eval()
    use_jf = bool(getattr(model, "joker_filters", False))
    detached_critic = None
    if critic_weights:
        from training.models.critic import load_detached_critic
        detached_critic = load_detached_critic(critic_weights, device=dev)
        print(f"[Critic] Benchmarking DetachedEnsembleCritic ({detached_critic.n_folds} folds, h={detached_critic.hidden}) from {critic_weights}", flush=True)

    n_bu_target = num_states // 4 if include_bu else 0
    bu_items = _load_bu_legal_macro_snapshots(n_bu_target, seed, joker_filters=use_jf)
    n_on_target = max(1, (num_states - len(bu_items)) * 2 // 3)
    n_off_target = max(0, num_states - len(bu_items) - n_on_target)

    # Collect on-policy + off-policy macro snapshots + counterfactual pairs via fast VecEnv
    col_vec = BalatroVecEnv(64, stake=8, threads=threads, reorder_mask=True, joker_filters=use_jf, endless_ante=8)
    on_items: list[dict[str, Any]] = []
    off_items: list[dict[str, Any]] = []
    cf_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []  # (post-arm-1 state, post-arm-2 state)

    try:
        seeds_init = rng.integers(1, 2**31 - 1, size=64, dtype=np.uint64)
        o, info = col_vec.reset(seeds=seeds_init)
        steps_col = 0
        while (len(on_items) < n_on_target or len(off_items) < n_off_target or len(cf_pairs) < 40) and steps_col < 600:
            x = torch.cat(
                [torch.from_numpy(col_vec.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)],
                dim=1,
            )
            m = torch.from_numpy(info["action_mask"]).to(dev)
            sp = torch.from_numpy(col_vec._specs).to(dev)
            hctx_np = col_vec._hctx
            hctx_t = torch.from_numpy(hctx_np).to(dev)
            with torch.inference_mode():
                a, _, _, pk, _, _ = model.act(x, m, sp, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=greedy)
            a_np = a.cpu().numpy().astype(np.int32)
            pk_np = pk.cpu().numpy().astype(np.int32)
            if combat_solver:
                col_vec.apply_combat_solver(a_np, pk_np, None, full_combat=False, fast_guard=fast_guard)

            # Inspect statuses on a stride to harvest Ante 1-6 Shop/BlindSelect states
            if steps_col >= 6 and steps_col % 5 == 0:
                statuses = col_vec.game_statuses()
                masks_np = info["action_mask"]
                for si, (st_name, ante, _, _, _, _, term) in enumerate(statuses):
                    if term or not (1 <= ante <= 6) or st_name not in ("Shop", "BlindSelect"):
                        continue
                    legal = np.flatnonzero(masks_np[si])
                    if len(legal) < 2:
                        continue
                    u = float(rng.random())
                    if len(on_items) < n_on_target and u < 0.45:
                        on_items.append({"env": col_vec.snapshot_slot(si), "source": "on_policy", "ante": int(ante)})
                    elif (len(off_items) < n_off_target or len(cf_pairs) < 40) and u >= 0.45:
                        snap = col_vec.snapshot_slot(si)
                        # Pick 2 distinct parameter-free macro arms (e.g. policy argmax vs alt legal BUY/REROLL/END_SHOP/SKIP)
                        no_pick_legal = [
                            int(ai)
                            for ai in legal
                            if int(model.sel_vmap[ai].item()) < 0
                            or int(col_vec._specs[si, int(model.sel_vmap[ai].item()), 1]) < 0
                        ]
                        if len(no_pick_legal) >= 2:
                            arm1 = int(a_np[si]) if int(a_np[si]) in no_pick_legal else no_pick_legal[0]
                            alts = [ai for ai in no_pick_legal if ai != arm1]
                            arm2 = int(alts[int(rng.integers(len(alts)))])
                            e1 = snap.clone_env()
                            _, _, t1, _, i1 = e1.step(arm1)
                            e2 = snap.clone_env()
                            _, _, t2, _, i2 = e2.step(arm2)
                            snap.close()
                            if (not t1 and not i1["illegal"]) and (not t2 and not i2["illegal"]):
                                if len(off_items) < n_off_target:
                                    off_items.append({"env": e2.clone_env(), "source": "off_policy", "ante": int(ante)})
                                if len(cf_pairs) < 40:
                                    cf_pairs.append(
                                        (
                                            {"env": e1, "source": "cf_arm1", "ante": int(ante), "act": ACTIONS[arm1]},
                                            {"env": e2, "source": "cf_arm2", "ante": int(ante), "act": ACTIONS[arm2]},
                                        )
                                    )
                                else:
                                    e1.close()
                                    e2.close()
                            else:
                                e1.close()
                                e2.close()
                        else:
                            snap.close()

            o, _, _, _, info = col_vec.step(a_np, pk_np)
            steps_col += 1
    finally:
        col_vec.close()

    all_states = on_items + off_items + bu_items
    pair_flat = [item for p1, p2 in cf_pairs for item in (p1, p2)]
    eval_list = all_states + pair_flat
    n_eval = len(eval_list)
    if n_eval == 0:
        raise RuntimeError("Failed to collect any macro states for critic benchmark.")

    # Compute V_hat (and OOF V_hat if critic_folds exist)
    x_eval = np.empty((n_eval, obs_dim), dtype=np.float32)
    for idx, item in enumerate(eval_list):
        item["env"].write_obs()
        x_eval[idx] = item["env"].full_obs.astype(np.float32)

    v_hat = np.empty(n_eval, dtype=np.float32)
    v_oof = np.empty(n_eval, dtype=np.float32)
    v_lcb = np.empty(n_eval, dtype=np.float32)
    has_folds = (detached_critic is not None) or (getattr(model, "critic_folds", None) is not None)
    with torch.no_grad():
        for i0 in range(0, n_eval, 256):
            xb = torch.from_numpy(x_eval[i0 : i0 + 256]).to(dev)
            if detached_critic is not None:
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    ro_b = model(xb, extra=True)[3][:, 0].float()
                vo = detached_critic.predict_oof(ro_b, xb).float().cpu().numpy()
                vl = detached_critic.predict_lcb(ro_b, xb, lcb_beta=lcb_beta).float().cpu().numpy()
                v_hat[i0 : i0 + 256] = vo
                v_oof[i0 : i0 + 256] = vo
                v_lcb[i0 : i0 + 256] = vl
            else:
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    _, vv = model(xb, extra=False)
                v_hat[i0 : i0 + 256] = vv.float().cpu().numpy()
                if has_folds:
                    v_oof[i0 : i0 + 256] = model.predict_value_oof(xb, amp=amp).float().cpu().numpy()
                    v_lcb[i0 : i0 + 256] = model.predict_value_lcb(xb, lcb_beta=lcb_beta, amp=amp).float().cpu().numpy()
                else:
                    v_oof[i0 : i0 + 256] = v_hat[i0 : i0 + 256]
                    v_lcb[i0 : i0 + 256] = v_hat[i0 : i0 + 256]

    # Expand all states x `worlds` CRN seeds (using SAME seed vector for each state & counterfactual pair!)
    crn_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(worlds)]
    roll_envs: list[BalatroEnv] = []
    roll_seeds: list[int] = []
    for item in all_states:
        for w_s in crn_seeds:
            roll_envs.append(item["env"])
            roll_seeds.append(w_s)
    for p1, p2 in cf_pairs:
        p_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(worlds)]
        for item in (p1, p2):
            for w_s in p_seeds:
                roll_envs.append(item["env"])
                roll_seeds.append(w_s)

    outcomes = _batched_full_rollout_crn(
        roll_envs,
        roll_seeds,
        net,
        dev,
        batch_size=min(1024, max(256, len(roll_envs))),
        threads=threads,
        combat_solver=combat_solver,
        fast_guard=fast_guard,
        greedy=greedy,
        amp=amp,
    ).reshape(n_eval, worlds)
    r_bar = outcomes.mean(axis=1)

    n_states = len(all_states)
    st_r = r_bar[:n_states]
    st_v = v_hat[:n_states]
    st_oof = v_oof[:n_states]
    st_lcb = v_lcb[:n_states]
    err = st_v - st_r
    rmse = float(math.sqrt(float(np.mean(err**2))))
    mae = float(np.mean(np.abs(err)))
    var_r = float(np.var(st_r))
    r2 = float(1.0 - np.mean(err**2) / max(1e-6, var_r)) if var_r > 1e-6 else 0.0
    oof_rmse = float(math.sqrt(float(np.mean((st_oof - st_r) ** 2)))) if has_folds else rmse
    oof_r2 = float(1.0 - np.mean((st_oof - st_r) ** 2) / max(1e-6, var_r)) if (has_folds and var_r > 1e-6) else r2
    lcb_rmse = float(math.sqrt(float(np.mean((st_lcb - st_r) ** 2)))) if has_folds else rmse
    lcb_r2 = float(1.0 - np.mean((st_lcb - st_r) ** 2) / max(1e-6, var_r)) if (has_folds and var_r > 1e-6) else r2

    by_source: dict[str, dict[str, Any]] = {}
    srcs = np.array([s["source"] for s in all_states])
    for src in ("on_policy", "off_policy", "bu_pool_b"):
        ms = srcs == src
        if ms.any():
            e_s = st_v[ms] - st_r[ms]
            by_source[src] = {
                "count": int(ms.sum()),
                "mean_r_bar": float(st_r[ms].mean()),
                "mean_v_hat": float(st_v[ms].mean()),
                "rmse": float(math.sqrt(float(np.mean(e_s**2)))),
                "bias": float(e_s.mean()),
            }

    # Pairwise counterfactual ΔV ranking accuracy
    pair_r1 = r_bar[n_states::2]
    pair_r2 = r_bar[n_states + 1 :: 2]
    pair_v1 = v_oof[n_states::2] if has_folds else v_hat[n_states::2]
    pair_v2 = v_oof[n_states + 1 :: 2] if has_folds else v_hat[n_states + 1 :: 2]
    dr = pair_r1 - pair_r2
    dv = pair_v1 - pair_v2
    sig3 = np.abs(dr) >= 0.03
    sig5 = np.abs(dr) >= 0.05
    acc3 = float((np.sign(dv[sig3]) == np.sign(dr[sig3])).mean()) if sig3.any() else float("nan")
    acc5 = float((np.sign(dv[sig5]) == np.sign(dr[sig5])).mean()) if sig5.any() else float("nan")
    dv_lcb = v_lcb[n_states::2] - v_lcb[n_states + 1 :: 2]
    lcb_acc3 = float((np.sign(dv_lcb[sig3]) == np.sign(dr[sig3])).mean()) if (has_folds and sig3.any()) else acc3

    for item in eval_list:
        item["env"].close()

    res = {
        "weights": str(weights),
        "num_states": int(n_states),
        "worlds": int(worlds),
        "total_rollouts": int(len(roll_envs)),
        "rmse_v_vs_rbar": rmse,
        "oof_rmse_vs_rbar": oof_rmse,
        "oof_r2_vs_rbar": oof_r2,
        "lcb_rmse_vs_rbar": lcb_rmse,
        "lcb_r2_vs_rbar": lcb_r2,
        "mae_v_vs_rbar": mae,
        "r2_v_vs_rbar": r2,
        "mean_rbar": float(st_r.mean()),
        "mean_vhat": float(st_v.mean()),
        "by_source": by_source,
        "pairwise_total": int(len(cf_pairs)),
        "pairwise_sig_03_count": int(sig3.sum()),
        "pairwise_acc_03": acc3,
        "pairwise_lcb_acc_03": lcb_acc3,
        "pairwise_sig_05_count": int(sig5.sum()),
        "pairwise_acc_05": acc5,
    }
    print(f"\n=== STEP A: {n_states}-STATE x M={worlds} MULTI-ROLLOUT CRITIC BENCHMARK ===")
    print(
        f"RMSE(V_hat, R_bar_{worlds})={rmse:.4f} (OOF={oof_rmse:.4f} R^2={oof_r2:.4f} | LCB={lcb_rmse:.4f} R^2={lcb_r2:.4f}) "
        f"| MAE={mae:.4f} | R^2={r2:.4f} | Pairwise ΔV acc (|ΔR|>=0.03, n={res['pairwise_sig_03_count']})={acc3:.1%} (LCB={lcb_acc3:.1%}) | (>=0.05, n={res['pairwise_sig_05_count']})={acc5:.1%}"
    )
    for src, st in by_source.items():
        print(
            f"  {src:<10s} n={st['count']:3d}  mean_R={st['mean_r_bar']:.3f}  mean_V={st['mean_v_hat']:.3f}  bias={st['bias']:+.3f}  RMSE={st['rmse']:.4f}"
        )
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved critic benchmark JSON: {p}", flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Multi-rollout CRN critic calibration & ranking benchmark.")
    p.add_argument("--weights", required=True)
    p.add_argument("--critic-weights", default="", help="Optional standalone DetachedEnsembleCritic checkpoint.")
    p.add_argument("--compare-base", action="store_true", help="Accepted for explicit paired base comparison (seeds torch+numpy).")
    p.add_argument("--lcb-beta", type=float, default=0.5)
    p.add_argument("--num-states", type=int, default=200)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--seed", type=int, default=77_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--combat-solver", action="store_true", help="Enable Rust combat solver during benchmark rollouts (default off to match raw greedy).")
    p.add_argument("--no-greedy", action="store_true", help="Use sampled rollouts instead of greedy rollouts.")
    p.add_argument("--no-fast-guard", action="store_true")
    p.add_argument("--no-bu-states", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="")
    ns = p.parse_args(argv)
    run_benchmark(
        weights=ns.weights,
        critic_weights=ns.critic_weights,
        lcb_beta=ns.lcb_beta,
        num_states=ns.num_states,
        worlds=ns.worlds,
        seed=ns.seed,
        threads=ns.threads,
        combat_solver=bool(ns.combat_solver),
        fast_guard=not ns.no_fast_guard,
        greedy=not ns.no_greedy,
        include_bu=not ns.no_bu_states,
        device_str=ns.device,
        out_json=ns.out_json,
    )


if __name__ == "__main__":
    main()
