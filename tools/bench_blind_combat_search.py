"""Benchmark Early-Ante Blind-Outcome CRN Combat Search (Zero Heuristic Override Bias).

At `SelectingHand` steps (`ante <= max_ante`), whenever `NN greedy` and `Rust full_combat`
disagree (or NN entropy >= ent_thresh), evaluates deduplicated `{NN greedy, NN #2, Rust full_combat,
Rust discard}` over `M` paired CRN deck-draw worlds rolled out ONLY to the end of the current blind
(typically 1-5 steps!). Overrides `NN greedy` only when `best` beats `NN greedy` by
`>= max(min_margin, se_mult * SE)`.

Tests:
1. `50` greedy-lost `b_black` seeds from `tools/frontier_193_seeds.json`
2. `300g` Gold Stake (`seed=100000`, all 15 decks) vs `61.67%` baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.frontier_rest_em import _build_slot_queues
from training.sim.env import ACTION_INDEX, BalatroEnv, BalatroVecEnv, DECKS, obs_layout

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_COMBAT_STATE = 1


@torch.no_grad()
def _nn_action_for_mask(net, dev: torch.device, buf: np.ndarray, sel: np.ndarray, inf: dict[str, Any], mask: np.ndarray) -> tuple[int, tuple[int, ...], torch.Tensor]:
    amp = dev.type == "cuda"
    obs_t = torch.cat([torch.from_numpy(buf), torch.from_numpy(sel)]).unsqueeze(0).to(dev)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(dev)
    spec_t = torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(dev).long()
    hctx_t = torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(dev)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        logits, _, _, glob_h, _, _ = net.model(obs_t, extra=True)
        lp, _ = net.model.action_dist(logits, glob_h, mask_t)
        a_t, _, _, pk_t, _, _ = net.model.act(
            obs_t, mask_t, spec_t, hctx_t, inf["hand_ctx"][None, :], amp=amp, pick_fn=net.pick_roll, greedy=True
        )
    aid = int(a_t.item())
    pks = tuple(int(p) for p in pk_t[0].tolist() if int(p) >= 0)
    return aid, pks, lp[0].float().cpu()


@torch.no_grad()
def _picks_for_forced_action(net, dev: torch.device, buf: np.ndarray, sel: np.ndarray, inf: dict[str, Any], aid: int) -> tuple[int, tuple[int, ...]]:
    amp = dev.type == "cuda"
    obs_t = torch.cat([torch.from_numpy(buf), torch.from_numpy(sel)]).unsqueeze(0).to(dev)
    m1 = np.zeros_like(inf["action_mask"], dtype=bool)
    m1[int(aid)] = True
    mask_t = torch.from_numpy(m1).unsqueeze(0).to(dev)
    spec_t = torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(dev).long()
    hctx_t = torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(dev)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        a_t, _, _, pk_t, _, _ = net.model.act(
            obs_t, mask_t, spec_t, hctx_t, inf["hand_ctx"][None, :], amp=amp, pick_fn=net.pick_roll, greedy=True
        )
    return int(a_t.item()), tuple(int(p) for p in pk_t[0].tolist() if int(p) >= 0)


@torch.no_grad()
def _score_combat_arms_crn(
    net,
    dev: torch.device,
    vec: BalatroVecEnv,
    sc_off: int,
    ev: BalatroEnv,
    cands: list[tuple[int, tuple[int, ...]]],
    *,
    start_ante: int,
    start_round: int,
    start_dollars: float,
    worlds: int,
    seed_tag: int,
) -> tuple[int, dict[str, float]]:
    """Evaluates `cands` (`cands[0]` = NN greedy) across `worlds` paired CRN deck-draw worlds to end of current blind."""
    n_cands = len(cands)
    total = n_cands * worlds
    snaps = [ev] * total
    seeds = [seed_tag + wi * 37 for _ in range(n_cands) for wi in range(worlds)]
    slot_ids = list(range(total))
    o, info = vec.load_slots(slot_ids, snaps, seeds)

    n_envs = vec.obs_buffer.shape[0]
    active = np.zeros(n_envs, dtype=bool)
    active[:total] = True
    scores = np.zeros(total, dtype=np.float32)
    cleared = np.zeros(total, dtype=np.float32)
    first_step = True
    last_act = np.full(n_envs, -1, dtype=np.int32)
    amp = dev.type == "cuda"
    steps = 0

    while active.any() and steps < 24:
        steps += 1
        buf = vec.obs_buffer
        obs_t = torch.cat([torch.from_numpy(buf).to(dev), torch.from_numpy(o["selection"]).to(dev)], dim=1)
        mask_np = info["action_mask"].astype(bool).copy()
        ro_blk = (last_act == _REORDER_ID) & (mask_np.sum(axis=1) > 1)
        if ro_blk.any():
            mask_np[ro_blk, _REORDER_ID] = False
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            a_t, _, _, pk_t, _, _ = net.model.act(
                obs_t,
                torch.from_numpy(mask_np).to(dev),
                torch.from_numpy(info["sel_spec"]).to(dev).long(),
                torch.from_numpy(info["hand_ctx"]).to(dev),
                info["hand_ctx"],
                amp=amp,
                pick_fn=net.pick_roll,
                greedy=True,
            )
        a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
        pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
        if first_step:
            for ci, (ca, cpk) in enumerate(cands):
                for wi in range(worlds):
                    si = ci * worlds + wi
                    a_np[si] = int(ca)
                    pk_np[si] = -1
                    for k, pv in enumerate(cpk[: pk_np.shape[1]]):
                        pk_np[si, k] = int(pv)
            first_step = False
        last_act[:] = a_np
        o, _, term, trunc, info = vec.step(a_np, pk_np)
        buf2 = vec.obs_buffer
        for si in np.where(active)[0]:
            if term[si] or trunc[si]:
                won = bool(info["won"][si])
                scores[si] = 1.0 if won else 0.0
                cleared[si] = 1.0 if won else 0.0
                active[si] = False
                continue
            sc2 = buf2[si, sc_off : sc_off + 48]
            st2 = int(np.argmax(sc2[:10]))
            ante2 = int(round(float(sc2[10])))
            rnd2 = int(round(float(sc2[11])))
            if st2 != _COMBAT_STATE or ante2 != start_ante or rnd2 != start_round:
                # Cleared current blind! Score survival + hands_left + extra dollars earned
                hl = max(0.0, float(sc2[13]))
                dlr_gain = max(0.0, float(sc2[12]) - start_dollars)
                cleared[si] = 1.0
                scores[si] = 1.0 + 0.02 * hl + 0.01 * min(6.0, dlr_gain)
                active[si] = False

    # If any slot hit step cap without ending blind, fallback to chip progress
    for si in np.where(active)[0]:
        sc2 = vec.obs_buffer[si, sc_off : sc_off + 48]
        need = max(1.0, float(sc2[16]))
        scores[si] = 0.25 * min(0.99, float(sc2[15]) / need)

    mat = scores.reshape(n_cands, worlds)
    cmat = cleared.reshape(n_cands, worlds)
    base = mat[0]
    best_ci = 0
    best_margin = 0.0
    best_se = 0.0
    for ci in range(1, n_cands):
        diff = mat[ci] - base
        m = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(max(1, worlds))) if worlds > 1 else 0.0
        if m > best_margin and m >= max(0.06, 1.5 * se):
            best_ci = ci
            best_margin = m
            best_se = se
    return best_ci, {
        "best_ci": float(best_ci),
        "margin": best_margin,
        "se": best_se,
        "p_clr_nn": float(cmat[0].mean()),
        "p_clr_best": float(cmat[best_ci].mean()),
    }


@torch.no_grad()
def eval_tasks_with_blind_search(
    net,
    dev: torch.device,
    tasks: list[tuple[str, int]],
    *,
    max_ante: int = 3,
    worlds: int = 16,
    ent_thresh: float = 0.35,
    threads: int = 16,
) -> dict[str, Any]:
    groups, _ = obs_layout()
    sc_off = next(off for name, off, _, _ in groups if name == "scalars")
    vec = BalatroVecEnv(
        max(128, 6 * worlds),
        deck="b_red",
        stake=8,
        max_steps=2500,
        endless_ante=8,
        threads=threads,
        seed_start=1,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    ev = BalatroEnv(deck="b_red", stake=8, max_steps=2500, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)

    wins = 0
    ante_sum = 0.0
    ante1_deaths = 0
    searches = 0
    overrides = 0
    per_deck_w: dict[str, list[int]] = {}

    try:
        for gi, (deck, sd) in enumerate(tasks):
            ev.set_deck(deck, 8)
            o, inf = ev.reset(seed=int(sd))
            done = False
            last_act = -1
            step_i = 0
            while not done:
                step_i += 1
                buf = ev.obs_buffer
                sc = buf[sc_off : sc_off + 48]
                st_idx = int(np.argmax(sc[:10]))
                ante = int(round(float(sc[10])))
                rnd = int(round(float(sc[11])))
                mask = inf["action_mask"].astype(bool).copy()
                if last_act == _REORDER_ID and mask.sum() > 1:
                    mask[_REORDER_ID] = False
                a_nn, pk_nn, lp = _nn_action_for_mask(net, dev, buf, o["selection"], inf, mask)
                aid, pks = a_nn, pk_nn

                if st_idx == _COMBAT_STATE and ante <= max_ante:
                    probs = torch.exp(lp)
                    ent = float(-(probs[probs > 0] * lp[probs > 0]).sum().item())
                    res_fc = ev.solve_combat(a_nn, policy_picks=pk_nn, full_combat=True)
                    rust_cand = (int(res_fc[0]), tuple(int(p) for p in res_fc[1] if int(p) >= 0)) if res_fc is not None else None
                    disagrees = rust_cand is not None and (rust_cand[0] != a_nn or tuple(sorted(rust_cand[1])) != tuple(sorted(pk_nn)))
                    if disagrees or ent >= ent_thresh:
                        cands: list[tuple[int, tuple[int, ...]]] = [(a_nn, pk_nn)]
                        seen = {(a_nn, tuple(sorted(pk_nn)))}
                        if rust_cand is not None and (rust_cand[0], tuple(sorted(rust_cand[1]))) not in seen:
                            cands.append(rust_cand)
                            seen.add((rust_cand[0], tuple(sorted(rust_cand[1]))))
                        # Also test Rust discard-leaning option if discards_left > 0
                        if float(sc[14]) > 0.0 and bool(mask[_DISCARD_ID]):
                            res_dc = ev.solve_combat(_DISCARD_ID, policy_picks=None, full_combat=True)
                            if res_dc is not None:
                                dc_c = (int(res_dc[0]), tuple(int(p) for p in res_dc[1] if int(p) >= 0))
                                if (dc_c[0], tuple(sorted(dc_c[1]))) not in seen:
                                    cands.append(dc_c)
                                    seen.add((dc_c[0], tuple(sorted(dc_c[1]))))
                        # Add NN #2 alternative combat action if prob >= 0.04
                        vals, idxs = torch.topk(probs, min(3, probs.shape[0]))
                        for pv, iv in zip(vals.tolist(), idxs.tolist()):
                            if pv >= 0.04 and iv != a_nn and iv != _REORDER_ID and len(cands) < 5:
                                a2, pk2 = _picks_for_forced_action(net, dev, buf, o["selection"], inf, int(iv))
                                if (a2, tuple(sorted(pk2))) not in seen:
                                    cands.append((a2, pk2))
                                    seen.add((a2, tuple(sorted(pk2))))
                        if len(cands) >= 2:
                            searches += 1
                            best_ci, _ = _score_combat_arms_crn(
                                net,
                                dev,
                                vec,
                                sc_off,
                                ev,
                                cands,
                                start_ante=ante,
                                start_round=rnd,
                                start_dollars=float(sc[12]),
                                worlds=worlds,
                                seed_tag=700001 + gi * 4099 + step_i * 101,
                            )
                            if best_ci > 0:
                                aid, pks = cands[best_ci]
                                overrides += 1

                last_act = aid
                o, _, term, trunc, inf = ev.step((aid, pks))
                done = term or trunc

            won = bool(inf.get("won", False))
            fa = int(inf.get("ante", 1))
            if won:
                wins += 1
            elif fa == 1:
                ante1_deaths += 1
            ante_sum += fa
            row = per_deck_w.setdefault(deck, [0, 0])
            row[0] += 1 if won else 0
            row[1] += 1
    finally:
        ev.close()
        vec.close()

    return {
        "games": len(tasks),
        "wins": wins,
        "win_rate": wins / max(1, len(tasks)),
        "mean_ante": ante_sum / max(1, len(tasks)),
        "ante1_deaths": ante1_deaths,
        "searches": searches,
        "overrides": overrides,
        "per_deck": {d: {"wins": v[0], "games": v[1], "wr": v[0] / max(1, v[1])} for d, v in sorted(per_deck_w.items())},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Early-Ante Blind-Outcome CRN Combat Search")
    p.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    p.add_argument("--max-ante", type=int, default=3)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--seed", type=int, default=100_000)
    p.add_argument("--out-json", default="tools/bench_blind_combat_search.json")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, preset="d512", len_buckets=1, compile_model=False)

    bb_lost = [( "b_black", int(sd) ) for sd in json.loads(Path("tools/frontier_193_seeds.json").read_text(encoding="utf-8")).get("b_black", [])[:50]]
    print(f"[BlindSearch] 1) Testing 50 greedy-lost b_black seeds (max_ante={args.max_ante}, W={args.worlds})...", flush=True)
    r_bb = eval_tasks_with_blind_search(net, dev, bb_lost, max_ante=args.max_ante, worlds=args.worlds)
    print(f"[BlindSearch] b_black_50: {r_bb}", flush=True)

    tasks_15: list[tuple[str, int]] = []
    cur = args.seed
    for i, d in enumerate(DECKS):
        cnt = args.episodes // len(DECKS) + (1 if i < args.episodes % len(DECKS) else 0)
        for sd in range(cur, cur + cnt):
            tasks_15.append((d, sd))
        cur += cnt
    print(f"[BlindSearch] 2) Testing {len(tasks_15)}g Gold Stake (seed={args.seed})...", flush=True)
    r_all = eval_tasks_with_blind_search(net, dev, tasks_15, max_ante=args.max_ante, worlds=args.worlds)
    print(f"[BlindSearch] all_{len(tasks_15)}: {r_all}", flush=True)

    Path(args.out_json).write_text(json.dumps({"b_black_50": r_bb, "eval_all": r_all}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
