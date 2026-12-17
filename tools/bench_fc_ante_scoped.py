"""Fast 1,500g vectorized benchmark of Ante-scoped `full_combat` (`ante <= max_ante`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.frontier_rest_em import _build_slot_queues
from training.sim.env import ACTION_INDEX, BalatroVecEnv, DECKS, obs_layout

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_COMBAT_STATE = 1


@torch.no_grad()
def run_eval(net, dev: torch.device, *, episodes: int, seed: int, max_ante: int, full_combat: bool, b_black_only: bool = False) -> dict:
    groups, _ = obs_layout()
    sc_off = next(off for name, off, _, _ in groups if name == "scalars")
    tasks: dict[str, list[int]] = {}
    cur = seed
    for i, d in enumerate(DECKS):
        cnt = episodes // len(DECKS) + (1 if i < episodes % len(DECKS) else 0)
        if cnt > 0:
            tasks[d] = list(range(cur, cur + cnt))
        cur += cnt

    env_decks, slot_queues = _build_slot_queues(tasks, max_envs=256)
    n_envs = len(env_decks)
    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=8,
        max_steps=2500,
        endless_ante=8,
        threads=min(16, n_envs),
        seed_start=seed,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, 8)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)
    wins = 0
    games = 0
    ante_sum = 0.0
    a1_deaths = 0
    per_deck = {d: [0, 0, 0] for d in DECKS}  # wins, games, a1_deaths
    last_act = np.full(n_envs, -1, dtype=np.int32)
    amp = dev.type == "cuda"
    net.model.eval()
    t0 = time.perf_counter()

    try:
        while games < episodes:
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
            if max_ante > 0:
                st_idx = np.argmax(buf[:, sc_off : sc_off + 10], axis=1)
                ante_arr = np.rint(buf[:, sc_off + 10]).astype(np.int32)
                act_slots = (st_idx == _COMBAT_STATE) & (ante_arr <= max_ante)
                if b_black_only:
                    is_bb = np.array([d == "b_black" for d in env_decks], dtype=bool)
                    act_slots &= is_bb
                if act_slots.any():
                    vec.apply_combat_solver(a_np, pk_np, active_slots=act_slots.astype(np.uint8), full_combat=full_combat, fast_guard=False)

            last_act[:] = a_np
            next_seeds = np.array(
                [slot_queues[i][slot_ptr[i] + 1] if slot_ptr[i] + 1 < len(slot_queues[i]) else (i + 1) for i in range(n_envs)],
                dtype=np.uint64,
            )
            o, _, term, trunc, info = vec.step(a_np, pk_np, reset_seeds=next_seeds)
            for i in range(n_envs):
                if slot_ptr[i] >= len(slot_queues[i]):
                    continue
                if term[i] or trunc[i]:
                    games += 1
                    won = bool(info["won"][i])
                    fa = int(info["ante"][i])
                    dk = env_decks[i]
                    per_deck[dk][1] += 1
                    if won:
                        wins += 1
                        per_deck[dk][0] += 1
                    elif fa == 1:
                        a1_deaths += 1
                        per_deck[dk][2] += 1
                    ante_sum += fa
                    last_act[i] = -1
                    slot_ptr[i] += 1
    finally:
        vec.close()

    return {
        "episodes": games,
        "win_rate": wins / max(1, games),
        "mean_ante": ante_sum / max(1, games),
        "a1_deaths": a1_deaths,
        "b_black_wr": per_deck["b_black"][0] / max(1, per_deck["b_black"][1]),
        "b_black_a1_deaths": per_deck["b_black"][2],
        "elapsed_sec": time.perf_counter() - t0,
        "per_deck": {d: {"wr": v[0] / max(1, v[1]), "a1d": v[2], "games": v[1]} for d, v in per_deck.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=100_000)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, preset="d512", len_buckets=1, compile_model=False)

    configs = [
        ("baseline_raw", 0, False, False),
        ("fc_ante1_all", 1, True, False),
        ("fc_ante2_all", 2, True, False),
        ("fc_ante2_black_only", 2, True, True),
        ("guard_ante2_all", 2, False, False),
    ]
    out = {}
    for label, ma, fc, bbo in configs:
        r = run_eval(net, dev, episodes=args.episodes, seed=args.seed, max_ante=ma, full_combat=fc, b_black_only=bbo)
        out[label] = r
        print(
            f"[{label:20s}] WR={r['win_rate']:.2%} A={r['mean_ante']:.2f} A1d={r['a1_deaths']} | "
            f"b_black={r['b_black_wr']:.2%} (A1d={r['b_black_a1_deaths']}) [{r['elapsed_sec']:.1f}s]",
            flush=True,
        )
    Path("tools/bench_fc_ante_scoped.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
