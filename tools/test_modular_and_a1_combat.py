"""Fast Falsification Diagnostics:
1. Modular Dual-Policy (Combat = vine_vine_stage2_h0_v1/last.pt, Macro = bc_bu_macro_v1 / bc_bu_hybrid_v1)
   on 300g Gold Stake (seed=100000) to isolate shared-trunk interference vs macro distribution shift.
2. Why `--full-combat` increased A1 deaths (25 vs 12) + whether `--full-combat` rescues `0/48` b_black seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, BalatroEnv, BalatroVecEnv, DECKS, obs_layout

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_COMBAT_STATE = 1


@torch.no_grad()
def eval_dual_policy(combat_net, macro_net, device: torch.device, *, episodes: int = 300, seed: int = 100_000) -> dict:
    groups, _ = obs_layout()
    sc_off = next(off for name, off, _, _ in groups if name == "scalars")
    n_envs = min(256, episodes)
    per_deck_n = [episodes // len(DECKS) + (1 if i < (episodes % len(DECKS)) else 0) for i in range(len(DECKS))]
    env_decks = []
    slot_queues = []
    cur = seed
    tasks = {}
    for d, cnt in zip(DECKS, per_deck_n):
        tasks[d] = list(range(cur, cur + cnt))
        cur += cnt

    from training.reinforcement.frontier_rest_em import _build_slot_queues

    env_decks, slot_queues = _build_slot_queues(tasks, max_envs=n_envs)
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
    bb_wins = 0
    bb_games = 0
    last_act = np.full(n_envs, -1, dtype=np.int32)
    amp = device.type == "cuda"
    combat_net.model.eval()
    macro_net.model.eval()

    try:
        while games < episodes:
            buf = vec.obs_buffer
            st_idx = np.argmax(buf[:, sc_off : sc_off + 10], axis=1)
            is_c = torch.from_numpy(st_idx == _COMBAT_STATE).to(device)
            obs_t = torch.cat([torch.from_numpy(buf).to(device), torch.from_numpy(o["selection"]).to(device)], dim=1)
            mask_np = info["action_mask"].astype(bool).copy()
            ro_blk = (last_act == _REORDER_ID) & (mask_np.sum(axis=1) > 1)
            if ro_blk.any():
                mask_np[ro_blk, _REORDER_ID] = False
            mask_t = torch.from_numpy(mask_np).to(device)
            spec_t = torch.from_numpy(info["sel_spec"]).to(device).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(device)

            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                ac, _, _, pkc, _, _ = combat_net.model.act(
                    obs_t, mask_t, spec_t, hctx_t, info["hand_ctx"], amp=amp, pick_fn=combat_net.pick_roll, greedy=True
                )
                am, _, _, pkm, _, _ = macro_net.model.act(
                    obs_t, mask_t, spec_t, hctx_t, info["hand_ctx"], amp=amp, pick_fn=macro_net.pick_roll, greedy=True
                )
            a_t = torch.where(is_c, ac, am)
            pk_t = torch.where(is_c.unsqueeze(1), pkc, pkm)
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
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
                    if won:
                        wins += 1
                    ante_sum += float(info["ante"][i])
                    if env_decks[i] == "b_black":
                        bb_games += 1
                        if won:
                            bb_wins += 1
                    last_act[i] = -1
                    slot_ptr[i] += 1
    finally:
        vec.close()

    return {
        "episodes": games,
        "win_rate": wins / max(1, games),
        "mean_ante": ante_sum / max(1, games),
        "b_black_win": bb_wins / max(1, bb_games),
    }


@torch.no_grad()
def inspect_full_combat_on_bblack_lost(combat_net, device: torch.device, seeds_json: str) -> dict:
    seeds = json.loads(Path(seeds_json).read_text(encoding="utf-8")).get("b_black", [])[:50]
    ev = BalatroEnv(deck="b_black", stake=8, max_steps=2500, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
    amp = device.type == "cuda"
    groups, _ = obs_layout()
    sc_off = next(off for name, off, _, _ in groups if name == "scalars")
    wins_fc = 0
    ante1_deaths_nn = 0
    ante1_deaths_fc = 0
    sample_diff: list[dict] = []

    try:
        for mode in ("nn", "fc_all", "fc_a12"):
            w = 0
            a1d = 0
            for idx, sd in enumerate(seeds):
                o, inf = ev.reset(seed=int(sd))
                done = False
                last_act = -1
                trace = []
                while not done:
                    buf = ev.obs_buffer
                    st_idx = int(np.argmax(buf[sc_off : sc_off + 10]))
                    ante = int(round(float(buf[sc_off + 10])))
                    rnd = int(round(float(buf[sc_off + 11])))
                    mask = inf["action_mask"].astype(bool).copy()
                    if last_act == _REORDER_ID and mask.sum() > 1:
                        mask[_REORDER_ID] = False
                    obs_t = torch.cat([torch.from_numpy(buf), torch.from_numpy(o["selection"])]).unsqueeze(0).to(device)
                    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                        a_t, _, _, pk_t, _, _ = combat_net.model.act(
                            obs_t,
                            torch.from_numpy(mask).unsqueeze(0).to(device),
                            torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(device).long(),
                            torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(device),
                            inf["hand_ctx"][None, :],
                            amp=amp,
                            pick_fn=combat_net.pick_roll,
                            greedy=True,
                        )
                    aid = int(a_t.item())
                    pks = tuple(int(p) for p in pk_t[0].tolist() if int(p) >= 0)
                    if mode == "fc_all" or (mode == "fc_a12" and ante <= 2):
                        res = ev.solve_combat(aid, policy_picks=pks, full_combat=True)
                        if res is not None:
                            aid, pks = int(res[0]), tuple(int(x) for x in res[1] if int(x) >= 0)
                    last_act = aid
                    if idx < 4 and ante == 1:
                        trace.append(f"R{rnd}:{st_idx}:{aid}{pks}")
                    o, _, term, trunc, inf = ev.step((aid, pks))
                    done = term or trunc
                won = bool(inf.get("won", False))
                final_ante = int(inf.get("ante", 1))
                if won:
                    w += 1
                elif final_ante == 1:
                    a1d += 1
                    if idx < 4:
                        sample_diff.append({"mode": mode, "seed": sd, "trace_a1": trace[:12]})
            if mode == "nn":
                ante1_deaths_nn = a1d
            elif mode == "fc_all":
                wins_fc = w
                ante1_deaths_fc = a1d
            print(f"[A1Check] mode={mode:7s} | b_black_lost_50 wins={w}/50 ante1_deaths={a1d}/50", flush=True)
    finally:
        ev.close()

    return {"wins_fc_all": wins_fc, "a1_deaths_nn": ante1_deaths_nn, "a1_deaths_fc": ante1_deaths_fc, "sample_a1": sample_diff[:6]}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    base_net = build_policy(groups, dev, weights="training/weights/vine_vine_stage2_h0_v1/last.pt", preset="d512", len_buckets=1)
    bu_macro_net = build_policy(groups, dev, weights="training/weights/bc_bu_macro_v1/best.pt", preset="d512", len_buckets=1)
    bu_hyb_net = build_policy(groups, dev, weights="training/weights/bc_bu_hybrid_v1/best.pt", preset="d512", len_buckets=1)

    r_macro = eval_dual_policy(base_net, bu_macro_net, dev, episodes=300, seed=100_000)
    print(f"[Modular] Combat=stage2 + Macro=bc_bu_macro_v1:  {r_macro}", flush=True)
    r_hyb = eval_dual_policy(base_net, bu_hyb_net, dev, episodes=300, seed=100_000)
    print(f"[Modular] Combat=stage2 + Macro=bc_bu_hybrid_v1: {r_hyb}", flush=True)
    fc_res = inspect_full_combat_on_bblack_lost(base_net, dev, "tools/frontier_193_seeds.json")
    Path("tools/modular_and_a1_combat.json").write_text(
        json.dumps({"dual_bu_macro": r_macro, "dual_bu_hybrid": r_hyb, "bblack_fc": fc_res}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
