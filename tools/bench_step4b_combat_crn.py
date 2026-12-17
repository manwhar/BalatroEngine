"""Zero-training Step 4B falsification gate: Greedy vs 1-Blind CRN CombatVine Search (n=300)."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from training.models.io import load_checkpoint
from training.reinforcement.combat_vine import (
    CombatVineConfig,
    evaluate_combat_probes_crn,
)
from training.sim.env import ACTIONS, DECKS, BalatroEnv, BalatroVecEnv, obs_layout

_PLAY_ID = ACTIONS.index("PLAY")
_DISCARD_ID = ACTIONS.index("DISCARD")


def _run_300g_mode(
    net_model: Any,
    net_wrap: Any,
    dev: torch.device,
    *,
    use_combat_vine: bool,
    episodes: int = 300,
    seed: int = 100_000,
    conc: int = 60,
    cfg: CombatVineConfig,
    ent_thresh: float = 0.25,
    max_probes_per_game: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert episodes % len(DECKS) == 0, f"episodes={episodes} must be divisible by {len(DECKS)}"
    n_slots = min(conc, episodes)
    assert n_slots % len(DECKS) == 0
    vec = BalatroVecEnv(
        n_slots,
        deck=DECKS[0],
        stake=8,
        max_steps=2500,
        endless_ante=8,
        threads=min(16, n_slots),
        seed_start=seed,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    branch_vec = (
        BalatroVecEnv(
            512,
            deck=DECKS[0],
            stake=8,
            max_steps=2000,
            endless_ante=8,
            threads=16,
            seed_start=seed + 99999,
            reorder_mask=True,
            obs_hide_face_down=True,
            disable_softlocks=True,
        )
        if use_combat_vine
        else None
    )

    games_per_slot = episodes // n_slots
    slot_deck: list[str] = [DECKS[si % len(DECKS)] for si in range(n_slots)]
    slot_round = np.zeros(n_slots, dtype=np.int32)
    slot_active = np.ones(n_slots, dtype=bool)
    probes_used = np.zeros(n_slots, dtype=np.int32)

    for si in range(n_slots):
        vec.set_deck(si, slot_deck[si], 8)
    init_seeds = np.array([seed + si * 100 for si in range(n_slots)], dtype=np.uint64)
    vec.reset(seeds=init_seeds)

    wins = 0
    ante_sum = 0.0
    blinds_sum = 0.0
    done_cnt = 0
    per_deck: dict[str, dict[str, float]] = {d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0} for d in DECKS}
    loss_ante_hist: dict[int, int] = defaultdict(int)
    ep_blinds = np.zeros(n_slots, dtype=np.int32)
    prev_round = np.zeros(n_slots, dtype=np.int32)

    total_probes = 0
    total_overrides = 0
    total_src_counts: dict[str, int] = defaultdict(int)
    q_margins: list[float] = []
    rng = np.random.default_rng(seed + 42)

    net_model.eval()
    prev_b = getattr(net_model, "len_buckets", 1)

    try:
        while done_cnt < episodes:
            act_slots = [si for si in range(n_slots) if slot_active[si]]
            if not act_slots:
                break
            arr = np.asarray(act_slots, dtype=np.int64)
            x_np = np.concatenate([vec.obs_buffer[arr], vec._sel[arr]], axis=1)
            m_np = vec._masks[arr].astype(bool)
            sp_np = vec._specs[arr]
            hctx_np = vec._hctx[arr]

            with torch.no_grad():
                net_model.len_buckets = 1 if len(arr) <= 64 else prev_b
                x_t = torch.from_numpy(x_np).to(dev)
                m_t = torch.from_numpy(m_np).to(dev)
                sp_t = torch.from_numpy(sp_np).to(dev)
                hctx_t = torch.from_numpy(hctx_np).to(dev)
                out = net_model(x_t, extra=True)
                lp, ent_t = net_model.action_dist(out[0], out[3], m_t)
                ga_t, _, _, pk_t, _, _ = net_model.act(
                    x_t, m_t, sp_t, hctx_t, hctx_np, amp=True, pick_fn=net_wrap.pick_roll, greedy=True
                )

            a_full = np.zeros(n_slots, dtype=np.int32)
            pk_full = np.full((n_slots, 5), -1, dtype=np.int32)
            idle = [si for si in range(n_slots) if not slot_active[si]]
            if idle:
                a_full[idle] = np.argmax(vec._masks[idle], axis=1).astype(np.int32)
            a_full[arr] = ga_t.cpu().numpy().astype(np.int32)
            pk_full[arr] = pk_t.cpu().numpy().astype(np.int32)

            if use_combat_vine:
                statuses = vec.game_statuses()
                ent_np = ent_t.float().cpu().numpy()
                prob_np = lp.exp().float().cpu().numpy()
                probe_envs: list[BalatroEnv] = []
                probe_meta: list[tuple[int, int, str]] = []
                for li, si in enumerate(act_slots):
                    dk = slot_deck[si]
                    st_name, ante_now, _, _, _, _, term_now = statuses[si]
                    if term_now or st_name != "SelectingHand" or int(ante_now) > cfg.max_ante:
                        continue
                    if probes_used[si] >= max_probes_per_game:
                        continue
                    if not (bool(m_np[li, _PLAY_ID]) and bool(m_np[li, _DISCARD_ID])):
                        continue
                    p_top = float(prob_np[li].max())
                    if dk in ("b_black", "b_nebula", "b_plasma") or float(ent_np[li]) >= ent_thresh or p_top < 0.85:
                        probe_envs.append(vec.snapshot_slot(si))
                        probe_meta.append((si, int(ante_now), dk))
                        probes_used[si] += 1

                if probe_envs:
                    try:
                        res_list = evaluate_combat_probes_crn(
                            probe_envs,
                            probe_meta,
                            net_wrap,
                            dev,
                            branch_vec=branch_vec,
                            cfg=cfg,
                            rng=rng,
                            amp=True,
                        )
                    finally:
                        for pe in probe_envs:
                            pe.close()
                    for res in res_list:
                        total_probes += 1
                        if res.override:
                            total_overrides += 1
                            q_margins.append(res.margin)
                            total_src_counts[res.arms[res.best_idx].source] += 1
                            si = int(res.seed)
                            a_full[si] = int(res.best_action)
                            pk_full[si] = res.best_picks.astype(np.int32)

            active_u8 = slot_active.astype(np.uint8)
            vec.apply_combat_solver(a_full, pk_full, active_u8, full_combat=False, fast_guard=True)
            rst_seeds = np.array([seed + si * 100 + int(slot_round[si]) + 1 for si in range(n_slots)], dtype=np.uint64)
            _, _, term, trunc, info = vec.step(a_full, pk_full, reset_seeds=rst_seeds)

            r_now = info["round"].astype(np.int32)
            ep_blinds += (r_now > prev_round).astype(np.int32)
            prev_round = r_now

            for si in range(n_slots):
                if not slot_active[si]:
                    continue
                if bool(term[si] or trunc[si]):
                    dk = slot_deck[si]
                    won_i = bool(info["won"][si] or int(info["ante"][si]) > 8)
                    ante_i = 9 if won_i else int(info["ante"][si])
                    wins += int(won_i)
                    ante_sum += float(ante_i)
                    blinds_sum += float(ep_blinds[si])
                    done_cnt += 1
                    per_deck[dk]["games"] += 1.0
                    per_deck[dk]["wins"] += float(won_i)
                    per_deck[dk]["ante_sum"] += float(ante_i)
                    if not won_i:
                        loss_ante_hist[int(info["ante"][si])] += 1

                    ep_blinds[si] = 0
                    prev_round[si] = 0
                    probes_used[si] = 0
                    slot_round[si] += 1
                    if int(slot_round[si]) >= games_per_slot:
                        slot_active[si] = False
    finally:
        net_model.len_buckets = prev_b
        vec.close()
        if branch_vec is not None:
            branch_vec.close()

    elapsed = time.perf_counter() - t0
    return {
        "mode": "combat_vine" if use_combat_vine else "greedy",
        "episodes": done_cnt,
        "win_rate": wins / max(1, done_cnt),
        "mean_ante": ante_sum / max(1, done_cnt),
        "mean_blinds": blinds_sum / max(1, done_cnt),
        "loss_ante_hist": dict(sorted(loss_ante_hist.items())),
        "per_deck": {
            dk: {
                "games": int(v["games"]),
                "win_rate": v["wins"] / max(1.0, v["games"]),
                "mean_ante": v["ante_sum"] / max(1.0, v["games"]),
            }
            for dk, v in per_deck.items()
        },
        "probes": total_probes,
        "overrides": total_overrides,
        "mean_override_margin": float(np.mean(q_margins)) if q_margins else 0.0,
        "override_sources": dict(total_src_counts),
        "elapsed_s": elapsed,
    }


class _NetWrap:
    def __init__(self, model: Any) -> None:
        self.model = model

    def pick_roll(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.pick_cards(*args, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--k-worlds", type=int, default=16)
    ap.add_argument("--max-ante", type=int, default=4)
    ap.add_argument("--se-mult", type=float, default=1.5)
    ap.add_argument("--min-margin", type=float, default=0.020)
    ap.add_argument("--out-json", default="tools/step4b_combat_crn_300.json")
    ns = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    model, _, _ = load_checkpoint(ns.weights, groups, dev)
    wrap = _NetWrap(model)
    cfg = CombatVineConfig(
        max_ante=ns.max_ante,
        k_worlds=ns.k_worlds,
        max_arms=6,
        n_stoch=4,
        include_solver=True,
        min_margin=ns.min_margin,
        se_mult=ns.se_mult,
    )

    # Note: to ensure exact deck + seed control per game cleanly without auto-reset deck mismatch,
    # iterate fixed 15-deck batches where slot si keeps fixed deck across all rounds!
    print("Note: checking fixed-deck-per-slot batch execution cleanly...")
    res_g = _run_300g_mode(model, wrap, dev, use_combat_vine=False, episodes=ns.episodes, seed=ns.seed, cfg=cfg)
    print(f"Greedy    : win={res_g['win_rate']*100:.2f}% ante={res_g['mean_ante']:.2f} ({res_g['elapsed_s']:.1f}s) | A_hist={res_g['loss_ante_hist']}")
    res_c = _run_300g_mode(model, wrap, dev, use_combat_vine=True, episodes=ns.episodes, seed=ns.seed, cfg=cfg)
    print(
        f"CombatVine: win={res_c['win_rate']*100:.2f}% ante={res_c['mean_ante']:.2f} ({res_c['elapsed_s']:.1f}s) | "
        f"probes={res_c['probes']} ov={res_c['overrides']} srcs={res_c['override_sources']} | A_hist={res_c['loss_ante_hist']}"
    )
    print(f"Delta: {(res_c['win_rate'] - res_g['win_rate'])*100:+.2f}%")
    for dk in ("b_black", "b_nebula", "b_plasma", "b_anaglyph", "b_blue"):
        print(f"  {dk:12s}: greedy={res_g['per_deck'][dk]['win_rate']*100:5.1f}% -> cv={res_c['per_deck'][dk]['win_rate']*100:5.1f}%")
    with open(ns.out_json, "w", encoding="utf-8") as f:
        json.dump({"greedy": res_g, "combat_vine": res_c}, f, indent=2)


if __name__ == "__main__":
    main()
