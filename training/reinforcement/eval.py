"""Vectorized Gold-Stake evaluation across all 15 Balatro decks via `antezero_sim`.

Can be imported by Behavior Cloning / Critic Warmup / PPO loops (`evaluate_policy`) or run
standalone:
    python -m training.reinforcement.eval --weights training/weights/bc_run1/best.pt --episodes 300
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..models.io import build_policy
from ..sim.env import BalatroVecEnv, DECKS, obs_layout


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
) -> EvalResult:
    """Runs `episodes` complete games across `decks` at `stake` in parallel `BalatroVecEnv`."""
    t0 = time.perf_counter()
    decks_list = list(decks)
    n_envs = int(num_envs if num_envs is not None else min(max(len(decks_list), episodes), 256))
    vec = BalatroVecEnv(
        n_envs,
        deck=decks_list[0],
        stake=stake,
        max_steps=max_steps,
        threads=min(threads, n_envs),
        seed_start=seed,
        reorder_mask=reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )

    # Assign deck balance across envs, keeping separate RNG seeds for every slot
    env_decks = [decks_list[i % len(decks_list)] for i in range(n_envs)]
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    o, info = vec.reset()
    model = net.model
    was_training = model.training
    model.eval()
    use_amp = bool(amp and device.type == "cuda")

    deck_stats: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in decks_list
    }
    ep_blinds = np.zeros(n_envs, dtype=np.int32)
    prev_round = np.zeros(n_envs, dtype=np.int32)
    # Count which slots are still needed so fast losing slots don't skew harder/longer slots
    slot_active = np.ones(n_envs, dtype=bool)
    total_started = n_envs
    done_games = 0
    step_i = 0

    try:
        while done_games < episodes and step_i < max_steps * 4:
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
            a_np = apk[:, 0]
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc
            ep_blinds += np.maximum(0, info["round"] - prev_round)
            prev_round = np.where(done, 0, info["round"])

            for i in np.flatnonzero(done):
                if slot_active[i]:
                    d = env_decks[i]
                    won = bool(info["won"][i])
                    ante = int(info["ante"][i])
                    bl = int(ep_blinds[i])
                    ds = deck_stats[d]
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if won else 0.0
                    ds["ante_sum"] += float(ante)
                    ds["blinds_sum"] += float(bl)
                    done_games += 1
                ep_blinds[i] = 0
                if total_started < episodes:
                    nxt_d = decks_list[total_started % len(decks_list)]
                    env_decks[i] = nxt_d
                    vec.set_deck(i, nxt_d, stake)
                    total_started += 1
                    slot_active[i] = True
                else:
                    slot_active[i] = False
    finally:
        vec.close()
        if was_training:
            model.train()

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
    )


def evaluate_policy(
    net,
    device: torch.device,
    *,
    episodes: int = 120,
    stake: int = 8,
    threads: int = 16,
    seed: int = 100_000,
    amp: bool = True,
    reorder_mask: bool = False,
    include_sampled: bool = True,
) -> dict[str, Any]:
    """Evaluates greedy (and optionally sampled) Gold-Stake performance across all 15 decks."""
    greedy_res = run_eval_episodes(
        net,
        device,
        episodes=episodes,
        greedy=True,
        stake=stake,
        threads=threads,
        seed=seed,
        amp=amp,
        reorder_mask=reorder_mask,
    )
    out: dict[str, Any] = {
        "greedy_win": greedy_res.win_rate,
        "greedy_ci": (greedy_res.ci_low, greedy_res.ci_high),
        "greedy_ante": greedy_res.mean_ante,
        "greedy_blinds": greedy_res.mean_blinds,
        "greedy_games": greedy_res.episodes,
        "greedy_per_deck": greedy_res.per_deck,
        "eval_sec": greedy_res.elapsed_sec,
    }
    if include_sampled:
        samp_res = run_eval_episodes(
            net,
            device,
            episodes=episodes,
            greedy=False,
            stake=stake,
            threads=threads,
            seed=seed + 50_000,
            amp=amp,
            reorder_mask=reorder_mask,
        )
        out["sampled_win"] = samp_res.win_rate
        out["sampled_ci"] = (samp_res.ci_low, samp_res.ci_high)
        out["sampled_ante"] = samp_res.mean_ante
        out["sampled_blinds"] = samp_res.mean_blinds
        out["eval_sec"] += samp_res.elapsed_sec
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on Gold Stake across all 15 decks.")
    p.add_argument("--weights", required=True, help="Path to checkpoint `.pt` or run directory.")
    p.add_argument("--episodes", type=int, default=300, help="Episodes per mode (greedy & sampled).")
    p.add_argument("--stake", type=int, default=8, help="Balatro stake 1..8 (8 = Gold).")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=200_000)
    p.add_argument("--greedy-only", action="store_true")
    p.add_argument("--reorder-mask", action="store_true", help="Mask provably neutral joker reorders.")
    p.add_argument("--search", action="store_true", help="Also benchmark Run95RoundSearch lookahead.")
    p.add_argument("--search-gate", type=int, default=16)
    p.add_argument("--search-final", type=int, default=32)
    p.add_argument("--search-samples", type=int, default=12)
    p.add_argument("--search-endgame", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="", help="Optional JSON output path for deck metrics.")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4)
    res = evaluate_policy(
        net,
        dev,
        episodes=args.episodes,
        stake=args.stake,
        threads=args.threads,
        seed=args.seed,
        amp=(dev.type == "cuda"),
        reorder_mask=args.reorder_mask,
        include_sampled=not args.greedy_only,
    )
    lo, hi = res["greedy_ci"]
    print(
        f"Greedy  (n={res['greedy_games']}, stake={args.stake}): "
        f"win={res['greedy_win']:.2%} [95% CI {lo:.2%}..{hi:.2%}] "
        f"mean_ante={res['greedy_ante']:.2f} blinds={res['greedy_blinds']:.2f}"
    )
    if "sampled_win" in res:
        slo, shi = res["sampled_ci"]
        print(
            f"Sampled (n={res['greedy_games']}, stake={args.stake}): "
            f"win={res['sampled_win']:.2%} [95% CI {slo:.2%}..{shi:.2%}] "
            f"mean_ante={res['sampled_ante']:.2f} blinds={res['sampled_blinds']:.2f}"
        )
    if args.search:
        from .search import evaluate_with_search

        sres = evaluate_with_search(
            net,
            dev,
            episodes=args.episodes,
            stake=args.stake,
            seed=args.seed,
            gate=args.search_gate,
            final=args.search_final,
            samples=args.search_samples,
            endgame=args.search_endgame,
            reorder_mask=args.reorder_mask,
            threads=args.threads,
            amp=(dev.type == "cuda"),
        )
        slo2, shi2 = sres["search_ci"]
        print(
            f"Search  (n={sres['search_games']}, stake={args.stake}): "
            f"win={sres['search_win']:.2%} [95% CI {slo2:.2%}..{shi2:.2%}] "
            f"mean_ante={sres['search_ante']:.2f} blinds={sres['search_blinds']:.2f} "
            f"| gate_pass={sres['gate_passes']}/{sres['searches_round']} overrides={sres['overrides_round']} "
            f"({sres['elapsed_sec']:.1f}s)"
        )
        res["search"] = sres
    print("\nPer-deck greedy breakdown:")
    for d, ds in sorted(res["greedy_per_deck"].items()):
        print(
            f"  {d:<13s}  games={int(ds['games']):3d}  wins={int(ds['wins']):3d} "
            f"({ds['win_rate']:6.2%})  ante={ds['mean_ante']:4.2f}  blinds={ds['mean_blinds']:5.2f}"
        )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
