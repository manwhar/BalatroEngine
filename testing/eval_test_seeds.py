"""Manual string-seed evaluation benchmark across all 15 decks on TEST0000..TEST9999.

Assigns each seed index `i` in `[start, start + count)` to:
  seed_str = f"TEST{i:04d}"
  deck     = DECKS[i % 15]

Uses `BalatroEnv.reset(seed=seed_str)` + `BalatroVecEnv.load_slots(...)` so the exact
Balatro string seed is evaluated in parallel without modifying the simulator.

Example (gentle alongside live training):
  python -m testing.eval_test_seeds \
    --weights training/weights/rl_d512_rolemat_v1b/best.pt \
    --num-envs 128 --threads 6 \
    --out-json tools/test0000_9999_best.json --save-per-seed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.eval import wilson_ci
from training.sim.env import BalatroEnv, BalatroVecEnv, DECKS, obs_layout


def _flush_loads(
    vec: BalatroVecEnv,
    seeders: dict[str, BalatroEnv],
    pending: list[tuple[int, str, str]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    """Loads `(slot, seed_str, deck)` triples into `vec`, batching by unique deck seeder."""
    if not pending:
        return None
    last_out = None
    batch_slots: list[int] = []
    batch_envs: list[BalatroEnv] = []
    seen_decks: set[str] = set()
    for slot, seed_str, deck in pending:
        if deck in seen_decks:
            last_out = vec.load_slots(batch_slots, batch_envs, [None] * len(batch_slots))
            batch_slots.clear()
            batch_envs.clear()
            seen_decks.clear()
        env_d = seeders[deck]
        env_d.reset(seed=seed_str)
        batch_slots.append(slot)
        batch_envs.append(env_d)
        seen_decks.add(deck)
    if batch_slots:
        last_out = vec.load_slots(batch_slots, batch_envs, [None] * len(batch_slots))
    return last_out


@torch.no_grad()
def eval_test_seeds(
    weights: str,
    *,
    start: int = 0,
    count: int = 10_000,
    stake: int = 8,
    num_envs: int = 128,
    threads: int = 6,
    max_steps: int = 2000,
    greedy: bool = True,
    reorder_mask: bool = True,
    compile_model: bool = False,
    len_buckets: int = 4,
    amp: bool = True,
    device_str: str | None = None,
    out_json: str | None = None,
    save_per_seed: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    if count <= 0:
        raise ValueError(f"count must be > 0, got {count}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")

    dev_name = device_str or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)
    use_amp = bool(amp and device.type == "cuda")
    groups, _ = obs_layout()

    net = build_policy(
        groups,
        device,
        weights=weights,
        len_buckets=len_buckets,
        compile_model=compile_model,
    )
    model = net.model
    model.eval()
    prn = getattr(net, "pick_roll_nomask", None)

    n_envs = min(int(num_envs), int(count))
    seed_range = range(int(start), int(start) + int(count))
    next_ptr = 0

    seeders: dict[str, BalatroEnv] = {
        d: BalatroEnv(
            deck=d,
            stake=stake,
            max_steps=max_steps,
            endless_ante=8,
            reorder_mask=reorder_mask,
            obs_hide_face_down=True,
            disable_softlocks=True,
        )
        for d in DECKS
    }
    vec = BalatroVecEnv(
        n_envs,
        deck=DECKS[0],
        stake=stake,
        max_steps=max_steps,
        endless_ante=8,
        threads=min(int(threads), n_envs),
        seed_start=1,
        reorder_mask=reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )

    deck_stats: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in DECKS
    }
    ante_hist: dict[str, list[int]] = {d: [0] * 8 for d in DECKS}
    loss_ante_hist: dict[str, list[int]] = {d: [0] * 8 for d in DECKS}
    per_seed: list[dict[str, Any]] = []

    slot_active: list[tuple[int, str, str] | None] = [None] * n_envs
    ep_blinds = np.zeros(n_envs, dtype=np.int32)
    prev_round = np.zeros(n_envs, dtype=np.int32)

    pbar = None
    t0 = time.perf_counter()
    done_games = 0
    done_wins = 0

    try:
        vec.reset()
        init_pending: list[tuple[int, str, str]] = []
        for s_i in range(n_envs):
            idx = seed_range[next_ptr]
            next_ptr += 1
            seed_str = f"TEST{idx:04d}"
            deck = DECKS[idx % len(DECKS)]
            slot_active[s_i] = (idx, seed_str, deck)
            init_pending.append((s_i, seed_str, deck))
        loaded = _flush_loads(vec, seeders, init_pending)
        assert loaded is not None
        o, info = loaded

        if progress:
            try:
                from tqdm import tqdm

                end_idx = int(start) + int(count) - 1
                pbar = tqdm(
                    total=int(count),
                    desc=f"TEST{start:04d}..TEST{end_idx:04d} (S{stake})",
                    unit="game",
                    dynamic_ncols=True,
                )
            except ImportError:
                pbar = None

        while done_games < int(count):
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
                pick_roll_nomask=prn,
                greedy=greedy,
            )
            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc
            ep_blinds += np.maximum(0, info["round"] - prev_round)
            prev_round = np.where(done, 0, info["round"])

            refill_pending: list[tuple[int, str, str]] = []
            newly_done = 0
            for s_i in np.flatnonzero(done):
                meta = slot_active[s_i]
                if meta is not None:
                    s_idx, seed_str, deck = meta
                    won = bool(info["won"][s_i])
                    ante = int(info["ante"][s_i])
                    bl = int(ep_blinds[s_i])
                    ds = deck_stats[deck]
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if won else 0.0
                    ds["ante_sum"] += float(ante)
                    ds["blinds_sum"] += float(bl)
                    a_idx = max(0, min(7, ante - 1))
                    ante_hist[deck][a_idx] += 1
                    if not won:
                        loss_ante_hist[deck][a_idx] += 1
                    if save_per_seed:
                        per_seed.append(
                            {
                                "seed_idx": s_idx,
                                "seed": seed_str,
                                "deck": deck,
                                "won": won,
                                "ante": ante,
                                "blinds": bl,
                            }
                        )
                    done_games += 1
                    done_wins += 1 if won else 0
                    newly_done += 1
                ep_blinds[s_i] = 0

                if next_ptr < int(count):
                    idx = seed_range[next_ptr]
                    next_ptr += 1
                    n_seed_str = f"TEST{idx:04d}"
                    n_deck = DECKS[idx % len(DECKS)]
                    slot_active[s_i] = (idx, n_seed_str, n_deck)
                    refill_pending.append((int(s_i), n_seed_str, n_deck))
                else:
                    slot_active[s_i] = None

            if refill_pending:
                refilled = _flush_loads(vec, seeders, refill_pending)
                assert refilled is not None
                o, info = refilled
                for s_i, _, _ in refill_pending:
                    ep_blinds[s_i] = 0
                    prev_round[s_i] = 0

            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()
        for e in seeders.values():
            e.close()

    elapsed = time.perf_counter() - t0
    wins = int(sum(v["wins"] for v in deck_stats.values()))
    games = int(sum(v["games"] for v in deck_stats.values()))
    ante_sum = sum(v["ante_sum"] for v in deck_stats.values())
    blinds_sum = sum(v["blinds_sum"] for v in deck_stats.values())
    wr, lo, hi = wilson_ci(wins, games)

    per_deck_out: dict[str, dict[str, float]] = {}
    for d in DECKS:
        ds = deck_stats[d]
        g = int(ds["games"])
        w = int(ds["wins"])
        d_wr, d_lo, d_hi = wilson_ci(w, g)
        per_deck_out[d] = {
            "games": float(g),
            "wins": float(w),
            "win_rate": d_wr,
            "ci_low": d_lo,
            "ci_high": d_hi,
            "mean_ante": (ds["ante_sum"] / g) if g > 0 else 0.0,
            "mean_blinds": (ds["blinds_sum"] / g) if g > 0 else 0.0,
        }

    overall_loss_hist = [sum(loss_ante_hist[d][k] for d in DECKS) for k in range(8)]
    if save_per_seed:
        per_seed.sort(key=lambda r: int(r["seed_idx"]))

    mode = "Greedy" if greedy else "Sampled"
    end_idx = int(start) + int(count) - 1
    print(
        f"\n{mode} TEST{start:04d}..TEST{end_idx:04d} (n={games}, stake={stake}): "
        f"win={wr * 100:.2f}% [95% CI {lo * 100:.2f}%..{hi * 100:.2f}%] "
        f"mean_ante={ante_sum / max(1, games):.2f} blinds={blinds_sum / max(1, games):.2f} "
        f"({elapsed:.1f}s, {games / max(1e-6, elapsed):.2f}game/s)"
    )
    print("\nPer-deck breakdown (deck = DECKS[seed_idx % 15]):")
    for d in DECKS:
        p = per_deck_out[d]
        print(
            f"  {d:14s} games={int(p['games']):4d}  wins={int(p['wins']):4d} "
            f"({p['win_rate'] * 100:5.2f}%)  ante={p['mean_ante']:.2f}  blinds={p['mean_blinds']:.2f}"
        )
    parts = [f"A{k + 1}={overall_loss_hist[k]}({overall_loss_hist[k] / max(1, games) * 100:.1f}%)" for k in range(7)]
    parts.append(f"A8L={overall_loss_hist[7]}({overall_loss_hist[7] / max(1, games) * 100:.1f}%)")
    parts.append(f"Win={wins}({wr * 100:.1f}%)")
    print("\nOverall ante distribution:", " ".join(parts))

    result: dict[str, Any] = {
        "weights": str(weights),
        "start": int(start),
        "count": int(count),
        "stake": int(stake),
        "mode": "greedy" if greedy else "sampled",
        "reorder_mask": bool(reorder_mask),
        "games": games,
        "wins": wins,
        "win_rate": wr,
        "ci_low": lo,
        "ci_high": hi,
        "mean_ante": ante_sum / max(1, games),
        "mean_blinds": blinds_sum / max(1, games),
        "elapsed_sec": elapsed,
        "per_deck": per_deck_out,
        "ante_hist": ante_hist,
        "loss_ante_hist": loss_ante_hist,
    }
    if save_per_seed:
        result["seeds"] = per_seed

    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved JSON: {out_p}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on Balatro string seeds TEST0000..TEST9999 (deck = seed_idx % 15).")
    p.add_argument("--weights", required=True, help="Path to checkpoint (.pt).")
    p.add_argument("--start", type=int, default=0, help="Starting seed index (default 0 -> TEST0000).")
    p.add_argument("--count", type=int, default=10_000, help="Number of seeds to evaluate (default 10000 -> TEST0000..TEST9999).")
    p.add_argument("--stake", type=int, default=8, help="Stake 1..8 (default 8 = Gold).")
    p.add_argument("--num-envs", type=int, default=128, help="Parallel VecEnv slots (default 128; gentle alongside training).")
    p.add_argument("--threads", type=int, default=6, help="Rust worker threads (default 6; gentle alongside training).")
    p.add_argument("--max-steps", type=int, default=2000, help="Max steps per episode.")
    p.add_argument("--sampled", action="store_true", help="Sample actions instead of greedy decoding.")
    p.add_argument("--no-reorder-mask", action="store_true", help="Disable reorder_mask.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile.")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--device", default=None, help="Device override (default: cuda if available else cpu).")
    p.add_argument("--out-json", default=None, help="Optional JSON output path.")
    p.add_argument("--save-per-seed", action="store_true", help="Include per-seed results list in --out-json.")
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv)
    eval_test_seeds(
        ns.weights,
        start=ns.start,
        count=ns.count,
        stake=ns.stake,
        num_envs=ns.num_envs,
        threads=ns.threads,
        max_steps=ns.max_steps,
        greedy=not ns.sampled,
        reorder_mask=not ns.no_reorder_mask,
        compile_model=ns.compile,
        len_buckets=ns.len_buckets,
        amp=not ns.no_bf16,
        device_str=ns.device,
        out_json=ns.out_json,
        save_per_seed=ns.save_per_seed,
        progress=not ns.no_progress,
    )


if __name__ == "__main__":
    main()
