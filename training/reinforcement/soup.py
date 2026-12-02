"""Checkpoint weight-averaging ("soup") utility for `Policy` checkpoints.

Usage:
    # Average specific checkpoints:
    python -m training.reinforcement.soup --inputs ckpt_a.pt ckpt_b.pt --out avg.pt

    # Average the last 5 periodic checkpoints of a run and evaluate on Gold Stake:
    python -m training.reinforcement.soup --run-dir training/weights/rl_rl_run2 --last-k 5 --out training/weights/rl_rl_run2/soup.pt --eval-episodes 300
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Sequence

import torch

from ..models.io import build_policy, save_checkpoint
from ..sim.env import obs_layout
from .eval import evaluate_policy


def average_checkpoints(paths: Sequence[str | Path], out_path: str | Path) -> Path:
    """Averages floating-point tensors in `model` state_dicts across `paths` and writes `out_path`."""
    ckpt_paths = [Path(p) for p in paths]
    if not ckpt_paths:
        raise ValueError("Need at least one checkpoint path to average.")

    ref = torch.load(ckpt_paths[-1], map_location="cpu", weights_only=False)
    ref_sd = ref["model"]
    accum: dict[str, torch.Tensor] = {
        k: (v.float().clone() if torch.is_floating_point(v) else v.clone())
        for k, v in ref_sd.items()
    }
    for p in ckpt_paths[:-1]:
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        for k, v in accum.items():
            if torch.is_floating_point(v):
                v.add_(sd[k].float())

    n = float(len(ckpt_paths))
    avg_sd = {
        k: ((v / n).to(dtype=ref_sd[k].dtype) if torch.is_floating_point(v) else v)
        for k, v in accum.items()
    }

    groups, _ = obs_layout()
    net = build_policy(groups, "cpu", preset=str(ref["config"].get("preset", "run95")))
    net.model.load_state_dict(avg_sd)
    return save_checkpoint(
        out_path,
        net.model,
        ref["config"],
        state=ref.get("state"),
        extra={"soup_sources": [str(p) for p in ckpt_paths]},
    )


def _discover_last_k(run_dir: Path, k: int) -> list[Path]:
    cands = sorted(
        run_dir.glob("ckpt_*.pt"),
        key=lambda p: (int(m.group(1)) if (m := re.search(r"(\d+)", p.stem)) else -1, p.name),
    )
    if not cands:
        raise FileNotFoundError(f"No periodic `ckpt_*.pt` checkpoints found in {run_dir}")
    return cands[-max(1, k) :]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Average Policy weights across multiple checkpoints.")
    p.add_argument("--inputs", nargs="*", default=None, help="Explicit list of `.pt` checkpoints to average.")
    p.add_argument("--run-dir", default="", help="Run weights directory containing `ckpt_*.pt`.")
    p.add_argument("--last-k", type=int, default=5, help="Number of latest `ckpt_*.pt` files to average with `--run-dir`.")
    p.add_argument("--out", required=True, help="Output `.pt` path.")
    p.add_argument("--eval-episodes", type=int, default=0, help="If > 0, benchmark averaged model on Gold Stake.")
    p.add_argument("--reorder-mask", action="store_true", help="Enable reorder_mask during evaluation.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    paths = [Path(x) for x in (args.inputs or [])]
    if args.run_dir:
        paths.extend(_discover_last_k(Path(args.run_dir), args.last_k))
    if not paths:
        raise SystemExit("Pass either --inputs or --run-dir.")

    out = average_checkpoints(paths, args.out)
    print(f"[Soup] Averaged {len(paths)} checkpoints -> {out}", flush=True)
    for cp in paths:
        print(f"  - {cp}", flush=True)

    if args.eval_episodes > 0:
        dev = torch.device(args.device)
        groups, _ = obs_layout()
        net = build_policy(groups, dev, weights=out, len_buckets=4)
        res = evaluate_policy(
            net,
            dev,
            episodes=args.eval_episodes,
            stake=8,
            seed=200_000,
            amp=(dev.type == "cuda"),
            reorder_mask=args.reorder_mask,
            include_sampled=False,
        )
        lo, hi = res["greedy_ci"]
        print(
            f"[Soup] Greedy Gold Eval (n={res['greedy_games']}): "
            f"{res['greedy_win']:.2%} [95% CI {lo:.2%}..{hi:.2%}] | mean_ante={res['greedy_ante']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
