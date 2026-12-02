"""Critic Warmup trainer & CLI: calibrates `model.v` on GAE returns with frozen actor weights.

Usage:
    python -m training.critic_warmup --weights training/weights/bc_run1/best.pt --name critic_run1
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..behavior_clone.dataset import DEFAULT_TRAJECTORIES_DIR
from ..metrics.logger import MetricsLogger
from ..metrics.plots import plot_critic_dashboard
from ..models.io import build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import BalatroVecEnv, obs_layout
from ..sim.pool_builder import DEFAULT_POOL_CACHE_DIR
from .collector import RolloutCollector
from .config import CriticWarmupConfig, STAKE_NAMES, parse_stake_weights
from .curriculum import TaskCurriculum
from .rollout import RolloutBuffer, explained_variance

TRAINING_DIR = Path(__file__).resolve().parent.parent


def _cosine_lr(u: int, total: int, lr_hi: float, lr_lo: float) -> float:
    prog = min(1.0, max(0.0, float(u) / float(max(1, total - 1))))
    return lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog))


def train_critic_warmup(cfg: CriticWarmupConfig) -> dict[str, Any]:
    """Freezes every parameter except `model.v` and trains value estimates on on-policy GAE returns."""
    if not cfg.weights:
        raise ValueError("Critic warmup requires `--weights <checkpoint.pt>`.")
    device = torch.device(cfg.device)
    amp = bool(cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    weights_dir = TRAINING_DIR / "weights" / f"critic_{cfg.name}"
    metrics_dir = TRAINING_DIR / "metrics" / f"critic_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    groups, _ = obs_layout()
    net = build_policy(groups, device, weights=cfg.weights, len_buckets=cfg.len_buckets)
    model = net.model

    # Freeze entire actor trunk & heads; only `model.v` stays trainable
    actor_snapshot: dict[str, torch.Tensor] = {}
    critic_params: list[nn.Parameter] = []
    for n, p in model.named_parameters():
        if n.startswith("v."):
            p.requires_grad_(True)
            critic_params.append(p)
        else:
            p.requires_grad_(False)
            actor_snapshot[n] = p.detach().clone()
    if not critic_params:
        raise RuntimeError("No `v.*` critic parameters found in Policy model.")

    opt, _ = build_optimizer(
        model,
        optimizer="adamw",
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fast_opt=True,
        dev=device,
    )

    env = BalatroVecEnv(
        cfg.num_envs,
        stake=cfg.stake,
        max_steps=cfg.max_steps,
        endless_ante=cfg.endless_ante,
        reward_win_log=True,
        reward_skip_deferred=True,
        disable_softlocks=True,
        obs_hide_face_down=True,
        threads=cfg.env_threads,
        seed_start=cfg.seed,
    )
    curriculum = TaskCurriculum(
        env,
        seed=cfg.seed,
        stake=cfg.stake,
        stake_only=cfg.stake_only,
        stake_weights=cfg.stake_weights,
        emphasize_hard_decks=cfg.emphasize_hard_decks,
        start_frac=cfg.start_frac,
        start_reseed=cfg.start_reseed,
        trajectories_dir=cfg.trajectories_dir if cfg.start_frac > 0 else None,
        pool_cache_dir=cfg.pool_cache_dir if cfg.start_frac > 0 else None,
        start_min_ante=cfg.start_min_ante,
        start_max_ante=cfg.start_max_ante,
        max_points_per_run=cfg.max_points_per_run,
        max_pool_runs=cfg.max_pool_runs,
    )
    collector = RolloutCollector(env, net, device, curriculum, amp=amp, seed=cfg.seed, log_dir=metrics_dir)
    buf = RolloutBuffer(cfg.num_steps, cfg.num_envs, env.obs_size + 44, env.n_actions, device, device)
    collector.reset()

    logger = MetricsLogger(metrics_dir, resume=False)
    history: list[dict[str, Any]] = []
    best_ev = -1e9
    total_steps = 0

    try:
        for update in range(1, cfg.updates + 1):
            t0 = time.perf_counter()
            lr_now = _cosine_lr(update - 1, cfg.updates, cfg.lr, cfg.lr_min)
            for gp in opt.param_groups:
                gp["lr"] = lr_now

            roll_stats = collector.collect(buf, cfg.num_steps, update)
            total_steps += cfg.num_envs * cfg.num_steps

            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                _, last_v = model(collector.last_x)
            batch = buf.gae(last_v.float(), cfg.gamma, cfg.gae_lambda)

            ev_before = explained_variance(batch.values, batch.ret)
            n_rows = cfg.num_envs * cfg.num_steps

            # Optimize critic (`model.v`) only; eval() keeps encoder dropout=0 deterministic while gradients flow to `v`.
            model.eval()
            v_losses: list[float] = []
            gnorms: list[float] = []
            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(n_rows, device=device)
                for i0 in range(0, n_rows, cfg.minibatch_size):
                    jb = perm[i0 : i0 + cfg.minibatch_size]
                    nb = len(jb)
                    opt.zero_grad(set_to_none=True)
                    cs = cfg.microbatch_size or nb
                    mb_vloss = 0.0
                    for c0 in range(0, nb, cs):
                        j = jb[c0 : c0 + cs]
                        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                            _, v_pred = model(batch.x[j])
                        v_pred_f = v_pred.float()
                        loss = 0.5 * ((v_pred_f - batch.ret[j]) ** 2).sum() / nb
                        loss.backward()
                        mb_vloss += float(loss.detach().item())
                    gn = float(nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm).item())
                    opt.step()
                    v_losses.append(mb_vloss)
                    gnorms.append(gn)

            # Re-measure after-update predictions on random sample for honest post-fit EV & ante calibration
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                _, v_after = model(batch.x[: min(8192, n_rows)])
            v_after_f = v_after.float()
            ret_sub = batch.ret[: len(v_after_f)]
            ante_sub = batch.ante[: len(v_after_f)]
            pool_sub = batch.is_pool[: len(v_after_f)]
            ev_after = explained_variance(v_after_f, ret_sub)

            max_drift = max(
                float((p.detach() - actor_snapshot[n]).abs().max().item())
                for n, p in model.named_parameters()
                if n in actor_snapshot
            )
            if max_drift != 0.0:
                raise RuntimeError(f"Actor parameter drift detected during Critic Warmup: max_drift={max_drift}")

            cur_stats = curriculum.rolling_stats()
            dt = max(1e-6, time.perf_counter() - t0)
            sps = (cfg.num_envs * cfg.num_steps) / dt

            mean_v = float(v_after_f.mean().item())
            mean_ret = float(ret_sub.mean().item())
            row: dict[str, Any] = {
                "update": update,
                "steps": total_steps,
                "lr": lr_now,
                "value_loss": float(np.mean(v_losses)) if v_losses else float("nan"),
                "explained_var": ev_after,
                "explained_var_pre": ev_before,
                "mean_v": mean_v,
                "mean_ret": mean_ret,
                "bias": mean_v - mean_ret,
                "grad_norm": float(np.mean(gnorms)) if gnorms else 0.0,
                "max_actor_drift": max_drift,
                "win_fresh": cur_stats["win_fresh"],
                "ante_fresh": cur_stats["ante_fresh"],
                "win_pool": cur_stats["win_pool"],
                "start_share": cur_stats["start_share"],
                "games": roll_stats["games"],
                "blinds_per_game": roll_stats["blinds_per_game"],
                "sps": sps,
            }
            logger.log(row)
            history.append(row)

            # Per-Ante calibration table for dashboard & summary
            ante_calib: dict[int, dict[str, float]] = {}
            for a_i in range(1, 9):
                am = ante_sub == a_i
                if int(am.sum().item()) > 0:
                    ante_calib[a_i] = {
                        "count": float(am.sum().item()),
                        "mean_v": float(v_after_f[am].mean().item()),
                        "mean_ret": float(ret_sub[am].mean().item()),
                    }

            if ev_after >= best_ev or update == 1:
                best_ev = ev_after
                save_checkpoint(
                    weights_dir / "best.pt",
                    model,
                    net.config,
                    state={"warmup_update": update, "explained_var": ev_after},
                    extra={"source_weights": str(cfg.weights)},
                )
            if update % cfg.save_every == 0 or update == cfg.updates:
                save_checkpoint(
                    weights_dir / "last.pt",
                    model,
                    net.config,
                    state={"warmup_update": update, "explained_var": ev_after},
                    extra={"source_weights": str(cfg.weights)},
                )

            if update == 1 or update % 5 == 0 or update == cfg.updates:
                plot_critic_dashboard(
                    metrics_dir / "critic_dashboard.png",
                    history,
                    ante_calib=ante_calib,
                    scatter_pred=v_after_f.cpu().numpy(),
                    scatter_ret=ret_sub.cpu().numpy(),
                    scatter_is_pool=pool_sub.cpu().numpy(),
                    title=f"Critic Warmup ({cfg.name}) — Frozen Actor + Symlog/Raw GAE Return Fit",
                )
                logger.write_summary(
                    f"Critic Warmup Summary — `{cfg.name}`",
                    {
                        "Source Weights": cfg.weights,
                        "Update": f"{update}/{cfg.updates}",
                        "Total Env Steps": f"{total_steps:,}",
                        "Best Explained Var": best_ev,
                        "Latest Explained Var": ev_after,
                        "Latest Value Loss": row["value_loss"],
                        "Latest V(s) Bias": row["bias"],
                        "Actor Parameter Drift": f"{max_drift:.1e}",
                        "Rollout + Fit Speed": f"{sps:,.0f} steps/s",
                        "Best Checkpoint": str(weights_dir / "best.pt"),
                    },
                )
            print(
                f"[Critic:{cfg.name}] upd {update:03d}/{cfg.updates} | "
                f"v_loss={row['value_loss']:.4f} | EV={ev_before:.3f}->{ev_after:.3f} | "
                f"V={mean_v:.2f} R={mean_ret:.2f} | drift={max_drift:.0f} | {sps:,.0f} sps",
                flush=True,
            )
    finally:
        env.close()
        # Restore requires_grad=True on model in case caller reuses the returned model in-process
        for p in model.parameters():
            p.requires_grad_(True)

    return {
        "weights_dir": str(weights_dir),
        "metrics_dir": str(metrics_dir),
        "best_checkpoint": str(weights_dir / "best.pt"),
        "dashboard": str(metrics_dir / "critic_dashboard.png"),
        "best_ev": best_ev,
        "last_row": history[-1],
    }


def parse_args(argv: list[str] | None = None) -> CriticWarmupConfig:
    p = argparse.ArgumentParser(description="Warm up Critic value head (`model.v`) with frozen actor weights.")
    p.add_argument("--weights", required=True, help="Checkpoint `.pt` (e.g. `training/weights/bc_run1/best.pt`).")
    p.add_argument("--name", default="default", help="Run name -> weights/critic_<name> & metrics/critic_<name>.")
    p.add_argument("--trajectories-dir", default=str(DEFAULT_TRAJECTORIES_DIR))
    p.add_argument("--pool-cache-dir", default=str(DEFAULT_POOL_CACHE_DIR))
    p.add_argument("--max-pool-runs", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--env-threads", type=int, default=16)
    p.add_argument("--start-frac", type=float, default=0.20)
    p.add_argument("--no-start-reseed", action="store_true")
    p.add_argument(
        "--stake-weights",
        default="1,2,3,5,9,15,25,40",
        help="8 weights for stakes 1..8 (White..Gold), e.g. '1,2,3,5,9,15,25,40'.",
    )
    p.add_argument("--stake-only", type=int, default=0, help="0 = weighted across all 8 stakes; 1..8 = single stake.")
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--microbatch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-min", type=float, default=5e-5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    return CriticWarmupConfig(
        name=ns.name,
        weights=ns.weights,
        trajectories_dir=ns.trajectories_dir,
        pool_cache_dir=ns.pool_cache_dir,
        max_pool_runs=ns.max_pool_runs,
        seed=ns.seed,
        num_envs=ns.num_envs,
        num_steps=ns.num_steps,
        env_threads=ns.env_threads,
        stake_only=ns.stake_only,
        stake_weights=parse_stake_weights(ns.stake_weights),
        start_frac=ns.start_frac,
        start_reseed=not ns.no_start_reseed,
        updates=ns.updates,
        ppo_epochs=ns.ppo_epochs,
        minibatch_size=ns.minibatch_size,
        microbatch_size=ns.microbatch_size,
        lr=ns.lr,
        lr_min=ns.lr_min,
        gamma=ns.gamma,
        gae_lambda=ns.gae_lambda,
        bf16=not ns.no_bf16,
        len_buckets=ns.len_buckets,
        save_every=ns.save_every,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    train_critic_warmup(parse_args(argv))


if __name__ == "__main__":
    main()
