"""Learning rate, KL, and entropy schedules ported from AnteZero `az_run95`."""

from __future__ import annotations

import math

import numpy as np


def compute_lr(cfg, update: int, steps: int, kl_ctl: dict) -> float:
    """Computes learning rate at `update`, with optional linear warmup and exp/linear decay."""
    lr0, lr_floor, warmup_u = cfg.resolved_lr()
    if warmup_u > 0 and update < warmup_u:
        base_lr = lr_floor + (lr0 - lr_floor) * float(update + 1) / float(warmup_u)
    elif cfg.lr_schedule == "exp":
        if lr0 <= lr_floor:
            base_lr = lr_floor
        else:
            ratio = min(0.5, max(1e-6, lr_floor / (lr0 - lr_floor)))
            tau = -cfg.lr_decay_updates / math.log(ratio)
            adj_u = max(0, update - warmup_u)
            base_lr = lr_floor + (lr0 - lr_floor) * math.exp(-adj_u / max(1.0, tau))
    else:
        frac = min(1.0, float(steps) / float(max(1, cfg.total_steps)))
        base_lr = lr_floor + (lr0 - lr_floor) * (1.0 - frac)
    return float(base_lr) * float(kl_ctl["m"])


def update_ent_controller(cfg, update: int, ent: float, ent_ctl: dict) -> float:
    """Adjusts entropy coefficient in log-space toward `ent_target_at(update)` when > 0."""
    target = cfg.ent_target_at(update) if hasattr(cfg, "ent_target_at") else float(cfg.ent_target)
    if target <= 0.0 or np.isnan(ent):
        return float(ent_ctl["coef"])
    ent_ctl["ema"] = ent if ent_ctl["ema"] is None else (1.0 - cfg.ent_ema) * ent_ctl["ema"] + cfg.ent_ema * ent
    if update >= cfg.ent_start:
        step = cfg.ent_gain * (target - ent_ctl["ema"]) / target
        ent_ctl["coef"] = float(np.clip(ent_ctl["coef"] * math.exp(step), cfg.ent_coef_min, cfg.ent_coef_max))
    return float(ent_ctl["coef"])


def update_kl_controller(cfg, update: int, kl: float, kl_ctl: dict) -> float:
    """Scales learning rate multiplier based on approx-KL EMA relative to `target_kl`."""
    if cfg.target_kl > 0 and not np.isnan(kl):
        kl_obs = min(float(kl), 5.0 * float(cfg.target_kl))
        kl_ctl["ema"] = kl_obs if kl_ctl["ema"] is None else (1.0 - cfg.kl_ema) * kl_ctl["ema"] + cfg.kl_ema * kl_obs
        if update >= cfg.kl_start:
            kl_min = float(getattr(cfg, "kl_min_factor", 0.25))
            if kl_ctl["ema"] > cfg.kl_high * cfg.target_kl:
                kl_ctl["m"] = max(kl_min, kl_ctl["m"] * (1.0 - cfg.kl_step))
            elif kl_ctl["ema"] < cfg.kl_low * cfg.target_kl:
                kl_ctl["m"] = min(cfg.kl_max_factor, kl_ctl["m"] * (1.0 + cfg.kl_step))
    return float(kl_ctl["m"])


def update_share_controller(cfg, ctl: dict, n_pg: float, n_ent: float, n_vl: float, *, active: bool = True) -> None:
    """Balances trunk gradient norms of `vf_coef * grad(vl)` and optionally `ent_coef * grad(ent)` vs `grad(pg)`."""
    if not all(math.isfinite(v) and v > 0.0 for v in (n_pg, n_ent, n_vl)):
        return
    logs = {"ema_pg": math.log(n_pg), "ema_ent": math.log(n_ent), "ema_vl": math.log(n_vl)}
    first = ctl["n"] == 0
    for k, v in logs.items():
        ctl[k] = v if first else (1.0 - cfg.share_ema) * ctl[k] + cfg.share_ema * v
    if not active:
        ctl["n"] += 1
        return
    first = first and cfg.share_start <= 0
    want_vf = cfg.share_vf_target * math.exp(ctl["ema_pg"] - ctl["ema_vl"])
    want_ent = cfg.share_ent_target * math.exp(ctl["ema_pg"] - ctl["ema_ent"])
    if not first:
        lo, hi = 1.0 - cfg.share_max_step, 1.0 + cfg.share_max_step
        want_vf = ctl["vf"] * float(np.clip(want_vf / ctl["vf"], lo, hi))
        want_ent = ctl["ent"] * float(np.clip(want_ent / ctl["ent"], lo, hi))
    ctl["vf"] = float(np.clip(want_vf, cfg.share_vf_min, cfg.share_vf_max))
    if getattr(cfg, "share_ent_ctl", False):
        ctl["ent"] = float(np.clip(want_ent, cfg.ent_coef_min, cfg.ent_coef_max))
    ctl["n"] += 1
