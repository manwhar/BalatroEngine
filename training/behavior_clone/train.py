"""Behavior Cloning trainer & CLI for the AnteZero `az_run95` Entity Transformer.

Usage:
    python -m training.behavior_clone --name bc_run1 --epochs 20
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..metrics.logger import MetricsLogger
from ..metrics.plots import plot_bc_dashboard
from ..models import speed as SP
from ..models.io import PRESETS, build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import BalatroVecEnv, DECKS, obs_layout
from .dataset import (
    ACTION_FAMILIES,
    BCDataset,
    BCDatasetSummary,
    DEFAULT_CACHE_DIR,
    DEFAULT_TRAJECTORIES_DIR,
    build_bc_datasets,
)

TRAINING_DIR = Path(__file__).resolve().parent.parent


_MACRO_FAMILY_NAMES: tuple[str, ...] = (
    "SELECT_BLIND",
    "SKIP_BLIND",
    "REROLL_BOSS",
    "CASH_OUT",
    "BUY",
    "BUY_USE",
    "REROLL_SHOP",
    "END_SHOP",
    "REDEEM",
    "OPEN_PACK",
    "PICK_PACK",
    "SKIP_PACK",
    "SELL",
    "USE_CONS",
)
_MACRO_FAM_ID_SET = frozenset(ACTION_FAMILIES.index(n) for n in _MACRO_FAMILY_NAMES)


@dataclass
class BCConfig:
    name: str = "default"
    trajectories_dir: str = str(DEFAULT_TRAJECTORIES_DIR)
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    val_split: float = 0.10
    seed: int = 42
    max_runs: int | None = None
    workers: int | None = None
    force_rebuild_cache: bool = False

    preset: str = "run95"
    weights: str | None = None
    epochs: int = 20
    batch_size: int = 1024
    optimizer: str = "muon"
    lr: float = 3e-4
    lr_min: float = 1e-5
    warmup_frac: float = 0.05
    weight_decay: float = 1e-4
    muon_wd: float = 0.02
    grad_clip: float = 1.0
    embed_freeze_epochs: int = 1

    label_smoothing: float = 0.02
    pick_weight: float = 1.0
    macro_only: bool = False
    deck_reweight: bool = False
    slot_perm_aug: bool = False
    early_stop_patience: int = 0
    bf16: bool = True
    len_buckets: int = 4
    eval_every: int = 5
    eval_episodes: int = 120
    eval_threads: int = 16
    eval_reorder_mask: bool = False
    eval_assisted: bool = False
    rl_replay_weights: str | None = None
    rl_replay_samples: int = 131_072
    rl_macro_keep_prob: float = 0.0
    rl_batch_size: int = 512
    rl_combat_coef: float = 1.5
    combat_kl_coef: float = 1.0
    freeze_trunk: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


_FREEZE_TRUNK_ALLOW_PREFIXES: tuple[str, ...] = (
    "verb_head.",
    "glob_head.",
    "jmove_gate.",
    "shop_preview.",
    "shop_econ.",
    "norm.",
)


@dataclass
class _RLReplayBuffer:
    x: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    action_sp: torch.Tensor
    picks: torch.Tensor
    pick_masks: torch.Tensor

    def __len__(self) -> int:
        return int(self.action.shape[0])

    def slice_to(self, idx: torch.Tensor, device: torch.device, *, pgather=None) -> tuple[torch.Tensor, ...]:
        idx_cpu = idx.cpu() if idx.device.type != "cpu" else idx
        if pgather is not None and device.type == "cuda":
            xb = pgather(self.x, idx_cpu)
        else:
            xb = self.x[idx_cpu].to(device, non_blocking=True)
        return (
            xb,
            self.mask[idx_cpu].to(device, non_blocking=True),
            self.action[idx_cpu].to(device, non_blocking=True),
            self.action_sp[idx_cpu].to(device, non_blocking=True),
            self.picks[idx_cpu].to(device, non_blocking=True),
            self.pick_masks[idx_cpu].to(device, non_blocking=True),
        )


@torch.no_grad()
def _collect_rl_combat_replay(
    weights_path: str,
    groups,
    device: torch.device,
    *,
    preset: str,
    len_buckets: int,
    n_samples: int,
    macro_keep_prob: float,
    need_anchor: bool,
    seed: int,
    threads: int,
    amp: bool,
):
    """Collects live Gold-Stake transitions from `weights_path` across all 15 decks + optional AnchorPolicy."""
    from ..reinforcement.anchor import AnchorPolicy

    t0 = time.perf_counter()
    rl_net = build_policy(
        groups,
        device,
        preset=preset,
        weights=weights_path,
        len_buckets=len_buckets,
        compile_model=False,
    )
    rl_model = rl_net.model
    rl_model.eval()

    anchor = AnchorPolicy.from_model(rl_model) if need_anchor else None

    target_n = max(1, int(n_samples))
    n_envs = min(1024, max(64, target_n // 16))
    vec = BalatroVecEnv(
        n_envs,
        deck=DECKS[0],
        stake=8,
        max_steps=2000,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=int(seed) + 777_000,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )

    filled = 0
    n_combat = 0
    steps = 0
    rng = np.random.default_rng(int(seed) + 777_001)
    use_amp = bool(amp and device.type == "cuda")

    try:
        for i in range(n_envs):
            vec.set_deck(i, DECKS[i % len(DECKS)], 8)
        o, info = vec.reset()

        obs_dim = int(vec.obs_size + o["selection"].shape[1])
        n_act = int(info["action_mask"].shape[1])
        buf_x = torch.empty((target_n, obs_dim), dtype=torch.float32)
        buf_mask = torch.empty((target_n, n_act), dtype=torch.bool)
        buf_a = torch.empty((target_n,), dtype=torch.long)
        buf_sp = torch.empty((target_n, 4), dtype=torch.long)
        buf_pk = torch.empty((target_n, 5), dtype=torch.long)
        buf_pm = torch.empty((target_n, 5), dtype=torch.int32)

        while filled < target_n and steps < 2500:
            steps += 1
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

            a, _, _, pk, _, _ = rl_model.act(
                obs_t,
                mask_t,
                spec_t,
                hctx_t,
                info["hand_ctx"],
                amp=use_amp,
                pick_fn=rl_net.pick_roll,
                greedy=False,
            )

            is_combat = vec.obs_buffer[:, 1] > 0.5
            keep = is_combat | (rng.random(n_envs) < float(macro_keep_prob))
            sel_np = np.flatnonzero(keep)
            if sel_np.size > 0:
                take = min(int(sel_np.size), target_n - filled)
                idx_np = sel_np[:take]
                idx_t = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
                obs_sel = obs_t.index_select(0, idx_t)
                mask_sel = mask_t.index_select(0, idx_t)
                spec_sel = spec_t.index_select(0, idx_t)
                hctx_sel = hctx_t.index_select(0, idx_t)
                hctx_sel_np = np.ascontiguousarray(info["hand_ctx"][idx_np])
                ga, _, _, gpk, gsp, gpm = rl_model.act(
                    obs_sel,
                    mask_sel,
                    spec_sel,
                    hctx_sel,
                    hctx_sel_np,
                    amp=use_amp,
                    pick_fn=rl_net.pick_roll,
                    greedy=True,
                )
                sl = slice(filled, filled + take)
                buf_x[sl].copy_(obs_sel.cpu())
                buf_mask[sl].copy_(mask_sel.cpu())
                buf_a[sl].copy_(ga.cpu())
                buf_sp[sl].copy_(gsp.cpu())
                buf_pk[sl].copy_(gpk.cpu())
                buf_pm[sl].copy_(gpm.cpu())
                filled += take
                n_combat += int(is_combat[idx_np].sum())

            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            o, _, _, _, info = vec.step(a_np, pk_np)
    finally:
        vec.close()
        del rl_net
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if filled < target_n:
        buf_x = buf_x[:filled].clone()
        buf_mask = buf_mask[:filled].clone()
        buf_a = buf_a[:filled].clone()
        buf_sp = buf_sp[:filled].clone()
        buf_pk = buf_pk[:filled].clone()
        buf_pm = buf_pm[:filled].clone()

    dt = time.perf_counter() - t0
    c_pct = 100.0 * n_combat / max(1, filled)
    print(
        f"[RL-Replay] Collected {filled:,} transitions across {len(DECKS)} decks in {dt:.1f}s "
        f"(combat={c_pct:.1f}%, labels=greedy, anchor={'on' if anchor is not None else 'off'})",
        flush=True,
    )
    return _RLReplayBuffer(buf_x, buf_mask, buf_a, buf_sp, buf_pk, buf_pm), anchor


def _apply_slot_perm_aug(batch, groups, sel_vmap: torch.Tensor) -> None:
    """In-place exact random slot permutation across Shop (0..7), Boosters (0..3), and Pack (0..7) slots."""
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    if "shop" not in gmap:
        return
    dev = batch.x.device
    bsz = batch.x.shape[0]
    from ..sim.env import ACTION_INDEX

    def _perm_slice(gname: str, perm: torch.Tensor) -> None:
        if gname not in gmap:
            return
        off, rows, cols = gmap[gname]
        sl = batch.x[:, off : off + rows * cols].reshape(bsz, rows, cols)
        batch.x[:, off : off + rows * cols] = sl.gather(1, perm[:, :, None].expand(-1, -1, cols)).reshape(bsz, rows * cols)

    # 1. Permute occupied shop card slots (0..7) preserving empty positions at the right
    s_off, s_rows, s_cols = gmap["shop"]
    shop_mat = batch.x[:, s_off : s_off + s_rows * s_cols].reshape(bsz, s_rows, s_cols)
    occ_s = shop_mat[..., 0] > 0.5
    rnd_s = torch.rand(bsz, s_rows, device=dev).masked_fill(~occ_s, 2.0)
    inv_s = rnd_s.argsort(dim=1)  # inv_s[b, new_i] = old_i
    fwd_s = inv_s.argsort(dim=1)  # fwd_s[b, old_i] = new_i
    _perm_slice("shop", inv_s)
    _perm_slice("shop_preview", inv_s)
    _perm_slice("shop_econ_items", inv_s)

    b0 = ACTION_INDEX["BUY_0"]
    bu0 = ACTION_INDEX["BUY_USE_0"]
    new_buy_m = batch.mask[:, b0 : b0 + s_rows].gather(1, inv_s)
    new_bu_m = batch.mask[:, bu0 : bu0 + s_rows].gather(1, inv_s)
    batch.mask[:, b0 : b0 + s_rows] = new_buy_m
    batch.mask[:, bu0 : bu0 + s_rows] = new_bu_m
    is_b = (batch.action >= b0) & (batch.action < b0 + s_rows)
    if bool(is_b.any().item()):
        old_s = (batch.action - b0).clamp(0, s_rows - 1)
        batch.action.copy_(torch.where(is_b, b0 + fwd_s.gather(1, old_s[:, None]).squeeze(1), batch.action))
    is_bu = (batch.action >= bu0) & (batch.action < bu0 + s_rows)
    if bool(is_bu.any().item()):
        old_s = (batch.action - bu0).clamp(0, s_rows - 1)
        batch.action.copy_(torch.where(is_bu, bu0 + fwd_s.gather(1, old_s[:, None]).squeeze(1), batch.action))

    # 2. Permute occupied booster slots (0..3)
    bo_off, bo_rows, bo_cols = gmap["boosters"]
    bo_mat = batch.x[:, bo_off : bo_off + bo_rows * bo_cols].reshape(bsz, bo_rows, bo_cols)
    occ_bo = bo_mat[..., 0] > 0.5
    rnd_bo = torch.rand(bsz, bo_rows, device=dev).masked_fill(~occ_bo, 2.0)
    inv_bo = rnd_bo.argsort(dim=1)
    fwd_bo = inv_bo.argsort(dim=1)
    _perm_slice("boosters", inv_bo)
    _perm_slice("booster_econ", inv_bo)
    o0 = ACTION_INDEX["OPEN_0"]
    batch.mask[:, o0 : o0 + bo_rows] = batch.mask[:, o0 : o0 + bo_rows].gather(1, inv_bo)
    is_op = (batch.action >= o0) & (batch.action < o0 + bo_rows)
    if bool(is_op.any().item()):
        old_s = (batch.action - o0).clamp(0, bo_rows - 1)
        batch.action.copy_(torch.where(is_op, o0 + fwd_bo.gather(1, old_s[:, None]).squeeze(1), batch.action))

    # 3. Permute occupied pack card slots (0..7)
    p_off, p_rows, p_cols = gmap["pack"]
    pk_mat = batch.x[:, p_off : p_off + p_rows * p_cols].reshape(bsz, p_rows, p_cols)
    occ_pk = pk_mat[..., 0] > 0.5
    rnd_pk = torch.rand(bsz, p_rows, device=dev).masked_fill(~occ_pk, 2.0)
    inv_pk = rnd_pk.argsort(dim=1)
    fwd_pk = inv_pk.argsort(dim=1)
    _perm_slice("pack", inv_pk)
    _perm_slice("pack_preview", inv_pk)
    pk0 = ACTION_INDEX["PICK_0"]
    batch.mask[:, pk0 : pk0 + p_rows] = batch.mask[:, pk0 : pk0 + p_rows].gather(1, inv_pk)
    is_pk = (batch.action >= pk0) & (batch.action < pk0 + p_rows)
    if bool(is_pk.any().item()):
        old_s = (batch.action - pk0).clamp(0, p_rows - 1)
        new_a = pk0 + fwd_pk.gather(1, old_s[:, None]).squeeze(1)
        batch.action.copy_(torch.where(is_pk, new_a, batch.action))
        batch.action_sp[:, 0] = torch.where(is_pk, sel_vmap.to(dev)[new_a], batch.action_sp[:, 0])


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _evaluate_validation(
    net,
    ds: BCDataset,
    device: torch.device,
    *,
    batch_size: int,
    pick_weight: float,
    amp: bool,
    pgather,
    indices: torch.Tensor | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[int, dict[str, float]]]:
    """Runs full validation pass and breaks down accuracy across Action Families and Antes."""
    model = net.model
    model.eval()
    eval_idx = indices if indices is not None else torch.arange(len(ds), dtype=torch.long)
    n = len(eval_idx)
    n_fam = len(ACTION_FAMILIES)
    fam_counts = torch.zeros(n_fam, dtype=torch.long, device=device)
    fam_top1 = torch.zeros(n_fam, dtype=torch.long, device=device)
    fam_full = torch.zeros(n_fam, dtype=torch.long, device=device)

    max_ante = 16
    ante_counts = torch.zeros(max_ante, dtype=torch.long, device=device)
    ante_top1 = torch.zeros(max_ante, dtype=torch.long, device=device)
    ante_full = torch.zeros(max_ante, dtype=torch.long, device=device)

    tot_loss = tot_ace = tot_pce = tot_ent = tot_pent = tot_conf = tot_tprob = 0.0
    tot_top1 = tot_top3 = tot_full = 0
    tot_pick_ok = tot_pick_cnt = 0

    for i0 in range(0, n, batch_size):
        idx = eval_idx[i0 : min(i0 + batch_size, n)]
        b = ds.slice_to(idx, device, pgather=pgather)
        res = model.bc_loss(
            b.x,
            b.mask,
            b.action,
            b.action_sp,
            b.picks,
            b.pick_masks,
            label_smoothing=0.0,
            pick_weight=pick_weight,
            amp=amp,
            pick_fn=net.pick_roll,
        )
        bs = len(idx)
        tot_loss += float(res["loss"].item()) * bs
        tot_ace += float(res["action_ce"].item()) * bs
        tot_pce += float(res["pick_ce"].item()) * bs
        tot_ent += float(res["entropy"].item()) * bs
        tot_pent += float(res["pick_entropy"].item()) * bs
        tot_conf += float(res["confidence"].sum().item())
        tot_tprob += float(res["target_prob"].sum().item())

        t1 = res["top1_ok"]
        t3 = res["top3_ok"]
        fo = res["full_ok"]
        ap = res["active_pick"]
        po = res["pick_ok"] & ap

        tot_top1 += int(t1.sum().item())
        tot_top3 += int(t3.sum().item())
        tot_full += int(fo.sum().item())
        tot_pick_ok += int(po.sum().item())
        tot_pick_cnt += int(ap.sum().item())

        fid = b.family_id.clamp(0, n_fam - 1)
        fam_counts.scatter_add_(0, fid, torch.ones_like(fid))
        fam_top1.scatter_add_(0, fid, t1.long())
        fam_full.scatter_add_(0, fid, fo.long())

        aid = b.ante.clamp(0, max_ante - 1)
        ante_counts.scatter_add_(0, aid, torch.ones_like(aid))
        ante_top1.scatter_add_(0, aid, t1.long())
        ante_full.scatter_add_(0, aid, fo.long())

    denom = max(1, n)
    metrics = {
        "val_loss": tot_loss / denom,
        "val_action_ce": tot_ace / denom,
        "val_pick_ce": tot_pce / denom,
        "val_top1": tot_top1 / denom,
        "val_top3": tot_top3 / denom,
        "val_pick_acc": (tot_pick_ok / max(1, tot_pick_cnt)) if tot_pick_cnt > 0 else 1.0,
        "val_full_acc": tot_full / denom,
        "val_entropy": tot_ent / denom,
        "val_pick_entropy": tot_pent / denom,
        "val_conf": tot_conf / denom,
        "val_target_prob": tot_tprob / denom,
    }

    fam_stats: dict[str, dict[str, float]] = {}
    fc, ft1, ffl = fam_counts.cpu().tolist(), fam_top1.cpu().tolist(), fam_full.cpu().tolist()
    for fid, name in enumerate(ACTION_FAMILIES):
        if fc[fid] > 0:
            fam_stats[name] = {
                "count": float(fc[fid]),
                "top1": ft1[fid] / fc[fid],
                "full": ffl[fid] / fc[fid],
            }

    ante_stats: dict[int, dict[str, float]] = {}
    ac, at1, afl = ante_counts.cpu().tolist(), ante_top1.cpu().tolist(), ante_full.cpu().tolist()
    for ante_i in range(1, max_ante):
        if ac[ante_i] > 0:
            ante_stats[ante_i] = {
                "count": float(ac[ante_i]),
                "top1": at1[ante_i] / ac[ante_i],
                "full": afl[ante_i] / ac[ante_i],
            }

    return metrics, fam_stats, ante_stats


def train_bc(cfg: BCConfig) -> dict[str, Any]:
    """Executes Behavior Cloning with incremental cache compilation, dashboards, and checkpoints."""
    _set_seed(cfg.seed)
    device = torch.device(cfg.device)
    amp = bool(cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    weights_dir = TRAINING_DIR / "weights" / f"bc_{cfg.name}"
    metrics_dir = TRAINING_DIR / "metrics" / f"bc_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BC:{cfg.name}] Loading & incrementally compiling trajectories from {cfg.trajectories_dir} ...", flush=True)
    t_load0 = time.perf_counter()
    train_ds, val_ds, ds_summary = build_bc_datasets(
        cfg.trajectories_dir,
        cfg.cache_dir,
        val_split=cfg.val_split,
        seed=cfg.seed,
        max_runs=cfg.max_runs,
        workers=cfg.workers,
        force_rebuild=cfg.force_rebuild_cache,
        pin_memory=False,
    )
    load_sec = time.perf_counter() - t_load0
    print(
        f"[BC:{cfg.name}] Loaded {ds_summary.total_vods} VODs in {load_sec:.1f}s | "
        f"Train: {ds_summary.train_vods} runs ({ds_summary.train_samples:,} steps) | "
        f"Val: {ds_summary.val_vods} runs ({ds_summary.val_samples:,} steps) | "
        f"Skipped/Errors: {ds_summary.skipped_steps}/{ds_summary.error_steps}",
        flush=True,
    )
    if len(train_ds) == 0:
        raise RuntimeError("No training samples extracted from trajectories.")

    if cfg.macro_only:
        tr_mask = (
            torch.tensor([int(f) in _MACRO_FAM_ID_SET for f in train_ds.family_id.tolist()], dtype=torch.bool)
            & train_ds.shop_clean
        )
        train_pool_idx = torch.nonzero(tr_mask, as_tuple=False).squeeze(1)
        if len(val_ds) > 0:
            va_mask = (
                torch.tensor([int(f) in _MACRO_FAM_ID_SET for f in val_ds.family_id.tolist()], dtype=torch.bool)
                & val_ds.shop_clean
            )
            val_pool_idx = torch.nonzero(va_mask, as_tuple=False).squeeze(1)
        else:
            val_pool_idx = torch.empty((0,), dtype=torch.long)
    else:
        train_pool_idx = torch.arange(len(train_ds), dtype=torch.long)
        val_pool_idx = torch.arange(len(val_ds), dtype=torch.long)

    train_sample_weights: torch.Tensor | None = None
    if cfg.deck_reweight and len(train_pool_idx) > 0:
        d_sub = train_ds.deck_id[train_pool_idx]
        d_cnt = torch.bincount(d_sub, minlength=16).float().clamp(min=1.0)
        inv_w = (1.0 / d_cnt)[d_sub]
        train_sample_weights = inv_w / inv_w.mean().clamp(min=1e-6)

    print(
        f"[BC:{cfg.name}] Active pool: train={len(train_pool_idx):,}/{len(train_ds):,} | "
        f"val={len(val_pool_idx):,}/{len(val_ds):,} | macro_only={cfg.macro_only} deck_rew={cfg.deck_reweight} "
        f"slot_perm={cfg.slot_perm_aug} early_stop={cfg.early_stop_patience}",
        flush=True,
    )

    (metrics_dir / "dataset_split.json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "dataset": {
                    **asdict(ds_summary),
                    "load_sec": load_sec,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    groups, _ = obs_layout()
    net = build_policy(
        groups,
        device,
        preset=cfg.preset,
        weights=cfg.weights,
        len_buckets=cfg.len_buckets,
    )
    model = net.model
    if cfg.freeze_trunk:
        for n, p in model.named_parameters():
            if not n.startswith(_FREEZE_TRUNK_ALLOW_PREFIXES):
                p.requires_grad_(False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[BC:{cfg.name}] Policy preset={cfg.preset} params={n_params / 1e6:.2f}M "
        f"(trainable={n_trainable / 1e6:.2f}M freeze_trunk={cfg.freeze_trunk}) device={device} "
        f"bf16={amp} len_buckets={cfg.len_buckets}",
        flush=True,
    )

    rl_replay: _RLReplayBuffer | None = None
    rl_anchor = None
    if cfg.rl_replay_weights:
        rl_replay, rl_anchor = _collect_rl_combat_replay(
            cfg.rl_replay_weights,
            groups,
            device,
            preset=cfg.preset,
            len_buckets=cfg.len_buckets,
            n_samples=cfg.rl_replay_samples,
            macro_keep_prob=cfg.rl_macro_keep_prob,
            need_anchor=cfg.combat_kl_coef > 0.0,
            seed=cfg.seed,
            threads=cfg.eval_threads,
            amp=amp,
        )

    opt, emb_ids = build_optimizer(
        model,
        optimizer=cfg.optimizer,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        muon_wd=cfg.muon_wd,
        fast_opt=True,
        dev=device,
        emb_params=net.emb_params,
    )
    pgather = SP.PinnedGather(device) if device.type == "cuda" else None

    steps_per_epoch = max(1, math.ceil(len(train_pool_idx) / cfg.batch_size))
    total_opt_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(round(total_opt_steps * cfg.warmup_frac))

    logger = MetricsLogger(metrics_dir, resume=False)
    history: list[dict[str, Any]] = []
    sim_eval_history: list[dict[str, Any]] = []
    best_val_full = -1.0
    best_val_ce = float("inf")
    best_sim_win = -1.0
    no_improve = 0
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(train_pool_idx))
        freeze_emb = epoch <= cfg.embed_freeze_epochs and bool(emb_ids)

        tr_loss = tr_ace = tr_pce = tr_grad = 0.0
        tr_c_loss = tr_c_kl = 0.0
        tr_c_top1 = tr_c_full = c_seen = 0
        tr_top1 = tr_full = 0
        seen = 0
        last_lr = cfg.lr

        for b_i, i0 in enumerate(range(0, len(train_pool_idx), cfg.batch_size)):
            p_sub = perm[i0 : i0 + cfg.batch_size]
            idx = train_pool_idx[p_sub]
            lr_now = _cosine_lr(global_step, total_opt_steps, cfg.lr, cfg.lr_min, warmup_steps)
            for gp in opt.param_groups:
                is_emb = freeze_emb and any(id(p) in emb_ids for p in gp["params"])
                gp["lr"] = 0.0 if is_emb else lr_now
            last_lr = lr_now

            batch = train_ds.slice_to(idx, device, pgather=pgather)
            if cfg.slot_perm_aug:
                _apply_slot_perm_aug(batch, groups, model.sel_vmap)
            sw_mb = train_sample_weights[p_sub].to(device, non_blocking=True) if train_sample_weights is not None else None
            opt.zero_grad(set_to_none=True)
            out = model.bc_loss(
                batch.x,
                batch.mask,
                batch.action,
                batch.action_sp,
                batch.picks,
                batch.pick_masks,
                label_smoothing=cfg.label_smoothing,
                pick_weight=cfg.pick_weight,
                amp=amp,
                pick_fn=net.pick_train,
                sample_weights=sw_mb,
            )
            total_loss = out["loss"]
            if rl_replay is not None:
                n_rl = len(rl_replay)
                r_bs = min(int(cfg.rl_batch_size), n_rl)
                r_idx = torch.randint(0, n_rl, (r_bs,))
                cx, cm, ca, csp, cpk, cpm = rl_replay.slice_to(r_idx, device, pgather=pgather)
                c_out = model.bc_loss(
                    cx,
                    cm,
                    ca,
                    csp,
                    cpk,
                    cpm,
                    label_smoothing=0.0,
                    pick_weight=cfg.pick_weight,
                    amp=amp,
                    pick_fn=net.pick_train,
                )
                total_loss = total_loss + float(cfg.rl_combat_coef) * c_out["loss"]
                c_kl_v = 0.0
                if rl_anchor is not None and cfg.combat_kl_coef > 0.0:
                    c_kl, c_kl_v = rl_anchor.action_kl(cx, cm, c_out["lp_all"], amp=amp)
                    total_loss = total_loss + float(cfg.combat_kl_coef) * c_kl
                tr_c_loss += float(c_out["loss"].detach().item()) * r_bs
                tr_c_kl += float(c_kl_v) * r_bs
                tr_c_top1 += int(c_out["top1_ok"].sum().item())
                tr_c_full += int(c_out["full_ok"].sum().item())
                c_seen += r_bs

            total_loss.backward()
            gnorm = float(nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip).item())
            opt.step()

            bs = len(idx)
            seen += bs
            tr_loss += float(out["loss"].item()) * bs
            tr_ace += float(out["action_ce"].item()) * bs
            tr_pce += float(out["pick_ce"].item()) * bs
            tr_grad += gnorm
            tr_top1 += int(out["top1_ok"].sum().item())
            tr_full += int(out["full_ok"].sum().item())
            global_step += 1

        ep_train_sec = max(1e-6, time.perf_counter() - t_ep0)
        sps = seen / ep_train_sec

        if len(val_pool_idx) > 0:
            val_metrics, fam_stats, ante_stats = _evaluate_validation(
                net,
                val_ds,
                device,
                batch_size=cfg.batch_size,
                pick_weight=cfg.pick_weight,
                amp=amp,
                pgather=pgather,
                indices=val_pool_idx,
            )
        else:
            val_metrics = {
                "val_loss": float("nan"),
                "val_action_ce": float("nan"),
                "val_pick_ce": float("nan"),
                "val_top1": float("nan"),
                "val_top3": float("nan"),
                "val_pick_acc": float("nan"),
                "val_full_acc": float("nan"),
                "val_entropy": float("nan"),
                "val_pick_entropy": float("nan"),
                "val_conf": float("nan"),
                "val_target_prob": float("nan"),
            }
            fam_stats, ante_stats = {}, {}

        row: dict[str, Any] = {
            "epoch": epoch,
            "opt_step": global_step,
            "lr": last_lr,
            "train_loss": tr_loss / max(1, seen),
            "train_action_ce": tr_ace / max(1, seen),
            "train_pick_ce": tr_pce / max(1, seen),
            "train_top1": tr_top1 / max(1, seen),
            "train_full_acc": tr_full / max(1, seen),
            "combat_bc_loss": (tr_c_loss / max(1, c_seen)) if c_seen > 0 else float("nan"),
            "combat_kl": (tr_c_kl / max(1, c_seen)) if c_seen > 0 else float("nan"),
            "combat_top1": (tr_c_top1 / max(1, c_seen)) if c_seen > 0 else float("nan"),
            "combat_full_acc": (tr_c_full / max(1, c_seen)) if c_seen > 0 else float("nan"),
            "grad_norm": tr_grad / max(1, steps_per_epoch),
            "steps_per_sec": sps,
            **val_metrics,
        }

        if cfg.eval_episodes > 0 and cfg.eval_every > 0 and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs):
            from ..reinforcement.eval import evaluate_policy

            use_rm = bool(cfg.eval_reorder_mask or cfg.rl_replay_weights)
            if cfg.rl_replay_weights:
                sim_raw = evaluate_policy(
                    net,
                    device,
                    episodes=cfg.eval_episodes,
                    threads=cfg.eval_threads,
                    seed=100_000,
                    amp=amp,
                    reorder_mask=use_rm,
                    combat_solver=False,
                    include_sampled=False,
                )
                row["sim_greedy_win"] = sim_raw["greedy_win"]
                row["sim_greedy_ante"] = sim_raw["greedy_ante"]
                hist_row = {"epoch": epoch, **sim_raw}
                if cfg.eval_assisted:
                    sim_ass = evaluate_policy(
                        net,
                        device,
                        episodes=cfg.eval_episodes,
                        threads=cfg.eval_threads,
                        seed=100_000,
                        amp=amp,
                        reorder_mask=use_rm,
                        combat_solver=True,
                        include_sampled=False,
                    )
                    row["sim_assisted_win"] = sim_ass["greedy_win"]
                    row["sim_assisted_ante"] = sim_ass["greedy_ante"]
                    hist_row["assisted_win"] = sim_ass["greedy_win"]
                sim_eval_history.append(hist_row)
            else:
                sim_res = evaluate_policy(
                    net,
                    device,
                    episodes=cfg.eval_episodes,
                    threads=cfg.eval_threads,
                    seed=50_000 + epoch * 1000,
                    amp=amp,
                    reorder_mask=use_rm,
                    include_sampled=True,
                )
                row["sim_greedy_win"] = sim_res["greedy_win"]
                row["sim_greedy_ante"] = sim_res["greedy_ante"]
                row["sim_sampled_win"] = sim_res.get("sampled_win", float("nan"))
                sim_eval_history.append({"epoch": epoch, **sim_res})

        logger.log(row)
        history.append(row)

        val_score = row["val_full_acc"] if math.isfinite(row["val_full_acc"]) else row["train_full_acc"]
        val_ce = row["val_action_ce"] if math.isfinite(row["val_action_ce"]) else row["train_action_ce"]
        improved_ce = val_ce < best_val_ce - 1e-4
        if improved_ce:
            best_val_ce = val_ce
            no_improve = 0
        else:
            no_improve += 1
        if val_score >= best_val_full:
            best_val_full = val_score

        if cfg.rl_replay_weights and cfg.eval_episodes > 0:
            sim_w = float(row.get("sim_greedy_win", float("nan")))
            improved_sim = math.isfinite(sim_w) and sim_w >= best_sim_win
            if improved_sim:
                best_sim_win = sim_w
                save_checkpoint(
                    weights_dir / "best_sim.pt",
                    model,
                    net.config,
                    opt=opt,
                    state={"epoch": epoch, "best_val_full": best_val_full, "best_val_ce": best_val_ce, "best_sim_win": best_sim_win},
                    extra={"bc_metrics": row},
                )
                save_checkpoint(
                    weights_dir / "best.pt",
                    model,
                    net.config,
                    opt=opt,
                    state={"epoch": epoch, "best_val_full": best_val_full, "best_val_ce": best_val_ce, "best_sim_win": best_sim_win},
                    extra={"bc_metrics": row},
                )
            if improved_ce:
                save_checkpoint(
                    weights_dir / "best_val_ce.pt",
                    model,
                    net.config,
                    opt=opt,
                    state={"epoch": epoch, "best_val_full": best_val_full, "best_val_ce": best_val_ce, "best_sim_win": best_sim_win},
                    extra={"bc_metrics": row},
                )
        else:
            improved = improved_ce if cfg.macro_only else (val_score >= best_val_full)
            if improved:
                save_checkpoint(
                    weights_dir / "best.pt",
                    model,
                    net.config,
                    opt=opt,
                    state={"epoch": epoch, "best_val_full": best_val_full, "best_val_ce": best_val_ce},
                    extra={"bc_metrics": row},
                )
        save_checkpoint(
            weights_dir / "last.pt",
            model,
            net.config,
            opt=opt,
            state={"epoch": epoch, "best_val_full": best_val_full, "best_sim_win": best_sim_win},
            extra={"bc_metrics": row},
        )

        # Write breakdown & render live PNG dashboard
        plot_bc_dashboard(
            metrics_dir / "bc_dashboard.png",
            history,
            val_family_stats=fam_stats,
            val_ante_stats=ante_stats,
            sim_eval_history=sim_eval_history,
            title=f"Behavior Cloning ({cfg.name}) — {cfg.preset} ({ds_summary.train_vods} train / {ds_summary.val_vods} val VODs)",
        )
        fam_lines = [
            "| Action Family | Val Samples | Top-1 Acc | Full Exact Acc |",
            "|---|---|---|---|",
        ] + [
            f"| {k} | {int(v['count']):,} | {v['top1']:.2%} | {v['full']:.2%} |"
            for k, v in sorted(fam_stats.items(), key=lambda kv: -kv[1]["count"])
        ]
        ante_lines = [
            "| Ante | Val Samples | Top-1 Acc | Full Exact Acc |",
            "|---|---|---|---|",
        ] + [
            f"| Ante {a} | {int(v['count']):,} | {v['top1']:.2%} | {v['full']:.2%} |"
            for a, v in sorted(ante_stats.items())
        ]
        logger.write_summary(
            f"Behavior Cloning Summary — `{cfg.name}`",
            {
                "Preset": cfg.preset,
                "Epoch": f"{epoch}/{cfg.epochs}",
                "Train Runs / Samples": f"{ds_summary.train_vods} / {ds_summary.train_samples:,}",
                "Val Runs / Samples": f"{ds_summary.val_vods} / {ds_summary.val_samples:,}",
                "Best Val Full Exact Acc": f"{best_val_full:.2%}",
                "Latest Val Top-1 Action": f"{row['val_top1']:.2%}" if math.isfinite(row["val_top1"]) else "n/a",
                "Latest Val Top-3 Action": f"{row['val_top3']:.2%}" if math.isfinite(row["val_top3"]) else "n/a",
                "Latest Val Card-Pick Exact": f"{row['val_pick_acc']:.2%}" if math.isfinite(row["val_pick_acc"]) else "n/a",
                "Train Throughput": f"{sps:,.0f} samples/s",
                "Best Checkpoint": str(weights_dir / "best.pt"),
            },
            extra_sections=[("Validation by Action Family", fam_lines), ("Validation by Ante", ante_lines)],
        )

        combat_note = (
            f" | cmbt_top1={row['combat_top1']:.1%} cmbt_kl={row['combat_kl']:.4f}"
            if c_seen > 0
            else ""
        )
        if "sim_assisted_win" in row:
            sim_note = (
                f" | sim_ass={row['sim_assisted_win']:.1%}(A{row['sim_assisted_ante']:.2f}) "
                f"raw={row['sim_greedy_win']:.1%}(A{row['sim_greedy_ante']:.2f})"
            )
        elif "sim_greedy_win" in row:
            sim_note = f" | sim_win={row['sim_greedy_win']:.1%} (A{row['sim_greedy_ante']:.2f})"
        else:
            sim_note = ""
        print(
            f"[BC:{cfg.name}] ep {epoch:02d}/{cfg.epochs} | "
            f"loss {row['train_loss']:.4f}/{row['val_loss']:.4f} | "
            f"top1 {row['train_top1']:.1%}/{row['val_top1']:.1%} | "
            f"pick {row['val_pick_acc']:.1%} | full {row['val_full_acc']:.1%} | "
            f"{sps:,.0f} samp/s{combat_note}{sim_note}",
            flush=True,
        )
        if cfg.early_stop_patience > 0 and len(val_pool_idx) > 0 and no_improve >= cfg.early_stop_patience:
            print(
                f"[BC:{cfg.name}] Early-stopping at epoch {epoch}: val_action_ce stalled for {no_improve} epochs (best={best_val_ce:.4f}).",
                flush=True,
            )
            break

    return {
        "weights_dir": str(weights_dir),
        "metrics_dir": str(metrics_dir),
        "best_checkpoint": str(weights_dir / "best.pt"),
        "dashboard": str(metrics_dir / "bc_dashboard.png"),
        "best_val_full": best_val_full,
        "last_row": history[-1],
    }


def parse_args(argv: list[str] | None = None) -> BCConfig:
    p = argparse.ArgumentParser(description="Train AnteZero az_run95 Behavior Cloning on scraped VOD runs.")
    p.add_argument("--name", default="default", help="Run identifier -> weights/bc_<name> & metrics/bc_<name>.")
    p.add_argument("--trajectories-dir", default=str(DEFAULT_TRAJECTORIES_DIR))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--val-split", type=float, default=0.10, help="Fraction of runs held out for validation (~0.10).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-runs", type=int, default=None, help="Optional cap on VOD files loaded (for tests).")
    p.add_argument("--workers", type=int, default=None, help="Parallel VOD compilation workers.")
    p.add_argument("--force-rebuild-cache", action="store_true")

    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="run95")
    p.add_argument("--weights", default=None, help="Optional checkpoint path to initialize weights from.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--muon-wd", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--embed-freeze-epochs", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--pick-weight", type=float, default=1.0)
    p.add_argument("--macro-only", action="store_true", help="Train strictly on clean Shop/Pack/BlindSelect macro steps (actor-only).")
    p.add_argument("--deck-reweight", action="store_true", help="Inverse-frequency balance per-deck weights.")
    p.add_argument("--slot-perm-aug", action="store_true", help="Randomly permute shop/booster/pack slot positions & matching action masks/IDs.")
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop when val_action_ce stalls for K epochs (saves best at min val CE).")
    p.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast.")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=5, help="Run live Gold-Stake sim eval every N epochs (0 disables).")
    p.add_argument("--eval-episodes", type=int, default=120, help="Gold-Stake episodes per sim eval (0 disables).")
    p.add_argument("--eval-threads", type=int, default=16)
    p.add_argument("--eval-reorder-mask", action="store_true", help="Enable reorder_mask during live sim eval.")
    p.add_argument("--eval-assisted", action="store_true", help="Also run --combat-solver eval alongside raw greedy eval.")
    p.add_argument("--rl-replay-weights", default=None, help="RL checkpoint for live SelectingHand/macro replay + combat KL.")
    p.add_argument("--rl-replay-samples", type=int, default=131_072, help="Live RL replay samples collected at startup.")
    p.add_argument("--rl-macro-keep-prob", type=float, default=0.0, help="Keep fraction of non-combat RL states in replay.")
    p.add_argument("--rl-batch-size", type=int, default=512, help="Paired RL replay minibatch size per BC step.")
    p.add_argument("--rl-combat-coef", type=float, default=1.5, help="Loss weight on RL replay bc_loss.")
    p.add_argument("--combat-kl-coef", type=float, default=1.0, help="Forward KL weight KL(pi_RL || pi_theta) on RL replay.")
    p.add_argument("--freeze-trunk", action="store_true", help="Freeze trunk/embeddings/pick heads and train only macro heads + norm.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    return BCConfig(
        name=ns.name,
        trajectories_dir=ns.trajectories_dir,
        cache_dir=ns.cache_dir,
        val_split=ns.val_split,
        seed=ns.seed,
        max_runs=ns.max_runs,
        workers=ns.workers,
        force_rebuild_cache=ns.force_rebuild_cache,
        preset=ns.preset,
        weights=ns.weights,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        optimizer=ns.optimizer,
        lr=ns.lr,
        lr_min=ns.lr_min,
        warmup_frac=ns.warmup_frac,
        weight_decay=ns.weight_decay,
        muon_wd=ns.muon_wd,
        grad_clip=ns.grad_clip,
        embed_freeze_epochs=ns.embed_freeze_epochs,
        label_smoothing=ns.label_smoothing,
        pick_weight=ns.pick_weight,
        macro_only=ns.macro_only,
        deck_reweight=ns.deck_reweight,
        slot_perm_aug=ns.slot_perm_aug,
        early_stop_patience=ns.early_stop_patience,
        bf16=not ns.no_bf16,
        len_buckets=ns.len_buckets,
        eval_every=ns.eval_every,
        eval_episodes=ns.eval_episodes,
        eval_threads=ns.eval_threads,
        eval_reorder_mask=ns.eval_reorder_mask,
        eval_assisted=ns.eval_assisted,
        rl_replay_weights=ns.rl_replay_weights,
        rl_replay_samples=ns.rl_replay_samples,
        rl_macro_keep_prob=ns.rl_macro_keep_prob,
        rl_batch_size=ns.rl_batch_size,
        rl_combat_coef=ns.rl_combat_coef,
        combat_kl_coef=ns.combat_kl_coef,
        freeze_trunk=ns.freeze_trunk,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    train_bc(cfg)


if __name__ == "__main__":
    main()
