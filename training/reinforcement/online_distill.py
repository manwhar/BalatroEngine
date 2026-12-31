"""Online Teacher-Student Distillation (DAgger) for scaling `Policy` (e.g., `d384x8 -> d512x12`).

Streams 100% fresh Gold Stake transitions via `BalatroVecEnv` + `TaskCurriculum` (zero offline
memorization, zero 0/1 RL variance) and supervises the student with dense soft teacher targets:
  - Action-head forward KL:       KL(pi_teacher(.|s) || pi_student(.|s))
  - RustMaskGate soft binary KL:  KL(sigma(z_teacher) || sigma(z_student))
  - Card-pick pointer NLL:        -log pi_student(pk_teacher | s, a_teacher, set_invariant=True)
  - HL-Gauss value soft CE:       CE(softmax(v_logits_teacher), v_logits_student)
  - Auxiliary head distillation:  soft BCE on P(win), P(beat_ante) + SmoothL1 on dollars_sym

Usage:
    python -u -m training.reinforcement.online_distill \
      --name d512_dagger_v1 \
      --teacher-weights training/weights/rl_phase3_pwin_shop_v2/last.pt \
      --student-preset d512 --compile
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
import torch.nn.functional as F

from ..metrics.logger import MetricsLogger
from ..models import hand_select as HS
from ..models.io import PRESETS, build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import ACTIONS, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout
from .config import DEFAULT_STAKE_WEIGHTS, TRAINING_DIR, parse_stake_weights
from .curriculum import TaskCurriculum
from .eval import evaluate_policy


@dataclass
class OnlineDistillConfig:
    """Configuration for online DAgger teacher-student distillation."""

    name: str = "d512_dagger_v1"
    teacher_weights: str = ""
    teacher_map: str = ""            # Optional deck:ckpt comma-separated overrides for MOPD consolidation
    macro_teacher_weights: str = ""  # Optional frozen Macro teacher (e.g. bc_bu_macro_v2/best.pt) for dual-teacher DAgger
    macro_teacher_mix: float = 0.0   # Linear probability mix weight alpha on Shop/Pack: (1-a)*p_RL + a*p_BU
    blind_select_bu_mix: float = -1.0  # Optional override alpha on BlindSelect (<0 uses macro_teacher_mix)
    teacher_preset: str = "run95"
    student_preset: str = "d512"
    student_weights: str = ""        # Optional warm-start (empty = train student from scratch)
    multi_glob_tokens: bool = False  # Build/train student with 4-token split global stem (prefix_tokens=7)
    deck_seal_tokens: bool = False   # Add 4 summary tokens for Gold/Red/Blue/Purple deck seals (student only)
    emb_fix: bool = False            # Initialize/rescale nn.Embedding tables to std=0.02 (student only)
    ent_enc: str = "id"              # "id" | "rolemat" declarative entity encoder (student only)
    joker_filters: bool = False      # Enable zero-cost TRIGGER_JOKER_i play/discard filters
    joker_filter_direct: bool = False # Use lse_other-centered direct per-joker logits instead of global jmove_gate
    run_root: str = ""               # Optional override base dir (defaults to training/{weights,metrics})
    resume: bool = False
    seed: int = 0

    # Streaming simulator settings
    num_envs: int = 512
    num_steps: int = 64
    env_threads: int = 16
    max_steps: int = 3000
    endless_ante: int = 8
    stake: int = 8
    stake_only: int = 8
    stake_weights: tuple[float, ...] = DEFAULT_STAKE_WEIGHTS
    emphasize_hard_decks: bool = True
    reorder_mask: bool = True
    disable_softlocks: bool = True
    obs_hide_face_down: bool = True

    # DAgger rollout mixing schedule (probability an env is stepped by teacher vs student)
    teacher_rollout_prob_start: float = 1.0
    teacher_rollout_prob_end: float = 0.25
    teacher_rollout_anneal_updates: int = 2000
    teacher_greedy_rollout: bool = False

    # Optimization & loss weights
    total_steps: int = 131_072_000   # 4,000 updates @ 512 x 64
    epochs: int = 1
    minibatch_size: int = 4096
    microbatch_size: int = 2048
    optimizer: str = "muon"
    lr: float = 4e-4
    lr_floor: float = 4e-5
    lr_warmup_updates: int = 50
    muon_wd: float = 0.05
    weight_decay: float = 0.0
    embed_adam: bool = True
    shop_preview_lr_mult: float = 2.0
    max_grad_norm: float = 1.0

    pick_weight: float = 1.0
    gate_weight: float = 0.5
    value_weight: float = 0.5
    aux_coef: float = 0.25

    critic_type: str = "hl_gauss"
    aux_heads: bool = True
    aux_version: int = 1
    kl_mode: str = "forward"
    combat_solver: bool = False
    decks: str = ""
    bf16: bool = True
    len_buckets: int = 4
    compile_model: bool = False
    device: str = "cuda"

    # Evaluation & checkpointing
    save_every: int = 100
    eval_every: int = 200
    eval_episodes: int = 600
    eval_seed: int = 200_000

    def teacher_prob_at(self, update: int) -> float:
        """Linearly anneals teacher rollout mixing probability from start -> end."""
        if self.teacher_rollout_anneal_updates <= 0:
            return float(self.teacher_rollout_prob_start)
        t = min(1.0, max(0.0, float(update - 1) / float(self.teacher_rollout_anneal_updates)))
        return float(
            self.teacher_rollout_prob_start
            + t * (self.teacher_rollout_prob_end - self.teacher_rollout_prob_start)
        )

    def lr_at(self, update: int, max_updates: int) -> float:
        """Linear warmup followed by cosine decay to `lr_floor`."""
        if self.lr_warmup_updates > 0 and update <= self.lr_warmup_updates:
            return float(self.lr * max(0.05, float(update) / float(self.lr_warmup_updates)))
        span = max(1, int(max_updates) - int(self.lr_warmup_updates))
        prog = min(1.0, max(0.0, float(update - self.lr_warmup_updates) / float(span)))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(self.lr_floor + (self.lr - self.lr_floor) * cos_w)


def _macro_mix_weights(
    xb: torch.Tensor,
    sc_off: int,
    *,
    macro_teacher_mix: float,
    blind_select_bu_mix: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(alpha_vec, is_blind_select, is_shop_or_pack)` from `scalars[0..9]` (`obs.rs:335`)."""
    sc = xb[:, sc_off : sc_off + 10]
    is_bs = sc[:, 0] > 0.5
    is_sp = (sc[:, 3] > 0.5) | (sc[:, 4:9].max(dim=1).values > 0.5)
    a_bs = float(macro_teacher_mix if blind_select_bu_mix < 0.0 else blind_select_bu_mix)
    a_sp = float(macro_teacher_mix)
    alpha = torch.where(
        is_bs,
        torch.full((xb.shape[0],), a_bs, device=xb.device, dtype=torch.float32),
        torch.where(
            is_sp,
            torch.full((xb.shape[0],), a_sp, device=xb.device, dtype=torch.float32),
            torch.zeros((xb.shape[0],), device=xb.device, dtype=torch.float32),
        ),
    )
    return alpha, is_bs, is_sp


def online_distill_loss(
    student_model: nn.Module,
    teacher_model: nn.Module,
    xb: torch.Tensor,
    mb_mask: torch.Tensor,
    mb_sp: torch.Tensor,
    mb_pk: torch.Tensor,
    mb_pm: torch.Tensor,
    *,
    macro_teacher_model: nn.Module | None = None,
    macro_teacher_mix: float = 0.0,
    blind_select_bu_mix: float = -1.0,
    pick_weight: float = 1.0,
    gate_weight: float = 0.5,
    value_weight: float = 0.5,
    aux_coef: float = 0.25,
    kl_mode: str = "forward",
    amp: bool = True,
    pick_fn=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes dense online teacher-student KL (`forward`/`reverse`/`js`) + RustMaskGate KL + pick NLL + HL-Gauss CE + aux loss."""
    s_raw = getattr(student_model, "_orig_mod", student_model)
    t_raw = getattr(teacher_model, "_orig_mod", teacher_model)
    pick_fn = pick_fn or s_raw.pick_cards
    use_amp = bool(amp and xb.device.type == "cuda")
    use_macro_mix = (
        macro_teacher_model is not None
        and (float(macro_teacher_mix) > 0.0 or float(blind_select_bu_mix) > 0.0)
    )

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        t_logits, t_v_pred, t_hand_h, t_glob_h, _, _ = teacher_model(xb, extra=True)
        t_ro = t_glob_h[:, 0]
        t_lp_all, _ = t_raw.action_dist(t_logits, t_ro, mb_mask)
        t_v_logits = t_raw.v_dist.forward_logits(t_ro) if t_raw.v_dist is not None else None
        t_aux = t_raw.aux.forward_all(t_ro) if t_raw.aux is not None else None
        t_mask_avail, t_gate_z, _ = t_raw._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], t_hand_h, t_glob_h)

        # Optional dual-teacher probability mixture strictly on BlindSelect / Shop / Pack (never SelectingHand / RoundEval)
        t_p_base = torch.where(mb_mask, t_lp_all.float().exp(), torch.zeros_like(t_lp_all, dtype=torch.float32))
        t_p = t_p_base
        bu_lp_full: torch.Tensor | None = None
        mac_idx: torch.Tensor | None = None
        is_bs_mask: torch.Tensor | None = None
        is_mac_mask: torch.Tensor | None = None
        if use_macro_mix:
            sc_off = t_raw.g["scalars"][0]
            alpha_v, is_bs_mask, is_sp_mask = _macro_mix_weights(
                xb,
                sc_off,
                macro_teacher_mix=macro_teacher_mix,
                blind_select_bu_mix=blind_select_bu_mix,
            )
            is_mac_mask = is_bs_mask | is_sp_mask
            mac_idx = torch.nonzero(alpha_v > 0.0, as_tuple=False).squeeze(-1)
            if mac_idx.numel() > 0:
                mt_raw = getattr(macro_teacher_model, "_orig_mod", macro_teacher_model)
                xb_m = xb.index_select(0, mac_idx)
                mb_m = mb_mask.index_select(0, mac_idx)
                mt_lg, _, _, mt_gh, _, _ = macro_teacher_model(xb_m, extra=True)
                mt_lp, _ = mt_raw.action_dist(mt_lg, mt_gh[:, 0], mb_m)
                mt_p = torch.where(mb_m, mt_lp.float().exp(), torch.zeros_like(mt_lp, dtype=torch.float32))
                a_m = alpha_v.index_select(0, mac_idx)[:, None]
                mix_m = (1.0 - a_m) * t_p_base.index_select(0, mac_idx) + a_m * mt_p
                mix_m = torch.where(mb_m, mix_m, torch.zeros_like(mix_m))
                mix_sum = mix_m.sum(dim=1, keepdim=True).clamp(min=1e-12)
                mix_m = mix_m / mix_sum
                t_p = t_p_base.clone()
                t_p.index_copy_(0, mac_idx, mix_m)
                bu_lp_full = mt_lp.float()

    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        s_logits, s_v_pred, s_hand_h, s_glob_h, s_hand_info, s_joker_h = student_model(xb, extra=True)
        s_ro = s_glob_h[:, 0]
        s_lp_all, s_ent = s_raw.action_dist(s_logits, s_ro, mb_mask)
        s_v_logits = s_raw.v_dist.forward_logits(s_ro) if s_raw.v_dist is not None else None
        s_aux = s_raw.aux.forward_all(s_ro) if s_raw.aux is not None else None

    # 1. Exact forward / reverse / JS KL between (mixed) teacher and student over legal actions
    t_lp_tgt = torch.where((t_p > 1e-12) & mb_mask, t_p.clamp(min=1e-12).log(), torch.full_like(t_p, -30.0))
    t_lp_c = t_lp_tgt.float().clamp(min=-30.0)
    s_lp_c = s_lp_all.float().clamp(min=-30.0)
    if kl_mode == "forward":
        pos = (t_p > 1e-12) & mb_mask
        kl_terms = torch.where(pos, t_p * (t_lp_c - s_lp_c), torch.zeros_like(t_p))
    else:
        s_p = torch.where(mb_mask, s_lp_all.float().exp(), torch.zeros_like(s_lp_all, dtype=torch.float32))
        rev_terms = torch.where((s_p > 1e-12) & mb_mask, s_p * (s_lp_c - t_lp_c), torch.zeros_like(s_p))
        if kl_mode == "reverse":
            kl_terms = rev_terms
        else:
            fwd_terms = torch.where((t_p > 1e-12) & mb_mask, t_p * (t_lp_c - s_lp_c), torch.zeros_like(t_p))
            kl_terms = 0.5 * (fwd_terms + rev_terms)
    loss_kl = kl_terms.sum(dim=1).mean()

    # 2. RustMaskGate soft binary KL + card-pick pointer supervision on teacher's chosen action
    if s_raw.training and hasattr(s_raw, "augment_discard_picks"):
        pk_in, pm_in = s_raw.augment_discard_picks(mb_sp, mb_pk, mb_pm)
    else:
        pk_in, pm_in = mb_pk, mb_pm

    used_rust, pm_clean = s_raw.strip_rust_mask_flag(pm_in)
    s_mask_avail, s_gate_z, _ = s_raw._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], s_hand_h, s_glob_h)
    mask_avail = s_mask_avail & t_mask_avail
    used_rust_valid = used_rust & mask_avail

    if bool(mask_avail.any().item()) and gate_weight > 0.0:
        t_gp = torch.sigmoid(t_gate_z.float())
        gate_kl_vec = t_gp * (F.logsigmoid(t_gate_z.float()) - F.logsigmoid(s_gate_z.float())) + (1.0 - t_gp) * (
            F.logsigmoid(-t_gate_z.float()) - F.logsigmoid(-s_gate_z.float())
        )
        loss_gate = (gate_kl_vec * mask_avail.float()).sum() / mask_avail.float().sum().clamp(min=1.0)
        gate_agree = float((((s_gate_z >= 0.0) == (t_gate_z >= 0.0)) & mask_avail).float().sum().item() / max(1, int(mask_avail.sum().item())))
    else:
        loss_gate = torch.zeros((), device=xb.device, dtype=torch.float32)
        gate_agree = 1.0

    active_pick = (mb_sp[:, 0] >= 0) & (mb_sp[:, 2] >= 0)
    active_ptr = active_pick & ~used_rust_valid
    hi_pk = torch.where(used_rust_valid, -1, mb_sp[:, 2])
    if bool(active_ptr.any().item()) and pick_weight > 0.0:
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            _, lp_pk, _, pick_match = pick_fn(
                s_hand_h.float(),
                s_glob_h.float(),
                mb_sp[:, 0],
                mb_sp[:, 1],
                hi_pk,
                mb_sp[:, 3],
                picks=pk_in,
                hand_info=s_hand_info,
                pmask=pm_clean,
                joker_h=s_joker_h.float(),
                return_match=True,
                set_invariant=True,
            )
        ptr_nll = (-lp_pk.float()).clamp(max=10.0)
        loss_pick = (ptr_nll * active_ptr.float()).sum() / active_ptr.float().sum().clamp(min=1.0)
        pick_acc = float((pick_match & active_ptr).float().sum().item() / max(1, int(active_ptr.sum().item())))
    else:
        loss_pick = torch.zeros((), device=xb.device, dtype=torch.float32)
        pick_acc = 1.0

    # 3. Value head distillation (soft HL-Gauss distribution KL/CE when both have v_dist, else MSE)
    if s_v_logits is not None and t_v_logits is not None:
        t_v_probs = F.softmax(t_v_logits.float(), dim=-1)
        t_v_logp = F.log_softmax(t_v_logits.float(), dim=-1)
        s_v_logp = F.log_softmax(s_v_logits.float(), dim=-1)
        loss_val = (t_v_probs * (t_v_logp - s_v_logp)).sum(dim=-1).mean()
    elif s_v_logits is not None and s_raw.v_dist is not None:
        loss_val = s_raw.v_dist.loss(s_v_logits, t_v_pred.float().detach())
    else:
        loss_val = 0.5 * F.mse_loss(s_v_pred.float(), t_v_pred.float().detach())

    # 4. Auxiliary heads distillation (soft BCE on P(win), P(beat_ante), Ante 2..8 survival + SmoothL1 on dollars_sym)
    if s_aux is not None and t_aux is not None and aux_coef > 0.0:
        t_w, t_a, t_d = t_aux[0], t_aux[1], t_aux[2]
        s_w, s_a, s_d = s_aux[0], s_aux[1], s_aux[2]
        t_pw = torch.sigmoid(t_w.float())
        t_pa = torch.sigmoid(t_a.float())
        loss_aux_w = F.binary_cross_entropy_with_logits(s_w.float(), t_pw)
        loss_aux_a = F.binary_cross_entropy_with_logits(s_a.float(), t_pa)
        loss_aux_d = F.smooth_l1_loss(s_d.float(), t_d.float())
        loss_aux = loss_aux_w + loss_aux_a + 0.25 * loss_aux_d
        t_surv = t_aux[3] if len(t_aux) > 3 else None
        s_surv = s_aux[3] if len(s_aux) > 3 else None
        if s_surv is not None and t_surv is not None:
            loss_aux = loss_aux + 0.5 * F.binary_cross_entropy_with_logits(s_surv.float(), torch.sigmoid(t_surv.float()))
    else:
        loss_aux = torch.zeros((), device=xb.device, dtype=torch.float32)

    total = (
        loss_kl
        + float(gate_weight) * loss_gate
        + float(pick_weight) * loss_pick
        + float(value_weight) * loss_val
        + float(aux_coef) * loss_aux
    )

    with torch.no_grad():
        s_top1 = s_lp_all.argmax(dim=1)
        t_top1 = t_lp_all.argmax(dim=1)
        top1_agree = float((s_top1 == t_top1).float().mean().item())
        val_mae = float((s_v_pred.float() - t_v_pred.float()).abs().mean().item())
        bu_agree = 0.0
        if bu_lp_full is not None and mac_idx is not None and mac_idx.numel() > 0:
            bu_agree = float((s_top1.index_select(0, mac_idx) == bu_lp_full.argmax(dim=1)).float().mean().item())
        skip_id = s_raw.actions.index("SKIP_BLIND")
        bs_skip_mask = mb_mask[:, skip_id]
        if is_bs_mask is not None:
            bs_skip_mask = bs_skip_mask & is_bs_mask
        skip_p_mean = (
            float(s_lp_all[bs_skip_mask, skip_id].float().exp().mean().item())
            if bool(bs_skip_mask.any().item())
            else 0.0
        )

    metrics = {
        "loss": float(total.detach().item()),
        "policy_kl": float(loss_kl.detach().item()),
        "gate_kl": float(loss_gate.detach().item()),
        "pick_nll": float(loss_pick.detach().item()),
        "val_kl": float(loss_val.detach().item()),
        "aux_loss": float(loss_aux.detach().item()),
        "top1_agree": top1_agree,
        "bu_agree": bu_agree,
        "skip_p": skip_p_mean,
        "gate_agree": gate_agree,
        "pick_acc": pick_acc,
        "val_mae": val_mae,
        "ent": float(s_ent.float().mean().item()),
    }
    return total, metrics


def _write_summary(
    path: Path,
    cfg: OnlineDistillConfig,
    *,
    update: int,
    max_updates: int,
    total_steps: int,
    last_row: dict[str, Any],
    best_eval_win: float,
    best_eval_ante: float,
    best_path: Path,
) -> None:
    lines = [
        f"# Online DAgger Distillation Summary — `{cfg.name}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Teacher | `{cfg.teacher_weights}` (`{cfg.teacher_preset}`) |",
        f"| Macro Teacher | `{cfg.macro_teacher_weights or 'none'}` (mix={cfg.macro_teacher_mix:.2f}, bs_mix={cfg.blind_select_bu_mix:.2f}) |",
        f"| Student Preset | `{cfg.student_preset}` (multi_glob={cfg.multi_glob_tokens}) |",
        f"| Update | {update}/{max_updates} |",
        f"| Total Env Steps | {total_steps:,} |",
        f"| Best Eval Greedy WR | {best_eval_win:.2%} (ante={best_eval_ante:.2f}) |",
        f"| Policy KL | {last_row.get('policy_kl', float('nan')):.4f} |",
        f"| Top-1 Agreement (RL / BU) | {last_row.get('top1_agree', float('nan')):.2%} / {last_row.get('bu_agree', float('nan')):.2%} |",
        f"| BlindSelect SKIP Prob | {last_row.get('skip_p', float('nan')):.3%} |",
        f"| Pick Accuracy | {last_row.get('pick_acc', float('nan')):.2%} |",
        f"| Value MAE | {last_row.get('val_mae', float('nan')):.4f} |",
        f"| Teacher Rollout Prob | {last_row.get('teacher_prob', float('nan')):.2%} |",
        f"| Throughput | {last_row.get('sps', 0.0):,.0f} steps/s |",
        f"| Best Checkpoint | {best_path} |",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_online_distill(cfg: OnlineDistillConfig) -> dict[str, Any]:
    """Runs streaming DAgger online teacher-student distillation."""
    if not cfg.teacher_weights:
        raise ValueError("--teacher-weights is required for online_distill.py")
    device = torch.device(cfg.device)
    amp = bool(cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(int(cfg.seed) + 77_123)

    base_root = Path(cfg.run_root) if cfg.run_root else TRAINING_DIR
    weights_dir = base_root / "weights" / f"distill_{cfg.name}"
    metrics_dir = base_root / "metrics" / f"distill_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "ckpt.pt"
    best_path = weights_dir / "best.pt"

    resumed_payload: dict[str, Any] | None = None
    student_init = cfg.student_weights or None
    if cfg.resume and ckpt_path.exists():
        resumed_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        student_init = str(ckpt_path)

    groups, obs_size = obs_layout()
    obs_dim = obs_size + len(SEL_FEATURES)
    n_actions = len(ACTIONS)

    # Frozen teacher(s): index 0 is default `--teacher-weights`, optional `--teacher-map` per-deck overrides
    teacher_net = build_policy(
        groups,
        device,
        preset=cfg.teacher_preset,
        critic_type=cfg.critic_type,
        aux_heads=cfg.aux_heads,
        aux_version=cfg.aux_version,
        weights=cfg.teacher_weights,
        len_buckets=cfg.len_buckets,
        compile_model=cfg.compile_model,
    )
    teacher_net.model.eval()
    teacher_net.model.requires_grad_(False)
    teachers: list[Any] = [teacher_net]
    path_to_tid: dict[str, int] = {str(Path(cfg.teacher_weights).resolve()): 0}
    deck_to_tid: dict[str, int] = {}
    if cfg.teacher_map:
        for entry in str(cfg.teacher_map).split(","):
            entry = entry.strip()
            if not entry or ":" not in entry:
                continue
            dk_s, p_s = entry.split(":", 1)
            dk_s, p_s = dk_s.strip(), p_s.strip()
            r_p = str(Path(p_s).resolve())
            if r_p not in path_to_tid:
                tn = build_policy(
                    groups,
                    device,
                    preset=cfg.teacher_preset,
                    critic_type=cfg.critic_type,
                    aux_heads=cfg.aux_heads,
                    aux_version=cfg.aux_version,
                    weights=p_s,
                    len_buckets=cfg.len_buckets,
                    compile_model=cfg.compile_model,
                )
                tn.model.eval()
                tn.model.requires_grad_(False)
                path_to_tid[r_p] = len(teachers)
                teachers.append(tn)
            deck_to_tid[dk_s] = path_to_tid[r_p]

    # Optional frozen Macro teacher (e.g. clean CASH_OUT-fixed bc_bu_macro_v2/best.pt)
    macro_teacher_net = None
    if str(cfg.macro_teacher_weights).strip() and (float(cfg.macro_teacher_mix) > 0.0 or float(cfg.blind_select_bu_mix) > 0.0):
        macro_teacher_net = build_policy(
            groups,
            device,
            weights=cfg.macro_teacher_weights,
            len_buckets=cfg.len_buckets,
            compile_model=cfg.compile_model,
        )
        macro_teacher_net.model.eval()
        macro_teacher_net.model.requires_grad_(False)
        print(
            f"[Distill:{cfg.name}] Macro teacher loaded: {cfg.macro_teacher_weights} "
            f"(shop_pack_mix={cfg.macro_teacher_mix:.2f}, blind_select_mix="
            f"{cfg.macro_teacher_mix if cfg.blind_select_bu_mix < 0.0 else cfg.blind_select_bu_mix:.2f})",
            flush=True,
        )

    # Trainable student (`d512 x 12`, optional `--multi-glob-tokens` 4-token split global stem)
    student_net = build_policy(
        groups,
        device,
        preset=cfg.student_preset,
        critic_type=cfg.critic_type,
        aux_heads=cfg.aux_heads,
        aux_version=cfg.aux_version,
        multi_glob_tokens=(True if cfg.multi_glob_tokens else None),
        deck_seal_tokens=(True if cfg.deck_seal_tokens else None),
        emb_fix=(True if cfg.emb_fix else None),
        ent_enc=(cfg.ent_enc if cfg.ent_enc != "id" else None),
        joker_filters=(True if cfg.joker_filters else None),
        joker_filter_direct=(True if cfg.joker_filter_direct else None),
        weights=student_init,
        len_buckets=cfg.len_buckets,
        compile_model=cfg.compile_model,
    )
    s_raw = getattr(student_net.model, "_orig_mod", student_net.model)
    opt, _ = build_optimizer(
        s_raw,
        optimizer=cfg.optimizer,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        muon_wd=cfg.muon_wd,
        embed_adam=cfg.embed_adam,
        fast_opt=True,
        dev=device,
        emb_params=student_net.emb_params,
        shop_preview_lr_mult=float(cfg.shop_preview_lr_mult),
    )
    pick_fn = student_net.pick_train or s_raw.pick_cards

    start_update = 0
    total_steps = 0
    best_score = -1e9
    best_eval_win = 0.0
    best_eval_ante = 0.0
    if resumed_payload is not None:
        if "opt" in resumed_payload:
            opt.load_state_dict(resumed_payload["opt"])
        st = resumed_payload.get("state", {})
        start_update = int(st.get("update", 0))
        total_steps = int(st.get("steps", 0))
        best_score = float(st.get("best_score", -1e9))
        best_eval_win = float(st.get("best_win", 0.0))
        best_eval_ante = float(st.get("best_ante", 0.0))
        print(f"[Distill:{cfg.name}] Resumed at update={start_update} steps={total_steps:,}", flush=True)
    else:
        (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    env = BalatroVecEnv(
        cfg.num_envs,
        stake=cfg.stake,
        max_steps=cfg.max_steps,
        endless_ante=cfg.endless_ante,
        reward_blind=0.0,
        reward_win=1.0,
        reward_lose=0.0,
        reorder_mask=cfg.reorder_mask,
        joker_filters=bool(cfg.joker_filters or getattr(s_raw, "joker_filters", False)),
        disable_softlocks=cfg.disable_softlocks,
        obs_hide_face_down=cfg.obs_hide_face_down,
        threads=cfg.env_threads,
        seed_start=cfg.seed + start_update * cfg.num_envs,
    )
    eval_decks = (
        tuple(d.strip() for d in str(cfg.decks).split(",") if d.strip())
        if str(cfg.decks).strip()
        else DECKS
    )
    curriculum = TaskCurriculum(
        env,
        seed=cfg.seed + start_update,
        stake=cfg.stake,
        stake_only=cfg.stake_only,
        stake_weights=cfg.stake_weights,
        emphasize_hard_decks=cfg.emphasize_hard_decks,
        decks=cfg.decks,
        start_frac=0.0,
    )

    # Pin host buffers for fast H2D transfer on CUDA
    if device.type == "cuda":
        obs_pin = torch.zeros(env._obs.shape, dtype=torch.float32, pin_memory=True)
        sel_pin = torch.zeros(env._sel.shape, dtype=torch.float32, pin_memory=True)
        mask_pin = torch.zeros(env._masks.shape, dtype=torch.uint8, pin_memory=True)
        spec_pin = torch.zeros(env._specs.shape, dtype=torch.int32, pin_memory=True)
        hctx_pin = torch.zeros(env._hctx.shape, dtype=torch.int32, pin_memory=True)
        env._obs = obs_pin.numpy()
        env._sel = sel_pin.numpy()
        env._masks = mask_pin.numpy()
        env._specs = spec_pin.numpy()
        env._hctx = hctx_pin.numpy()
    else:
        obs_pin = sel_pin = mask_pin = spec_pin = hctx_pin = None

    def _to_dev(o_dict: dict[str, np.ndarray], inf_dict: dict[str, Any]):
        if obs_pin is not None:
            raw_t = obs_pin.to(device, non_blocking=True)
            sel_t = sel_pin.to(device, non_blocking=True)
            m_t = mask_pin.to(device, non_blocking=True).bool()
            sp_t = spec_pin.to(device, non_blocking=True).long()
            hc_t = hctx_pin.to(device, non_blocking=True)
        else:
            raw_t = torch.from_numpy(env.obs_buffer).to(device)
            sel_t = torch.from_numpy(o_dict["selection"]).to(device)
            m_t = torch.from_numpy(inf_dict["action_mask"]).to(device).bool()
            sp_t = torch.from_numpy(inf_dict["sel_spec"]).to(device).long()
            hc_t = torch.from_numpy(inf_dict["hand_ctx"]).to(device)
        return torch.cat([raw_t, sel_t], dim=1), m_t, sp_t, hc_t, inf_dict["hand_ctx"]

    # Per-update on-device rollout buffers (T x N)
    T, N = int(cfg.num_steps), int(cfg.num_envs)
    batch_steps = T * N
    max_updates = max(start_update + 1, math.ceil(cfg.total_steps / batch_steps))
    buf_x = torch.empty((T, N, obs_dim), dtype=torch.float32, device=device)
    buf_mask = torch.empty((T, N, n_actions), dtype=torch.bool, device=device)
    buf_sp = torch.empty((T, N, 4), dtype=torch.long, device=device)
    buf_pk = torch.empty((T, N, 5), dtype=torch.long, device=device)
    buf_pm = torch.empty((T, N, 5), dtype=torch.int32, device=device)
    buf_tid = torch.zeros((T, N), dtype=torch.long, device=device)

    logger = MetricsLogger(
        metrics_dir,
        resume=(resumed_payload is not None),
        resume_step=total_steps if resumed_payload is not None else None,
    )

    n_params_t = sum(p.numel() for p in teacher_net.model.parameters())
    n_params_s = sum(p.numel() for p in student_net.model.parameters())
    print(
        f"[Distill:{cfg.name}] teacher={cfg.teacher_preset}({n_params_t:,}) -> student={cfg.student_preset}({n_params_s:,}) "
        f"envs={N}x{T} ({batch_steps:,}/upd) target_updates={max_updates} lr={cfg.lr:.2e}->{cfg.lr_floor:.2e} "
        f"p_teacher={cfg.teacher_rollout_prob_start:.2f}->{cfg.teacher_rollout_prob_end:.2f} "
        f"over {cfg.teacher_rollout_anneal_updates}u",
        flush=True,
    )

    seed_rng = np.random.default_rng(int(cfg.seed) + 999_983)
    curriculum.start()
    o, info = env.reset(seeds=curriculum.random_seeds(seed_rng))
    curriculum.after_reset()
    x, mask, spec_t, hctx_t, hctx_np = _to_dev(o, info)
    # Track per-env rollout owner for current episode (sticky per episode so trajectories are coherent)
    env_use_teacher = np.ones(N, dtype=bool)
    last_row: dict[str, Any] = {}

    try:
        for update in range(start_update + 1, max_updates + 1):
            t_u0 = time.perf_counter()
            p_teacher = cfg.teacher_prob_at(update)
            lr_now = cfg.lr_at(update, max_updates)
            for pg in opt.param_groups:
                mult = float(pg.get("lr_mult", 1.0))
                pg["lr"] = lr_now * mult

            # 1. Stream T x N transitions via DAgger mixed rollouts
            student_net.model.eval()
            games_done = 0
            wins_done = 0
            for t in range(T):
                buf_x[t].copy_(x)
                buf_mask[t].copy_(mask)

                # Always query routed frozen teacher(s) for pick labels (and actions for teacher-controlled envs)
                if len(teachers) == 1:
                    buf_tid[t].zero_()
                    t_a, _, _, t_pk, t_sp, t_pm = teachers[0].model.act(
                        x,
                        mask,
                        spec_t,
                        hctx_t,
                        hctx_np,
                        amp=amp,
                        pick_fn=teachers[0].pick_roll,
                        greedy=cfg.teacher_greedy_rollout,
                    )
                else:
                    tids_cur = np.array([deck_to_tid.get(curriculum.cur[i].deck, 0) for i in range(N)], dtype=np.int64)
                    tids_t = torch.from_numpy(tids_cur).to(device)
                    buf_tid[t].copy_(tids_t)
                    t_a = torch.empty(N, dtype=torch.long, device=device)
                    t_pk = torch.empty((N, 5), dtype=torch.long, device=device)
                    t_sp = torch.empty((N, 4), dtype=torch.long, device=device)
                    t_pm = torch.empty((N, 5), dtype=torch.int32, device=device)
                    for tid_u in np.unique(tids_cur):
                        tid_i = int(tid_u)
                        tn_u = teachers[tid_i]
                        sub_np = np.flatnonzero(tids_cur == tid_i)
                        sub_idx = torch.from_numpy(sub_np).to(device)
                        ta_s, _, _, tpk_s, tsp_s, tpm_s = tn_u.model.act(
                            x.index_select(0, sub_idx),
                            mask.index_select(0, sub_idx),
                            spec_t.index_select(0, sub_idx),
                            hctx_t.index_select(0, sub_idx),
                            hctx_np[sub_np],
                            amp=amp,
                            pick_fn=tn_u.pick_roll,
                            greedy=cfg.teacher_greedy_rollout,
                        )
                        t_a.index_copy_(0, sub_idx, ta_s)
                        t_pk.index_copy_(0, sub_idx, tpk_s)
                        t_sp.index_copy_(0, sub_idx, tsp_s)
                        t_pm.index_copy_(0, sub_idx, tpm_s)
                buf_sp[t].copy_(t_sp)
                buf_pk[t].copy_(t_pk)
                buf_pm[t].copy_(t_pm)

                if env_use_teacher.all():
                    exec_a, exec_pk = t_a, t_pk
                elif not env_use_teacher.any():
                    s_a, _, _, s_pk, _, _ = student_net.model.act(
                        x,
                        mask,
                        spec_t,
                        hctx_t,
                        hctx_np,
                        amp=amp,
                        pick_fn=student_net.pick_roll,
                        greedy=False,
                    )
                    exec_a, exec_pk = s_a, s_pk
                else:
                    s_a, _, _, s_pk, _, _ = student_net.model.act(
                        x,
                        mask,
                        spec_t,
                        hctx_t,
                        hctx_np,
                        amp=amp,
                        pick_fn=student_net.pick_roll,
                        greedy=False,
                    )
                    use_t_dev = torch.from_numpy(env_use_teacher).to(device)
                    exec_a = torch.where(use_t_dev, t_a, s_a)
                    exec_pk = torch.where(use_t_dev[:, None], t_pk, s_pk)

                apk = torch.cat([exec_a[:, None], exec_pk], dim=1).cpu().numpy()
                a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
                pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
                if cfg.combat_solver:
                    env.apply_combat_solver(a_np, pk_np, None, full_combat=False)

                rseeds = curriculum.random_seeds(seed_rng)
                o, _, term, trunc, info = env.step(a_np, pk_np, reset_seeds=rseeds)
                done = term | trunc
                for i in np.flatnonzero(done):
                    won_i = bool(info["won"][i])
                    curriculum.game_over(int(i), won_i, int(info["ante"][i]))
                    games_done += 1
                    wins_done += 1 if won_i else 0
                    env_use_teacher[int(i)] = bool(rng.random() < p_teacher)

                x, mask, spec_t, hctx_t, hctx_np = _to_dev(o, info)

            # 2. Supervised gradient updates on freshly collected batch
            student_net.model.train()
            flat_x = buf_x.reshape(batch_steps, obs_dim)
            flat_mask = buf_mask.reshape(batch_steps, n_actions)
            flat_sp = buf_sp.reshape(batch_steps, 4)
            flat_pk = buf_pk.reshape(batch_steps, 5)
            flat_pm = buf_pm.reshape(batch_steps, 5)
            flat_tid = buf_tid.reshape(batch_steps)

            mb_size = max(1, min(int(cfg.minibatch_size), batch_steps))
            ub_size = max(1, min(int(cfg.microbatch_size), mb_size))
            accum: dict[str, list[float]] = {}
            for _ep in range(max(1, int(cfg.epochs))):
                perm = torch.randperm(batch_steps, device=device)
                for m0 in range(0, batch_steps, mb_size):
                    mb_idx = perm[m0 : m0 + mb_size]
                    if mb_idx.numel() == 0:
                        continue
                    opt.zero_grad(set_to_none=True)
                    mb_n = int(mb_idx.numel())
                    step_m: dict[str, float] = {}
                    for u0 in range(0, mb_n, ub_size):
                        u_idx = mb_idx[u0 : u0 + ub_size]
                        if len(teachers) == 1:
                            scale = float(u_idx.numel()) / float(mb_n)
                            loss_u, m_u = online_distill_loss(
                                student_net.model,
                                teachers[0].model,
                                flat_x.index_select(0, u_idx),
                                flat_mask.index_select(0, u_idx),
                                flat_sp.index_select(0, u_idx),
                                flat_pk.index_select(0, u_idx),
                                flat_pm.index_select(0, u_idx),
                                macro_teacher_model=(macro_teacher_net.model if macro_teacher_net is not None else None),
                                macro_teacher_mix=cfg.macro_teacher_mix,
                                blind_select_bu_mix=cfg.blind_select_bu_mix,
                                pick_weight=cfg.pick_weight,
                                gate_weight=cfg.gate_weight,
                                value_weight=cfg.value_weight,
                                aux_coef=cfg.aux_coef,
                                kl_mode=cfg.kl_mode,
                                amp=amp,
                                pick_fn=pick_fn,
                            )
                            (loss_u * scale).backward()
                            for mk, mv in m_u.items():
                                step_m[mk] = step_m.get(mk, 0.0) + mv * scale
                        else:
                            u_tids = flat_tid.index_select(0, u_idx)
                            for tid_t in torch.unique(u_tids):
                                tid_i = int(tid_t.item())
                                sub_idx = u_idx[u_tids == tid_i]
                                if sub_idx.numel() == 0:
                                    continue
                                scale = float(sub_idx.numel()) / float(mb_n)
                                loss_u, m_u = online_distill_loss(
                                    student_net.model,
                                    teachers[tid_i].model,
                                    flat_x.index_select(0, sub_idx),
                                    flat_mask.index_select(0, sub_idx),
                                    flat_sp.index_select(0, sub_idx),
                                    flat_pk.index_select(0, sub_idx),
                                    flat_pm.index_select(0, sub_idx),
                                    macro_teacher_model=(macro_teacher_net.model if macro_teacher_net is not None else None),
                                    macro_teacher_mix=cfg.macro_teacher_mix,
                                    blind_select_bu_mix=cfg.blind_select_bu_mix,
                                    pick_weight=cfg.pick_weight,
                                    gate_weight=cfg.gate_weight,
                                    value_weight=cfg.value_weight,
                                    aux_coef=cfg.aux_coef,
                                    kl_mode=cfg.kl_mode,
                                    amp=amp,
                                    pick_fn=pick_fn,
                                )
                                (loss_u * scale).backward()
                                for mk, mv in m_u.items():
                                    step_m[mk] = step_m.get(mk, 0.0) + mv * scale
                    nn.utils.clip_grad_norm_(student_net.model.parameters(), cfg.max_grad_norm)
                    opt.step()
                    for mk, mv in step_m.items():
                        accum.setdefault(mk, []).append(mv)

            total_steps += batch_steps
            dt = max(1e-6, time.perf_counter() - t_u0)
            sps = float(batch_steps) / dt
            row: dict[str, Any] = {
                "update": update,
                "steps": total_steps,
                "lr": lr_now,
                "teacher_prob": p_teacher,
                "teacher_env_frac": float(env_use_teacher.mean()),
                "sps": sps,
                "games": float(games_done),
                "rollout_win": float(wins_done / games_done) if games_done > 0 else float("nan"),
                **{k: float(np.mean(v)) for k, v in accum.items()},
            }

            # 3. Periodic fixed-seed Gold Stake greedy evaluation
            should_save_best = False
            if cfg.eval_episodes > 0 and cfg.eval_every > 0 and (update % cfg.eval_every == 0 or update == max_updates):
                ev_res = evaluate_policy(
                    student_net,
                    device,
                    episodes=cfg.eval_episodes,
                    stake=cfg.stake,
                    decks=eval_decks,
                    threads=cfg.env_threads,
                    seed=cfg.eval_seed,
                    amp=amp,
                    reorder_mask=cfg.reorder_mask,
                    joker_filters=cfg.joker_filters,
                    combat_solver=cfg.combat_solver,
                    include_sampled=False,
                )
                row["eval_greedy_win"] = float(ev_res["greedy_win"])
                row["eval_greedy_ante"] = float(ev_res["greedy_ante"])
                (metrics_dir / "eval_decks.json").write_text(json.dumps(ev_res, indent=2), encoding="utf-8")
                score = row["eval_greedy_win"] * 100.0 + row["eval_greedy_ante"] * 0.1
                if score >= best_score or not best_path.exists():
                    best_score = score
                    best_eval_win = row["eval_greedy_win"]
                    best_eval_ante = row["eval_greedy_ante"]
                    should_save_best = True
            elif not best_path.exists() and update == max_updates:
                should_save_best = True

            logger.log(row)
            last_row = row

            state_blob = {
                "update": update,
                "steps": total_steps,
                "best_score": best_score,
                "best_win": best_eval_win,
                "best_ante": best_eval_ante,
            }
            if should_save_best:
                save_checkpoint(
                    best_path,
                    s_raw,
                    student_net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"distill_metrics": row, "pwin_mode": True},
                )
            if update % cfg.save_every == 0 or update == max_updates:
                save_checkpoint(
                    ckpt_path,
                    s_raw,
                    student_net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"distill_metrics": row, "pwin_mode": True},
                )
                save_checkpoint(
                    weights_dir / "last.pt",
                    s_raw,
                    student_net.config,
                    state=state_blob,
                    extra={"distill_metrics": row, "pwin_mode": True},
                )
                _write_summary(
                    metrics_dir / "summary.md",
                    cfg,
                    update=update,
                    max_updates=max_updates,
                    total_steps=total_steps,
                    last_row=row,
                    best_eval_win=best_eval_win,
                    best_eval_ante=best_eval_ante,
                    best_path=best_path,
                )

            if update == start_update + 1 or update % 10 == 0 or update == max_updates or "eval_greedy_win" in row:
                ev_s = (
                    f" eval={row['eval_greedy_win']:.2%}(A{row['eval_greedy_ante']:.2f})"
                    if "eval_greedy_win" in row
                    else ""
                )
                bu_s = f" bu={row.get('bu_agree', 0.0):.1%} skp={row.get('skip_p', 0.0):.2%}" if macro_teacher_net is not None else ""
                print(
                    f"[Distill:{cfg.name}] u={update:4d}/{max_updates} steps={total_steps:10,d} "
                    f"loss={row['loss']:.3f} kl={row['policy_kl']:.3f} top1={row['top1_agree']:.1%}{bu_s} "
                    f"pk={row['pick_acc']:.1%} vmae={row['val_mae']:.3f} p_t={p_teacher:.2f} "
                    f"lr={lr_now:.2e} {sps:6.0f}sps{ev_s}",
                    flush=True,
                )
    finally:
        env.close()

    return {
        "name": cfg.name,
        "weights_dir": str(weights_dir),
        "metrics_dir": str(metrics_dir),
        "best_path": str(best_path),
        "best_eval_win": best_eval_win,
        "best_eval_ante": best_eval_ante,
        "last_row": last_row,
    }


def parse_args(argv: list[str] | None = None) -> OnlineDistillConfig:
    p = argparse.ArgumentParser(description="Online DAgger teacher-student distillation.")
    p.add_argument("--name", required=True)
    p.add_argument("--teacher-weights", required=True, help="Default frozen teacher checkpoint `.pt`.")
    p.add_argument("--teacher-map", default="", help="Optional comma-separated deck:ckpt overrides (e.g. b_black:path/best.pt).")
    p.add_argument("--macro-teacher-weights", default="", help="Optional frozen Macro teacher checkpoint `.pt` (e.g. bc_bu_macro_v2/best.pt).")
    p.add_argument("--macro-teacher-mix", type=float, default=0.0, help="Linear mix weight alpha on Shop/Pack: (1-a)*p_RL + a*p_BU.")
    p.add_argument("--blind-select-bu-mix", type=float, default=-1.0, help="Optional mix weight alpha override on BlindSelect (<0 uses --macro-teacher-mix).")
    p.add_argument("--teacher-preset", choices=tuple(PRESETS.keys()), default="run95")
    p.add_argument("--student-preset", choices=tuple(PRESETS.keys()), default="d512")
    p.add_argument("--student-weights", default="", help="Optional student warm-start `.pt`.")
    p.add_argument("--multi-glob-tokens", action="store_true", help="Train student with 4-token split global stem (prefix_tokens=7).")
    p.add_argument("--deck-seal-tokens", action="store_true", help="Add 4 summary tokens for Gold/Red/Blue/Purple deck seals (student only).")
    p.add_argument("--emb-fix", action="store_true", help="Init/rescale student nn.Embedding tables to std=0.02 (excludes zero-init embs).")
    p.add_argument("--ent-enc", choices=("id", "rolemat"), default="id", help="Student entity encoder: plain id table or declarative rolemat.")
    p.add_argument("--joker-filters", action="store_true", help="Enable zero-cost TRIGGER_JOKER_i play/discard filters.")
    p.add_argument("--joker-filter-direct", action="store_true", help="Use lse_other-centered direct per-joker logits instead of global jmove_gate.")
    p.add_argument("--run-root", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--env-threads", type=int, default=16)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--stake-only", type=int, default=8)
    p.add_argument("--stake-weights", default="")
    p.add_argument("--uniform-decks", action="store_true")
    p.add_argument("--decks", default="")
    p.add_argument("--no-reorder-mask", action="store_true")
    p.add_argument("--combat-solver", action="store_true")

    p.add_argument("--teacher-rollout-prob-start", type=float, default=1.0)
    p.add_argument("--teacher-rollout-prob-end", type=float, default=0.25)
    p.add_argument("--teacher-rollout-anneal-updates", type=int, default=2000)
    p.add_argument("--teacher-greedy-rollout", action="store_true")

    p.add_argument("--total-steps", type=int, default=131_072_000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--microbatch-size", type=int, default=2048)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--lr-floor", type=float, default=4e-5)
    p.add_argument("--lr-warmup-updates", type=int, default=50)
    p.add_argument("--muon-wd", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--shop-preview-lr-mult", type=float, default=2.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    p.add_argument("--pick-weight", type=float, default=1.0)
    p.add_argument("--gate-weight", type=float, default=0.5)
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--aux-coef", type=float, default=0.25)

    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-episodes", type=int, default=600)
    p.add_argument("--eval-seed", type=int, default=200_000)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--critic-type", choices=("scalar", "hl_gauss", "hl_gauss_pwin"), default="hl_gauss")
    p.add_argument("--aux-version", type=int, default=1)
    p.add_argument("--kl-mode", choices=("forward", "reverse", "js"), default="forward")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    return OnlineDistillConfig(
        name=ns.name,
        teacher_weights=ns.teacher_weights,
        teacher_map=ns.teacher_map,
        macro_teacher_weights=ns.macro_teacher_weights,
        macro_teacher_mix=float(ns.macro_teacher_mix),
        blind_select_bu_mix=float(ns.blind_select_bu_mix),
        teacher_preset=ns.teacher_preset,
        student_preset=ns.student_preset,
        student_weights=ns.student_weights,
        multi_glob_tokens=bool(ns.multi_glob_tokens),
        deck_seal_tokens=bool(ns.deck_seal_tokens),
        emb_fix=bool(ns.emb_fix),
        ent_enc=str(ns.ent_enc),
        joker_filters=bool(ns.joker_filters),
        joker_filter_direct=bool(ns.joker_filter_direct and ns.joker_filters),
        run_root=ns.run_root,
        resume=ns.resume,
        seed=ns.seed,
        num_envs=ns.num_envs,
        num_steps=ns.num_steps,
        env_threads=ns.env_threads,
        stake=ns.stake,
        stake_only=ns.stake_only,
        stake_weights=parse_stake_weights(ns.stake_weights) if ns.stake_weights else DEFAULT_STAKE_WEIGHTS,
        emphasize_hard_decks=not ns.uniform_decks,
        reorder_mask=not ns.no_reorder_mask,
        teacher_rollout_prob_start=ns.teacher_rollout_prob_start,
        teacher_rollout_prob_end=ns.teacher_rollout_prob_end,
        teacher_rollout_anneal_updates=ns.teacher_rollout_anneal_updates,
        teacher_greedy_rollout=ns.teacher_greedy_rollout,
        total_steps=ns.total_steps,
        epochs=ns.epochs,
        minibatch_size=ns.minibatch_size,
        microbatch_size=ns.microbatch_size,
        optimizer=ns.optimizer,
        lr=ns.lr,
        lr_floor=ns.lr_floor,
        lr_warmup_updates=ns.lr_warmup_updates,
        muon_wd=ns.muon_wd,
        weight_decay=ns.weight_decay,
        shop_preview_lr_mult=ns.shop_preview_lr_mult,
        max_grad_norm=ns.max_grad_norm,
        pick_weight=ns.pick_weight,
        gate_weight=ns.gate_weight,
        value_weight=ns.value_weight,
        aux_coef=ns.aux_coef,
        save_every=ns.save_every,
        eval_every=ns.eval_every,
        eval_episodes=ns.eval_episodes,
        eval_seed=ns.eval_seed,
        critic_type=ns.critic_type,
        aux_version=ns.aux_version,
        kl_mode=ns.kl_mode,
        combat_solver=ns.combat_solver,
        decks=ns.decks,
        bf16=not ns.no_bf16,
        len_buckets=ns.len_buckets,
        compile_model=ns.compile,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    train_online_distill(parse_args(argv))


if __name__ == "__main__":
    main()
