"""Phase 4 Expert Iteration (`ex_it.py`): Batched Gumbel Search -> Prioritized Distillation -> Interleaved P(win) PPO.

Usage:
    python -m training.reinforcement.ex_it --weights training/weights/rl_phase3_pwin/best.pt --name phase4_exit

Pipeline per cycle:
1. Generate search-guided trajectories across balanced decks via `BatchedSearchEngine`
   (Value-Bootstrapped Short-Horizon Shop Search + Round Macro-Action Gumbel MCTS),
   backfilling exact Monte Carlo outcomes (`z_win`, `z_ante`, `z_dlr`) into
   `SearchReplayDataset`.
2. Distill the policy & critic on prioritized minibatches:
      L = KL(pi_search || pi_theta) + pick_weight * pick_CE + value_weight * HL-Gauss(V, z_win) + aux_coef * L_aux
3. Interleave short on-policy pure `P(win)` PPO fine-tuning anchored to the distilled
   policy so online trajectories and search priors co-adapt smoothly.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..metrics.logger import MetricsLogger
from ..metrics.plots import plot_rl_dashboard
from ..models import hand_select as HS
from ..models.io import PRESETS, build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout
from .anchor import AnchorPolicy
from .collector import RolloutCollector
from .config import (
    DEFAULT_STAKE_WEIGHTS,
    ExItConfig,
    RLConfig,
    TRAINING_DIR,
    combo_weight_table,
    default_combo_weights,
    parse_stake_weights,
)
from .curriculum import TaskCurriculum
from .eval import evaluate_policy
from .ppo import PPOTrainer
from .replay import SearchReplayDataset
from .search import BatchedSearchEngine, detect_critic_is_pwin


def _symlog_np(x: float) -> float:
    return math.copysign(math.log1p(abs(float(x))), float(x))


def distill_batch_loss(
    model,
    batch: dict[str, torch.Tensor],
    *,
    pick_weight: float = 1.0,
    value_weight: float = 0.5,
    aux_coef: float = 0.25,
    ent_reg: float = 0.002,
    anchor: AnchorPolicy | None = None,
    anchor_kl_coef: float = 0.0,
    amp: bool = False,
    pick_fn=None,
    macro_only_actor: bool = False,
    sted_coef: float = 0.0,
    sted_margin: float = 0.04,
    critic_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes `KL(pi_search || pi_theta) + pick_CE + StED + HL-Gauss(V, z_win) + aux + anchor_KL`."""
    pick_fn = pick_fn or model.pick_cards
    xb = batch["obs"]
    mb_mask = batch["mask"]
    mb_pi = batch["pi_search"]
    mb_sp = batch["sel_spec"]
    mb_pk = batch["picks"]
    mb_pm = batch["pick_masks"]
    mb_z_win = batch["z_win"]
    mb_z_ante = batch["z_ante"]
    mb_z_dlr = batch["z_dlr"]
    mb_dlr_mask = batch["dlr_mask"]
    mb_ep_seed = batch.get("ep_seed")
    w = batch["weights"].float()
    am = batch["actor_mask"].float() if "actor_mask" in batch else torch.ones_like(w)
    if "is_full_search" in batch:
        am = am * batch["is_full_search"].float()
    if macro_only_actor:
        sc_off = model.g["scalars"][0]
        sc_x = xb[:, sc_off : sc_off + 10]
        is_mac_x = (sc_x[:, 1] < 0.5) & (sc_x[:, 9] < 0.5)
        am = am * is_mac_x.float()
    if critic_only:
        am = torch.zeros_like(w)
    w_act = w * am
    w_sum = w.sum().clamp(min=1e-6)
    w_act_sum = w_act.sum().clamp(min=1e-6)

    use_amp = bool(amp and xb.device.type == "cuda")
    use_folds = getattr(model, "critic_folds", None) is not None
    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        out = model(xb, extra=True, return_folds=True) if use_folds else model(xb, extra=True)
        logits, v_pred, hand_h, glob_h, hand_info, joker_h = out[:6]
        fold_logits = out[6] if (use_folds and len(out) > 6) else None
        ro = glob_h[:, 0]
        lp_all, ent_a = model.action_dist(logits, ro, mb_mask)
        v_logits = model.v_dist.forward_logits(ro) if model.v_dist is not None else None
        aux_preds = model.aux.forward_all(ro) if model.aux is not None else None

    # 1. Exact forward KL(pi_search || pi_theta), safely masking zero-probability actions
    pi_s = mb_pi.float().clamp(min=0.0) * mb_mask.float()
    pi_sum = pi_s.sum(dim=1, keepdim=True)
    uniform_fallback = mb_mask.float() / mb_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
    pi_s = torch.where(pi_sum > 1e-8, pi_s / pi_sum.clamp(min=1e-8), uniform_fallback)

    pos = (pi_s > 1e-12) & mb_mask
    kl_terms = torch.where(
        pos,
        pi_s * (pi_s.clamp(min=1e-12).log() - lp_all.float().clamp(min=-30.0)),
        torch.zeros_like(pi_s),
    )
    loss_kl = (kl_terms.sum(dim=1) * w_act).sum() / w_act_sum

    # 2. Conditional card-pick pointer cross-entropy + binary use_rust_mask gate BCE
    if model.training and hasattr(model, "augment_discard_picks"):
        pk_in, pm_in = model.augment_discard_picks(mb_sp, mb_pk, mb_pm)
    else:
        pk_in, pm_in = mb_pk, mb_pm

    used_rust, pm_clean = model.strip_rust_mask_flag(pm_in)
    mask_avail, gate_z, _ = model._eval_rust_mask_gate(xb, mb_sp[:, 0], mb_sp[:, 2], hand_h, glob_h)
    used_rust_valid = used_rust & mask_avail
    hi_pk = torch.where(used_rust_valid, -1, mb_sp[:, 2])

    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        _, lp_pk, ent_pk, pick_match = pick_fn(
            hand_h.float(),
            glob_h.float(),
            mb_sp[:, 0],
            mb_sp[:, 1],
            hi_pk,
            mb_sp[:, 3],
            picks=pk_in,
            hand_info=hand_info,
            pmask=pm_clean,
            joker_h=joker_h.float(),
            return_match=True,
            set_invariant=True,
        )

    active_pick = (mb_sp[:, 0] >= 0) & (mb_sp[:, 2] >= 0)
    active_ptr = active_pick & ~used_rust_valid
    gate_nll = F.binary_cross_entropy_with_logits(gate_z, used_rust_valid.float(), reduction="none")
    # Clamp per-sample pointer NLL so rare symbolic macro outliers (-40 log-prob) don't blow up trunk grads
    ptr_nll = (-lp_pk.float()).clamp(max=10.0)
    joint_pk_nll = torch.where(mask_avail, gate_nll, 0.0) + torch.where(active_ptr, ptr_nll, 0.0)
    if bool(active_pick.any().item()) and bool((am > 0.5).any().item()):
        pk_w = w_act * active_pick.float()
        loss_pick = (joint_pk_nll * pk_w).sum() / pk_w.sum().clamp(min=1e-6)
        gate_ok = torch.where(mask_avail, (gate_z >= 0.0) == used_rust_valid, torch.ones_like(active_pick))
        ptr_ok = torch.where(active_ptr, pick_match, torch.ones_like(active_pick))
        act_cnt = ((am > 0.5) & active_pick).float().sum().item()
        pick_acc = float(((gate_ok & ptr_ok) & active_pick & (am > 0.5)).float().sum().item() / max(1.0, act_cnt))
    else:
        loss_pick = torch.zeros((), device=xb.device, dtype=torch.float32)
        pick_acc = 1.0

    # 3. Value head distillation against true Monte Carlo win outcome z_win in [0, 1]
    if model.v_dist is not None and v_logits is not None:
        loss_val = model.v_dist.loss(v_logits, mb_z_win, weights=w)
    else:
        loss_val = (0.5 * ((v_pred.float() - mb_z_win.float()) ** 2) * w).sum() / w_sum
    extra_val_m: dict[str, float] = {}
    if getattr(model, "critic_folds", None) is not None and fold_logits is not None:
        sf = mb_ep_seed if mb_ep_seed is not None else torch.full((xb.shape[0],), -1, device=xb.device, dtype=torch.long)
        loss_folds, oof_brier = model.critic_folds.loss(fold_logits, mb_z_win, sf, weights=w)
        loss_val = 0.5 * (loss_val + loss_folds)
        extra_val_m["oof_brier"] = oof_brier

    # 4. Auxiliary heads (P(win), P(beat_ante), future dollars, Ante 2..8 survival)
    aux_m: dict[str, float] = {}
    if model.aux is not None and aux_preds is not None and aux_coef > 0.0:
        ret_surv = None
        cur_ante = None
        if "z_surv" in batch and "has_z_surv" in batch and bool(batch["has_z_surv"].all().item()):
            ret_surv = batch["z_surv"]
            sc_off_a = model.g["scalars"][0]
            cur_ante = torch.clamp(torch.round(xb[:, sc_off_a + 10]), 1.0, 16.0)
        loss_aux, aux_m = model.aux.loss(
            aux_preds,
            mb_z_win,
            mb_z_ante,
            mb_z_dlr,
            mb_dlr_mask,
            weights=w,
            ret_surv=ret_surv,
            cur_ante=cur_ante,
        )
    else:
        loss_aux = torch.zeros((), device=xb.device, dtype=torch.float32)

    mean_ent = (ent_a.float() * w_act).sum() / w_act_sum
    p_use = torch.sigmoid(gate_z)
    ent_gate = torch.where(
        mask_avail,
        -(p_use * F.logsigmoid(gate_z) + (1.0 - p_use) * F.logsigmoid(-gate_z)),
        0.0,
    )
    mean_ent_gate = (ent_gate * w_act).sum() / w_act_sum

    # 5. Anchor-policy KL regularizer preventing policy collapse / entropy blowup during off-policy distill
    if anchor is not None and float(anchor_kl_coef) > 0.0 and (not critic_only) and bool((w > 0.0).any().item()):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            ref_out = anchor.model(xb, extra=True)
            ref_logits, _, ref_hand_h, ref_glob_h, ref_hand_info, ref_joker_h = ref_out
            ref_lp_all, _ = anchor.model.action_dist(ref_logits, ref_glob_h, mb_mask)
        ref_p_a = torch.where(
            mb_mask,
            ref_lp_all.float().exp(),
            torch.zeros_like(ref_lp_all, dtype=torch.float32),
        )
        ref_pos_a = (ref_p_a > 1e-12) & mb_mask
        act_kl_terms = torch.where(
            ref_pos_a,
            ref_p_a * (ref_lp_all.float().clamp(min=-30.0) - lp_all.float().clamp(min=-30.0)),
            torch.zeros_like(ref_p_a),
        )
        anch_row_w = torch.where(is_mac_x, 0.15 * w, w) if macro_only_actor else w
        loss_anch = (act_kl_terms.sum(dim=1) * anch_row_w).sum() / w_sum

        if getattr(anchor.model, "rust_mask", None) is not None and bool(mask_avail.any().item()):
            with torch.no_grad():
                _, ref_gz, _ = anchor.model._eval_rust_mask_gate(
                    xb, mb_sp[:, 0], mb_sp[:, 2], ref_hand_h, ref_glob_h
                )
            ref_p = torch.sigmoid(ref_gz)
            kl_gate_vec = ref_p * (F.logsigmoid(ref_gz) - F.logsigmoid(gate_z)) + (1.0 - ref_p) * (
                F.logsigmoid(-ref_gz) - F.logsigmoid(-gate_z)
            )
            gate_w_anch = w * mask_avail.float()
            loss_anch = loss_anch + 0.5 * ((kl_gate_vec * gate_w_anch).sum() / gate_w_anch.sum().clamp(min=1e-6))

        if bool(active_ptr.any().item()):
            hi_ref = torch.where(used_rust_valid, -1, mb_sp[:, 2])
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                ref_pick_fn = anchor.pick_fn or anchor.model.pick_cards
                _, ref_lp_pk, _ = ref_pick_fn(
                    ref_hand_h.float(),
                    ref_glob_h.float(),
                    mb_sp[:, 0],
                    mb_sp[:, 1],
                    hi_ref,
                    mb_sp[:, 3],
                    picks=pk_in,
                    hand_info=ref_hand_info,
                    pmask=pm_clean,
                    joker_h=ref_joker_h.float(),
                    set_invariant=True,
                )
            delta_pk = (ref_lp_pk.float() - lp_pk.float()).clamp(-3.0, 3.0)
            kl_pk_vec = delta_pk.exp() - 1.0 - delta_pk
            pk_w_raw = (torch.where(is_mac_x, 0.15 * w, w) if macro_only_actor else w) * active_ptr.float()
            loss_anch = loss_anch + 0.5 * ((kl_pk_vec * pk_w_raw).sum() / (w * active_ptr.float()).sum().clamp(min=1e-6))
        anchor_kl_val = float(loss_anch.detach().item())
    else:
        loss_anch = torch.zeros((), device=xb.device, dtype=torch.float32)
        anchor_kl_val = 0.0

    # 6. StED pairwise preference hinge loss on decisive searched candidate Qs
    loss_sted = torch.zeros((), device=xb.device, dtype=torch.float32)
    if float(sted_coef) > 0.0 and "cand_valid" in batch and bool((am > 0.5).any().item()):
        c_act = batch["cand_actions"]
        c_q = batch["cand_qs"].float()
        c_val = batch["cand_valid"].bool()
        n_val = c_val.sum(dim=1)
        has_pair = (n_val >= 2) & (am > 0.5)
        if bool(has_pair.any().item()):
            cq_m = torch.where(c_val, c_q, -1e9)
            best_idx = cq_m.argmax(dim=1, keepdim=True)
            best_q = cq_m.gather(1, best_idx)
            best_act = c_act.gather(1, best_idx).clamp(min=0)
            lp_f = lp_all.float().clamp(min=-30.0)
            lp_best = lp_f.gather(1, best_act)
            lp_arms = lp_f.gather(1, c_act.clamp(min=0))
            q_gap = (best_q - c_q).clamp(min=0.0)
            decisive = c_val & (q_gap >= float(sted_margin)) & has_pair[:, None]
            if bool(decisive.any().item()):
                margin_tgt = (0.15 + 2.5 * q_gap).clamp(max=1.5)
                hinge = F.softplus(margin_tgt - (lp_best - lp_arms))
                pw = torch.where(decisive, q_gap * w_act[:, None], torch.zeros_like(q_gap))
                loss_sted = (hinge * pw).sum() / pw.sum().clamp(min=1e-6)

    if critic_only:
        total = float(value_weight) * loss_val + float(aux_coef) * loss_aux
    else:
        total = (
            loss_kl
            + float(pick_weight) * loss_pick
            + float(sted_coef) * loss_sted
            + float(value_weight) * loss_val
            + float(aux_coef) * loss_aux
            + float(anchor_kl_coef) * loss_anch
            - float(ent_reg) * (mean_ent + 0.5 * mean_ent_gate)
        )

    with torch.no_grad():
        pred_a = lp_all.argmax(dim=1)
        tgt_a = pi_s.argmax(dim=1)
        am_b = am > 0.5
        top1_agree = (
            float(((pred_a == tgt_a) & am_b).float().sum().item() / max(1, int(am_b.sum().item())))
            if bool(am_b.any().item())
            else 1.0
        )
        brier = float(((v_pred.float().clamp(0.0, 1.0) - mb_z_win.float()) ** 2).mean().item())

    metrics = {
        "loss": float(total.detach().item()),
        "policy_kl": float(loss_kl.detach().item()),
        "pick_ce": float(loss_pick.detach().item()),
        "sted_loss": float(loss_sted.detach().item()),
        "val_loss": float(loss_val.detach().item()),
        "anchor_kl": anchor_kl_val,
        "top1_agree": top1_agree,
        "pick_acc": pick_acc,
        "brier": brier,
        "ent": float(mean_ent.detach().item()),
        **extra_val_m,
        **aux_m,
    }
    return total, metrics


def _collect_search_games(
    engine: BatchedSearchEngine,
    replay: SearchReplayDataset,
    cfg: ExItConfig,
    rng: np.random.Generator,
    *,
    num_games: int,
    seed_base: int,
    cycle: int = 0,
    cycles: int = 0,
) -> dict[str, float]:
    """Plays `num_games` search-guided full games concurrently and inserts backfilled traces into `replay`."""
    cw = default_combo_weights(stake_weights=cfg.stake_weights, emphasize_hard_decks=cfg.emphasize_hard_decks)
    table = combo_weight_table(cw, stake_only=cfg.stake_only)
    combos = [c for c, _ in table]
    probs = np.array([w for _, w in table], dtype=np.float64)
    probs /= probs.sum()

    def sample_combo() -> tuple[str, int]:
        ci = int(rng.choice(len(combos), p=probs))
        return combos[ci]

    n_conc = min(max(1, int(cfg.concurrent_games)), max(1, int(num_games)))
    envs: list[BalatroEnv] = []
    infos: list[dict[str, Any]] = []
    game_ids: list[int] = []
    dec_ids: list[int] = []
    trajs: list[list[dict[str, Any]]] = [[] for _ in range(n_conc)]
    ante_before: list[int] = [1] * n_conc
    cur_blinds: list[int] = [0] * n_conc
    dlr_hist: list[list[float]] = [[] for _ in range(n_conc)]

    wins = 0
    games_done = 0
    ante_sum = 0.0
    blinds_sum = 0.0
    steps_added = 0
    override_cnt = 0
    search_cnt = 0
    next_gi = 0
    t_sp0 = time.perf_counter()
    log_step = min(64, max(16, num_games // 4))
    next_log_done = log_step if num_games >= 16 else (num_games + 1)
    sp_desc = f"[cyc {cycle}/{cycles}] selfplay" if cycle > 0 else "selfplay"
    pbar = tqdm(
        total=num_games,
        desc=sp_desc,
        unit="game",
        file=sys.stderr,
        mininterval=1.0,
        dynamic_ncols=True,
        leave=False,
    )
    last_pbar_t = t_sp0
    batch_iter = 0

    try:
        use_jf = bool(getattr(engine.model, "joker_filters", False))
        for s in range(n_conc):
            dk, st = sample_combo()
            ev = BalatroEnv(
                deck=dk,
                stake=st,
                max_steps=cfg.max_steps_per_game,
                endless_ante=8,
                reorder_mask=cfg.reorder_mask,
                joker_filters=use_jf,
                obs_hide_face_down=cfg.obs_hide_face_down,
                disable_softlocks=cfg.disable_softlocks,
            )
            _, inf = ev.reset(seed=int(seed_base) + next_gi)
            envs.append(ev)
            infos.append(inf)
            game_ids.append(int(seed_base) + next_gi)
            dec_ids.append(0)
            ante_before[s] = int(ev.status()[1])
            cur_blinds[s] = 0
            next_gi += 1

        running_slots = list(range(n_conc))
        parked_slots: list[int] = []
        pool_cap = engine.macro_vine_pool_cap()
        coalesce_target = min(max(16, n_conc // 2), 32)
        defer_macro = bool(getattr(cfg, "macro_vine_search", False))

        def _step_slot(s: int, sres) -> bool:
            nonlocal games_done, wins, ante_sum, blinds_sum, steps_added
            nonlocal override_cnt, search_cnt, next_gi, next_log_done
            ev = envs[s]
            inf = infos[s]
            full_obs_now = ev.full_obs.copy()
            mask_now = inf["action_mask"].copy().astype(bool)
            dlr_now = float(inf.get("dollars", 0.0))

            # Record noise-free argmax(pi_improved) action & picks for clean distillation
            d_act = int(sres.distill_action) if sres.distill_action >= 0 else int(sres.action)
            d_pks = sres.distill_picks if sres.distill_picks is not None else sres.picks
            d_spec = sres.distill_sel_spec if sres.distill_sel_spec is not None else sres.sel_spec
            d_pms = sres.distill_pick_masks if sres.distill_pick_masks is not None else sres.pick_masks

            pk5 = np.full(5, -1, dtype=np.int8)
            for pj, pv in enumerate(d_pks[:5]):
                pk5[pj] = int(pv)

            dec_ids[s] += 1
            if sres.used_search:
                search_cnt += 1
                if sres.overrode_greedy:
                    override_cnt += 1

            _, _, term, trunc, ninf = ev.step((sres.action, sres.picks))
            done = bool(term or trunc)
            next_ante = int(ninf.get("ante", ante_before[s]))
            won_flag = bool(ninf.get("won", False))
            cur_blinds[s] += int(ninf.get("blinds", 0))
            ante_up = (not done and next_ante > ante_before[s]) or won_flag

            dlr_hist[s].append(_symlog_np(float(ninf.get("dollars", dlr_now))))
            trajs[s].append(
                {
                    "obs": full_obs_now,
                    "mask": mask_now,
                    "pi": sres.pi_improved,
                    "action": d_act,
                    "spec": d_spec,
                    "picks": pk5,
                    "pms": d_pms,
                    "q": sres.q_root,
                    "v": sres.v_prior,
                    "kl": sres.kl_prior,
                    "ov": sres.overrode_greedy,
                    "actor_mask": True if (not cfg.mask_solver_actor) else (not bool(sres.solver_controlled)),
                    "is_full_search": bool(getattr(sres, "is_full_search", True)),
                    "cand_actions": (
                        np.asarray(sres.cand_actions, dtype=np.int32)
                        if getattr(sres, "cand_actions", None) is not None
                        else np.full(8, -1, dtype=np.int32)
                    ),
                    "cand_qs": (
                        np.asarray(sres.cand_qs, dtype=np.float32)
                        if getattr(sres, "cand_qs", None) is not None
                        else np.zeros(8, dtype=np.float32)
                    ),
                    "cand_priors": (
                        np.asarray(sres.cand_priors, dtype=np.float32)
                        if getattr(sres, "cand_priors", None) is not None
                        else np.zeros(8, dtype=np.float32)
                    ),
                    "cand_valid": (
                        np.asarray(sres.cand_valid, dtype=bool)
                        if getattr(sres, "cand_valid", None) is not None
                        else np.zeros(8, dtype=bool)
                    ),
                    "ep_seed": int(game_ids[s]),
                    "ante_up": ante_up,
                    "ante_cleared": int(ante_before[s]) if ante_up else 0,
                }
            )
            ante_before[s] = next_ante

            if done:
                games_done += 1
                is_trunc_timeout = bool(trunc and not term and not won_flag)
                if is_trunc_timeout and trajs[s]:
                    z_outcome = float(np.clip(trajs[s][-1]["q"], 0.0, 1.0))
                else:
                    z_outcome = 1.0 if won_flag else 0.0
                wins += int(won_flag)
                ante_sum += float(next_ante)
                blinds_sum += float(cur_blinds[s])
                cur_blinds[s] = 0

                # Flush complete trajectory with backfilled outcomes into replay buffer
                tr = trajs[s]
                ep_len = len(tr)
                if ep_len > 0:
                    z_win_arr = np.full(ep_len, z_outcome, dtype=np.float32)
                    z_ante_arr = np.zeros(ep_len, dtype=np.float32)
                    cur_a = 1.0 if won_flag else (z_outcome if is_trunc_timeout else 0.0)
                    for t in range(ep_len - 1, -1, -1):
                        if tr[t]["ante_up"]:
                            cur_a = 1.0
                        elif t == ep_len - 1 and not won_flag and not is_trunc_timeout:
                            cur_a = 0.0
                        z_ante_arr[t] = cur_a

                    max_ante_cl = max([0] + [int(x.get("ante_cleared", 0)) for x in tr])
                    if won_flag:
                        max_ante_cl = max(max_ante_cl, 8)
                    z_surv_row = np.array(
                        [1.0 if (won_flag or max_ante_cl >= (k_s + 1)) else 0.0 for k_s in range(7)],
                        dtype=np.float32,
                    )
                    z_surv_arr = np.broadcast_to(z_surv_row, (ep_len, 7)).copy()

                    # 8-step ahead dollar target matching RolloutBuffer
                    dh = dlr_hist[s]
                    z_dlr_arr = np.array(
                        [dh[min(ep_len - 1, t + 8)] for t in range(ep_len)],
                        dtype=np.float32,
                    )
                    dlr_mask_arr = np.ones(ep_len, dtype=np.float32)

                    obs_b = np.stack([x["obs"] for x in tr], axis=0)
                    mask_b = np.stack([x["mask"] for x in tr], axis=0)
                    pi_b = np.stack([x["pi"] for x in tr], axis=0)
                    act_b = np.array([x["action"] for x in tr], dtype=np.int32)
                    spec_b = np.stack([x["spec"] for x in tr], axis=0)
                    pk_b = np.stack([x["picks"] for x in tr], axis=0)
                    pm_b = np.stack([x["pms"] for x in tr], axis=0)
                    q_b = np.array([x["q"] for x in tr], dtype=np.float32)
                    v_b = np.array([x["v"] for x in tr], dtype=np.float32)
                    kl_b = np.array([x["kl"] for x in tr], dtype=np.float32)
                    ov_b = np.array([x["ov"] for x in tr], dtype=bool)
                    am_b = np.array([x["actor_mask"] for x in tr], dtype=bool)
                    ifs_b = np.array([x["is_full_search"] for x in tr], dtype=bool)
                    ca_b = np.stack([x["cand_actions"] for x in tr], axis=0)
                    cq_b = np.stack([x["cand_qs"] for x in tr], axis=0)
                    cp_b = np.stack([x["cand_priors"] for x in tr], axis=0)
                    cv_b = np.stack([x["cand_valid"] for x in tr], axis=0)
                    seed_b = np.array([x["ep_seed"] for x in tr], dtype=np.int64)
                    prio = replay.compute_priorities(q_b, v_b, kl_b + 0.25 * np.abs(z_win_arr - v_b), ov_b)

                    steps_added += replay.add_batch(
                        obs=obs_b,
                        mask=mask_b,
                        pi_search=pi_b,
                        action=act_b,
                        sel_spec=spec_b,
                        picks=pk_b,
                        pick_masks=pm_b,
                        z_win=z_win_arr,
                        z_ante=z_ante_arr,
                        z_dlr=z_dlr_arr,
                        dlr_mask=dlr_mask_arr,
                        z_surv=z_surv_arr,
                        q_search=q_b,
                        v_prior=v_b,
                        overrode=ov_b,
                        priorities=prio,
                        actor_mask=am_b,
                        ep_seed=seed_b,
                        is_full_search=ifs_b,
                        cand_actions=ca_b,
                        cand_qs=cq_b,
                        cand_priors=cp_b,
                        cand_valid=cv_b,
                    )

                trajs[s].clear()
                dlr_hist[s].clear()

                if games_done >= next_log_done and games_done < num_games:
                    dt_sp = time.perf_counter() - t_sp0
                    rate_gpm = games_done / max(1e-6, dt_sp / 60.0)
                    tqdm.write(
                        f"[ExIt:{cfg.name}] selfplay games={games_done}/{num_games} "
                        f"search_win={wins / games_done:.1%} ov={override_cnt / max(1, search_cnt):.1%} "
                        f"rate={rate_gpm:.1f} games/min ({dt_sp:.1f}s)"
                    )
                    while next_log_done <= games_done:
                        next_log_done += log_step

                if next_gi < num_games:
                    ndk, nst = sample_combo()
                    ev.set_deck(ndk, nst)
                    _, ninf2 = ev.reset(seed=int(seed_base) + next_gi)
                    infos[s] = ninf2
                    game_ids[s] = int(seed_base) + next_gi
                    dec_ids[s] = 0
                    ante_before[s] = int(ev.status()[1])
                    next_gi += 1
                    return True
                return False
            infos[s] = ninf
            return True

        while running_slots or parked_slots or engine.has_pending_macro_vine():
            prev_done = games_done
            if running_slots:
                batch_iter += 1
                sres_list = engine.search_batch(
                    [envs[s] for s in running_slots],
                    [infos[s] for s in running_slots],
                    [game_ids[s] for s in running_slots],
                    [dec_ids[s] for s in running_slots],
                    defer_macro_vine=defer_macro,
                )
                next_running: list[int] = []
                newly_parked: list[int] = []
                for s, sres in zip(running_slots, sres_list):
                    if sres.action < 0:
                        if defer_macro:
                            newly_parked.append(s)
                        else:
                            parked_slots.append(s)
                    elif _step_slot(s, sres):
                        next_running.append(s)
                running_slots = next_running
                if newly_parked:
                    imm = engine.submit_macro_vine_batch(
                        newly_parked,
                        [envs[s] for s in newly_parked],
                        [infos[s] for s in newly_parked],
                        [game_ids[s] for s in newly_parked],
                        [dec_ids[s] for s in newly_parked],
                    )
                    for s_i, sres_i in imm:
                        if _step_slot(s_i, sres_i):
                            running_slots.append(s_i)

            if defer_macro and engine.has_pending_macro_vine() and (not running_slots or engine.macro_vine_load() >= pool_cap):
                n_pump = 32 if not running_slots else 16
                for s_i, sres_i in engine.step_macro_vine_pool(max_steps=n_pump):
                    if _step_slot(s_i, sres_i):
                        running_slots.append(s_i)
            elif parked_slots and (len(parked_slots) >= coalesce_target or not running_slots):
                batch_iter += 1
                p_res = engine.search_batch(
                    [envs[s] for s in parked_slots],
                    [infos[s] for s in parked_slots],
                    [game_ids[s] for s in parked_slots],
                    [dec_ids[s] for s in parked_slots],
                    defer_macro_vine=False,
                )
                for s, sres in zip(parked_slots, p_res):
                    if _step_slot(s, sres):
                        running_slots.append(s)
                parked_slots = []

            batch_done = games_done - prev_done
            if batch_done:
                pbar.update(batch_done)
            now_t = time.perf_counter()
            if (now_t - last_pbar_t) >= 1.0:
                last_pbar_t = now_t
                win_s = f"{wins / games_done:.1%}" if games_done else "--"
                ov_s = f"{override_cnt / max(1, search_cnt):.1%}" if search_cnt else "--"
                pbar.set_postfix_str(
                    f"step={batch_iter} act={len(running_slots) + len(parked_slots)} mv={len(engine._mv_jobs)} win={win_s} ov={ov_s}",
                    refresh=True,
                )
    finally:
        pbar.close()
        for ev in envs:
            ev.close()

    g = max(1, games_done)
    return {
        "search_win": wins / g,
        "search_ante": ante_sum / g,
        "search_blinds": blinds_sum / g,
        "steps_added": float(steps_added),
        "search_decisions": float(search_cnt),
        "override_rate": override_cnt / max(1, search_cnt),
    }


def _interleaved_ppo_tune(
    net,
    device: torch.device,
    cfg: ExItConfig,
    *,
    cycle: int,
    metrics_dir: Path,
) -> dict[str, float]:
    """Runs short on-policy pure-P(win) PPO fine-tuning anchored to current distilled policy."""
    if cfg.ppo_updates_per_cycle <= 0:
        return {}

    ppo_cfg = RLConfig(
        name=f"{cfg.name}_ppo",
        preset=cfg.preset,
        seed=int(cfg.seed) + cycle * 10_000,
        start_frac=0.0,
        start_frac_end=0.0,
        num_envs=cfg.ppo_num_envs,
        num_steps=cfg.ppo_num_steps,
        env_threads=cfg.env_threads,
        max_steps=3000,
        endless_ante=8,
        stake=cfg.stake,
        stake_only=cfg.stake_only,
        stake_weights=cfg.stake_weights,
        emphasize_hard_decks=cfg.emphasize_hard_decks,
        reward_blind=0.0,
        reward_win=1.0,
        reward_lose=0.0,
        reward_lose_partial=False,
        win_log=False,
        pwin_mode=True,
        reorder_mask=cfg.reorder_mask,
        disable_softlocks=cfg.disable_softlocks,
        obs_hide_face_down=cfg.obs_hide_face_down,
        optimizer=cfg.optimizer,
        lr=cfg.ppo_lr,
        lr_floor=cfg.ppo_lr,
        muon_wd=cfg.muon_wd,
        weight_decay=cfg.weight_decay,
        embed_adam=cfg.embed_adam,
        gamma=1.0,
        gae_lambda=cfg.ppo_gae_lambda,
        minibatch_size=cfg.ppo_minibatch_size,
        microbatch_size=cfg.ppo_microbatch_size,
        muon_max_grad_norm=float(cfg.muon_max_grad_norm),
        adam_max_grad_norm=float(cfg.adam_max_grad_norm),
        critic_type=str(cfg.critic_type if cfg.critic_type is not None else net.config.get("critic_type", "hl_gauss")),
        critic_folds=int(cfg.critic_folds if cfg.critic_folds is not None else net.config.get("critic_folds", 0)),
        aux_heads=cfg.aux_heads,
        aux_version=int(cfg.aux_version if cfg.aux_version is not None else net.config.get("aux_version", 1)),
        aux_coef=cfg.aux_coef,
        combat_solver=bool(cfg.combat_solver or cfg.full_combat),
        full_combat=bool(cfg.full_combat),
        dynamic_combat_weights=bool(cfg.dynamic_combat_weights),
        v_mc_blend=float(cfg.v_mc_blend),
        mask_solver_actor=bool(cfg.mask_solver_actor),
        anchor_kl_coef=cfg.ppo_anchor_kl,
        anchor_kl_end=cfg.ppo_anchor_kl,
        anchor_kl_anneal_updates=0,
        share_ctl=cfg.share_ctl,
        kl_start=0,
        bf16=cfg.bf16,
        len_buckets=cfg.len_buckets,
        device=cfg.device,
    )

    groups, obs_size = obs_layout()
    anchor = AnchorPolicy.from_model(net.model) if cfg.ppo_anchor_kl > 0.0 else None
    trainer = PPOTrainer(ppo_cfg, net, device, anchor=anchor)
    trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=bool(cfg.bf16 and device.type == "cuda"))

    env = BalatroVecEnv(
        ppo_cfg.num_envs,
        stake=ppo_cfg.stake,
        max_steps=ppo_cfg.max_steps,
        endless_ante=8,
        reward_blind=0.0,
        reward_win=1.0,
        reward_win_log=False,
        reward_lose=0.0,
        reward_lose_partial=False,
        reorder_mask=ppo_cfg.reorder_mask,
        joker_filters=bool(getattr(net.model, "joker_filters", False)),
        disable_softlocks=ppo_cfg.disable_softlocks,
        obs_hide_face_down=ppo_cfg.obs_hide_face_down,
        threads=ppo_cfg.env_threads,
        seed_start=ppo_cfg.seed,
    )
    curriculum = TaskCurriculum(
        env,
        seed=ppo_cfg.seed,
        stake=ppo_cfg.stake,
        stake_only=ppo_cfg.stake_only,
        stake_weights=ppo_cfg.stake_weights,
        emphasize_hard_decks=ppo_cfg.emphasize_hard_decks,
        start_frac=0.0,
    )
    from .combat_weights import CombatWeightsEstimator

    ppo_w_est = (
        CombatWeightsEstimator(
            net.model,
            device,
            ppo_cfg.num_envs,
            critic_is_pwin=True,
            amp=bool(cfg.bf16 and device.type == "cuda"),
        )
        if (ppo_cfg.combat_solver and ppo_cfg.dynamic_combat_weights)
        else None
    )
    collector = RolloutCollector(
        env,
        net,
        device,
        curriculum,
        amp=bool(cfg.bf16 and device.type == "cuda"),
        seed=ppo_cfg.seed,
        log_dir=metrics_dir,
        combat_solver=ppo_cfg.combat_solver,
        full_combat=ppo_cfg.full_combat,
        combat_weights_estimator=ppo_w_est,
        mask_solver_actor=ppo_cfg.mask_solver_actor,
    )

    last_m: dict[str, float] = {}
    try:
        collector.reset()
        for upd in range(1, cfg.ppo_updates_per_cycle + 1):
            trainer.begin_update(upd - 1, (upd - 1) * cfg.ppo_num_envs * cfg.ppo_num_steps)
            collector.collect(trainer.buffer, cfg.ppo_num_steps, upd)  # type: ignore[arg-type]
            last_m = trainer.update(collector.last_x, upd)
    finally:
        env.close()

    cur = curriculum.rolling_stats()
    return {
        "ppo_win_fresh": float(cur["win_fresh"]) if math.isfinite(cur["win_fresh"]) else float("nan"),
        "ppo_win_gold": float(cur["win_fresh_gold"]) if math.isfinite(cur["win_fresh_gold"]) else float("nan"),
        "ppo_ev": float(last_m.get("explained_var", float("nan"))),
        "ppo_kl": float(last_m.get("kl", float("nan"))),
    }


def run_ex_it(cfg: ExItConfig) -> dict[str, Any]:
    """Executes the full Phase 4 Expert Iteration training loop."""
    device = torch.device(cfg.device)
    amp = bool(cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(int(cfg.seed) + 31_337)

    base_root = Path(cfg.run_root) if cfg.run_root else TRAINING_DIR
    weights_dir = base_root / "weights" / f"exit_{cfg.name}"
    metrics_dir = base_root / "metrics" / f"exit_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    replay_path = weights_dir / "replay.pt"
    ckpt_path = weights_dir / "ckpt.pt"

    resumed_payload: dict[str, Any] | None = None
    init_weights = cfg.weights or None
    if cfg.resume and ckpt_path.exists():
        resumed_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        init_weights = str(ckpt_path)

    groups, obs_size = obs_layout()
    teacher_net = None
    if cfg.student_preset:
        if cfg.weights and not cfg.distill_replay:
            teacher_net = build_policy(
                groups,
                device,
                preset=cfg.preset,
                critic_type=cfg.critic_type,
                aux_heads=cfg.aux_heads,
                aux_version=cfg.aux_version,
                weights=cfg.weights,
                len_buckets=cfg.len_buckets,
                compile_model=False,
            )
            teacher_net.model.eval()
            teacher_net.model.requires_grad_(False)
        student_critic = (
            cfg.critic_type
            if cfg.critic_type is not None
            else (str(teacher_net.config.get("critic_type", "hl_gauss")) if teacher_net is not None else (None if resumed_payload is not None else "hl_gauss"))
        )
        student_aux_ver = (
            cfg.aux_version
            if cfg.aux_version is not None
            else (int(teacher_net.config.get("aux_version", 1)) if teacher_net is not None else None)
        )
        net = build_policy(
            groups,
            device,
            preset=cfg.student_preset,
            critic_type=student_critic,
            aux_heads=cfg.aux_heads,
            aux_version=student_aux_ver,
            critic_folds=cfg.critic_folds,
            weights=str(ckpt_path) if resumed_payload is not None else None,
            len_buckets=cfg.len_buckets,
            compile_model=False,
        )
    else:
        build_critic = cfg.critic_type if cfg.critic_type is not None else (None if init_weights else "hl_gauss")
        lora_rank_arg = int(cfg.macro_lora_rank) if int(cfg.macro_lora_rank) > 0 else None
        net = build_policy(
            groups,
            device,
            preset=cfg.preset,
            critic_type=build_critic,
            aux_heads=cfg.aux_heads,
            aux_version=cfg.aux_version,
            critic_folds=cfg.critic_folds,
            macro_lora_rank=lora_rank_arg,
            weights=init_weights,
            len_buckets=cfg.len_buckets,
            compile_model=bool(cfg.compile_model),
        )
    combat_net = (
        build_policy(
            groups,
            device,
            weights=cfg.combat_weights,
            len_buckets=cfg.len_buckets,
            compile_model=False,
        )
        if getattr(cfg, "combat_weights", "")
        else None
    )
    if combat_net is not None:
        combat_net.model.eval()
        combat_net.model.requires_grad_(False)
    critic_fold_models: list[Any] | None = None
    if cfg.critic_fold_weights:
        fold_paths = [p.strip() for p in cfg.critic_fold_weights.split(",") if p.strip()]
        if fold_paths:
            critic_fold_models = []
            for fp in fold_paths:
                fm = build_policy(groups, device, weights=fp, len_buckets=cfg.len_buckets, compile_model=False).model
                fm.eval()
                fm.requires_grad_(False)
                critic_fold_models.append(fm)
    if getattr(cfg, "critic_weights", ""):
        from training.models.critic import load_detached_critic
        dc = load_detached_critic(cfg.critic_weights, device=device)
        net.model._detached_critic = dc
        net.model._detached_critic_blend = float(getattr(cfg, "critic_blend", 1.0))
        net.model._detached_critic_lcb_beta = float(getattr(cfg, "critic_lcb_beta", 0.5))
        print(f"[ExIt:{cfg.name}] Loaded DetachedEnsembleCritic ({dc.n_folds} folds, h={dc.hidden}, d_ctx={dc.d_ctx}, blend={float(getattr(cfg, 'critic_blend', 1.0)):.2f}) from {cfg.critic_weights}", flush=True)
    proposer_model = None
    if getattr(cfg, "proposer_weights", ""):
        proposer_model = build_policy(
            groups,
            device,
            weights=cfg.proposer_weights,
            len_buckets=cfg.len_buckets,
            compile_model=False,
        ).model
        proposer_model.eval()
        proposer_model.requires_grad_(False)
    resolved_critic_type = str(net.config.get("critic_type", getattr(net.model, "critic_type", "hl_gauss")))
    resolved_aux_ver = int(net.config.get("aux_version", 1))
    macro_lora_active = int(getattr(net.model, "macro_lora_rank", 0)) > 0
    if bool(getattr(cfg, "critic_only", False)):
        n_cr_p = 0
        for pname, param in net.model.named_parameters():
            keep_grad = pname.startswith(("v_dist.", "v.", "critic_folds.", "aux."))
            param.requires_grad_(keep_grad)
            if keep_grad:
                n_cr_p += int(param.numel())
        print(
            f"[ExIt:{cfg.name}] Critic-Only calibration mode active "
            f"(trainable={n_cr_p:,} critic+aux params; actor & trunk 100% frozen).",
            flush=True,
        )
    elif macro_lora_active:
        n_lora_p = 0
        for pname, param in net.model.named_parameters():
            keep_grad = ("_lora." in pname) or ("lora_" in pname)
            param.requires_grad_(keep_grad)
            if keep_grad:
                n_lora_p += int(param.numel())
        print(
            f"[ExIt:{cfg.name}] State-Gated MacroLoRA active (rank={net.model.macro_lora_rank}, "
            f"trainable={n_lora_p:,} params; SelectingHand/Critic 100% frozen).",
            flush=True,
        )
    opt, emb_ids = build_optimizer(
        net.model,
        optimizer=("adamw" if (macro_lora_active or bool(getattr(cfg, "critic_only", False))) else cfg.optimizer),
        lr=cfg.lr,
        weight_decay=(0.01 if (macro_lora_active or bool(getattr(cfg, "critic_only", False))) else cfg.weight_decay),
        muon_wd=cfg.muon_wd,
        embed_adam=cfg.embed_adam,
        fast_opt=True,
        dev=device,
        emb_params=net.emb_params,
        shop_preview_lr_mult=float(getattr(cfg, "shop_preview_lr_mult", 1.0)),
    )
    ema_decay = float(getattr(cfg, "ema_decay", 0.0))
    ema_state: dict[str, torch.Tensor] | None = (
        {
            k: v.detach().float().clone()
            for k, v in net.model.state_dict().items()
            if torch.is_floating_point(v)
        }
        if 0.0 < ema_decay < 1.0
        else None
    )
    pick_fn = net.pick_train or net.model.pick_cards

    replay = SearchReplayDataset(
        cfg.replay_capacity,
        obs_dim=obs_size + len(SEL_FEATURES),
        n_actions=len(ACTIONS),
        alpha=cfg.replay_alpha,
        beta=cfg.replay_beta,
    )

    start_cycle = 0
    best_score = -1e9
    best_eval_win = 0.0
    best_eval_ante = 0.0
    if resumed_payload is not None:
        if "opt" in resumed_payload:
            try:
                opt.load_state_dict(resumed_payload["opt"])
            except ValueError as exc:
                print(f"[ExIt:{cfg.name}] Warning: optimizer state mismatch on resume ({exc}); starting fresh opt.", flush=True)
        st = resumed_payload.get("state", {})
        start_cycle = int(st.get("cycle", 0))
        best_score = float(st.get("best_score", -1e9))
        best_eval_win = float(st.get("best_win", 0.0))
        best_eval_ante = float(st.get("best_ante", 0.0))
        if cfg.replay_save and replay_path.exists():
            n_loaded = replay.load(replay_path)
            n_ov = int(replay.overrode[: replay.size].sum().item())
            print(f"[ExIt:{cfg.name}] Resumed cycle={start_cycle}, replay={n_loaded:,} transitions (overrode={n_ov:,})", flush=True)
    else:
        (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        if cfg.distill_replay and Path(cfg.distill_replay).exists():
            n_loaded = replay.load(Path(cfg.distill_replay))
            n_ov = int(replay.overrode[: replay.size].sum().item())
            print(f"[ExIt:{cfg.name}] Loaded external replay {cfg.distill_replay}: {n_loaded:,} transitions (overrode={n_ov:,})", flush=True)

    # Auto-detect whether critic head is calibrated on [0, 1] P(win) vs blind rewards
    critic_is_pwin = bool(
        resumed_payload is not None
        or resolved_critic_type == "hl_gauss_pwin"
        or detect_critic_is_pwin(init_weights)
    )

    logger = MetricsLogger(metrics_dir, resume=(resumed_payload is not None), resume_step=start_cycle if resumed_payload else None)
    history: list[dict[str, Any]] = list(logger.rows)

    print(
        f"[ExIt:{cfg.name}] cycles={cfg.cycles} games/cycle={cfg.games_per_cycle} conc={cfg.concurrent_games} "
        f"macro_vine={cfg.macro_vine_search} shop_search={cfg.search_shops} (H={cfg.shop_horizon_blinds}blinds) round_search={cfg.search_rounds} "
        f"m={cfg.gumbel_m} min_w={cfg.min_worlds} c_scale={cfg.c_scale} mix={cfg.lp_prior_mix} compile={cfg.compile_model} "
        f"risk_gate={cfg.risk_gate_during_selfplay} distill={cfg.distill_steps_per_cycle}steps ov_frac={cfg.override_frac:.2f} ppo={cfg.ppo_updates_per_cycle}upd",
        flush=True,
    )

    # Cycle-0 fixed-seed baseline evaluation protects `best.pt` against overwriting with regressions
    if cfg.eval_episodes > 0 and (resumed_payload is None or best_score < -1e8 or not (weights_dir / "best.pt").exists()):
        ev0 = evaluate_policy(
            net,
            device,
            episodes=cfg.eval_episodes,
            stake=cfg.stake,
            threads=cfg.env_threads,
            seed=cfg.eval_seed,
            amp=amp,
            reorder_mask=cfg.reorder_mask,
            combat_solver=bool(cfg.combat_solver or cfg.full_combat),
            full_combat=bool(cfg.full_combat),
            combat_weights=bool(cfg.dynamic_combat_weights),
            combat_net=combat_net,
            include_sampled=False,
        )
        best_eval_win = float(ev0["greedy_win"])
        best_eval_ante = float(ev0["greedy_ante"])
        best_score = best_eval_win * 100.0 + best_eval_ante * 0.1
        save_checkpoint(
            weights_dir / "best.pt",
            net.model,
            net.config,
            opt=opt,
            state={"cycle": start_cycle, "best_score": best_score, "best_win": best_eval_win, "best_ante": best_eval_ante},
            extra={"exit_metrics": {"cycle": start_cycle, "eval_greedy_win": best_eval_win, "eval_greedy_ante": best_eval_ante}, "pwin_mode": critic_is_pwin},
        )
        print(
            f"[ExIt:{cfg.name}] Cycle 0 baseline: eval={best_eval_win:.2%} ante={best_eval_ante:.2f} (score={best_score:.2f})",
            flush=True,
        )

    for cycle in range(start_cycle + 1, cfg.cycles + 1):
        t0 = time.perf_counter()

        # 1. Search Self-Play Generation (skipped when distilling standalone from `--distill-replay`)
        t_phase = time.perf_counter()
        if cfg.distill_replay and cfg.games_per_cycle <= 0:
            gen_stats = {"search_win": 0.0, "search_ante": 0.0, "override_rate": 0.0, "new_transitions": 0.0}
        else:
            sp_net = teacher_net if (teacher_net is not None and (cycle == 1 or best_eval_win < 0.52)) else net
            engine = BatchedSearchEngine(
                sp_net,
                device,
                max_workers=max(cfg.max_search_workers, 1024) if cfg.macro_vine_search else cfg.max_search_workers,
                threads=cfg.env_threads,
                amp=amp,
                reorder_mask=cfg.reorder_mask,
                search_rounds=False if cfg.macro_vine_search else cfg.search_rounds,
                search_shops=False if cfg.macro_vine_search else cfg.search_shops,
                shop_beam=cfg.shop_beam,
                shop_beam_width=cfg.shop_beam_width,
                shop_beam_depth=cfg.shop_beam_depth,
                shop_beam_worlds=cfg.shop_beam_worlds,
                shop_beam_verify_finalists=cfg.shop_beam_verify_finalists,
                shop_beam_verify_worlds=cfg.shop_beam_verify_worlds,
                shop_beam_verify_blinds=cfg.shop_beam_verify_blinds,
                lethal_verb_guard=cfg.lethal_verb_guard,
                gumbel_m=cfg.gumbel_m,
                round_sim_budget=cfg.round_sim_budget,
                shop_sim_budget=cfg.shop_sim_budget,
                shop_horizon_blinds=cfg.shop_horizon_blinds,
                shop_kl_tau=cfg.shop_kl_tau,
                shop_kl_top_k=cfg.shop_kl_top_k,
                shop_kl_depth=cfg.shop_kl_depth,
                shop_conf_thresh=cfg.shop_conf_thresh,
                round_samples=cfg.round_samples,
                min_worlds=cfg.min_worlds,
                max_final_worlds=cfg.max_final_worlds,
                round_max_steps=cfg.round_max_steps,
                shop_max_steps=cfg.shop_max_steps,
                c_visit=cfg.c_visit,
                c_scale=cfg.c_scale,
                risk_gate=cfg.risk_gate_during_selfplay,
                use_gumbel_noise=False if cfg.macro_vine_search else True,
                bootstrap_round_pwin=True,
                value_source=cfg.value_source,
                critic_is_pwin=critic_is_pwin,
                critic_fold_models=critic_fold_models,
                critic_lcb_beta=float(getattr(cfg, "critic_lcb_beta", 0.0)),
                lp_prior_mix=cfg.lp_prior_mix,
                q_span_floor=cfg.q_span_floor,
                combat_solver=bool(cfg.combat_solver or cfg.full_combat),
                rollout_combat_solver=bool(getattr(cfg, "rollout_combat_solver", False)),
                full_combat=bool(cfg.full_combat),
                combat_weights=bool(cfg.dynamic_combat_weights),
                combat_model=(combat_net.model if combat_net is not None else None),
                playout_cap_p=float(getattr(cfg, "playout_cap_p", 1.0)),
                macro_explore_prob=float(getattr(cfg, "macro_explore_prob", 0.0)),
                macro_vine_search=bool(cfg.macro_vine_search),
                macro_search_max_ante=int(cfg.macro_search_max_ante),
                macro_search_full_ante=int(getattr(cfg, "macro_search_full_ante", 0)),
                macro_search_arms=int(cfg.macro_search_arms),
                macro_search_stage1_worlds=int(cfg.macro_search_stage1_worlds),
                macro_search_worlds=int(cfg.macro_search_worlds),
                macro_search_horizon_antes=int(cfg.macro_search_horizon_antes),
                macro_search_ent_thresh=float(cfg.macro_search_ent_thresh),
                macro_search_min_margin=float(cfg.macro_search_min_margin),
                macro_search_se_mult=float(cfg.macro_search_se_mult),
                macro_search_max_per_game=int(cfg.macro_search_max_per_game),
                macro_search_shop_dollars=float(cfg.macro_search_shop_dollars),
                macro_shop_seq=bool(cfg.macro_shop_seq),
                macro_seq_depth=int(cfg.macro_seq_depth),
                macro_early_blind_ante=int(cfg.macro_early_blind_ante),
                proposer_model=proposer_model,
                seed=cfg.seed + cycle * 1_000_000,
            )
            try:
                gen_stats = _collect_search_games(
                    engine,
                    replay,
                    cfg,
                    rng,
                    num_games=cfg.games_per_cycle,
                    seed_base=cfg.seed + cycle * 100_000,
                    cycle=cycle,
                    cycles=cfg.cycles,
                )
            finally:
                engine.close()
        selfplay_s = time.perf_counter() - t_phase

        # 2. Prioritized Distillation anchored to Cycle-start Policy Snapshot
        t_phase = time.perf_counter()
        distill_accum: dict[str, list[float]] = {}
        if len(replay) >= min(cfg.min_replay_to_train, cfg.batch_size):
            frac = min(1.0, float(cycle - 1) / max(1, cfg.cycles - 1)) if cfg.cycles > 1 else 0.0
            lr_now = cfg.lr_floor + (cfg.lr - cfg.lr_floor) * (1.0 - frac)
            for gp in opt.param_groups:
                gp["lr"] = lr_now * float(gp.get("lr_mult", 1.0))

            use_anchor_kl = (cfg.distill_anchor_kl > 0.0) and not (cfg.student_preset and (cycle == 1 or best_eval_win < 0.50))
            distill_anchor = AnchorPolicy.from_model(net.model) if use_anchor_kl else None
            net.model.train()
            mb_size = min(cfg.batch_size, cfg.microbatch_size) if cfg.microbatch_size > 0 else cfg.batch_size

            dist_pbar = tqdm(
                range(cfg.distill_steps_per_cycle),
                desc=f"[cyc {cycle}/{cfg.cycles}] distill",
                unit="step",
                file=sys.stderr,
                mininterval=1.0,
                dynamic_ncols=True,
                leave=False,
            )
            last_dp_t = time.perf_counter()
            try:
                for _step_i in dist_pbar:
                    strat_active = (not cfg.critic_only) and (float(cfg.override_frac) > 0.0 or float(cfg.full_search_frac) > 0.0)
                    split_critic_batch = strat_active and (not macro_lora_active) and (float(cfg.value_weight) > 0.0 or float(cfg.aux_coef) > 0.0)
                    batch_full = replay.sample(
                        cfg.batch_size,
                        rng,
                        device,
                        override_frac=cfg.override_frac,
                        full_search_frac=cfg.full_search_frac,
                    )
                    critic_full = (
                        replay.sample(cfg.batch_size, rng, device, override_frac=0.0, full_search_frac=0.0)
                        if split_critic_batch
                        else None
                    )
                    opt.zero_grad(set_to_none=True)
                    bs_tot = int(batch_full["obs"].shape[0])
                    step_m: dict[str, float] = {}
                    for s0 in range(0, bs_tot, mb_size):
                        sub = {k: v[s0 : s0 + mb_size] for k, v in batch_full.items()}
                        scale = float(sub["obs"].shape[0]) / float(bs_tot)
                        loss_sub, m_sub = distill_batch_loss(
                            net.model,
                            sub,
                            pick_weight=cfg.pick_weight,
                            value_weight=(0.0 if (macro_lora_active or split_critic_batch) else cfg.value_weight),
                            aux_coef=(0.0 if (macro_lora_active or split_critic_batch) else cfg.aux_coef),
                            ent_reg=cfg.ent_reg,
                            anchor=distill_anchor,
                            anchor_kl_coef=cfg.distill_anchor_kl,
                            amp=amp,
                            pick_fn=pick_fn,
                            macro_only_actor=bool(macro_lora_active or getattr(cfg, "macro_only_actor", False)),
                            sted_coef=float(getattr(cfg, "sted_coef", 0.0)),
                            sted_margin=float(getattr(cfg, "sted_margin", 0.04)),
                            critic_only=bool(getattr(cfg, "critic_only", False)),
                        )
                        if loss_sub.requires_grad:
                            (loss_sub * scale).backward()
                        for mk, mv in m_sub.items():
                            if split_critic_batch and mk in ("val_loss", "oof_brier", "brier", "aux_win_bce", "aux_ante_bce", "aux_dlr_l1", "aux_surv_bce", "p_win_mean"):
                                continue
                            step_m[mk] = step_m.get(mk, 0.0) + mv * scale
                    if critic_full is not None:
                        cs_tot = int(critic_full["obs"].shape[0])
                        for s0 in range(0, cs_tot, mb_size):
                            csub = {k: v[s0 : s0 + mb_size] for k, v in critic_full.items()}
                            cscale = float(csub["obs"].shape[0]) / float(cs_tot)
                            closs, cm = distill_batch_loss(
                                net.model,
                                csub,
                                pick_weight=0.0,
                                value_weight=cfg.value_weight,
                                aux_coef=cfg.aux_coef,
                                ent_reg=0.0,
                                anchor=None,
                                anchor_kl_coef=0.0,
                                amp=amp,
                                pick_fn=pick_fn,
                                macro_only_actor=False,
                                sted_coef=0.0,
                                critic_only=True,
                            )
                            if closs.requires_grad:
                                (closs * cscale).backward()
                            for mk in ("val_loss", "oof_brier", "brier", "aux_win_bce", "aux_ante_bce", "aux_dlr_l1", "aux_surv_bce", "p_win_mean"):
                                if mk in cm:
                                    step_m[mk] = step_m.get(mk, 0.0) + cm[mk] * cscale
                    opts = getattr(opt, "opts", None)
                    if opts is not None and len(opts) >= 2:
                        muon_clip = float(getattr(cfg, "muon_max_grad_norm", 0.0) or cfg.max_grad_norm)
                        adam_clip = float(getattr(cfg, "adam_max_grad_norm", 0.0) or cfg.max_grad_norm)
                        m_ps = [p for g in opts[0].param_groups for p in g["params"] if p.grad is not None]
                        a_ps = [p for o in opts[1:] for g in o.param_groups for p in g["params"] if p.grad is not None]
                        if m_ps:
                            nn.utils.clip_grad_norm_(m_ps, muon_clip)
                        if a_ps:
                            nn.utils.clip_grad_norm_(a_ps, adam_clip)
                    else:
                        nn.utils.clip_grad_norm_(net.model.parameters(), float(getattr(cfg, "adam_max_grad_norm", 0.0) or cfg.max_grad_norm))
                    opt.step()
                    if ema_state is not None:
                        with torch.no_grad():
                            d_ema = ema_decay
                            for ek, p_cur in net.model.named_parameters():
                                if ek in ema_state:
                                    ema_state[ek].mul_(d_ema).add_(p_cur.detach().float(), alpha=(1.0 - d_ema))
                            for ek, b_cur in net.model.named_buffers():
                                if ek in ema_state:
                                    ema_state[ek].copy_(b_cur.detach().float())
                    for mk, mv in step_m.items():
                        distill_accum.setdefault(mk, []).append(mv)
                    now_dp = time.perf_counter()
                    if (now_dp - last_dp_t) >= 1.0:
                        last_dp_t = now_dp
                        dist_pbar.set_postfix_str(
                            f"loss={step_m.get('loss', 0.0):.3f} kl={step_m.get('policy_kl', 0.0):.3f} "
                            f"pk={step_m.get('pick_acc', 0.0):.1%}",
                            refresh=False,
                        )
            finally:
                dist_pbar.close()
                del distill_anchor
            critic_is_pwin = True

        distill_mean = {k: float(sum(v) / len(v)) for k, v in distill_accum.items() if v}
        distill_s = time.perf_counter() - t_phase

        # 2b. Post-Distill Eval & Rollback Guardrail (>3% drop rolls back to best.pt & skips PPO)
        eval_s = 0.0
        post_ev: dict[str, Any] | None = None
        rolled_back = False
        live_backup: dict[str, torch.Tensor] | None = None
        if ema_state is not None:
            live_backup = {k: v.detach().clone() for k, v in net.model.state_dict().items()}
            net.model.load_state_dict({k: v.to(dtype=net.model.state_dict()[k].dtype) for k, v in ema_state.items()}, strict=False)
        if cfg.eval_episodes > 0 and distill_mean and cfg.eval_every_cycles > 0 and (cycle % cfg.eval_every_cycles == 0 or cycle == cfg.cycles):
            t_ev0 = time.perf_counter()
            post_ev = evaluate_policy(
                net,
                device,
                episodes=cfg.eval_episodes,
                stake=cfg.stake,
                threads=cfg.env_threads,
                seed=cfg.eval_seed,
                amp=amp,
                reorder_mask=cfg.reorder_mask,
                combat_solver=bool(cfg.combat_solver or cfg.full_combat),
                full_combat=bool(cfg.full_combat),
                combat_weights=bool(cfg.dynamic_combat_weights),
                combat_net=combat_net,
                include_sampled=False,
            )
            eval_s += time.perf_counter() - t_ev0
            post_win = float(post_ev["greedy_win"])
            if (best_eval_win - post_win) > cfg.distill_rollback_drop and (weights_dir / "best.pt").exists():
                rolled_back = True
                print(
                    f"[ExIt:{cfg.name}] WARNING: post-distill eval={post_win:.2%} dropped "
                    f">{cfg.distill_rollback_drop:.0%} below best={best_eval_win:.2%}; rolling back to best.pt & skipping PPO",
                    flush=True,
                )
                best_blob = torch.load(weights_dir / "best.pt", map_location=device, weights_only=False)
                net.model.load_state_dict(best_blob["model"])
                if "opt" in best_blob:
                    opt.load_state_dict(best_blob["opt"])
                if ema_state is not None:
                    ema_state = {
                        k: v.detach().float().clone()
                        for k, v in net.model.state_dict().items()
                        if torch.is_floating_point(v)
                    }
                live_backup = None

        # 3. Interleaved On-Policy P(win) PPO Fine-Tuning
        if live_backup is not None and not rolled_back and cfg.ppo_updates_per_cycle > 0:
            net.model.load_state_dict(live_backup, strict=False)
            live_backup = None
        t_phase = time.perf_counter()
        if rolled_back:
            ppo_stats: dict[str, float] = {"rolled_back": 1.0}
        else:
            ppo_stats = _interleaved_ppo_tune(net, device, cfg, cycle=cycle, metrics_dir=metrics_dir)
            if cfg.ppo_updates_per_cycle > 0:
                critic_is_pwin = True
        ppo_s = time.perf_counter() - t_phase

        # 4. Fixed-seed Eval & Protected Checkpoints
        row: dict[str, Any] = {
            "update": cycle,
            "cycle": cycle,
            "replay_size": len(replay),
            **gen_stats,
            **distill_mean,
            **ppo_stats,
            "selfplay_s": round(selfplay_s, 2),
            "distill_s": round(distill_s, 2),
            "ppo_s": round(ppo_s, 2),
        }
        if post_ev is not None:
            row["post_distill_win"] = float(post_ev["greedy_win"])
            row["post_distill_ante"] = float(post_ev["greedy_ante"])

        if cfg.eval_episodes > 0 and cfg.eval_every_cycles > 0 and (cycle % cfg.eval_every_cycles == 0 or cycle == cfg.cycles):
            if rolled_back:
                ev_res = {
                    "greedy_win": best_eval_win,
                    "greedy_ante": best_eval_ante,
                    "greedy_per_deck": post_ev.get("greedy_per_deck", {}) if post_ev else {},
                }
            elif post_ev is not None and cfg.ppo_updates_per_cycle <= 0:
                ev_res = post_ev
            else:
                t_ev1 = time.perf_counter()
                ev_res = evaluate_policy(
                    net,
                    device,
                    episodes=cfg.eval_episodes,
                    stake=cfg.stake,
                    threads=cfg.env_threads,
                    seed=cfg.eval_seed,
                    amp=amp,
                    reorder_mask=cfg.reorder_mask,
                    combat_solver=bool(cfg.combat_solver or cfg.full_combat),
                    full_combat=bool(cfg.full_combat),
                    combat_weights=bool(cfg.dynamic_combat_weights),
                    combat_net=combat_net,
                    include_sampled=False,
                )
                eval_s += time.perf_counter() - t_ev1
            row["eval_greedy_win"] = ev_res["greedy_win"]
            row["eval_greedy_ante"] = ev_res["greedy_ante"]
            (metrics_dir / "eval_decks.json").write_text(json.dumps(ev_res, indent=2), encoding="utf-8")

            score = ev_res["greedy_win"] * 100.0 + ev_res["greedy_ante"] * 0.1
            if not rolled_back and (score >= best_score or not (weights_dir / "best.pt").exists()):
                best_score = max(best_score, score)
                best_eval_win = float(ev_res["greedy_win"])
                best_eval_ante = float(ev_res["greedy_ante"])
                state_blob = {"cycle": cycle, "best_score": best_score, "best_win": best_eval_win, "best_ante": best_eval_ante}
                save_checkpoint(
                    weights_dir / "best.pt",
                    net.model,
                    net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"exit_metrics": row, "pwin_mode": True},
                )
        elif cfg.eval_episodes <= 0:
            score = gen_stats["search_win"] * 100.0 + gen_stats["search_ante"] * 0.1
            if score >= best_score or not (weights_dir / "best.pt").exists():
                best_score = max(best_score, score)
                state_blob = {"cycle": cycle, "best_score": best_score, "best_win": best_eval_win, "best_ante": best_eval_ante}
                save_checkpoint(
                    weights_dir / "best.pt",
                    net.model,
                    net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"exit_metrics": row, "pwin_mode": True},
                )

        row["eval_s"] = round(eval_s, 2)
        row["elapsed_sec"] = time.perf_counter() - t0

        if live_backup is not None:
            net.model.load_state_dict(live_backup, strict=False)
            live_backup = None
        save_checkpoint(
            ckpt_path,
            net.model,
            net.config,
            opt=opt,
            state={"cycle": cycle, "best_score": best_score, "best_win": best_eval_win, "best_ante": best_eval_ante},
            extra={"exit_metrics": row, "pwin_mode": True},
        )
        if cfg.replay_save and not (cfg.distill_replay and cfg.games_per_cycle <= 0):
            replay.save(replay_path)

        logger.log(row)
        history.append(row)
        logger.write_summary(
            f"Phase 4 Expert Iteration — `{cfg.name}`",
            {
                "Cycle": f"{cycle}/{cfg.cycles}",
                "Replay Transitions": f"{len(replay):,}",
                "Search Self-Play Win%": f"{gen_stats['search_win']:.2%}",
                "Search Override Rate": f"{gen_stats['override_rate']:.2%}",
                "Distill Policy KL": distill_mean.get("policy_kl", float("nan")),
                "Distill Anchor KL": distill_mean.get("anchor_kl", float("nan")),
                "Distill Top1 Agree": f"{distill_mean.get('top1_agree', 0.0):.1%}",
                "Distill Pick Acc": f"{distill_mean.get('pick_acc', 0.0):.1%}",
                "Post-Distill Win%": f"{row['post_distill_win']:.2%}" if "post_distill_win" in row else "n/a",
                "Eval Greedy Win%": f"{row['eval_greedy_win']:.2%}" if "eval_greedy_win" in row else "n/a",
                "Timings (sp/dist/ppo/ev)": f"{selfplay_s:.0f}s / {distill_s:.0f}s / {ppo_s:.0f}s / {eval_s:.0f}s",
                "Best Checkpoint": str(weights_dir / "best.pt"),
            },
        )
        print(
            f"[ExIt:{cfg.name}] cyc {cycle:03d}/{cfg.cycles} | search_win={gen_stats['search_win']:.1%} "
            f"ov={gen_stats['override_rate']:.1%} replay={len(replay):,} | "
            f"kl={distill_mean.get('policy_kl', float('nan')):.4f} anch={distill_mean.get('anchor_kl', 0.0):.4f} "
            f"agree={distill_mean.get('top1_agree', 0.0):.1%} eval={row.get('eval_greedy_win', float('nan')):.2%} "
            f"[sp={selfplay_s:.0f}s ds={distill_s:.0f}s ppo={ppo_s:.0f}s ev={eval_s:.0f}s tot={row['elapsed_sec']:.1f}s]",
            flush=True,
        )

    return {
        "weights_dir": str(weights_dir),
        "metrics_dir": str(metrics_dir),
        "best_checkpoint": str(weights_dir / "best.pt"),
        "ckpt_path": str(ckpt_path),
        "replay_path": str(replay_path),
        "replay_size": len(replay),
        "last_row": history[-1] if history else {},
    }


def parse_args(argv: list[str] | None = None) -> ExItConfig:
    dflt = ExItConfig()
    p = argparse.ArgumentParser(description="Phase 4 Expert Iteration (Batched Gumbel Shop+Round Search).")
    p.add_argument("--name", default=dflt.name)
    p.add_argument("--weights", required=True, help="Starting checkpoint `.pt` (Phase 3 P(win) recommended).")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=dflt.preset)
    p.add_argument("--seed", type=int, default=dflt.seed)

    p.add_argument("--stake", type=int, default=dflt.stake)
    p.add_argument("--stake-only", type=int, default=dflt.stake_only)
    p.add_argument("--stake-weights", default=",".join(str(int(w)) if w.is_integer() else str(w) for w in dflt.stake_weights))
    p.add_argument("--uniform-decks", action="store_true")

    p.add_argument("--cycles", type=int, default=dflt.cycles)
    p.add_argument("--games-per-cycle", type=int, default=dflt.games_per_cycle)
    p.add_argument("--concurrent-games", type=int, default=dflt.concurrent_games)
    p.add_argument("--max-search-workers", type=int, default=dflt.max_search_workers)
    p.add_argument("--env-threads", type=int, default=dflt.env_threads)

    p.add_argument("--no-search-rounds", action="store_true")
    p.add_argument("--no-search-shops", action="store_true")
    p.add_argument("--combat-solver", action="store_true", help="Enable Phase E1.5/E2 Rust combat solver inside self-play, PPO, and eval.")
    p.add_argument("--rollout-combat-solver", action="store_true", help="Also run Rust combat solver inside Macro-Vine rollout worlds (teacher parity).")
    p.add_argument("--full-combat", action="store_true", help="Enable full Regime A+B Rust combat oracle (skips round Gumbel search & masks actor distill).")
    p.add_argument("--dynamic-combat-weights", action="store_true", help="Feed batched GPU critic finite-difference CombatEconWeights into Rust solver.")
    p.add_argument("--v-mc-blend", type=float, default=0.0, help="Direct MC target blend for interleaved PPO critic.")
    p.add_argument("--no-mask-solver-actor", action="store_true", help="Do not mask actor KL/PG on solver-assisted steps.")
    p.add_argument("--critic-folds", type=int, default=None, help="Number of seed-fold cross-fitted critic heads (E=2..4).")
    p.add_argument("--critic-fold-weights", default="", help="Optional comma-separated external fold checkpoint paths.")
    p.add_argument("--critic-weights", default=dflt.critic_weights, help="Optional standalone DetachedEnsembleCritic checkpoint (.pt).")
    p.add_argument("--critic-blend", type=float, default=dflt.critic_blend, help="Blend weight on DetachedEnsembleCritic vs backbone critic.")
    p.add_argument("--critic-lcb-beta", type=float, default=dflt.critic_lcb_beta, help="LCB beta (mu - beta * std) for fold/ensemble leaf evaluation.")
    p.add_argument("--combat-weights", default=dflt.combat_weights, help="Optional frozen combat model `.pt` for decoupled SelectingHand execution.")
    p.add_argument("--playout-cap-p", type=float, default=dflt.playout_cap_p, help="Playout Cap fraction p in (0, 1] performing full search; remaining 1-p run fast playouts for critic only.")
    p.add_argument("--macro-explore-prob", type=float, default=dflt.macro_explore_prob, help="Forced exploratory macro action rate on non-full-search macro states.")
    p.add_argument("--shop-kl-tau", type=float, default=dflt.shop_kl_tau, help="Temperature tau for KL-regularized interior shop rollouts.")
    p.add_argument("--shop-kl-top-k", type=int, default=dflt.shop_kl_top_k, help="Top-K actions evaluated via probe_children per KL shop step.")
    p.add_argument("--shop-kl-depth", type=int, default=dflt.shop_kl_depth, help="Interior shop steps using KL lookahead probes.")
    p.add_argument("--shop-conf-thresh", type=float, default=dflt.shop_conf_thresh, help="Policy confidence threshold below which Shop/Pack triggers search.")
    p.add_argument("--shop-beam", action="store_true", help="Use Stage D selective depth 2-3 intra-shop beam search.")
    p.add_argument("--shop-beam-width", type=int, default=dflt.shop_beam_width)
    p.add_argument("--shop-beam-depth", type=int, default=dflt.shop_beam_depth)
    p.add_argument("--shop-beam-worlds", type=int, default=dflt.shop_beam_worlds)
    p.add_argument("--shop-beam-verify-finalists", type=int, default=dflt.shop_beam_verify_finalists)
    p.add_argument("--shop-beam-verify-worlds", type=int, default=dflt.shop_beam_verify_worlds)
    p.add_argument("--shop-beam-verify-blinds", type=int, default=dflt.shop_beam_verify_blinds)
    p.add_argument("--no-lethal-verb-guard", action="store_true")
    p.add_argument("--student-preset", choices=sorted(PRESETS.keys()) + [""], default=dflt.student_preset, help="Optional larger student preset (e.g. d512) for replay distillation.")
    p.add_argument("--distill-replay", default=dflt.distill_replay, help="Optional replay.pt path for standalone distillation into student.")
    p.add_argument("--shop-preview-lr-mult", type=float, default=dflt.shop_preview_lr_mult)
    p.add_argument("--gumbel-m", type=int, default=dflt.gumbel_m)
    p.add_argument("--round-sim-budget", type=int, default=dflt.round_sim_budget)
    p.add_argument("--shop-sim-budget", type=int, default=dflt.shop_sim_budget)
    p.add_argument("--shop-horizon-blinds", type=int, default=dflt.shop_horizon_blinds)
    p.add_argument("--min-worlds", type=int, default=dflt.min_worlds)
    p.add_argument("--max-final-worlds", type=int, default=dflt.max_final_worlds)
    p.add_argument("--c-scale", type=float, default=dflt.c_scale)
    p.add_argument("--lp-prior-mix", type=float, default=dflt.lp_prior_mix)
    p.add_argument("--q-span-floor", type=float, default=dflt.q_span_floor)
    p.add_argument("--no-risk-gate", action="store_true", help="Disable self-play unanimous-clear risk gate.")

    p.add_argument("--replay-capacity", type=int, default=dflt.replay_capacity)
    p.add_argument("--replay-alpha", type=float, default=dflt.replay_alpha)
    p.add_argument("--override-frac", type=float, default=dflt.override_frac, help="Fraction of each distillation batch stratified from overrode==True rows.")
    p.add_argument("--full-search-frac", type=float, default=dflt.full_search_frac, help="Fraction of each distillation batch stratified from is_full_search==True macro rows.")
    p.add_argument("--distill-steps", type=int, default=dflt.distill_steps_per_cycle)
    p.add_argument("--distill-anchor-kl", type=float, default=dflt.distill_anchor_kl)
    p.add_argument("--distill-rollback-drop", type=float, default=dflt.distill_rollback_drop, help="Post-distill eval winrate drop threshold vs best.pt before rolling back.")
    p.add_argument("--pick-weight", type=float, default=dflt.pick_weight, help="Card-pick pointer CE weight during ExIt distillation.")
    p.add_argument("--value-weight", type=float, default=dflt.value_weight, help="Critic value loss weight during ExIt distillation (0.0 keeps shared trunk frozen).")
    p.add_argument("--aux-coef", type=float, default=dflt.aux_coef, help="Auxiliary head loss weight during ExIt distillation (0.0 keeps shared trunk frozen).")
    p.add_argument("--ent-reg", type=float, default=dflt.ent_reg, help="Entropy bonus weight during ExIt distillation (0.0 avoids macro entropy inflation).")
    p.add_argument("--batch-size", type=int, default=dflt.batch_size)
    p.add_argument("--microbatch-size", type=int, default=dflt.microbatch_size)
    p.add_argument("--lr", type=float, default=dflt.lr)
    p.add_argument("--lr-floor", type=float, default=dflt.lr_floor)

    p.add_argument("--ppo-updates", type=int, default=dflt.ppo_updates_per_cycle)
    p.add_argument("--ppo-num-envs", type=int, default=dflt.ppo_num_envs)
    p.add_argument("--ppo-num-steps", type=int, default=dflt.ppo_num_steps)
    p.add_argument("--ppo-lr", type=float, default=dflt.ppo_lr)
    p.add_argument("--ppo-anchor-kl", type=float, default=dflt.ppo_anchor_kl)

    p.add_argument("--eval-every", type=int, default=dflt.eval_every_cycles)
    p.add_argument("--eval-episodes", type=int, default=dflt.eval_episodes)
    p.add_argument("--eval-seed", type=int, default=dflt.eval_seed)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile", action="store_true", help="Compile policy trunk & pick heads with torch.compile.")
    p.add_argument("--macro-vine-search", action="store_true", help="Enable Stage 3 W1->W SE-gated Macro Search teacher.")
    p.add_argument("--macro-search-max-ante", type=int, default=dflt.macro_search_max_ante)
    p.add_argument("--macro-search-full-ante", type=int, default=dflt.macro_search_full_ante)
    p.add_argument("--macro-search-arms", type=int, default=dflt.macro_search_arms)
    p.add_argument("--macro-search-stage1-worlds", type=int, default=dflt.macro_search_stage1_worlds)
    p.add_argument("--macro-search-worlds", type=int, default=dflt.macro_search_worlds)
    p.add_argument("--macro-search-horizon-antes", type=int, default=dflt.macro_search_horizon_antes)
    p.add_argument("--macro-search-ent-thresh", type=float, default=dflt.macro_search_ent_thresh)
    p.add_argument("--macro-search-min-margin", type=float, default=dflt.macro_search_min_margin)
    p.add_argument("--macro-search-se-mult", type=float, default=dflt.macro_search_se_mult)
    p.add_argument("--macro-search-max-per-game", type=int, default=dflt.macro_search_max_per_game)
    p.add_argument("--macro-search-shop-dollars", type=float, default=dflt.macro_search_shop_dollars, help="Trigger macro vine search on Shop states with dollars >= threshold (0 disables).")
    p.add_argument("--macro-shop-seq", action="store_true", help="Step 3A: expand multi-step deterministic Shop/Pack sequences and cache winning suffix plans.")
    p.add_argument("--macro-seq-depth", type=int, default=dflt.macro_seq_depth)
    p.add_argument("--macro-early-blind-ante", type=int, default=dflt.macro_early_blind_ante)
    p.add_argument("--macro-lora-rank", type=int, default=dflt.macro_lora_rank)
    p.add_argument("--proposer-weights", default=dflt.proposer_weights)
    p.add_argument("--macro-only-actor", action="store_true", help="Zero out SelectingHand actor gradients (keeps critic/aux training on all states).")
    p.add_argument("--sted-coef", type=float, default=dflt.sted_coef, help="Pairwise StED hinge loss weight on decisive candidate Qs.")
    p.add_argument("--sted-margin", type=float, default=dflt.sted_margin)
    p.add_argument("--ema-decay", type=float, default=dflt.ema_decay, help="Optional EMA decay (e.g. 0.999) evaluated/saved at best.pt.")
    p.add_argument("--critic-only", action="store_true", help="Freeze actor/trunk and calibrate only E=5 critic + v_dist + aux heads.")
    p.add_argument("--no-replay-save", action="store_true", help="Skip writing multi-GB replay.pt to disk each cycle.")
    p.add_argument("--no-reorder-mask", action="store_true")
    p.add_argument("--critic-type", choices=("scalar", "hl_gauss", "hl_gauss_pwin"), default=dflt.critic_type)
    p.add_argument("--aux-version", type=int, default=dflt.aux_version)
    p.add_argument("--muon-max-grad-norm", type=float, default=dflt.muon_max_grad_norm)
    p.add_argument("--adam-max-grad-norm", type=float, default=dflt.adam_max_grad_norm)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    return ExItConfig(
        name=ns.name,
        weights=ns.weights,
        resume=ns.resume,
        preset=ns.preset,
        seed=ns.seed,
        stake=ns.stake,
        stake_only=ns.stake_only,
        stake_weights=parse_stake_weights(ns.stake_weights),
        emphasize_hard_decks=not ns.uniform_decks,
        cycles=ns.cycles,
        games_per_cycle=ns.games_per_cycle,
        concurrent_games=ns.concurrent_games,
        max_search_workers=ns.max_search_workers,
        env_threads=ns.env_threads,
        search_rounds=not ns.no_search_rounds,
        search_shops=not ns.no_search_shops,
        combat_solver=bool(ns.combat_solver or ns.full_combat),
        rollout_combat_solver=bool(ns.rollout_combat_solver),
        full_combat=bool(ns.full_combat),
        dynamic_combat_weights=bool(ns.dynamic_combat_weights),
        v_mc_blend=float(ns.v_mc_blend),
        mask_solver_actor=not ns.no_mask_solver_actor,
        critic_folds=ns.critic_folds,
        critic_fold_weights=ns.critic_fold_weights,
        critic_weights=str(ns.critic_weights),
        critic_blend=float(ns.critic_blend),
        critic_lcb_beta=float(ns.critic_lcb_beta),
        combat_weights=str(ns.combat_weights),
        playout_cap_p=float(ns.playout_cap_p),
        macro_explore_prob=float(ns.macro_explore_prob),
        shop_kl_tau=float(ns.shop_kl_tau),
        shop_kl_top_k=int(ns.shop_kl_top_k),
        shop_kl_depth=int(ns.shop_kl_depth),
        shop_conf_thresh=float(ns.shop_conf_thresh),
        shop_beam=ns.shop_beam,
        shop_beam_width=ns.shop_beam_width,
        shop_beam_depth=ns.shop_beam_depth,
        shop_beam_worlds=ns.shop_beam_worlds,
        shop_beam_verify_finalists=ns.shop_beam_verify_finalists,
        shop_beam_verify_worlds=ns.shop_beam_verify_worlds,
        shop_beam_verify_blinds=ns.shop_beam_verify_blinds,
        lethal_verb_guard=not ns.no_lethal_verb_guard,
        student_preset=ns.student_preset,
        distill_replay=ns.distill_replay,
        shop_preview_lr_mult=ns.shop_preview_lr_mult,
        gumbel_m=ns.gumbel_m,
        round_sim_budget=ns.round_sim_budget,
        shop_sim_budget=ns.shop_sim_budget,
        shop_horizon_blinds=ns.shop_horizon_blinds,
        min_worlds=ns.min_worlds,
        max_final_worlds=ns.max_final_worlds,
        c_scale=ns.c_scale,
        lp_prior_mix=ns.lp_prior_mix,
        q_span_floor=ns.q_span_floor,
        risk_gate_during_selfplay=not ns.no_risk_gate,
        replay_capacity=ns.replay_capacity,
        replay_alpha=ns.replay_alpha,
        override_frac=float(ns.override_frac),
        full_search_frac=float(ns.full_search_frac),
        replay_save=not ns.no_replay_save,
        distill_steps_per_cycle=ns.distill_steps,
        distill_anchor_kl=ns.distill_anchor_kl,
        distill_rollback_drop=float(ns.distill_rollback_drop),
        pick_weight=float(ns.pick_weight),
        value_weight=float(ns.value_weight),
        aux_coef=float(ns.aux_coef),
        ent_reg=float(ns.ent_reg),
        macro_only_actor=bool(ns.macro_only_actor),
        sted_coef=float(ns.sted_coef),
        sted_margin=float(ns.sted_margin),
        ema_decay=float(ns.ema_decay),
        critic_only=bool(ns.critic_only),
        batch_size=ns.batch_size,
        microbatch_size=ns.microbatch_size,
        lr=ns.lr,
        lr_floor=ns.lr_floor,
        ppo_updates_per_cycle=ns.ppo_updates,
        ppo_num_envs=ns.ppo_num_envs,
        ppo_num_steps=ns.ppo_num_steps,
        ppo_lr=ns.ppo_lr,
        ppo_anchor_kl=ns.ppo_anchor_kl,
        eval_every_cycles=ns.eval_every,
        eval_episodes=ns.eval_episodes,
        eval_seed=ns.eval_seed,
        bf16=not ns.no_bf16,
        compile_model=bool(ns.compile),
        macro_vine_search=bool(ns.macro_vine_search),
        macro_search_max_ante=int(ns.macro_search_max_ante),
        macro_search_full_ante=int(ns.macro_search_full_ante),
        macro_search_arms=int(ns.macro_search_arms),
        macro_search_stage1_worlds=int(ns.macro_search_stage1_worlds),
        macro_search_worlds=int(ns.macro_search_worlds),
        macro_search_horizon_antes=int(ns.macro_search_horizon_antes),
        macro_search_ent_thresh=float(ns.macro_search_ent_thresh),
        macro_search_min_margin=float(ns.macro_search_min_margin),
        macro_search_se_mult=float(ns.macro_search_se_mult),
        macro_search_max_per_game=int(ns.macro_search_max_per_game),
        macro_search_shop_dollars=float(ns.macro_search_shop_dollars),
        macro_shop_seq=bool(ns.macro_shop_seq),
        macro_seq_depth=int(ns.macro_seq_depth),
        macro_early_blind_ante=int(ns.macro_early_blind_ante),
        macro_lora_rank=int(ns.macro_lora_rank),
        proposer_weights=str(ns.proposer_weights),
        reorder_mask=not ns.no_reorder_mask,
        critic_type=ns.critic_type,
        aux_version=ns.aux_version,
        muon_max_grad_norm=ns.muon_max_grad_norm,
        adam_max_grad_norm=ns.adam_max_grad_norm,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    run_ex_it(parse_args(argv))


if __name__ == "__main__":
    main()
