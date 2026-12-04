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
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..metrics.logger import MetricsLogger
from ..metrics.plots import plot_rl_dashboard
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
from .search import BatchedSearchEngine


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
    amp: bool = False,
    pick_fn=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes `KL(pi_search || pi_theta) + pick_CE + HL-Gauss(V, z_win) + aux` with IS weights."""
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
    w = batch["weights"].float()
    w_sum = w.sum().clamp(min=1e-6)

    use_amp = bool(amp and xb.device.type == "cuda")
    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        out = model(xb, extra=True)
        logits, v_pred, hand_h, glob_h, hand_info, joker_h = out
        ro = glob_h[:, 0]
        lp_all, ent_a = model.action_dist(logits, ro, mb_mask)
        v_logits = model.v_dist.forward_logits(ro) if model.v_dist is not None else None
        aux_preds = model.aux(ro) if model.aux is not None else None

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
    loss_kl = (kl_terms.sum(dim=1) * w).sum() / w_sum

    # 2. Conditional card-pick pointer cross-entropy on active selection verbs
    if model.training and hasattr(model, "augment_discard_picks"):
        pk_in, pm_in = model.augment_discard_picks(mb_sp, mb_pk, mb_pm)
    else:
        pk_in, pm_in = mb_pk, mb_pm

    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
        _, lp_pk, ent_pk, pick_match = pick_fn(
            hand_h.float(),
            glob_h.float(),
            mb_sp[:, 0],
            mb_sp[:, 1],
            mb_sp[:, 2],
            mb_sp[:, 3],
            picks=pk_in,
            hand_info=hand_info,
            pmask=pm_in,
            joker_h=joker_h.float(),
            return_match=True,
            set_invariant=True,
        )

    active_pick = (mb_sp[:, 0] >= 0) & (mb_sp[:, 2] >= 0)
    if bool(active_pick.any().item()):
        pk_w = w * active_pick.float()
        loss_pick = (-lp_pk.float() * pk_w).sum() / pk_w.sum().clamp(min=1e-6)
        pick_acc = float((pick_match & active_pick).float().sum().item() / max(1, int(active_pick.sum().item())))
    else:
        loss_pick = torch.zeros((), device=xb.device, dtype=torch.float32)
        pick_acc = 1.0

    # 3. Value head distillation against true Monte Carlo win outcome z_win in [0, 1]
    if model.v_dist is not None and v_logits is not None:
        loss_val = model.v_dist.loss(v_logits, mb_z_win, weights=w)
    else:
        loss_val = (0.5 * ((v_pred.float() - mb_z_win.float()) ** 2) * w).sum() / w_sum

    # 4. Auxiliary heads (P(win), P(beat_ante), future dollars)
    aux_m: dict[str, float] = {}
    if model.aux is not None and aux_preds is not None and aux_coef > 0.0:
        loss_aux, aux_m = model.aux.loss(
            aux_preds, mb_z_win, mb_z_ante, mb_z_dlr, mb_dlr_mask, weights=w
        )
    else:
        loss_aux = torch.zeros((), device=xb.device, dtype=torch.float32)

    mean_ent = (ent_a.float() * w).sum() / w_sum
    total = (
        loss_kl
        + float(pick_weight) * loss_pick
        + float(value_weight) * loss_val
        + float(aux_coef) * loss_aux
        - float(ent_reg) * mean_ent
    )

    with torch.no_grad():
        pred_a = lp_all.argmax(dim=1)
        tgt_a = pi_s.argmax(dim=1)
        top1_agree = float((pred_a == tgt_a).float().mean().item())
        brier = float(((v_pred.float().clamp(0.0, 1.0) - mb_z_win.float()) ** 2).mean().item())

    metrics = {
        "loss": float(total.detach().item()),
        "policy_kl": float(loss_kl.detach().item()),
        "pick_ce": float(loss_pick.detach().item()),
        "val_loss": float(loss_val.detach().item()),
        "top1_agree": top1_agree,
        "pick_acc": pick_acc,
        "brier": brier,
        "ent": float(mean_ent.detach().item()),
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

    try:
        for s in range(n_conc):
            dk, st = sample_combo()
            ev = BalatroEnv(
                deck=dk,
                stake=st,
                max_steps=cfg.max_steps_per_game,
                endless_ante=8,
                reorder_mask=cfg.reorder_mask,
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

        active_slots = list(range(n_conc))
        while active_slots:
            sub_envs = [envs[s] for s in active_slots]
            sub_infs = [infos[s] for s in active_slots]
            sub_gids = [game_ids[s] for s in active_slots]
            sub_dids = [dec_ids[s] for s in active_slots]

            sres_list = engine.search_batch(sub_envs, sub_infs, sub_gids, sub_dids)
            next_active: list[int] = []

            for s, sres in zip(active_slots, sres_list):
                ev = envs[s]
                inf = infos[s]
                full_obs_now = ev.full_obs.copy()
                mask_now = inf["action_mask"].copy().astype(bool)
                dlr_now = float(inf.get("dollars", 0.0))

                pk5 = np.full(5, -1, dtype=np.int8)
                for pj, pv in enumerate(sres.picks[:5]):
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
                        "action": sres.action,
                        "spec": sres.sel_spec,
                        "picks": pk5,
                        "pms": sres.pick_masks,
                        "q": sres.q_root,
                        "v": sres.v_prior,
                        "ov": sres.overrode_greedy,
                        "ante_up": ante_up,
                    }
                )
                ante_before[s] = next_ante

                if done:
                    games_done += 1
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
                        cur_a = 1.0 if won_flag else 0.0
                        for t in range(ep_len - 1, -1, -1):
                            if tr[t]["ante_up"]:
                                cur_a = 1.0
                            elif t == ep_len - 1 and not won_flag:
                                cur_a = 0.0
                            z_ante_arr[t] = cur_a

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
                        ov_b = np.array([x["ov"] for x in tr], dtype=bool)
                        # Approximate policy shift priority weight
                        ent_s = -(np.where(pi_b > 1e-8, pi_b * np.log(np.clip(pi_b, 1e-8, 1.0)), 0.0).sum(axis=1))
                        prio = replay.compute_priorities(q_b, v_b, ent_s * 0.1 + np.abs(z_win_arr - v_b), ov_b)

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
                            q_search=q_b,
                            v_prior=v_b,
                            overrode=ov_b,
                            priorities=prio,
                        )

                    trajs[s].clear()
                    dlr_hist[s].clear()

                    if next_gi < num_games:
                        ndk, nst = sample_combo()
                        ev.set_deck(ndk, nst)
                        _, ninf2 = ev.reset(seed=int(seed_base) + next_gi)
                        infos[s] = ninf2
                        game_ids[s] = int(seed_base) + next_gi
                        dec_ids[s] = 0
                        ante_before[s] = int(ev.status()[1])
                        next_gi += 1
                        next_active.append(s)
                else:
                    infos[s] = ninf
                    next_active.append(s)
            active_slots = next_active
    finally:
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
        critic_type=cfg.critic_type,
        aux_heads=cfg.aux_heads,
        aux_coef=cfg.aux_coef,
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
    collector = RolloutCollector(
        env,
        net,
        device,
        curriculum,
        amp=bool(cfg.bf16 and device.type == "cuda"),
        seed=ppo_cfg.seed,
        log_dir=metrics_dir,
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
    net = build_policy(
        groups,
        device,
        preset=cfg.preset,
        critic_type=cfg.critic_type,
        aux_heads=cfg.aux_heads,
        weights=init_weights,
        len_buckets=cfg.len_buckets,
        compile_model=False,
    )
    opt, emb_ids = build_optimizer(
        net.model,
        optimizer=cfg.optimizer,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        muon_wd=cfg.muon_wd,
        embed_adam=cfg.embed_adam,
        fast_opt=True,
        dev=device,
        emb_params=net.emb_params,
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
    if resumed_payload is not None:
        if "opt" in resumed_payload:
            opt.load_state_dict(resumed_payload["opt"])
        st = resumed_payload.get("state", {})
        start_cycle = int(st.get("cycle", 0))
        best_score = float(st.get("best_score", -1e9))
        if cfg.replay_save and replay_path.exists():
            n_loaded = replay.load(replay_path)
            print(f"[ExIt:{cfg.name}] Resumed cycle={start_cycle}, replay={n_loaded:,} transitions", flush=True)
    else:
        (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    # Auto-detect whether critic head is calibrated on [0, 1] P(win) vs blind rewards
    critic_is_pwin = bool(
        resumed_payload is not None
        or (init_weights and (
            Path(init_weights).parent / "config.json"
        ).exists() and json.loads((Path(init_weights).parent / "config.json").read_text(encoding="utf-8")).get("pwin_mode", False))
    )

    logger = MetricsLogger(metrics_dir, resume=(resumed_payload is not None), resume_step=start_cycle if resumed_payload else None)
    history: list[dict[str, Any]] = list(logger.rows)

    print(
        f"[ExIt:{cfg.name}] cycles={cfg.cycles} games/cycle={cfg.games_per_cycle} "
        f"shop_search={cfg.search_shops} (H={cfg.shop_horizon_blinds}blinds) round_search={cfg.search_rounds} "
        f"m={cfg.gumbel_m} distill={cfg.distill_steps_per_cycle}steps ppo={cfg.ppo_updates_per_cycle}upd",
        flush=True,
    )

    for cycle in range(start_cycle + 1, cfg.cycles + 1):
        t0 = time.perf_counter()

        # 1. Search Self-Play Generation
        engine = BatchedSearchEngine(
            net,
            device,
            max_workers=cfg.max_search_workers,
            threads=cfg.env_threads,
            amp=amp,
            reorder_mask=cfg.reorder_mask,
            search_rounds=cfg.search_rounds,
            search_shops=cfg.search_shops,
            gumbel_m=cfg.gumbel_m,
            round_sim_budget=cfg.round_sim_budget,
            shop_sim_budget=cfg.shop_sim_budget,
            shop_horizon_blinds=cfg.shop_horizon_blinds,
            round_samples=cfg.round_samples,
            min_worlds=cfg.min_worlds,
            max_final_worlds=cfg.max_final_worlds,
            round_max_steps=cfg.round_max_steps,
            shop_max_steps=cfg.shop_max_steps,
            c_visit=cfg.c_visit,
            c_scale=cfg.c_scale,
            risk_gate=cfg.risk_gate_during_selfplay,
            use_gumbel_noise=True,
            bootstrap_round_pwin=True,
            value_source=cfg.value_source,
            critic_is_pwin=critic_is_pwin,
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
            )
        finally:
            engine.close()

        # 2. Prioritized Distillation on replay buffer
        distill_accum: dict[str, list[float]] = {}
        if len(replay) >= min(cfg.min_replay_to_train, cfg.batch_size):
            frac = min(1.0, float(cycle - 1) / max(1, cfg.cycles - 1)) if cfg.cycles > 1 else 0.0
            lr_now = cfg.lr_floor + (cfg.lr - cfg.lr_floor) * (1.0 - frac)
            for gp in opt.param_groups:
                gp["lr"] = lr_now

            net.model.train()
            mb_size = min(cfg.batch_size, cfg.microbatch_size) if cfg.microbatch_size > 0 else cfg.batch_size
            n_micro = max(1, math.ceil(cfg.batch_size / max(1, mb_size)))

            for _step_i in range(cfg.distill_steps_per_cycle):
                batch_full = replay.sample(cfg.batch_size, rng, device)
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
                        value_weight=cfg.value_weight,
                        aux_coef=cfg.aux_coef,
                        ent_reg=cfg.ent_reg,
                        amp=amp,
                        pick_fn=pick_fn,
                    )
                    (loss_sub * scale).backward()
                    for mk, mv in m_sub.items():
                        step_m[mk] = step_m.get(mk, 0.0) + mv * scale
                nn.utils.clip_grad_norm_(net.model.parameters(), cfg.max_grad_norm)
                opt.step()
                for mk, mv in step_m.items():
                    distill_accum.setdefault(mk, []).append(mv)
            critic_is_pwin = True

        distill_mean = {k: float(sum(v) / len(v)) for k, v in distill_accum.items() if v}

        # 3. Interleaved On-Policy P(win) PPO Fine-Tuning
        ppo_stats = _interleaved_ppo_tune(net, device, cfg, cycle=cycle, metrics_dir=metrics_dir)
        if cfg.ppo_updates_per_cycle > 0:
            critic_is_pwin = True

        # 4. Fixed-seed Eval & Checkpoints
        row: dict[str, Any] = {
            "update": cycle,
            "cycle": cycle,
            "replay_size": len(replay),
            **gen_stats,
            **distill_mean,
            **ppo_stats,
            "elapsed_sec": time.perf_counter() - t0,
        }

        if cfg.eval_episodes > 0 and cfg.eval_every_cycles > 0 and (cycle % cfg.eval_every_cycles == 0 or cycle == cfg.cycles):
            ev_res = evaluate_policy(
                net,
                device,
                episodes=cfg.eval_episodes,
                stake=cfg.stake,
                threads=cfg.env_threads,
                seed=cfg.eval_seed,
                amp=amp,
                reorder_mask=cfg.reorder_mask,
                include_sampled=False,
            )
            row["eval_greedy_win"] = ev_res["greedy_win"]
            row["eval_greedy_ante"] = ev_res["greedy_ante"]
            (metrics_dir / "eval_decks.json").write_text(json.dumps(ev_res, indent=2), encoding="utf-8")

            score = ev_res["greedy_win"] * 100.0 + ev_res["greedy_ante"] * 0.1
            state_blob = {"cycle": cycle, "best_score": best_score}
            if score >= best_score or not (weights_dir / "best.pt").exists():
                best_score = max(best_score, score)
                state_blob["best_score"] = best_score
                save_checkpoint(
                    weights_dir / "best.pt",
                    net.model,
                    net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"exit_metrics": row, "pwin_mode": True},
                )
        else:
            score = gen_stats["search_win"] * 100.0 + gen_stats["search_ante"] * 0.1
            state_blob = {"cycle": cycle, "best_score": best_score}
            if score >= best_score or not (weights_dir / "best.pt").exists():
                best_score = max(best_score, score)
                state_blob["best_score"] = best_score
                save_checkpoint(
                    weights_dir / "best.pt",
                    net.model,
                    net.config,
                    opt=opt,
                    state=state_blob,
                    extra={"exit_metrics": row, "pwin_mode": True},
                )

        save_checkpoint(
            ckpt_path,
            net.model,
            net.config,
            opt=opt,
            state={"cycle": cycle, "best_score": best_score},
            extra={"exit_metrics": row, "pwin_mode": True},
        )
        if cfg.replay_save:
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
                "Distill Top1 Agree": f"{distill_mean.get('top1_agree', 0.0):.1%}",
                "Distill Pick Acc": f"{distill_mean.get('pick_acc', 0.0):.1%}",
                "Eval Greedy Win%": f"{row['eval_greedy_win']:.2%}" if "eval_greedy_win" in row else "n/a",
                "Best Checkpoint": str(weights_dir / "best.pt"),
            },
        )
        print(
            f"[ExIt:{cfg.name}] cyc {cycle:03d}/{cfg.cycles} | search_win={gen_stats['search_win']:.1%} "
            f"ov={gen_stats['override_rate']:.1%} replay={len(replay):,} | "
            f"kl={distill_mean.get('policy_kl', float('nan')):.4f} agree={distill_mean.get('top1_agree', 0.0):.1%} "
            f"eval={row.get('eval_greedy_win', float('nan')):.2%} ({row['elapsed_sec']:.1f}s)",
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
    p = argparse.ArgumentParser(description="Phase 4 Expert Iteration (Batched Gumbel Shop+Round Search).")
    p.add_argument("--name", default="phase4_exit")
    p.add_argument("--weights", required=True, help="Starting checkpoint `.pt` (Phase 3 P(win) recommended).")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="run95")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--stake-only", type=int, default=8)
    p.add_argument("--stake-weights", default="1,2,3,5,9,15,25,40")
    p.add_argument("--uniform-decks", action="store_true")

    p.add_argument("--cycles", type=int, default=10)
    p.add_argument("--games-per-cycle", type=int, default=2000)
    p.add_argument("--concurrent-games", type=int, default=128)
    p.add_argument("--max-search-workers", type=int, default=1024)
    p.add_argument("--env-threads", type=int, default=16)

    p.add_argument("--no-search-rounds", action="store_true")
    p.add_argument("--no-search-shops", action="store_true")
    p.add_argument("--gumbel-m", type=int, default=16)
    p.add_argument("--round-sim-budget", type=int, default=48)
    p.add_argument("--shop-sim-budget", type=int, default=64)
    p.add_argument("--shop-horizon-blinds", type=int, default=4)

    p.add_argument("--replay-capacity", type=int, default=500_000)
    p.add_argument("--distill-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--microbatch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-floor", type=float, default=1e-5)

    p.add_argument("--ppo-updates", type=int, default=25)
    p.add_argument("--ppo-num-envs", type=int, default=512)
    p.add_argument("--ppo-num-steps", type=int, default=64)
    p.add_argument("--ppo-lr", type=float, default=2.5e-5)
    p.add_argument("--ppo-anchor-kl", type=float, default=0.02)

    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--eval-seed", type=int, default=200_000)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-reorder-mask", action="store_true")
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
        gumbel_m=ns.gumbel_m,
        round_sim_budget=ns.round_sim_budget,
        shop_sim_budget=ns.shop_sim_budget,
        shop_horizon_blinds=ns.shop_horizon_blinds,
        replay_capacity=ns.replay_capacity,
        distill_steps_per_cycle=ns.distill_steps,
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
        reorder_mask=not ns.no_reorder_mask,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    run_ex_it(parse_args(argv))


if __name__ == "__main__":
    main()
