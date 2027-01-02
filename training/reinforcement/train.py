"""Main PPO Reinforcement Learning workflow for `az_run95` on the Rust Balatro simulator.

Usage:
    python -m training.reinforcement --weights training/weights/critic_run1/best.pt --name rl_run1
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..behavior_clone.dataset import DEFAULT_TRAJECTORIES_DIR
from ..metrics.logger import MetricsLogger
from ..metrics.plots import plot_rl_dashboard
from ..models.io import PRESETS, build_policy, save_checkpoint, unblock_joker_filters, unblock_reroll_boss, unblock_skip_blind
from ..sim.env import ACTIONS, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout
from ..sim.pool_builder import DEFAULT_POOL_CACHE_DIR
from .anchor import AnchorPolicy
from .collector import DoubleBufferedRolloutCollector, RolloutCollector
from .combat_weights import CombatWeightsEstimator
from .config import RLConfig, STAKE_NAMES, TRAINING_DIR, parse_stake_weights
from .crn_collector import AsyncCRNCollector, build_rare_synergy_pool
from .curriculum import TaskCurriculum
from .eval import evaluate_policy
from .ppo import PPOTrainer
from .search import detect_critic_is_pwin


def train_rl(cfg: RLConfig) -> dict[str, Any]:
    """Runs vectorized PPO training with 20% reseeded scraped mid-run starts and live dashboards."""
    device = torch.device(cfg.device)
    amp = bool(cfg.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    weights_dir = TRAINING_DIR / "weights" / f"rl_{cfg.name}"
    metrics_dir = TRAINING_DIR / "metrics" / f"rl_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = weights_dir / "ckpt.pt"
    resumed_payload: dict[str, Any] | None = None
    init_weights = cfg.weights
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
        aux_version=cfg.aux_version,
        critic_folds=cfg.critic_folds or None,
        multi_glob_tokens=(True if cfg.multi_glob_tokens else None),
        deck_seal_tokens=(True if cfg.deck_seal_tokens else None),
        ent_enc=(cfg.ent_enc if cfg.ent_enc != "id" else None),
        joker_filters=(True if cfg.joker_filters else None),
        joker_filter_direct=(True if cfg.joker_filter_direct else None),
        rc_skip_gate=(True if cfg.rc_skip_gate else None),
        luch_sell_gate=(True if cfg.luch_sell_gate else None),
        weights=init_weights,
        len_buckets=cfg.len_buckets,
        compile_model=cfg.compile_model,
        compile_mode=cfg.compile_mode,
    )

    peek_update = int(resumed_payload.get("state", {}).get("update", 0)) if resumed_payload is not None else 0
    if cfg.unblock_skip_prob > 0.0 and resumed_payload is None:
        unblock_skip_blind(net.model, cfg.unblock_skip_prob)
        unblock_reroll_boss(net.model, min(0.05, cfg.unblock_skip_prob))
        print(
            f"[RL:{cfg.name}] Unblocked SKIP_BLIND (p0={cfg.unblock_skip_prob:.1%}) "
            f"& REROLL_BOSS (p0={min(0.05, cfg.unblock_skip_prob):.1%}) logit priors",
            flush=True,
        )
    if cfg.unblock_joker_filters_prob > 0.0 and resumed_payload is None:
        unblock_joker_filters(net.model, cfg.unblock_joker_filters_prob)
        print(
            f"[RL:{cfg.name}] Unblocked TRIGGER_JOKER filters (p0={cfg.unblock_joker_filters_prob:.1%})",
            flush=True,
        )
    anchor: AnchorPolicy | None = None
    if cfg.anchor_kl_coef > 0.0 and not AnchorPolicy.should_release(cfg, peek_update):
        anchor_path = cfg.anchor_weights or cfg.weights or init_weights
        if not anchor_path:
            raise ValueError("Phase 3 anchor KL requires --anchor-weights or --weights when anchor_kl_coef > 0")
        anchor = AnchorPolicy(
            anchor_path,
            groups,
            device,
            len_buckets=cfg.len_buckets,
            multi_glob_tokens=(True if cfg.multi_glob_tokens else None),
            joker_filters=(True if cfg.joker_filters else None),
            joker_filter_direct=(True if cfg.joker_filter_direct else None),
            rc_skip_gate=(True if cfg.rc_skip_gate else None),
            luch_sell_gate=(True if cfg.luch_sell_gate else None),
            compile_model=cfg.compile_model,
            compile_mode=cfg.compile_mode,
        )
        anchor_is_fresh = Path(anchor_path).resolve() != ckpt_path.resolve()
        if cfg.unblock_skip_prob > 0.0 and anchor_is_fresh:
            unblock_skip_blind(anchor.model, cfg.unblock_skip_prob)
            unblock_reroll_boss(anchor.model, min(0.05, cfg.unblock_skip_prob))
        if cfg.unblock_joker_filters_prob > 0.0 and anchor_is_fresh:
            unblock_joker_filters(anchor.model, cfg.unblock_joker_filters_prob)
        print(
            f"[RL:{cfg.name}] Loaded frozen anchor policy from {anchor_path} "
            f"(anchor_kl={cfg.anchor_kl_coef:.4g}->{cfg.anchor_kl_end:.4g} over {cfg.anchor_kl_anneal_updates}u)",
            flush=True,
        )

    bu_anchor: AnchorPolicy | None = None
    if cfg.bu_kl_coef > 0.0 and cfg.bu_teacher_weights and not AnchorPolicy.should_release_bu(cfg, peek_update):
        bu_anchor = AnchorPolicy(cfg.bu_teacher_weights, groups, device, len_buckets=cfg.len_buckets)
        print(
            f"[RL:{cfg.name}] Loaded frozen BU macro KL teacher from {cfg.bu_teacher_weights} "
            f"(bu_kl={cfg.bu_kl_coef:.4g}->{cfg.bu_kl_end:.4g} over {cfg.bu_kl_anneal_updates}u)",
            flush=True,
        )

    trainer = PPOTrainer(cfg, net, device, anchor=anchor, bu_anchor=bu_anchor)
    trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=amp)

    start_update = 0
    total_steps = 0
    best_score = -1e9
    if resumed_payload is not None:
        if "opt" in resumed_payload:
            trainer.opt.load_state_dict(resumed_payload["opt"])
        if "algo" in resumed_payload:
            trainer.load_state_dict(resumed_payload["algo"])
        st = resumed_payload.get("state", {})
        start_update = int(st.get("update", 0))
        total_steps = int(st.get("steps", 0))
        best_score = float(st.get("best_score", -1e9))
        print(f"[RL:{cfg.name}] Resumed from {ckpt_path} at update={start_update} steps={total_steps:,}", flush=True)
    else:
        (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    if resumed_payload is not None and (metrics_dir / "config.json").exists():
        try:
            prev_cfg = json.loads((metrics_dir / "config.json").read_text(encoding="utf-8"))
        except Exception:
            prev_cfg = None
        if prev_cfg is not None:
            mismatches: list[str] = []
            if int(prev_cfg.get("num_steps", cfg.num_steps)) != int(cfg.num_steps):
                mismatches.append(f"num_steps: saved={prev_cfg.get('num_steps')} vs cli={cfg.num_steps}")
            if abs(float(prev_cfg.get("gae_lambda", cfg.gae_lambda)) - float(cfg.gae_lambda)) > 1e-6:
                mismatches.append(f"gae_lambda: saved={prev_cfg.get('gae_lambda')} vs cli={cfg.gae_lambda}")
            if abs(float(prev_cfg.get("gamma", cfg.gamma)) - float(cfg.gamma)) > 1e-6:
                mismatches.append(f"gamma: saved={prev_cfg.get('gamma')} vs cli={cfg.gamma}")
            if mismatches and not getattr(cfg, "allow_resume_mismatch", False):
                raise ValueError(
                    f"[PPO] Refusing `--resume` for `{cfg.name}` due to GAE horizon mismatch "
                    f"({', '.join(mismatches)}). Changing these mid-run alters bootstrap bias and can cause "
                    f"policy drift. Match the saved flags or pass `--allow-resume-mismatch` to override."
                )
            if (
                float(prev_cfg.get("adam_max_grad_norm", prev_cfg.get("max_grad_norm", 0.5))) != float(cfg.adam_max_grad_norm)
                or float(prev_cfg.get("muon_max_grad_norm", prev_cfg.get("max_grad_norm", 0.5))) != float(cfg.muon_max_grad_norm)
            ):
                print(
                    "[PPO WARNING] `--resume` detected a changed gradient-clip threshold while loading old Adam exp_avg_sq; "
                    "prefer a fresh optimizer (`--weights <ckpt>` without `--resume`) to avoid a transient Adam LR spike.",
                    flush=True,
                )

    dyn_reward = cfg.uses_dynamic_reward_shaping()
    use_async_collect = bool(
        cfg.async_collect
        and (not cfg.crn_mode)
        and (not cfg.combat_solver)
        and cfg.skip_explore_prob <= 0.0
        and cfg.num_envs >= 64
        and cfg.num_envs % 2 == 0
    )
    async_collector: DoubleBufferedRolloutCollector | None = None
    env: BalatroVecEnv | None = None
    curriculum: TaskCurriculum | None = None
    if use_async_collect:
        e_half = cfg.num_envs // 2
        # Leave CPU headroom for Python/CUDA/HandMasker so Rayon never starves the GPU dispatch thread.
        async_threads = min(cfg.env_threads, max(4, (os.cpu_count() or 16) - 4))
        env_a = BalatroVecEnv(
            e_half,
            stake=cfg.stake,
            max_steps=cfg.max_steps,
            endless_ante=cfg.endless_ante,
            reward_blind=1.0 if dyn_reward else cfg.reward_blind,
            reward_win=0.0 if dyn_reward else cfg.reward_win,
            reward_win_log=False if dyn_reward else cfg.win_log,
            reward_lose=0.0 if dyn_reward else cfg.reward_lose,
            reward_lose_partial=False if dyn_reward else cfg.reward_lose_partial,
            reward_skip_deferred=cfg.reward_skip_deferred,
            reward_money=(cfg.reward_mode == "money"),
            money_per_reward=cfg.money_per_reward,
            reward_best_score=(cfg.reward_mode == "best_score"),
            reorder_mask=cfg.reorder_mask,
            joker_filters=cfg.joker_filters,
            disable_softlocks=cfg.disable_softlocks,
            obs_hide_face_down=cfg.obs_hide_face_down,
            threads=async_threads,
            seed_start=cfg.seed + start_update * cfg.num_envs,
        )
        env_b = BalatroVecEnv(
            e_half,
            stake=cfg.stake,
            max_steps=cfg.max_steps,
            endless_ante=cfg.endless_ante,
            reward_blind=1.0 if dyn_reward else cfg.reward_blind,
            reward_win=0.0 if dyn_reward else cfg.reward_win,
            reward_win_log=False if dyn_reward else cfg.win_log,
            reward_lose=0.0 if dyn_reward else cfg.reward_lose,
            reward_lose_partial=False if dyn_reward else cfg.reward_lose_partial,
            reward_skip_deferred=cfg.reward_skip_deferred,
            reward_money=(cfg.reward_mode == "money"),
            money_per_reward=cfg.money_per_reward,
            reward_best_score=(cfg.reward_mode == "best_score"),
            reorder_mask=cfg.reorder_mask,
            joker_filters=cfg.joker_filters,
            disable_softlocks=cfg.disable_softlocks,
            obs_hide_face_down=cfg.obs_hide_face_down,
            threads=async_threads,
            seed_start=cfg.seed + start_update * cfg.num_envs + e_half,
        )
        cur_a = TaskCurriculum(
            env_a,
            seed=cfg.seed + start_update,
            stake=cfg.stake,
            stake_only=cfg.stake_only,
            stake_weights=cfg.stake_weights,
            emphasize_hard_decks=cfg.emphasize_hard_decks,
            decks=cfg.decks,
            start_frac=cfg.start_frac_at(start_update),
            start_reseed=cfg.start_reseed,
            trajectories_dir=cfg.trajectories_dir if max(cfg.start_frac, cfg.start_frac_end) > 0 else None,
            pool_cache_dir=cfg.pool_cache_dir if max(cfg.start_frac, cfg.start_frac_end) > 0 else None,
            start_min_ante=cfg.start_min_ante,
            start_max_ante=cfg.start_max_ante,
            max_points_per_run=cfg.max_points_per_run,
            max_pool_runs=cfg.max_pool_runs,
        )
        cur_b = TaskCurriculum(
            env_b,
            seed=cfg.seed + start_update + 10_000,
            stake=cfg.stake,
            stake_only=cfg.stake_only,
            stake_weights=cfg.stake_weights,
            emphasize_hard_decks=cfg.emphasize_hard_decks,
            decks=cfg.decks,
            start_frac=cfg.start_frac_at(start_update),
            start_reseed=cfg.start_reseed,
            start_min_ante=cfg.start_min_ante,
            start_max_ante=cfg.start_max_ante,
            max_points_per_run=cfg.max_points_per_run,
            max_pool_runs=cfg.max_pool_runs,
            pool_override=(cur_a.pool, cur_a.points) if cur_a.pool is not None else None,
        )
        env = env_a
        curriculum = cur_a
        print(f"[RL:{cfg.name}] Async double-buffered collector ON (2x{e_half} envs, threads={async_threads}, compile_mode={cfg.compile_mode})", flush=True)
    else:
        env = BalatroVecEnv(
            cfg.num_envs,
            stake=cfg.stake,
            max_steps=cfg.max_steps,
            endless_ante=cfg.endless_ante,
            reward_blind=1.0 if dyn_reward else cfg.reward_blind,
            reward_win=0.0 if dyn_reward else cfg.reward_win,
            reward_win_log=False if dyn_reward else cfg.win_log,
            reward_lose=0.0 if dyn_reward else cfg.reward_lose,
            reward_lose_partial=False if dyn_reward else cfg.reward_lose_partial,
            reward_skip_deferred=cfg.reward_skip_deferred,
            reward_money=(cfg.reward_mode == "money"),
            money_per_reward=cfg.money_per_reward,
            reward_best_score=(cfg.reward_mode == "best_score"),
            reorder_mask=cfg.reorder_mask,
            joker_filters=cfg.joker_filters,
            disable_softlocks=cfg.disable_softlocks,
            obs_hide_face_down=cfg.obs_hide_face_down,
            threads=cfg.env_threads,
            seed_start=cfg.seed + start_update * cfg.num_envs,
        )
        curriculum = TaskCurriculum(
            env,
            seed=cfg.seed + start_update,
            stake=cfg.stake,
            stake_only=cfg.stake_only,
            stake_weights=cfg.stake_weights,
            emphasize_hard_decks=cfg.emphasize_hard_decks,
            decks=cfg.decks,
            start_frac=cfg.start_frac_at(start_update),
            start_reseed=cfg.start_reseed,
            trajectories_dir=cfg.trajectories_dir if max(cfg.start_frac, cfg.start_frac_end) > 0 else None,
            pool_cache_dir=cfg.pool_cache_dir if max(cfg.start_frac, cfg.start_frac_end) > 0 else None,
            start_min_ante=cfg.start_min_ante,
            start_max_ante=cfg.start_max_ante,
            max_points_per_run=cfg.max_points_per_run,
            max_pool_runs=cfg.max_pool_runs,
        )
    w_est = (
        CombatWeightsEstimator(
            net.model,
            device,
            cfg.num_envs,
            critic_is_pwin=bool(cfg.pwin_mode or cfg.critic_type == "hl_gauss_pwin" or detect_critic_is_pwin(init_weights)),
            amp=amp,
        )
        if (cfg.combat_solver and cfg.dynamic_combat_weights)
        else None
    )
    crn_collector: AsyncCRNCollector | None = None
    collector: RolloutCollector | None = None
    if cfg.crn_mode:
        pool_b = (
            build_rare_synergy_pool(stake=cfg.stake, seed=cfg.seed + 777, decks=cfg.decks)
            if cfg.pool_b_frac > 0.0
            else None
        )
        frozen_phase_net = None
        if cfg.train_phase != "all":
            fp_w = str(getattr(cfg, "frozen_phase_weights", "") or "").strip()
            if fp_w:
                frozen_phase_net = build_policy(groups, device, weights=fp_w, len_buckets=cfg.len_buckets, multi_glob_tokens=None, compile_model=False)
                frozen_phase_net.model.eval()
                frozen_phase_net.model.requires_grad_(False)
            elif anchor is not None:
                frozen_phase_net = type("_FrozenRef", (), {"model": anchor.model, "pick_roll": anchor.pick_fn})()
            print(f"[RL:{cfg.name}] Phase-split training active: train_phase={cfg.train_phase} frozen_counterpart={'custom' if fp_w else ('anchor' if anchor is not None else 'NONE')}", flush=True)
        crn_collector = AsyncCRNCollector(
            env,
            net,
            device,
            curriculum,
            amp=amp,
            seed=cfg.seed + start_update,
            crn_k=cfg.crn_k,
            crn_rloo_weight=cfg.crn_rloo_weight,
            crn_phase_lambda=cfg.crn_phase_lambda,
            max_ep_steps=cfg.crn_max_ep_steps,
            pool_b=pool_b,
            pool_b_frac=cfg.pool_b_frac,
            skip_explore_prob=cfg.skip_explore_prob,
            toggle_cost=cfg.toggle_cost,
            unneeded_reorder_penalty=cfg.unneeded_reorder_penalty,
            lethal_generic_play_penalty=cfg.lethal_generic_play_penalty,
            reward_win=cfg.reward_win,
            reward_lose=cfg.reward_lose,
            combat_solver=cfg.combat_solver,
            full_combat=cfg.full_combat,
            fast_guard=cfg.fast_guard,
            combat_weights_estimator=w_est,
            mask_solver_actor=cfg.mask_solver_actor,
            macro_temp=cfg.macro_temp,
            crn_dapo=cfg.crn_dapo,
            dapo_drop_zero_frac=cfg.dapo_drop_zero_frac,
            train_phase=cfg.train_phase,
            frozen_phase_model=(frozen_phase_net.model if frozen_phase_net is not None else None),
            frozen_phase_pick_fn=(getattr(frozen_phase_net, "pick_roll", None) if frozen_phase_net is not None else None),
        )
        crn_collector.reset()
        batch_steps = max(cfg.num_envs * cfg.num_steps, int(cfg.crn_batch_steps))
    elif use_async_collect:
        async_collector = DoubleBufferedRolloutCollector(
            (env_a, env_b),
            net,
            device,
            (cur_a, cur_b),
            amp=amp,
            seed=cfg.seed + start_update,
            log_dir=metrics_dir,
            dynamic_reward_shaping=dyn_reward,
            reward_blind=cfg.reward_blind_at(start_update),
            reward_win=cfg.reward_win,
            reward_lose=cfg.reward_lose,
            toggle_cost=cfg.toggle_cost,
            unneeded_reorder_penalty=cfg.unneeded_reorder_penalty,
            lethal_generic_play_penalty=cfg.lethal_generic_play_penalty,
            skip_explore_prob=cfg.skip_explore_prob,
            mech_bonus_coef=cfg.mech_bonus_at(start_update),
            mech_bonus_ep_cap=cfg.mech_bonus_ep_cap,
        )
        async_collector.reset()
        batch_steps = cfg.num_envs * cfg.num_steps
    else:
        collector = RolloutCollector(
            env,
            net,
            device,
            curriculum,
            amp=amp,
            seed=cfg.seed + start_update,
            log_dir=metrics_dir,
            dynamic_reward_shaping=dyn_reward,
            reward_blind=cfg.reward_blind_at(start_update),
            reward_win=cfg.reward_win,
            reward_lose=cfg.reward_lose,
            toggle_cost=cfg.toggle_cost,
            unneeded_reorder_penalty=cfg.unneeded_reorder_penalty,
            lethal_generic_play_penalty=cfg.lethal_generic_play_penalty,
            skip_explore_prob=cfg.skip_explore_prob,
            mech_bonus_coef=cfg.mech_bonus_at(start_update),
            mech_bonus_ep_cap=cfg.mech_bonus_ep_cap,
            combat_solver=cfg.combat_solver,
            full_combat=cfg.full_combat,
            fast_guard=cfg.fast_guard,
            combat_weights_estimator=w_est,
            mask_solver_actor=cfg.mask_solver_actor,
            macro_temp=cfg.macro_temp,
            crn_dapo=cfg.crn_dapo,
            dapo_drop_zero_frac=cfg.dapo_drop_zero_frac,
        )
        collector.reset()
        batch_steps = cfg.num_envs * cfg.num_steps

    logger = MetricsLogger(metrics_dir, resume=(resumed_payload is not None), resume_step=total_steps if resumed_payload else None)
    history: list[dict[str, Any]] = list(logger.rows)
    latest_eval_decks: dict[str, float] | None = None

    max_updates = max(start_update + 1, math.ceil(cfg.total_steps / batch_steps))
    lr0, lr_floor, _ = cfg.resolved_lr()
    if cfg.stake_only:
        stake_desc = f"stake={STAKE_NAMES[cfg.stake_only - 1]}({cfg.stake_only})"
    else:
        tot_w = sum(cfg.stake_weights)
        stake_desc = "stakes=" + "/".join(
            f"{STAKE_NAMES[i][0]}:{100.0 * w / tot_w:.0f}%" for i, w in enumerate(cfg.stake_weights)
        )
    print(
        f"[RL:{cfg.name}] preset={cfg.preset} num_envs={cfg.num_envs} num_steps={cfg.num_steps} "
        f"threads={cfg.env_threads} {stake_desc} start_frac={cfg.start_frac:.0%} (reseed={cfg.start_reseed}) "
        f"lr={lr0:.2e}->floor={lr_floor:.2e} target_updates={max_updates}",
        flush=True,
    )

    try:
        for update in range(start_update + 1, max_updates + 1):
            t0 = time.perf_counter()
            curriculum.set_start_frac(cfg.start_frac_at(update - 1))
            r_blind_now = cfg.reward_blind_at(update - 1)
            mech_bonus_now = cfg.mech_bonus_at(update - 1)
            lr_now = trainer.begin_update(update - 1, total_steps)

            if crn_collector is not None:
                batch_obj, roll = crn_collector.collect_batch(batch_steps, update)
                step_inc = int(roll.get("env_steps", batch_steps))
                total_steps += step_inc
                ppo_metrics = trainer.update_from_batch(batch_obj, update)
                del batch_obj
            elif async_collector is not None:
                async_collector.set_start_frac(cfg.start_frac_at(update - 1))
                async_collector.set_reward_blind(r_blind_now)
                async_collector.set_mech_bonus(mech_bonus_now)
                roll = async_collector.collect(trainer.buffer, cfg.num_steps, update)  # type: ignore[arg-type]
                step_inc = batch_steps
                total_steps += step_inc
                ppo_metrics = trainer.update(async_collector.last_x, update)
            else:
                assert collector is not None
                collector.set_reward_blind(r_blind_now)
                collector.set_mech_bonus(mech_bonus_now)
                roll = collector.collect(trainer.buffer, cfg.num_steps, update)  # type: ignore[arg-type]
                step_inc = batch_steps
                total_steps += step_inc
                ppo_metrics = trainer.update(collector.last_x, update)

            dt = max(1e-6, time.perf_counter() - t0)
            sps = step_inc / dt
            cur = async_collector.rolling_stats() if async_collector is not None else curriculum.rolling_stats()

            row: dict[str, Any] = {
                "update": update,
                "steps": total_steps,
                "lr": lr_now,
                "win_fresh": cur["win_fresh"],
                "win_fresh_gold": cur["win_fresh_gold"],
                "ante_fresh": cur["ante_fresh"],
                "ante_fresh_gold": cur["ante_fresh_gold"],
                "win_pool": cur["win_pool"],
                "ante_pool": cur["ante_pool"],
                "ante_gain_pool": cur["ante_gain_pool"],
                "start_share": cur["start_share"],
                "fresh_games": cur["fresh_games_total"],
                "pool_games": cur["pool_games_total"],
                "blinds_per_game": roll["blinds_per_game"],
                "mean_ep_return": roll["mean_ep_return"],
                "reward_blind": r_blind_now,
                "illegal": roll["illegal"],
                "dead_ends": roll["dead_ends"],
                "games": roll["games"],
                "sps": sps,
                **ppo_metrics,
                "act_play_share": roll["act_play_share"],
                "act_disc_share": roll["act_disc_share"],
                "act_shop_share": roll["act_shop_share"],
                "act_jmove_share": roll["act_jmove_share"],
                "act_jfilter_share": roll.get("act_jfilter_share", 0.0),
                "reorder_unneeded_share": roll["reorder_unneeded_share"],
                "lethal_generic_misses": roll["lethal_generic_misses"],
                "skip_rate": roll["skip_rate"],
                "mc_rmse": roll.get("mc_rmse", float("nan")),
                "mc_brier": roll.get("mc_brier", float("nan")),
                "mc_r2": roll.get("mc_r2", float("nan")),
                "crn_nonzero_std_frac": roll.get("crn_nonzero_std_frac", float("nan")),
                "crn_rho_seed": roll.get("crn_rho_seed", float("nan")),
                "pool_b_games": roll.get("pool_b_games", 0.0),
                "solver_override_share": roll.get("solver_override_share", 0.0),
                "actor_active_share": roll.get("actor_active_share", 1.0),
                "mech_bonus_coef": mech_bonus_now,
                "mech_bonus_mean": roll.get("mech_bonus_mean", 0.0),
                "mech_dna": roll.get("mech_dna", 0.0),
                "mech_rc": roll.get("mech_rc", 0.0),
                "mech_dag": roll.get("mech_dag", 0.0),
                "mech_trd": roll.get("mech_trd", 0.0),
                "mech_six": roll.get("mech_six", 0.0),
                "mech_sq": roll.get("mech_sq", 0.0),
                "mech_face": roll.get("mech_face", 0.0),
                "mech_todo": roll.get("mech_todo", 0.0),
                "mech_run": roll.get("mech_run", 0.0),
                "mech_htr": roll.get("mech_htr", 0.0),
                "mech_cas": roll.get("mech_cas", 0.0),
                "mech_wee": roll.get("mech_wee", 0.0),
                "mech_luch": roll.get("mech_luch", 0.0),
                "mech_bp": roll.get("mech_bp", 0.0),
            }

            if cfg.eval_episodes > 0 and cfg.eval_every > 0 and (update % cfg.eval_every == 0 or update == max_updates):
                eval_decks = (
                    tuple(d.strip() for d in str(cfg.decks).split(",") if d.strip())
                    if str(cfg.decks).strip()
                    else DECKS
                )
                ev_main_net = frozen_phase_net if (cfg.train_phase == "combat" and frozen_phase_net is not None) else net
                ev_combat_net = (
                    net
                    if (cfg.train_phase == "combat" and frozen_phase_net is not None)
                    else (frozen_phase_net if (cfg.train_phase == "macro" and frozen_phase_net is not None) else None)
                )
                ev_res = evaluate_policy(
                    ev_main_net,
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
                    full_combat=cfg.full_combat,
                    combat_weights=cfg.dynamic_combat_weights,
                    combat_net=ev_combat_net,
                    include_sampled=True,
                )
                row["eval_greedy_win"] = ev_res["greedy_win"]
                row["eval_greedy_ante"] = ev_res["greedy_ante"]
                row["eval_sampled_win"] = ev_res["sampled_win"]
                latest_eval_decks = {d: float(v["win_rate"]) for d, v in ev_res["greedy_per_deck"].items()}
                (metrics_dir / "eval_decks.json").write_text(json.dumps(ev_res, indent=2), encoding="utf-8")

            logger.log(row)
            history.append(row)

            # Track `best.pt` strictly on fixed-seed Gold greedy eval when enabled
            # (never mixing All-Stakes rolling winrate into the same `best_score` scale).
            eval_enabled = cfg.eval_episodes > 0 and cfg.eval_every > 0
            best_path = weights_dir / "best.pt"
            state_blob = {"update": update, "steps": total_steps, "best_score": best_score}
            should_save_best = False
            if eval_enabled:
                if "eval_greedy_win" in row and math.isfinite(row["eval_greedy_win"]):
                    score = row["eval_greedy_win"] * 100.0 + row["eval_greedy_ante"] * 0.1
                    if score >= best_score:
                        best_score = score
                        should_save_best = True
                elif not best_path.exists():
                    should_save_best = True
            else:
                gold_ok = math.isfinite(cur["win_fresh_gold"])
                score = (
                    cur["win_fresh_gold"] * 100.0 + (cur["ante_fresh_gold"] if math.isfinite(cur["ante_fresh_gold"]) else 0.0)
                    if gold_ok
                    else (
                        (cur["win_fresh"] * 100.0 if math.isfinite(cur["win_fresh"]) else 0.0)
                        + (cur["ante_fresh"] if math.isfinite(cur["ante_fresh"]) else 0.0)
                    )
                )
                if score >= best_score or not best_path.exists():
                    best_score = score
                    should_save_best = True

            if should_save_best:
                state_blob["best_score"] = best_score
                save_checkpoint(
                    best_path,
                    net.model,
                    net.config,
                    opt=trainer.opt,
                    state=state_blob,
                    extra={"algo": trainer.state_dict(), "rl_metrics": row},
                )

            if update % cfg.save_every == 0 or update == max_updates:
                save_checkpoint(
                    ckpt_path,
                    net.model,
                    net.config,
                    opt=trainer.opt,
                    state=state_blob,
                    extra={"algo": trainer.state_dict(), "rl_metrics": row},
                )
                save_checkpoint(
                    weights_dir / "last.pt",
                    net.model,
                    net.config,
                    state=state_blob,
                    extra={"rl_metrics": row},
                )
            if cfg.keep_ckpt_every > 0 and update % cfg.keep_ckpt_every == 0:
                save_checkpoint(
                    weights_dir / f"ckpt_{update:06d}.pt",
                    net.model,
                    net.config,
                    opt=trainer.opt,
                    state=state_blob,
                    extra={"algo": trainer.state_dict()},
                )

            if update == start_update + 1 or update % 5 == 0 or update == max_updates:
                deck_rates_plot = latest_eval_decks or cur["deck_win_rates"] or None
                stake_label = (
                    STAKE_NAMES[cfg.stake_only - 1]
                    if cfg.stake_only
                    else "Weighted All-Stakes (40% Gold / 25% Orange / ... / 1% White)"
                )
                plot_rl_dashboard(
                    metrics_dir / "rl_dashboard.png",
                    history,
                    deck_win_rates=deck_rates_plot,
                    title=f"AnteZero PPO ({cfg.name}) — {cfg.preset} | {stake_label} + {cfg.start_frac:.0%} Pool",
                    multi_stake=(cfg.stake_only == 0),
                )
                stake_lines = ["| Stake | Fresh Share | Fresh Win Rate |", "|---|---|---|"]
                for s_name in STAKE_NAMES:
                    sh = cur["stake_shares"].get(s_name, 0.0)
                    wr_val = cur["stake_win_rates"].get(s_name)
                    wr_txt = f"{wr_val:.2%}" if wr_val is not None else "n/a"
                    stake_lines.append(f"| {s_name} | {sh:.1%} | {wr_txt} |")
                logger.write_summary(
                    f"PPO RL Summary — `{cfg.name}`",
                    {
                        "Preset": cfg.preset,
                        "Stake Schedule": stake_label,
                        "Update": f"{update}/{max_updates}",
                        "Total Env Steps": f"{total_steps:,}",
                        "Fresh Win% (Weighted All Stakes)": f"{cur['win_fresh']:.2%}" if math.isfinite(cur["win_fresh"]) else "n/a",
                        "Fresh Win% (Gold Stake Only)": f"{cur['win_fresh_gold']:.2%}" if math.isfinite(cur["win_fresh_gold"]) else "n/a",
                        "Fresh Mean Ante": cur["ante_fresh"],
                        "Pool Start Win%": f"{cur['win_pool']:.2%}" if math.isfinite(cur["win_pool"]) else "n/a",
                        "Explained Variance": ppo_metrics["explained_var"],
                        "Entropy": ppo_metrics["ent"],
                        "Approx KL": ppo_metrics["kl"],
                        "Throughput": f"{sps:,.0f} steps/s",
                        "Best Checkpoint": str(weights_dir / "best.pt"),
                    },
                    extra_sections=[("Fresh Performance by Stake", stake_lines)],
                )

            if update == start_update + 1 or update % 10 == 0 or update == max_updates:
                wf = f"{cur['win_fresh']:.1%}" if math.isfinite(cur["win_fresh"]) else "n/a"
                wg = f"{cur['win_fresh_gold']:.1%}" if math.isfinite(cur["win_fresh_gold"]) else "n/a"
                wp = f"{cur['win_pool']:.1%}" if math.isfinite(cur["win_pool"]) else "n/a"
                af = f"{cur['ante_fresh']:.2f}" if math.isfinite(cur["ante_fresh"]) else "n/a"
                mc_str = f" rmse={row['mc_rmse']:.3f}" if math.isfinite(row.get("mc_rmse", float("nan"))) else ""
                print(
                    f"[RL:{cfg.name}] upd {update:04d} ({total_steps/1e6:.2f}M) | "
                    f"win_fresh={wf} gold={wg} (A{af}) win_pool={wp} | "
                    f"EV={ppo_metrics['explained_var']:.3f}{mc_str} kl={ppo_metrics['kl']:.4f} ent={ppo_metrics['ent']:.3f} "
                    f"gn={ppo_metrics.get('grad_norm_muon', 0.0):.2f}/{ppo_metrics.get('grad_norm_adam', 0.0):.2f} | "
                    f"lr={lr_now:.1e} | {sps:,.0f} sps",
                    flush=True,
                )
    finally:
        if async_collector is not None:
            async_collector.close()
        elif env is not None:
            env.close()

    return {
        "weights_dir": str(weights_dir),
        "metrics_dir": str(metrics_dir),
        "best_checkpoint": str(weights_dir / "best.pt"),
        "ckpt_path": str(ckpt_path),
        "dashboard": str(metrics_dir / "rl_dashboard.png"),
        "total_steps": total_steps,
        "last_row": history[-1],
    }


def parse_args(argv: list[str] | None = None) -> RLConfig:
    p = argparse.ArgumentParser(description="Train AnteZero az_run95 PPO RL on Rust simulator.")
    p.add_argument("--name", default="default", help="Run identifier -> weights/rl_<name> & metrics/rl_<name>.")
    p.add_argument("--weights", default=None, help="Pretrained checkpoint to initialize from (BC or Critic Warmup).")
    p.add_argument("--resume", action="store_true", help="Resume optimizer, schedules, and step counts from `ckpt.pt`.")
    p.add_argument("--allow-resume-mismatch", action="store_true", help="Allow `--resume` even if `num_steps`, `gae_lambda`, or `gamma` differ from saved config.json.")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="run95")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--trajectories-dir", default=str(DEFAULT_TRAJECTORIES_DIR))
    p.add_argument("--pool-cache-dir", default=str(DEFAULT_POOL_CACHE_DIR))
    p.add_argument("--max-pool-runs", type=int, default=None)
    p.add_argument("--start-min-ante", type=int, default=1)
    p.add_argument("--start-max-ante", type=int, default=8)
    p.add_argument("--max-points-per-run", type=int, default=16)
    p.add_argument("--start-frac", type=float, default=0.20, help="Fraction of starts from scraped trajectories (0.20).")
    p.add_argument("--start-frac-end", type=float, default=0.0)
    p.add_argument("--start-frac-anneal-updates", type=int, default=20000)
    p.add_argument("--no-start-reseed", action="store_true", help="Disable RNG/hidden-state reseeding on pooled starts.")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--env-threads", type=int, default=16)
    p.add_argument("--stake", type=int, default=8, help="Benchmark evaluation stake (8 = Gold).")
    p.add_argument(
        "--stake-weights",
        default="1,2,3,5,9,15,25,40",
        help="8 sampling weights across stakes 1..8 (White..Gold), default: 1,2,3,5,9,15,25,40.",
    )
    p.add_argument("--stake-only", type=int, default=0, help="0 = all stakes weighted; 1..8 = single stake only.")
    p.add_argument("--uniform-decks", action="store_true", help="Sample all 15 decks uniformly instead of 2x Black/Plasma.")
    p.add_argument("--decks", default="", help="Optional comma-separated deck allowlist (e.g. b_black,b_nebula).")
    p.add_argument("--clip-high", type=float, default=0.0, help="Optional DAPO upper PPO clip ratio (0 = symmetric clip).")
    p.add_argument("--total-steps", type=int, default=131_072_000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--microbatch-size", type=int, default=4096)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-floor", type=float, default=None)
    p.add_argument("--lr-decay-updates", type=int, default=800)
    p.add_argument("--lr-warmup-updates", type=int, default=0)
    p.add_argument("--shop-preview-lr-mult", type=float, default=1.0, help="LR multiplier for shop_preview.* Adam group.")
    p.add_argument("--max-grad-norm", type=float, default=None, help="Optional uniform grad-clip override.")
    p.add_argument("--muon-max-grad-norm", type=float, default=None, help="Gradient norm clip for Muon trunk (default 2.0).")
    p.add_argument("--adam-max-grad-norm", type=float, default=None, help="Gradient norm clip for Adam heads/embeds (default 1.0).")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-target", type=float, default=0.0)
    p.add_argument("--ent-target-end", type=float, default=-1.0)
    p.add_argument("--ent-target-anneal-updates", type=int, default=0)
    p.add_argument("--ent-start", type=int, default=500)
    p.add_argument("--ent-coef-min", type=float, default=1e-4)
    p.add_argument("--ent-coef-max", type=float, default=0.05)
    p.add_argument("--toggle-cost", type=float, default=0.0, help="Universal reward penalty per REORDER_JOKERS step.")
    p.add_argument("--unneeded-reorder-penalty", type=float, default=0.0)
    p.add_argument("--lethal-generic-play-penalty", type=float, default=0.0, help="Penalty when picking generic ACT_PLAY while a declared lethal PLAY_* is legal.")
    p.add_argument("--unblock-skip-prob", type=float, default=0.0)
    p.add_argument("--unblock-joker-filters-prob", type=float, default=0.0, help="Unblock jmove_gate & JOKER_FRONT_ on policy+anchor to target TRIGGER_JOKER probability.")
    p.add_argument("--rc-skip-gate", action="store_true", help="Enable learnable Red Card SKIP_PACK gate (p0=15%% when active j_red_card in OpenPack).")
    p.add_argument("--luch-sell-gate", action="store_true", help="Enable learnable Luchador active-boss SELL_JOKER gate (p0=15%% when non-eternal j_luchador on active boss).")
    p.add_argument("--skip-explore-prob", type=float, default=0.0, help="Tag-targeted SKIP_BLIND exploration probability on Ante 1-3 strong tags.")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--critic-type", choices=("scalar", "hl_gauss", "hl_gauss_pwin"), default=None)
    p.add_argument("--critic-folds", type=int, default=0, help="Enable E-fold cross-fitted critic heads (>=2).")
    p.add_argument("--multi-glob-tokens", action="store_true", help="Enable/migrate to 4-token split global stem.")
    p.add_argument("--deck-seal-tokens", action="store_true", help="Add 4 summary tokens for Gold/Red/Blue/Purple deck seals.")
    p.add_argument("--ent-enc", choices=("id", "rolemat"), default="id", help="Entity encoder: plain id table or declarative rolemat.")
    p.add_argument("--aux-heads", action="store_true", help="Enable unbiased P(win)/P(ante)/dollars aux heads.")
    p.add_argument("--aux-version", type=int, default=None, help="Aux head version (1=legacy, 2=7-Ante survival).")
    p.add_argument("--aux-coef", type=float, default=0.25)
    p.add_argument("--critic-warmup-updates", type=int, default=None, help="Critic+aux-only updates before full PPO.")
    p.add_argument("--critic-warmup-lr", type=float, default=0.0, help="Optional higher LR for trunk-frozen critic warmup.")

    # Phase E1: Async Full-Episode Stream-Keyed CRN Dr. GRPO + Pool B
    p.add_argument("--crn-mode", action="store_true", help="Enable async full-episode Stream-Keyed CRN Dr. GRPO.")
    p.add_argument("--crn-k", type=int, default=4, help="Siblings per shared-seed CRN group.")
    p.add_argument("--crn-batch-steps", type=int, default=131_072, help="Completed steps per CRN PPO update.")
    p.add_argument("--crn-rloo-weight", type=float, default=0.5, help="Blend weight on centered RLOO advantage vs Phase-TD.")
    p.add_argument("--crn-phase-lambda", type=float, default=0.95, help="Blind-boundary lambda for Phase-TD(lambda).")
    p.add_argument("--crn-max-ep-steps", type=int, default=750, help="Max steps per full episode before safety cap.")
    p.add_argument("--crn-dapo", action="store_true", help="Mask zero-contrast CRN seed groups out of actor PG/entropy.")
    p.add_argument("--dapo-drop-zero-frac", type=float, default=0.0, help="Drop obs buffers on this fraction of zero-contrast CRN groups on completion (DAPO dynamic sampling).")
    p.add_argument("--train-phase", choices=("all", "macro", "combat"), default="all", help="Phase-split decoupled training: route the opposite phase to a frozen counterpart network.")
    p.add_argument("--frozen-phase-weights", default="", help="Optional separate checkpoint for the frozen phase counterpart (defaults to --anchor-weights).")
    p.add_argument("--macro-temp", type=float, default=1.0, help="Boltzmann exploration temperature on Shop/BlindSelect/Pack steps in CRN mode.")
    p.add_argument("--no-dr-grpo", action="store_true", help="Disable constant-scale Dr. GRPO advantage scaling.")
    p.add_argument("--dr-grpo-adv-scale", type=float, default=0.35, help="Constant divisor for Dr. GRPO advantages.")
    p.add_argument("--pool-b-frac", type=float, default=0.15, help="Fraction of CRN groups drawn from Pool B rare-synergy starts.")

    # Phase E2: Solver-Coupled Co-Training, Dynamic Critic Combat Weights & MC Critic Blend
    p.add_argument("--combat-solver", action="store_true", help="Run zero-peeking Rust combat solver inside RL rollouts & eval.")
    p.add_argument("--full-combat", action="store_true", help="Use full Regime A+B Rust combat oracle (masks solver-handled steps out of actor PG).")
    p.add_argument("--dynamic-combat-weights", action="store_true", help="Feed batched GPU critic finite-difference CombatEconWeights into Rust solver.")
    p.add_argument("--v-mc-blend", type=float, default=None, help="Direct MC outcome target blend weight for distributional/scalar value loss (0..1).")
    p.add_argument("--no-fast-guard", action="store_true", help="Disable fast_guard (enable slower Ante <= 2 CRN-24 discard sim).")
    p.add_argument("--bu-teacher-weights", default="", help="Frozen BU Macro-BC teacher checkpoint for on-policy macro KL anchoring.")
    p.add_argument("--bu-kl-coef", type=float, default=0.0)
    p.add_argument("--bu-kl-end", type=float, default=0.0)
    p.add_argument("--bu-kl-anneal-updates", type=int, default=200)
    p.add_argument("--no-mask-solver-actor", action="store_true", help="Do not mask actor PG/entropy on combat-solver-controlled steps (default already unmasked).")

    # Phase 3: P(win) objective, reward annealing & anchor KL
    p.add_argument(
        "--pwin-mode",
        action="store_true",
        help="Phase 3 preset: endless_ante=8, reward_win=1.0, no win_log/partial, reward_blind 0.5->0.0, gae_lambda=0.98, hl_gauss+aux, anchor KL.",
    )
    p.add_argument("--endless-ante", type=int, default=None)
    p.add_argument("--reward-blind", type=float, default=None)
    p.add_argument("--reward-blind-end", type=float, default=None)
    p.add_argument("--reward-blind-anneal-updates", type=int, default=None)
    p.add_argument("--reward-win", type=float, default=None)
    p.add_argument("--reward-lose", type=float, default=None)
    p.add_argument("--no-reward-lose-partial", action="store_true")
    p.add_argument("--no-win-log", action="store_true")
    p.add_argument("--gae-lambda", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--anchor-weights", default=None, help="Frozen Phase-2 checkpoint for transition KL penalty.")
    p.add_argument("--anchor-kl-coef", type=float, default=None)
    p.add_argument("--anchor-kl-end", type=float, default=None)
    p.add_argument("--anchor-kl-anneal-updates", type=int, default=None)

    p.add_argument("--target-kl", type=float, default=0.0012)
    p.add_argument("--kl-start", type=int, default=2000)
    p.add_argument("--share-ctl", action="store_true", help="Enable gradient-share controller for vf_coef.")
    p.add_argument("--share-vf-target", type=float, default=0.5)
    p.add_argument("--share-vf-min", type=float, default=0.005)
    p.add_argument("--share-every", type=int, default=8, help="Measure gradient-share norms every N updates.")
    p.add_argument("--share-ent-ctl", action="store_true", help="Also let share_ctl adapt ent_coef.")
    p.add_argument("--share-start", type=int, default=0)
    p.add_argument("--no-reorder-mask", action="store_true", help="Disable static joker reorder masking.")
    p.add_argument("--joker-filters", action="store_true", help="Enable zero-cost TRIGGER_JOKER play/discard filters.")
    p.add_argument("--joker-filter-direct", action="store_true", help="Replace global jmove_gate with per-joker lse_other-centered direct logits (requires --joker-filters).")
    p.add_argument("--mech-bonus-coef", type=float, default=0.0, help="Temporary per-trigger mechanic shaping bonus (e.g. 0.005, annealed to 0).")
    p.add_argument("--mech-bonus-anneal-updates", type=int, default=2500, help="Updates to linearly anneal --mech-bonus-coef to 0.0.")
    p.add_argument("--mech-bonus-ep-cap", type=float, default=0.03, help="Hard per-episode cap on total mechanic shaping bonus (<=0.03 keeps hl_gauss_pwin unclipped).")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--eval-seed", type=int, default=200_000)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor/Triton on Linux/WSL2).")
    p.add_argument("--compile-mode", choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead"), default="default", help="torch.compile mode.")
    p.add_argument("--async-collect", action="store_true", help="Enable opt-in double-buffered async CPU/GPU rollout collector (recommended only with T>=64).")
    p.add_argument("--no-async-collect", action="store_true", help="Disable double-buffered async CPU/GPU rollout collector (now default).")
    p.add_argument("--buf-device", default="", help="Set `cpu` if low on VRAM; empty keeps obs buffer on GPU.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    base = RLConfig()
    if ns.pwin_mode:
        endless_ante = 8
        reward_blind = 0.5
        reward_blind_end = 0.0
        reward_blind_anneal_updates = 750
        reward_win = 1.0
        reward_lose = 0.0
        reward_lose_partial = False
        win_log = False
        gae_lambda = 0.98
        critic_type = "hl_gauss"
        aux_heads = True
        anchor_kl_coef = 0.02
        anchor_kl_end = 0.0
        anchor_kl_anneal_updates = 1000
        critic_warmup_updates = 150
    else:
        endless_ante = base.endless_ante
        reward_blind = base.reward_blind
        reward_blind_end = base.reward_blind_end
        reward_blind_anneal_updates = base.reward_blind_anneal_updates
        reward_win = base.reward_win
        reward_lose = base.reward_lose
        reward_lose_partial = base.reward_lose_partial
        win_log = base.win_log
        gae_lambda = base.gae_lambda
        critic_type = base.critic_type
        aux_heads = base.aux_heads
        anchor_kl_coef = base.anchor_kl_coef
        anchor_kl_end = base.anchor_kl_end
        anchor_kl_anneal_updates = base.anchor_kl_anneal_updates
        critic_warmup_updates = base.critic_warmup_updates

    # Explicit flags override `--pwin-mode` preset cleanly
    if ns.endless_ante is not None:
        endless_ante = ns.endless_ante
    if ns.reward_blind is not None:
        reward_blind = ns.reward_blind
    if ns.reward_blind_end is not None:
        reward_blind_end = ns.reward_blind_end
    if ns.reward_blind_anneal_updates is not None:
        reward_blind_anneal_updates = ns.reward_blind_anneal_updates
    if ns.reward_win is not None:
        reward_win = ns.reward_win
    if ns.reward_lose is not None:
        reward_lose = ns.reward_lose
    if ns.no_reward_lose_partial:
        reward_lose_partial = False
    if ns.no_win_log:
        win_log = False
    if ns.gae_lambda is not None:
        gae_lambda = ns.gae_lambda
    gamma = ns.gamma if ns.gamma is not None else base.gamma
    if ns.critic_type is not None:
        critic_type = ns.critic_type
    if ns.aux_heads:
        aux_heads = True
    aux_version = ns.aux_version if ns.aux_version is not None else (2 if ns.critic_type == "hl_gauss_pwin" else base.aux_version)
    if ns.critic_warmup_updates is not None:
        critic_warmup_updates = ns.critic_warmup_updates
    if ns.anchor_kl_coef is not None:
        anchor_kl_coef = ns.anchor_kl_coef
    if ns.anchor_kl_end is not None:
        anchor_kl_end = ns.anchor_kl_end
    if ns.anchor_kl_anneal_updates is not None:
        anchor_kl_anneal_updates = ns.anchor_kl_anneal_updates
    muon_clip = (
        ns.muon_max_grad_norm
        if ns.muon_max_grad_norm is not None
        else (ns.max_grad_norm if ns.max_grad_norm is not None else base.muon_max_grad_norm)
    )
    adam_clip = (
        ns.adam_max_grad_norm
        if ns.adam_max_grad_norm is not None
        else (ns.max_grad_norm if ns.max_grad_norm is not None else base.adam_max_grad_norm)
    )
    uniform_clip = ns.max_grad_norm if ns.max_grad_norm is not None else base.max_grad_norm
    v_mc_blend = (
        float(ns.v_mc_blend)
        if ns.v_mc_blend is not None
        else (0.35 if (ns.combat_solver and ns.crn_mode) else base.v_mc_blend)
    )

    return RLConfig(
        name=ns.name,
        weights=ns.weights,
        resume=ns.resume,
        preset=ns.preset,
        seed=ns.seed,
        trajectories_dir=ns.trajectories_dir,
        pool_cache_dir=ns.pool_cache_dir,
        max_pool_runs=ns.max_pool_runs,
        start_min_ante=ns.start_min_ante,
        start_max_ante=ns.start_max_ante,
        max_points_per_run=ns.max_points_per_run,
        start_frac=ns.start_frac,
        start_frac_end=ns.start_frac_end,
        start_frac_anneal_updates=ns.start_frac_anneal_updates,
        start_reseed=not ns.no_start_reseed,
        num_envs=ns.num_envs,
        num_steps=ns.num_steps,
        env_threads=ns.env_threads,
        endless_ante=endless_ante,
        stake=ns.stake,
        stake_only=ns.stake_only,
        stake_weights=parse_stake_weights(ns.stake_weights),
        emphasize_hard_decks=not ns.uniform_decks,
        decks=str(ns.decks),
        reward_blind=reward_blind,
        reward_blind_end=reward_blind_end,
        reward_blind_anneal_updates=reward_blind_anneal_updates,
        reward_win=reward_win,
        win_log=win_log,
        reward_lose=reward_lose,
        reward_lose_partial=reward_lose_partial,
        pwin_mode=bool(ns.pwin_mode),
        reorder_mask=not ns.no_reorder_mask,
        joker_filters=bool(ns.joker_filters),
        joker_filter_direct=bool(ns.joker_filter_direct and ns.joker_filters),
        total_steps=ns.total_steps,
        epochs=ns.epochs,
        minibatch_size=ns.minibatch_size,
        microbatch_size=ns.microbatch_size,
        optimizer=ns.optimizer,
        lr=ns.lr,
        lr_floor=ns.lr_floor,
        lr_decay_updates=ns.lr_decay_updates,
        lr_warmup_updates=ns.lr_warmup_updates,
        shop_preview_lr_mult=ns.shop_preview_lr_mult,
        max_grad_norm=uniform_clip,
        clip_high=float(ns.clip_high),
        muon_max_grad_norm=muon_clip,
        adam_max_grad_norm=adam_clip,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ns.ent_coef,
        ent_target=ns.ent_target,
        ent_target_end=ns.ent_target_end,
        ent_target_anneal_updates=ns.ent_target_anneal_updates,
        ent_start=ns.ent_start,
        ent_coef_min=ns.ent_coef_min,
        ent_coef_max=ns.ent_coef_max,
        toggle_cost=ns.toggle_cost,
        unneeded_reorder_penalty=ns.unneeded_reorder_penalty,
        lethal_generic_play_penalty=ns.lethal_generic_play_penalty,
        unblock_skip_prob=ns.unblock_skip_prob,
        unblock_joker_filters_prob=ns.unblock_joker_filters_prob,
        rc_skip_gate=bool(ns.rc_skip_gate),
        luch_sell_gate=bool(ns.luch_sell_gate),
        skip_explore_prob=ns.skip_explore_prob,
        mech_bonus_coef=float(ns.mech_bonus_coef),
        mech_bonus_anneal_updates=int(ns.mech_bonus_anneal_updates),
        mech_bonus_ep_cap=float(ns.mech_bonus_ep_cap),
        vf_coef=ns.vf_coef,
        critic_type=critic_type,
        critic_folds=int(ns.critic_folds),
        multi_glob_tokens=bool(ns.multi_glob_tokens),
        deck_seal_tokens=bool(ns.deck_seal_tokens),
        ent_enc=str(ns.ent_enc),
        aux_heads=aux_heads,
        aux_version=aux_version,
        aux_coef=ns.aux_coef,
        critic_warmup_updates=critic_warmup_updates,
        critic_warmup_lr=ns.critic_warmup_lr,
        crn_mode=bool(ns.crn_mode),
        crn_k=ns.crn_k,
        crn_batch_steps=ns.crn_batch_steps,
        crn_rloo_weight=ns.crn_rloo_weight,
        crn_phase_lambda=ns.crn_phase_lambda,
        crn_max_ep_steps=ns.crn_max_ep_steps,
        crn_dapo=bool(ns.crn_dapo),
        dapo_drop_zero_frac=float(ns.dapo_drop_zero_frac),
        train_phase=str(ns.train_phase),
        frozen_phase_weights=str(ns.frozen_phase_weights),
        macro_temp=float(ns.macro_temp),
        dr_grpo=not ns.no_dr_grpo,
        dr_grpo_adv_scale=ns.dr_grpo_adv_scale,
        pool_b_frac=ns.pool_b_frac,
        combat_solver=bool(ns.combat_solver or ns.full_combat),
        full_combat=bool(ns.full_combat),
        fast_guard=not ns.no_fast_guard,
        dynamic_combat_weights=bool(ns.dynamic_combat_weights),
        v_mc_blend=v_mc_blend,
        mask_solver_actor=False,
        bu_teacher_weights=str(ns.bu_teacher_weights),
        bu_kl_coef=float(ns.bu_kl_coef),
        bu_kl_end=float(ns.bu_kl_end),
        bu_kl_anneal_updates=int(ns.bu_kl_anneal_updates),
        anchor_weights=ns.anchor_weights,
        anchor_kl_coef=anchor_kl_coef,
        anchor_kl_end=anchor_kl_end,
        anchor_kl_anneal_updates=anchor_kl_anneal_updates,
        target_kl=ns.target_kl,
        kl_start=ns.kl_start,
        share_ctl=ns.share_ctl,
        share_vf_target=ns.share_vf_target,
        share_vf_min=ns.share_vf_min,
        share_every=ns.share_every,
        share_ent_ctl=ns.share_ent_ctl,
        share_start=ns.share_start,
        save_every=ns.save_every,
        eval_every=ns.eval_every,
        eval_episodes=ns.eval_episodes,
        eval_seed=ns.eval_seed,
        bf16=not ns.no_bf16,
        len_buckets=ns.len_buckets,
        compile_model=ns.compile,
        compile_mode=str(ns.compile_mode),
        async_collect=bool(ns.async_collect and not ns.no_async_collect),
        allow_resume_mismatch=bool(ns.allow_resume_mismatch),
        buf_device=ns.buf_device,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    train_rl(parse_args(argv))


if __name__ == "__main__":
    main()
