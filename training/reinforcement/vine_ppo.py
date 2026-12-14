"""Steps C & D: Selective Full-Run CRN Rollout VinePPO + Async FIFO Branch Pool + Off-Policy Critic.

Addresses both bottlenecks that stalled pure PPO (`~60-61%`) and 1-blind `POST_BLIND` ExIt:
1. Decoupled Async FIFO Branch Pool (`BalatroVecEnv` at 100% slot utilization, `<100 MB` RAM)
   probing only `M_dec = 6..8` pivotal Ante 1-6 macro steps (`Shop`/`Pack`/`BlindSelect`) per game
   across `A = 4` candidate arms x `K = 4..8` paired CRN full-run (or `+H` Ante) rollouts.
2. Strictly unbiased linear counterfactual PG (`A_hat(s, a_i) = Q_K(s, a_i) - V_bar(s)`) per probed
   decision state — zero Winner's Curse inflation and zero raw-episode length-farming.
3. Supports Step B frozen BU Macro KL anchoring (`--bu-teacher-weights`, `--bu-q-filter`),
   Step C off-policy multi-rollout critic training on `(child_state, Q_K)` targets + BU Pool B
   native starts, and Step D hard-deck upsampling (`--hard-deck-branch-weight`) + solver-to-actor
   distillation (`--solver-distill-coef`) with live assisted vs unassisted parity evals.

Usage:
    python -m training.reinforcement.vine_ppo \
      --name vine_step_c_v1 --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
      --bu-teacher-weights training/weights/bc_bu_macro_v1/best.pt --bu-kl-coef 0.03
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics.logger import MetricsLogger
from ..models import hand_select as HS
from ..models.io import PRESETS, build_policy, save_checkpoint
from ..models.optim import build_optimizer
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout
from ..sim.state_bridge import compute_pick_masks
from .anchor import AnchorPolicy
from .config import TRAINING_DIR, combo_weight_table, default_gold_combo_weights
from .eval import evaluate_policy
from .search import detect_critic_is_pwin

_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]
_BUY_START = ACTION_INDEX["BUY_0"]
_BUY_END = ACTION_INDEX["BUY_USE_7"] + 1
_SELL_JOKER_START = ACTION_INDEX["SELL_JOKER_0"]
_SELL_JOKER_END = ACTION_INDEX["SELL_JOKER_7"] + 1
_HARD_DECKS = frozenset({"b_black", "b_nebula", "b_plasma"})


@dataclass
class VinePPOConfig:
    name: str = "vine_step_c"
    weights: str = ""
    resume: bool = False
    preset: str = "d512"
    multi_glob_tokens: bool = False
    seed: int = 42

    stake: int = 8
    uniform_decks: bool = False
    cycles: int = 20
    probes_per_cycle: int = 512
    main_envs: int = 96
    branch_envs: int = 1024
    env_threads: int = 16
    max_ep_steps: int = 750

    max_branch_ante: int = 6
    max_probes_per_game: int = 8
    arms_per_probe: int = 4
    k_worlds: int = 6
    horizon_antes: int = 0          # 0 = unbiased full-run to R_T in {0,1}; >0 = +H Antes bootstrap after calibration
    branch_ent_thresh: float = 0.28
    branch_margin_thresh: float = 0.35
    hard_deck_branch_weight: float = 2.5
    bu_start_frac: float = 0.15

    # Step B & Step D regularizers
    bu_teacher_weights: str = ""
    bu_kl_coef: float = 0.0
    bu_kl_end: float = 0.0
    bu_kl_anneal_cycles: int = 12
    bu_q_filter: bool = True
    solver_distill_coef: float = 0.20

    # Optimization
    lr: float = 1.5e-5
    lr_min: float = 5e-6
    muon_wd: float = 0.05
    weight_decay: float = 0.0
    muon_max_grad_norm: float = 2.0
    adam_max_grad_norm: float = 1.0
    ppo_clip: float = 0.2
    ent_coef: float = 0.004
    vf_coef: float = 0.25
    detach_critic_trunk: bool = False
    critic_folds: int = 0
    fast_guard: bool = True

    bf16: bool = True
    len_buckets: int = 4
    compile_model: bool = False
    eval_every: int = 2
    eval_episodes: int = 300
    eval_seed: int = 100_000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class _ProbeArm:
    action_id: int
    child_env: BalatroEnv
    child_obs: np.ndarray
    prior_prob: float
    is_composite_sell_buy: bool = False


@dataclass
class _ProbeRecord:
    root_obs: np.ndarray
    root_mask: np.ndarray
    seed: int
    ante: int
    deck: str
    bu_act_idx: int
    arms: list[_ProbeArm]
    arm_lp0: np.ndarray        # (A,) behavior log-prob on probed root state
    arm_returns: np.ndarray    # (A, K) outcomes/bootstraps
    arm_counts: np.ndarray     # (A,) completed worlds


def _load_bu_ante14_starts(limit: int, seed: int) -> list[dict[str, Any]]:
    """Loads up to `limit` verified legal Ante 1-4 macro snapshots from scraped BU trajectories (Pool B)."""
    tdir = Path("output/prod/trajectories")
    if limit <= 0 or not tdir.exists():
        return []
    try:
        from game.balatro_models import Location
        from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta
        from training.sim.state_bridge import build_state_dump
    except Exception:
        return []

    rng = np.random.default_rng(seed + 414)
    files = sorted(tdir.glob("*_trajectory.json"))
    if not files:
        return []
    picks = rng.choice(len(files), size=min(len(files), limit * 3), replace=False)
    env = BalatroEnv(reorder_mask=True)
    out: list[dict[str, Any]] = []
    try:
        for fi in picks:
            if len(out) >= limit:
                break
            try:
                data = json.loads(files[int(fi)].read_text(encoding="utf-8"))
                steps = data.get("steps") or []
                curr = _deserialize_initial_state(data["initial_state"])
                cands = []
                for sd in steps[1:]:
                    delta = deserialize_delta(sd, prev_state=curr)
                    curr = apply_delta(curr, delta)
                    if 1 <= int(curr.ante) <= 4 and curr.location in (Location.SHOP, Location.SELECT):
                        cands.append(curr)
                if not cands:
                    continue
                chosen = cands[int(rng.integers(len(cands)))]
                dump = build_state_dump(chosen)
                env.load_state_json(json.dumps(dump), auto_advance=False)
                st_name, ante, _, _, _, _, term = env.status()
                if term or st_name not in ("Shop", "BlindSelect"):
                    continue
                if int(env.action_masks().sum()) < 2:
                    continue
                out.append({"state_json": env.state_json(), "ante": int(ante), "deck": dump.get("back", "b_red")})
            except Exception:
                continue
    finally:
        env.close()
    return out


def _step_to_child(
    snap: BalatroEnv,
    action_id: int,
    net,
    dev: torch.device,
    *,
    amp: bool,
    follow_up_action: int | None = None,
) -> tuple[BalatroEnv, np.ndarray, bool, float] | None:
    """Clones `snap`, executes `action_id` (and optional `follow_up_action` for composite SELL->BUY), returns child."""
    c_env = snap.clone_env()
    obs_d, _, term, trunc, info = c_env.step((int(action_id), ()))
    if info.get("illegal"):
        c_env.close()
        return None
    done = bool(term or trunc)
    won = bool(info.get("won", False) or int(info.get("ante", 1)) > 8)
    if (not done) and follow_up_action is not None:
        mask2 = info["action_mask"]
        if bool(mask2[follow_up_action]):
            obs_d, _, term2, trunc2, info2 = c_env.step((int(follow_up_action), ()))
            if not info2.get("illegal"):
                done = bool(term2 or trunc2)
                won = bool(won or info2.get("won", False) or int(info2.get("ante", 1)) > 8)
    full_o = c_env.full_obs.astype(np.float32)
    return c_env, full_o, done, (1.0 if won else 0.0)


def _build_macro_arms(
    snap: BalatroEnv,
    root_mask: np.ndarray,
    root_specs: np.ndarray,
    root_lp: np.ndarray,
    state_name: str,
    model,
    net,
    dev: torch.device,
    *,
    max_arms: int,
    amp: bool,
) -> list[tuple[int, int | None, _ProbeArm]]:
    """Selects up to `max_arms` diverse macro arms (pinning END_SHOP / SKIP_BLIND / SELL->BUY) and creates child envs."""
    vmap = model.sel_vmap.cpu().numpy()
    legal = [int(ai) for ai in np.flatnonzero(root_mask) if int(vmap[ai]) < 0 or int(root_specs[int(vmap[ai]), 1]) < 0]
    if len(legal) < 2:
        return []

    ranked = sorted(legal, key=lambda a: -float(root_lp[a]))
    chosen_specs: list[tuple[int, int | None]] = [(a, None) for a in ranked[:max_arms]]
    chosen_ids = {a for a, _ in chosen_specs}

    # Pin essential strategic boundaries so exploration never drops them
    if state_name == "Shop" and bool(root_mask[_END_SHOP_ID]) and _END_SHOP_ID not in chosen_ids:
        if len(chosen_specs) >= max_arms:
            chosen_specs[-1] = (_END_SHOP_ID, None)
        else:
            chosen_specs.append((_END_SHOP_ID, None))
        chosen_ids.add(_END_SHOP_ID)
    elif state_name == "BlindSelect":
        for pin_id in (_SKIP_BLIND_ID, _SELECT_BLIND_ID):
            if bool(root_mask[pin_id]) and pin_id not in chosen_ids:
                if len(chosen_specs) >= max_arms:
                    chosen_specs[-1] = (pin_id, None)
                else:
                    chosen_specs.append((pin_id, None))
                chosen_ids.add(pin_id)
    elif state_name.endswith("Pack") and bool(root_mask[_SKIP_PACK_ID]) and _SKIP_PACK_ID not in chosen_ids:
        if len(chosen_specs) >= max_arms:
            chosen_specs[-1] = (_SKIP_PACK_ID, None)
        else:
            chosen_specs.append((_SKIP_PACK_ID, None))
        chosen_ids.add(_SKIP_PACK_ID)

    # Composite SELL_JOKER_i -> BUY_j arm when joker slots are capped
    if state_name == "Shop" and len(chosen_specs) < max_arms + 1:
        sells = [ai for ai in legal if _SELL_JOKER_START <= ai < _SELL_JOKER_END]
        buys = [ai for ai in legal if _BUY_START <= ai < _BUY_END]
        if sells and buys and len(sells) >= 4:
            # Test selling lowest-sell-idx or top sell candidate then buying top shop card
            s_top = max(sells, key=lambda a: float(root_lp[a]))
            b_top = max(buys, key=lambda a: float(root_lp[a]))
            if len(chosen_specs) >= max_arms:
                chosen_specs[-1] = (s_top, b_top)
            else:
                chosen_specs.append((s_top, b_top))

    probs = np.exp(root_lp - float(np.max(root_lp)))
    out: list[tuple[int, int | None, _ProbeArm]] = []
    seen_acts: set[int] = set()
    for a1, a2 in chosen_specs:
        if a1 in seen_acts and a2 is None:
            continue
        res = _step_to_child(snap, a1, net, dev, amp=amp, follow_up_action=a2)
        if res is None:
            continue
        c_env, c_obs, c_done, c_won = res
        seen_acts.add(a1)
        out.append(
            (
                a1,
                a2,
                _ProbeArm(
                    action_id=a1,
                    child_env=c_env,
                    child_obs=c_obs,
                    prior_prob=float(probs[a1]),
                    is_composite_sell_buy=(a2 is not None),
                ),
            )
        )
    if len(out) < 2:
        for _, _, arm in out:
            arm.child_env.close()
        return []
    return out


def _collect_vine_cycle(
    *,
    cfg: VinePPOConfig,
    net,
    dev: torch.device,
    bu_anchor: AnchorPolicy | None,
    bu_starts: list[dict[str, Any]],
    main_vec: BalatroVecEnv,
    branch_vec: BalatroVecEnv,
    deck_table: list[tuple[tuple[str, int], float]],
    rng: np.random.Generator,
    cycle: int,
) -> tuple[list[_ProbeRecord], list[dict[str, Any]], dict[str, float]]:
    """Runs main streams + decoupled Async FIFO Branch Pool in lockstep to collect `probes_per_cycle` completed branches."""
    model = net.model
    model.eval()
    amp = bool(cfg.bf16 and dev.type == "cuda")

    pairs = [pair for pair, _ in deck_table]
    p_wts = np.array([w for _, w in deck_table], dtype=np.float64)
    p_wts /= p_wts.sum()

    n_main = main_vec.n
    main_decks = []
    main_seeds = []
    main_probes_used = np.zeros(n_main, dtype=np.int32)
    o_m, info_m = main_vec.reset(seeds=rng.integers(1, 2**31 - 1, size=n_main, dtype=np.uint64))
    for si in range(n_main):
        idx_d = int(rng.choice(len(pairs), p=p_wts))
        main_decks.append(pairs[idx_d][0])
        main_seeds.append(int(rng.integers(1, 2**31 - 1)))

    # Async FIFO Branch Pool state
    probe_records: dict[int, _ProbeRecord] = {}
    branch_q: deque[tuple[int, int, int, BalatroEnv, int]] = deque()  # (probe_id, arm_idx, world_seed, child_env, start_ante)
    next_probe_id = 1
    completed_probes: list[_ProbeRecord] = []
    distill_samples: list[dict[str, Any]] = []

    b_cap = branch_vec.n
    b_slot_meta: list[tuple[int, int, int] | None] = [None] * b_cap  # (probe_id, arm_idx, start_ante)
    b_slot_steps = np.zeros(b_cap, dtype=np.int32)
    b_slot_won = np.zeros(b_cap, dtype=bool)
    b_active = np.zeros(b_cap, dtype=np.uint8)
    b_o, b_info = branch_vec.reset(
        seeds=rng.integers(1, 2**31 - 1, size=b_cap, dtype=np.uint64)
    )

    def _refill_branches() -> None:
        nonlocal b_o, b_info
        free_slots = [si for si in range(b_cap) if b_slot_meta[si] is None]
        if not free_slots or not branch_q:
            return
        load_idxs: list[int] = []
        load_envs: list[BalatroEnv] = []
        load_seeds: list[int] = []
        for si in free_slots:
            if not branch_q:
                break
            pid, a_i, ws, c_env, s_ante = branch_q.popleft()
            b_slot_meta[si] = (pid, a_i, s_ante)
            b_slot_steps[si] = 0
            b_slot_won[si] = False
            b_active[si] = 1
            load_idxs.append(si)
            load_envs.append(c_env)
            load_seeds.append(ws)
        if load_idxs:
            b_o, b_info = branch_vec.load_slots(load_idxs, load_envs, load_seeds)

    def _inject_bu_probes() -> None:
        nonlocal next_probe_id
        if not bu_starts:
            return
        n_bu = max(1, int(round(cfg.probes_per_cycle * cfg.bu_start_frac)))
        t_env = BalatroEnv(reorder_mask=True)
        try:
            for _ in range(n_bu):
                st = bu_starts[int(rng.integers(len(bu_starts)))]
                t_env.load_state_json(st["state_json"], auto_advance=False)
                st_name, ante, _, _, _, _, term = t_env.status()
                if term:
                    continue
                t_env.write_obs()
                root_obs = t_env.full_obs.astype(np.float32)
                root_mask = t_env.action_masks().copy()
                root_specs = t_env._specs.copy()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    xb = torch.from_numpy(root_obs[None]).to(dev)
                    out = model(xb, extra=True)
                    lp_all, _ = model.action_dist(out[0], out[3], torch.from_numpy(root_mask[None]).to(dev))
                    bu_idx = -1
                    if bu_anchor is not None:
                        b_out = bu_anchor.model(xb, extra=True)
                        b_lp, _ = bu_anchor.model.action_dist(b_out[0], b_out[3], torch.from_numpy(root_mask[None]).to(dev))
                        bu_idx = int(b_lp[0].argmax().item())
                lp_np = lp_all[0].float().cpu().numpy()
                built = _build_macro_arms(
                    t_env,
                    root_mask,
                    root_specs,
                    lp_np,
                    st_name,
                    model,
                    net,
                    dev,
                    max_arms=cfg.arms_per_probe,
                    amp=amp,
                )
                if not built:
                    continue
                arms = [arm for _, _, arm in built]
                if bu_idx >= 0 and bu_idx not in {ar.action_id for ar in arms}:
                    bu_pos = -1
                else:
                    bu_pos = next((idx for idx, ar in enumerate(arms) if ar.action_id == bu_idx), -1)
                pid = next_probe_id
                next_probe_id += 1
                w_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(cfg.k_worlds)]
                rec = _ProbeRecord(
                    root_obs=root_obs,
                    root_mask=root_mask,
                    seed=w_seeds[0],
                    ante=int(ante),
                    deck=str(st.get("deck", "b_red")),
                    bu_act_idx=bu_pos,
                    arms=arms,
                    arm_lp0=np.array([float(lp_np[ar.action_id]) for ar in arms], dtype=np.float32),
                    arm_returns=np.zeros((len(arms), cfg.k_worlds), dtype=np.float32),
                    arm_counts=np.zeros(len(arms), dtype=np.int32),
                )
                probe_records[pid] = rec
                for a_i, ar in enumerate(arms):
                    for wi in range(cfg.k_worlds):
                        branch_q.append((pid, a_i, w_seeds[wi], ar.child_env, int(ante)))
        finally:
            t_env.close()

    _inject_bu_probes()

    total_branch_steps = 0
    total_main_steps = 0
    probes_created = len(probe_records)
    hard_probes = 0
    solver_overrides = 0
    n_target = cfg.probes_per_cycle

    while len(completed_probes) < n_target:
        # 1. Step main streams when branch queue needs more work
        if probes_created < n_target and len(branch_q) < b_cap * 2:
            x_np = np.concatenate([main_vec.obs_buffer, o_m["selection"]], axis=1)
            mask_m = info_m["action_mask"].copy()
            empty_m = ~mask_m.any(axis=1)
            if bool(empty_m.any()):
                mask_m[empty_m, 0] = True
            x_t = torch.from_numpy(x_np).to(dev, non_blocking=True)
            m_t = torch.from_numpy(mask_m).to(dev, non_blocking=True)
            sp_t = torch.from_numpy(main_vec._specs).to(dev, non_blocking=True)
            hctx_np = main_vec._hctx
            hctx_t = torch.from_numpy(hctx_np).to(dev, non_blocking=True)
            with torch.inference_mode():
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out = model(x_t, extra=True)
                    lp_all, ent = model.action_dist(out[0], out[3], m_t)
                a_t = torch.multinomial(lp_all.exp(), 1, True).squeeze(1)
                pk_t, _, asp_t, pm_t = model.decode_action_picks(
                    x_t, a_t, sp_t, hctx_t, hctx_np, out[2], out[3], out[4], out[5], amp=amp, pick_fn=net.pick_roll, record=True
                )

            a_np = a_t.cpu().numpy().astype(np.int32)
            pk_np = pk_t.cpu().numpy().astype(np.int32)
            exec_a = a_np.copy()
            exec_pk = pk_np.copy()
            main_vec.apply_combat_solver(exec_a, exec_pk, None, full_combat=False, fast_guard=cfg.fast_guard)

            overrode = (exec_a != a_np) | np.any(exec_pk != pk_np, axis=1)
            if bool(overrode.any()) and cfg.solver_distill_coef > 0.0 and len(distill_samples) < 4096:
                solver_overrides += int(overrode.sum())
                for si in np.flatnonzero(overrode):
                    if len(distill_samples) >= 4096:
                        break
                    s_act = int(exec_a[si])
                    s_pks = [int(p) for p in exec_pk[si] if int(p) >= 0]
                    sp_vec, pm_vec = compute_pick_masks(
                        model.sel_vmap.cpu(),
                        model.sel_ht.cpu(),
                        s_act,
                        s_pks,
                        main_vec._specs[si],
                        main_vec._hctx[si],
                    )
                    distill_samples.append(
                        {
                            "x": x_np[si].copy(),
                            "mask": info_m["action_mask"][si].copy(),
                            "action": s_act,
                            "picks": exec_pk[si].astype(np.int64).copy(),
                            "action_sp": sp_vec,
                            "pick_masks": pm_vec,
                        }
                    )

            # Trigger selective macro branching on high-uncertainty Ante <= max_branch_ante steps
            lp_cpu = lp_all.float().cpu().numpy()
            ent_cpu = ent.float().cpu().numpy()
            statuses = main_vec.game_statuses()
            bu_acts: np.ndarray | None = None
            if bu_anchor is not None:
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    b_out = bu_anchor.model(x_t, extra=True)
                    b_lp, _ = bu_anchor.model.action_dist(b_out[0], b_out[3], m_t)
                bu_acts = b_lp.argmax(dim=-1).cpu().numpy()

            for si, (st_name, ante, _, _, _, _, term) in enumerate(statuses):
                if probes_created >= n_target or term or ante > cfg.max_branch_ante:
                    continue
                if st_name not in ("Shop", "BlindSelect") and not st_name.endswith("Pack"):
                    continue
                if main_probes_used[si] >= cfg.max_probes_per_game:
                    continue
                legal_m = info_m["action_mask"][si]
                if int(legal_m.sum()) < 2:
                    continue
                probs_s = np.exp(lp_cpu[si] - float(np.max(lp_cpu[si])))
                top2 = np.sort(probs_s[legal_m])[-2:]
                margin = float(top2[-1] - top2[-2]) if len(top2) == 2 else 1.0
                if float(ent_cpu[si]) < cfg.branch_ent_thresh and margin > cfg.branch_margin_thresh:
                    continue
                # Hard-deck upsampling: lower threshold / boost weight for Black/Nebula/Plasma Antes 1-3
                is_hard = (main_decks[si] in _HARD_DECKS) and (ante <= 3)
                p_take = 1.0 if is_hard else (1.0 / max(1.0, cfg.hard_deck_branch_weight))
                if float(rng.random()) > p_take:
                    continue

                snap = main_vec.snapshot_slot(si)
                built = _build_macro_arms(
                    snap,
                    legal_m,
                    main_vec._specs[si],
                    lp_cpu[si],
                    st_name,
                    model,
                    net,
                    dev,
                    max_arms=cfg.arms_per_probe,
                    amp=amp,
                )
                snap.close()
                if not built:
                    continue
                arms = [arm for _, _, arm in built]
                bu_pos = -1
                if bu_acts is not None:
                    b_id = int(bu_acts[si])
                    bu_pos = next((idx for idx, ar in enumerate(arms) if ar.action_id == b_id), -1)

                pid = next_probe_id
                next_probe_id += 1
                w_seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(cfg.k_worlds)]
                rec = _ProbeRecord(
                    root_obs=x_np[si].copy(),
                    root_mask=legal_m.copy(),
                    seed=w_seeds[0],
                    ante=int(ante),
                    deck=main_decks[si],
                    bu_act_idx=bu_pos,
                    arms=arms,
                    arm_lp0=np.array([float(lp_cpu[si, ar.action_id]) for ar in arms], dtype=np.float32),
                    arm_returns=np.zeros((len(arms), cfg.k_worlds), dtype=np.float32),
                    arm_counts=np.zeros(len(arms), dtype=np.int32),
                )
                probe_records[pid] = rec
                probes_created += 1
                main_probes_used[si] += 1
                if is_hard:
                    hard_probes += 1
                for a_i, ar in enumerate(arms):
                    for wi in range(cfg.k_worlds):
                        branch_q.append((pid, a_i, w_seeds[wi], ar.child_env, int(ante)))

            rst_seeds = np.array([int(rng.integers(1, 2**31 - 1)) for _ in range(n_main)], dtype=np.uint64)
            o_m, _, term_m, trunc_m, info_m = main_vec.step(exec_a, exec_pk, reset_seeds=rst_seeds)
            total_main_steps += n_main
            for si in np.flatnonzero(term_m | trunc_m):
                main_probes_used[si] = 0
                idx_d = int(rng.choice(len(pairs), p=p_wts))
                main_decks[si] = pairs[idx_d][0]

        # 2. Fill & step persistent Async FIFO Branch Pool (active slots only)
        _refill_branches()
        act_slots = np.flatnonzero((b_active > 0) & (branch_vec._masks.sum(axis=1) > 0))
        if len(act_slots) == 0:
            continue

        bx_np = np.concatenate([branch_vec.obs_buffer[act_slots], branch_vec._sel[act_slots]], axis=1)
        bm_np = branch_vec._masks[act_slots].astype(bool)
        bx_t = torch.from_numpy(bx_np).to(dev, non_blocking=True)
        bm_t = torch.from_numpy(bm_np).to(dev, non_blocking=True)
        bsp_t = torch.from_numpy(branch_vec._specs[act_slots]).to(dev, non_blocking=True)
        bhctx_np = branch_vec._hctx[act_slots]
        bhctx_t = torch.from_numpy(bhctx_np).to(dev, non_blocking=True)
        with torch.inference_mode():
            ba_sub, _, _, bpk_sub, _, _ = model.act(bx_t, bm_t, bsp_t, bhctx_t, bhctx_np, amp=amp, pick_fn=net.pick_roll)
        ba_np = np.zeros(b_cap, dtype=np.int32)
        bpk_np = np.full((b_cap, 5), -1, dtype=np.int32)
        # Keep any inactive slots safe with a legal first action from reset state
        idle_slots = np.flatnonzero(b_active == 0)
        if len(idle_slots) > 0:
            ba_np[idle_slots] = np.argmax(branch_vec._masks[idle_slots], axis=1).astype(np.int32)
        ba_np[act_slots] = ba_sub.cpu().numpy().astype(np.int32)
        bpk_np[act_slots] = bpk_sub.cpu().numpy().astype(np.int32)
        branch_vec.apply_combat_solver(ba_np, bpk_np, b_active, full_combat=False, fast_guard=cfg.fast_guard)
        b_o, _, b_term, b_trunc, b_info = branch_vec.step(ba_np, bpk_np)
        n_act_slots = int(b_active.sum())
        total_branch_steps += n_act_slots
        b_slot_steps += 1
        b_slot_won |= b_info["won"].astype(bool) | (b_info["ante"] > 8)

        h_cut = b_info["ante"] >= np.array(
            [(m[2] + cfg.horizon_antes if (m is not None and cfg.horizon_antes > 0) else 99) for m in b_slot_meta],
            dtype=np.int32,
        )
        done_b = (b_term | b_trunc | (b_slot_steps >= cfg.max_ep_steps) | h_cut) & (b_active > 0)
        if bool(done_b.any()):
            done_idxs = np.flatnonzero(done_b)
            # Bootstrap non-terminal `+H` horizon leaves using OOF/critic value
            boot_vals = np.zeros(len(done_idxs), dtype=np.float32)
            need_boot = (~b_term[done_idxs]) & (~b_slot_won[done_idxs]) & (cfg.horizon_antes > 0)
            if bool(need_boot.any()):
                boot_slots = done_idxs[need_boot]
                lx_np = np.concatenate([branch_vec.obs_buffer[boot_slots], b_o["selection"][boot_slots]], axis=1)
                with torch.no_grad():
                    lv = model.predict_value_oof(torch.from_numpy(lx_np).to(dev), amp=amp)
                boot_vals[need_boot] = lv.float().clamp(0.0, 1.0).cpu().numpy()

            for k_d, si in enumerate(done_idxs):
                meta = b_slot_meta[int(si)]
                if meta is None:
                    continue
                pid, a_i, _ = meta
                rec = probe_records.get(pid)
                if rec is not None:
                    val = 1.0 if bool(b_slot_won[int(si)]) else float(boot_vals[k_d])
                    k_idx = int(rec.arm_counts[a_i])
                    if k_idx < cfg.k_worlds:
                        rec.arm_returns[a_i, k_idx] = val
                        rec.arm_counts[a_i] += 1
                    if int(rec.arm_counts.sum()) >= len(rec.arms) * cfg.k_worlds:
                        completed_probes.append(probe_records.pop(pid))
                        for ar in rec.arms:
                            ar.child_env.close()
                b_slot_meta[int(si)] = None
                b_active[int(si)] = 0

    for rem in probe_records.values():
        for ar in rem.arms:
            ar.child_env.close()

    stats = {
        "probes": float(len(completed_probes)),
        "hard_probes": float(hard_probes),
        "main_steps": float(total_main_steps),
        "branch_steps": float(total_branch_steps),
        "distill_samples": float(len(distill_samples)),
        "solver_overrides": float(solver_overrides),
    }
    return completed_probes, distill_samples, stats


def train_vine_ppo(cfg: VinePPOConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)
    amp = bool(cfg.bf16 and dev.type == "cuda")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    weights_dir = TRAINING_DIR / "weights" / f"vine_{cfg.name}"
    metrics_dir = TRAINING_DIR / "metrics" / f"vine_{cfg.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    groups, _ = obs_layout()
    net = build_policy(
        groups,
        dev,
        preset=cfg.preset,
        critic_type="hl_gauss_pwin",
        aux_heads=True,
        aux_version=2,
        critic_folds=cfg.critic_folds or None,
        weights=(cfg.weights or None),
        len_buckets=cfg.len_buckets,
        compile_model=cfg.compile_model,
    )
    model = net.model

    bu_anchor: AnchorPolicy | None = None
    if cfg.bu_kl_coef > 0.0 and cfg.bu_teacher_weights:
        bu_anchor = AnchorPolicy(cfg.bu_teacher_weights, groups, dev, len_buckets=cfg.len_buckets)
        print(f"[VinePPO:{cfg.name}] Loaded Step B BU macro KL teacher: {cfg.bu_teacher_weights}", flush=True)

    opt, _ = build_optimizer(
        model,
        optimizer="muon",
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        muon_wd=cfg.muon_wd,
        embed_adam=True,
        fast_opt=True,
        dev=dev,
        emb_params=net.emb_params,
        shop_preview_lr_mult=1.0,
    )
    opts = getattr(opt, "opts", None)
    if opts is not None and len(opts) >= 2:
        muon_ps = [p for g in opts[0].param_groups for p in g["params"] if p.requires_grad]
        adam_ps = [p for o in opts[1:] for g in o.param_groups for p in g["params"] if p.requires_grad]
    else:
        muon_ps, adam_ps = [], [p for g in opt.param_groups for p in g["params"] if p.requires_grad]

    bu_starts = _load_bu_ante14_starts(max(32, int(cfg.probes_per_cycle * cfg.bu_start_frac * 2)), cfg.seed) if cfg.bu_start_frac > 0.0 else []
    deck_table = combo_weight_table(default_gold_combo_weights(emphasize_hard_decks=not cfg.uniform_decks), stake_only=cfg.stake)

    main_vec = BalatroVecEnv(cfg.main_envs, stake=cfg.stake, threads=min(cfg.env_threads, cfg.main_envs), reorder_mask=True, endless_ante=8)
    branch_vec = BalatroVecEnv(cfg.branch_envs, stake=cfg.stake, threads=cfg.env_threads, reorder_mask=True, endless_ante=8)
    logger = MetricsLogger(metrics_dir, resume=False)
    best_eval = -1.0

    try:
        for cycle in range(1, cfg.cycles + 1):
            t0 = time.perf_counter()
            frac = min(1.0, float(cycle - 1) / max(1, cfg.cycles - 1))
            lr_now = cfg.lr + frac * (cfg.lr_min - cfg.lr)
            for gp in opt.param_groups:
                gp["lr"] = lr_now
            bu_kl_now = (
                max(0.0, cfg.bu_kl_coef + min(1.0, float(cycle - 1) / max(1, cfg.bu_kl_anneal_cycles)) * (cfg.bu_kl_end - cfg.bu_kl_coef))
                if (bu_anchor is not None and cfg.bu_kl_coef > 0.0)
                else 0.0
            )

            probes, distill_rows, cstats = _collect_vine_cycle(
                cfg=cfg,
                net=net,
                dev=dev,
                bu_anchor=bu_anchor,
                bu_starts=bu_starts,
                main_vec=main_vec,
                branch_vec=branch_vec,
                deck_table=deck_table,
                rng=rng,
                cycle=cycle,
            )

            # Update actor (linear counterfactual VinePPO + BU macro KL + Step D solver distill) & off-policy critic
            model.train()
            t_upd0 = time.perf_counter()
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            kl_vals: list[float] = []
            distill_losses: list[float] = []
            critic_rmses: list[float] = []

            # Precompute child observation batch & targets for off-policy critic calibration
            child_obs_list: list[np.ndarray] = []
            child_tgt_list: list[float] = []
            child_seed_list: list[int] = []
            for rec in probes:
                q_arms = rec.arm_returns.mean(axis=1)
                probs0 = np.exp(rec.arm_lp0 - float(np.max(rec.arm_lp0)))
                probs0 /= max(1e-8, float(probs0.sum()))
                v_root_tgt = float(np.sum(probs0 * q_arms))
                child_obs_list.append(rec.root_obs)
                child_tgt_list.append(v_root_tgt)
                child_seed_list.append(rec.seed)
                for a_i, ar in enumerate(rec.arms):
                    child_obs_list.append(ar.child_obs)
                    child_tgt_list.append(float(q_arms[a_i]))
                    child_seed_list.append(rec.seed)

            # 1. VinePPO Counterfactual Actor Minibatches (zero Winner's Curse)
            n_p = len(probes)
            perm_p = rng.permutation(n_p)
            mb_p = 64
            for i0 in range(0, n_p, mb_p):
                sub_recs = [probes[int(idx)] for idx in perm_p[i0 : i0 + mb_p]]
                rx = torch.from_numpy(np.stack([r.root_obs for r in sub_recs])).to(dev)
                rm = torch.from_numpy(np.stack([r.root_mask for r in sub_recs])).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out = model(rx, extra=True)
                    lp_all, ent = model.action_dist(out[0], out[3], rm)
                lp_f = lp_all.float()
                pg_terms: list[torch.Tensor] = []
                qfilt_mask = []
                for bi, r in enumerate(sub_recs):
                    a_ids = torch.tensor([ar.action_id for ar in r.arms], device=dev, dtype=torch.long)
                    lp0_t = torch.from_numpy(r.arm_lp0).to(dev)
                    q_t = torch.from_numpy(r.arm_returns.mean(axis=1)).to(dev)
                    lp_cur = lp_f[bi, a_ids]
                    ratio = (lp_cur - lp0_t).clamp(-4.0, 4.0).exp()
                    pi_sub = F.softmax(lp0_t, dim=0)
                    v_bar = (pi_sub * q_t).sum()
                    adv_arms = q_t - v_bar  # Strictly unbiased linear counterfactual advantage!
                    s1 = ratio * adv_arms
                    s2 = ratio.clamp(1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_arms
                    pg_terms.append(-torch.minimum(s1, s2).sum())
                    # Optional BU Q-filter: apply BU KL only if Q(s, a_BU) >= best non-BU arm - 0.01
                    if cfg.bu_q_filter and r.bu_act_idx >= 0:
                        q_bu = float(q_t[r.bu_act_idx].item())
                        qfilt_mask.append(q_bu >= float(q_t.max().item()) - 0.01)
                    else:
                        qfilt_mask.append(True)

                pg_loss = torch.stack(pg_terms).mean()
                ent_loss = -float(cfg.ent_coef) * ent.float().mean()
                loss = pg_loss + ent_loss
                if bu_anchor is not None and bu_kl_now > 0.0:
                    qm_t = torch.tensor(qfilt_mask, device=dev, dtype=torch.bool)
                    bkl, bkl_v = bu_anchor.macro_action_kl(rx, rm, lp_f, amp=amp, row_mask=qm_t)
                    loss = loss + bu_kl_now * bkl
                    kl_vals.append(bkl_v)

                loss.backward()
                if muon_ps:
                    torch.nn.utils.clip_grad_norm_(muon_ps, cfg.muon_max_grad_norm)
                if adam_ps:
                    torch.nn.utils.clip_grad_norm_(adam_ps, cfg.adam_max_grad_norm)
                opt.step()
                pg_losses.append(float(pg_loss.detach().item()))

            # 2. Off-Policy Multi-Rollout Critic Update (child_obs -> Q_K)
            c_x = np.stack(child_obs_list)
            c_y = np.array(child_tgt_list, dtype=np.float32)
            c_sf = np.array(child_seed_list, dtype=np.int64)
            n_c = len(c_y)
            c_perm = rng.permutation(n_c)
            mb_c = 512
            for j0 in range(0, n_c, mb_c):
                idx_c = c_perm[j0 : j0 + mb_c]
                xb = torch.from_numpy(c_x[idx_c]).to(dev)
                yb = torch.from_numpy(c_y[idx_c]).to(dev)
                sfb = torch.from_numpy(c_sf[idx_c]).to(dev)
                opt.zero_grad(set_to_none=True)
                use_folds = model.critic_folds is not None
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out = model(xb, extra=True, return_folds=use_folds)
                    ro = out[3][:, 0].detach() if cfg.detach_critic_trunk else out[3][:, 0]
                    v_logits = model.v_dist.forward_logits(ro)
                    v_pred = model.v_dist.expected_value(v_logits)
                    vl = model.v_dist.loss(v_logits, yb)
                    if use_folds and len(out) > 6 and out[6] is not None:
                        vl_f, _ = model.critic_folds.loss(out[6], yb, sfb)
                        vl = 0.5 * (vl + vl_f)
                (float(cfg.vf_coef) * vl).backward()
                if muon_ps:
                    torch.nn.utils.clip_grad_norm_(muon_ps, cfg.muon_max_grad_norm)
                if adam_ps:
                    torch.nn.utils.clip_grad_norm_(adam_ps, cfg.adam_max_grad_norm)
                opt.step()
                vf_losses.append(float(vl.detach().item()))
                with torch.no_grad():
                    critic_rmses.append(float(torch.sqrt(((v_pred.float() - yb) ** 2).mean()).item()))

            # 3. Step D Solver-to-Actor Distillation Update
            if distill_rows and cfg.solver_distill_coef > 0.0:
                n_d = len(distill_rows)
                d_perm = rng.permutation(n_d)
                for k0 in range(0, n_d, 256):
                    sub = [distill_rows[int(idx)] for idx in d_perm[k0 : k0 + 256]]
                    dxb = torch.from_numpy(np.stack([r["x"] for r in sub])).to(dev)
                    dmb = torch.from_numpy(np.stack([r["mask"] for r in sub])).to(dev)
                    dab = torch.tensor([r["action"] for r in sub], device=dev, dtype=torch.long)
                    dpk = torch.from_numpy(np.stack([r["picks"] for r in sub])).to(dev)
                    dsp = torch.from_numpy(np.stack([r["action_sp"] for r in sub])).to(dev)
                    dpm = torch.from_numpy(np.stack([r["pick_masks"] for r in sub])).to(dev)
                    opt.zero_grad(set_to_none=True)
                    d_out = model.bc_loss(
                        dxb, dmb, dab, dsp, dpk, dpm, label_smoothing=0.02, pick_weight=1.0, amp=amp, pick_fn=net.pick_train
                    )
                    (float(cfg.solver_distill_coef) * d_out["loss"]).backward()
                    if muon_ps:
                        torch.nn.utils.clip_grad_norm_(muon_ps, cfg.muon_max_grad_norm)
                    if adam_ps:
                        torch.nn.utils.clip_grad_norm_(adam_ps, cfg.adam_max_grad_norm)
                    opt.step()
                    distill_losses.append(float(d_out["loss"].detach().item()))

            dt = max(1e-6, time.perf_counter() - t0)
            tot_steps = cstats["main_steps"] + cstats["branch_steps"]
            sps = tot_steps / dt
            row: dict[str, Any] = {
                "cycle": cycle,
                "steps": int(tot_steps),
                "sps": sps,
                "probes": cstats["probes"],
                "hard_probes": cstats["hard_probes"],
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "vl": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "branch_rmse": float(np.mean(critic_rmses)) if critic_rmses else float("nan"),
                "bu_macro_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
                "solver_distill_loss": float(np.mean(distill_losses)) if distill_losses else 0.0,
                "solver_overrides": cstats["solver_overrides"],
            }

            if cfg.eval_episodes > 0 and cfg.eval_every > 0 and (cycle % cfg.eval_every == 0 or cycle == cfg.cycles):
                ev_ass = evaluate_policy(
                    net,
                    dev,
                    episodes=cfg.eval_episodes,
                    threads=cfg.env_threads,
                    stake=cfg.stake,
                    seed=cfg.eval_seed,
                    amp=amp,
                    combat_solver=True,
                )
                ev_raw = evaluate_policy(
                    net,
                    dev,
                    episodes=cfg.eval_episodes,
                    threads=cfg.env_threads,
                    stake=cfg.stake,
                    seed=cfg.eval_seed,
                    amp=amp,
                    combat_solver=False,
                )
                row["eval_assisted_win"] = ev_ass["greedy_win"]
                row["eval_assisted_ante"] = ev_ass["greedy_ante"]
                row["eval_raw_win"] = ev_raw["greedy_win"]
                row["eval_raw_ante"] = ev_raw["greedy_ante"]
                if ev_ass["greedy_win"] >= best_eval:
                    best_eval = ev_ass["greedy_win"]
                    save_checkpoint(weights_dir / "best.pt", model, net.config, opt=opt, state={"cycle": cycle, "best_eval": best_eval})
            save_checkpoint(weights_dir / "last.pt", model, net.config, opt=opt, state={"cycle": cycle, "best_eval": best_eval})
            logger.log(row)
            ev_s = (
                f" | eval_ass={row['eval_assisted_win']:.1%} eval_raw={row['eval_raw_win']:.1%}"
                if "eval_assisted_win" in row
                else ""
            )
            print(
                f"[VinePPO:{cfg.name}] c={cycle:02d}/{cfg.cycles} | probes={int(cstats['probes'])} (hard={int(cstats['hard_probes'])}) | "
                f"{sps:,.0f} sps | branch_rmse={row['branch_rmse']:.4f} | bu_kl={row['bu_macro_kl']:.4f} | "
                f"distill={row['solver_distill_loss']:.4f}{ev_s}",
                flush=True,
            )
        return {"weights_dir": str(weights_dir), "metrics_dir": str(metrics_dir), "best_eval": best_eval}
    finally:
        main_vec.close()
        branch_vec.close()


def parse_args(argv: list[str] | None = None) -> VinePPOConfig:
    p = argparse.ArgumentParser(description="Steps C & D Selective Full-Run CRN Rollout VinePPO.")
    p.add_argument("--name", default="vine_step_c")
    p.add_argument("--weights", required=True)
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="d512")
    p.add_argument("--multi-glob-tokens", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--uniform-decks", action="store_true")
    p.add_argument("--cycles", type=int, default=20)
    p.add_argument("--probes-per-cycle", type=int, default=512)
    p.add_argument("--main-envs", type=int, default=96)
    p.add_argument("--branch-envs", type=int, default=1024)
    p.add_argument("--env-threads", type=int, default=16)
    p.add_argument("--max-branch-ante", type=int, default=6)
    p.add_argument("--max-probes-per-game", type=int, default=8)
    p.add_argument("--arms-per-probe", type=int, default=4)
    p.add_argument("--k-worlds", type=int, default=6)
    p.add_argument("--horizon-antes", type=int, default=0)
    p.add_argument("--branch-ent-thresh", type=float, default=0.28)
    p.add_argument("--branch-margin-thresh", type=float, default=0.35)
    p.add_argument("--hard-deck-branch-weight", type=float, default=2.5)
    p.add_argument("--bu-start-frac", type=float, default=0.15)
    p.add_argument("--bu-teacher-weights", default="")
    p.add_argument("--bu-kl-coef", type=float, default=0.0)
    p.add_argument("--bu-kl-end", type=float, default=0.0)
    p.add_argument("--bu-kl-anneal-cycles", type=int, default=12)
    p.add_argument("--no-bu-q-filter", action="store_true")
    p.add_argument("--solver-distill-coef", type=float, default=0.20)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--lr-min", type=float, default=5e-6)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--vf-coef", type=float, default=0.25)
    p.add_argument("--detach-critic-trunk", action="store_true")
    p.add_argument("--critic-folds", type=int, default=0)
    p.add_argument("--no-fast-guard", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--len-buckets", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--eval-seed", type=int, default=100_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ns = p.parse_args(argv)
    return VinePPOConfig(
        name=ns.name,
        weights=ns.weights,
        preset=ns.preset,
        multi_glob_tokens=bool(ns.multi_glob_tokens),
        seed=ns.seed,
        stake=ns.stake,
        uniform_decks=bool(ns.uniform_decks),
        cycles=ns.cycles,
        probes_per_cycle=ns.probes_per_cycle,
        main_envs=ns.main_envs,
        branch_envs=ns.branch_envs,
        env_threads=ns.env_threads,
        max_branch_ante=ns.max_branch_ante,
        max_probes_per_game=ns.max_probes_per_game,
        arms_per_probe=ns.arms_per_probe,
        k_worlds=ns.k_worlds,
        horizon_antes=ns.horizon_antes,
        branch_ent_thresh=ns.branch_ent_thresh,
        branch_margin_thresh=ns.branch_margin_thresh,
        hard_deck_branch_weight=ns.hard_deck_branch_weight,
        bu_start_frac=ns.bu_start_frac,
        bu_teacher_weights=ns.bu_teacher_weights,
        bu_kl_coef=ns.bu_kl_coef,
        bu_kl_end=ns.bu_kl_end,
        bu_kl_anneal_cycles=ns.bu_kl_anneal_cycles,
        bu_q_filter=not ns.no_bu_q_filter,
        solver_distill_coef=ns.solver_distill_coef,
        lr=ns.lr,
        lr_min=ns.lr_min,
        ent_coef=ns.ent_coef,
        vf_coef=ns.vf_coef,
        detach_critic_trunk=bool(ns.detach_critic_trunk),
        critic_folds=ns.critic_folds,
        fast_guard=not ns.no_fast_guard,
        bf16=not ns.no_bf16,
        len_buckets=ns.len_buckets,
        compile_model=bool(ns.compile),
        eval_every=ns.eval_every,
        eval_episodes=ns.eval_episodes,
        eval_seed=ns.eval_seed,
        device=ns.device,
    )


def main(argv: list[str] | None = None) -> None:
    train_vine_ppo(parse_args(argv))


if __name__ == "__main__":
    main()
