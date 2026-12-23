"""Step 4B Blind-Level Combat CRN Counterfactual Search & Advantage Training.

Unlike full-run (350-step) binary P(win) rollouts, SelectingHand decisions inside a
blind complete in ~2-6 steps. Rolling competing (action_id, picks) arms across
K paired CRN deck determinizations to blind completion (+ deterministic RoundEval
CASH_OUT into Shop) yields low-variance blind survival + post-cashout V(s) targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from training.models import hand_select as HS
from training.sim.env import ACTIONS, DECKS, BalatroEnv, BalatroVecEnv

_PLAY_ID: int = ACTIONS.index("PLAY")
_DISCARD_ID: int = ACTIONS.index("DISCARD")
_CASH_OUT_ID: int = ACTIONS.index("CASH_OUT")
_REORDER_JOKERS_ID: int = ACTIONS.index("REORDER_JOKERS")


@dataclass
class CombatVineConfig:
    max_ante: int = 4
    k_worlds: int = 16
    max_arms: int = 6
    n_stoch: int = 4
    max_blind_steps: int = 16
    min_margin: float = 0.020
    se_mult: float = 1.5
    include_solver: bool = True
    stoch_temp: float = 1.15
    adv_temp: float = 0.05
    black_weight: float = 3.0
    hard_weight: float = 2.0


@dataclass
class CombatArm:
    action_id: int
    picks: np.ndarray        # int8 (5,)
    sel_spec: np.ndarray     # int32 (4,)
    pick_mask: np.ndarray    # int32 (5,)
    child_env: BalatroEnv | None
    child_obs: np.ndarray
    child_done: bool
    child_won: bool
    logp_joint: float
    source: str = "policy"


@dataclass
class CombatProbeResult:
    root_obs: np.ndarray
    root_mask: np.ndarray
    seed: int
    ante: int
    deck: str
    arms: list[CombatArm]
    arm_returns: np.ndarray     # (A, K) float32
    cleared_fracs: np.ndarray   # (A,) float32
    q_means: np.ndarray         # (A,) float32
    best_idx: int
    margin: float
    se_diff: float
    override: bool
    best_action: int
    best_picks: np.ndarray      # int8 (5,)
    best_spec: np.ndarray       # int32 (4,)
    best_pick_mask: np.ndarray  # int32 (5,)


def canon_picks_key(action_id: int, picks: Sequence[int] | np.ndarray) -> tuple[int, tuple[int, ...]]:
    """Canonical deduplication key for a (action_id, picks) combat move.

    Trailing -1 pad slots are stripped. DISCARD picks are order-invariant (sorted);
    PLAY picks preserve card order because left-to-right trigger order matters in Balatro.
    """
    valid = [int(p) for p in picks if int(p) >= 0]
    if int(action_id) == _DISCARD_ID:
        valid.sort()
    return (int(action_id), tuple(valid))


def paired_crn_select(
    arm_returns: np.ndarray,
    *,
    min_margin: float = 0.020,
    se_mult: float = 1.5,
) -> tuple[int, np.ndarray, float, float, bool]:
    """Selects the best combat arm under a strict paired CRN standard-error gate.

    Arm 0 must be the greedy baseline arm so paired diffs are computed vs greedy.
    """
    arr = np.asarray(arm_returns, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"arm_returns must have shape (A>=1, K>=1), got {arr.shape}")
    q_means = arr.mean(axis=1).astype(np.float32)
    best_idx = int(np.argmax(q_means))
    if best_idx == 0 or arr.shape[0] == 1:
        return 0, q_means, 0.0, 0.0, False
    diffs = arr[best_idx] - arr[0]
    margin = float(diffs.mean())
    k = int(arr.shape[1])
    se_diff = float(diffs.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
    override = bool(margin >= float(min_margin) and margin >= float(se_mult) * se_diff)
    return (best_idx if override else 0), q_means, margin, se_diff, override


def _pad_picks5(picks: Sequence[int] | np.ndarray) -> np.ndarray:
    out = np.full(5, -1, dtype=np.int8)
    valid = [int(p) for p in picks if int(p) >= 0][:5]
    for i, v in enumerate(valid):
        out[i] = np.int8(v)
    return out


def _advance_post_blind(env: BalatroEnv) -> tuple[bool, bool]:
    """Advances a leaf out of RoundEval via deterministic CASH_OUT if legal.

    Returns (done, won) after advancing so Shop/BlindSelect V(s) sees Gold, Blue Seal,
    remaining-hand payout, and joker scaling.
    """
    st_name, ante, _, _, _, _, term = env.status()
    if term:
        return True, bool(int(ante) > 8)
    if st_name == "RoundEval":
        mask = env.action_masks()
        if bool(mask[_CASH_OUT_ID]):
            _, _, t2, tr2, info2 = env.step((_CASH_OUT_ID, ()))
            won2 = bool(info2.get("won", False) or int(info2.get("ante", 1)) > 8)
            return bool(t2 or tr2), won2
    return False, False


def _step_combat_arm(
    snap: BalatroEnv,
    action_id: int,
    picks: Sequence[int] | np.ndarray,
    sel_spec: np.ndarray,
    pick_mask: np.ndarray,
    logp_joint: float,
    source: str,
) -> CombatArm | None:
    """Clones `snap`, applies one combat (action_id, picks) move, and snapshots child."""
    c_env = snap.clone_env()
    pk_valid = tuple(int(p) for p in picks if int(p) >= 0)
    _, _, term, trunc, info = c_env.step((int(action_id), pk_valid))
    if info.get("illegal"):
        c_env.close()
        return None
    done = bool(term or trunc)
    won = bool(info.get("won", False) or int(info.get("ante", 1)) > 8)
    if not done:
        st_name, _, _, _, _, _, t_now = c_env.status()
        if t_now:
            done = True
        elif st_name == "RoundEval":
            mask = c_env.action_masks()
            if bool(mask[_CASH_OUT_ID]):
                _, _, t2, tr2, info2 = c_env.step((_CASH_OUT_ID, ()))
                done = bool(t2 or tr2)
                won = bool(won or info2.get("won", False) or int(info2.get("ante", 1)) > 8)
    c_env.write_obs()
    c_obs = c_env.full_obs.astype(np.float32).copy()
    if done:
        c_env.close()
        c_env_out: BalatroEnv | None = None
    else:
        c_env_out = c_env
    return CombatArm(
        action_id=int(action_id),
        picks=_pad_picks5(pk_valid),
        sel_spec=np.asarray(sel_spec, dtype=np.int32).copy(),
        pick_mask=np.asarray(pick_mask, dtype=np.int32).copy(),
        child_env=c_env_out,
        child_obs=c_obs,
        child_done=done,
        child_won=won,
        logp_joint=float(logp_joint),
        source=source,
    )


def build_combat_candidates(
    snap: BalatroEnv,
    net: Any,
    dev: torch.device,
    *,
    cfg: CombatVineConfig | None = None,
    amp: bool = False,
) -> list[CombatArm]:
    """Generates up to `cfg.max_arms` deduplicated (action_id, picks) arms for SelectingHand."""
    c = cfg or CombatVineConfig()
    snap.write_obs()
    root_obs = snap.full_obs.astype(np.float32)
    root_mask = snap.action_masks().astype(bool)
    root_specs = snap._specs.astype(np.int32)
    root_hctx = np.asarray(snap.hand_ctx()).copy()
    if int(root_mask.sum()) == 0:
        return []

    model = net.model
    x_t = torch.from_numpy(root_obs[None]).to(dev)
    m_t = torch.from_numpy(root_mask[None]).to(dev)
    sp_t = torch.from_numpy(root_specs[None]).to(dev)
    hctx_np = root_hctx[None]
    hctx_t = torch.from_numpy(hctx_np).to(dev)

    # Map (action_id, picks_tuple) with deduplication; keep Greedy first (index 0).
    seen: set[tuple[int, tuple[int, ...]]] = set()
    arms: list[CombatArm] = []

    def _try_add(act_i: int, pk_seq: Sequence[int] | np.ndarray, sp_row: np.ndarray, pm_row: np.ndarray, lp_val: float, src: str) -> None:
        if len(arms) >= c.max_arms:
            return
        key = canon_picks_key(act_i, pk_seq)
        if key in seen:
            return
        arm = _step_combat_arm(snap, act_i, pk_seq, sp_row, pm_row, lp_val, src)
        if arm is not None:
            seen.add(key)
            arms.append(arm)

    with torch.no_grad():
        # 1. Arm 0: Greedy policy move
        ga, glp, _, gpk, gsp, gpm = model.act(
            x_t, m_t, sp_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=True
        )
        ga_i = int(ga.item())
        gpk_np = gpk[0].cpu().numpy()
        _try_add(ga_i, gpk_np, gsp[0].cpu().numpy(), gpm[0].cpu().numpy(), float(glp.item()), "greedy")

        # 2. Forced counter-arms so PLAY vs DISCARD is always directly contested when legal
        for forced_id, src_name in ((_DISCARD_ID, "force_discard"), (_PLAY_ID, "force_play")):
            if forced_id != ga_i and bool(root_mask[forced_id]) and len(arms) < c.max_arms:
                fm = np.zeros_like(root_mask)
                fm[forced_id] = True
                fa, flp, _, fpk, fsp, fpm = model.act(
                    x_t, torch.from_numpy(fm[None]).to(dev), sp_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=True
                )
                _try_add(
                    int(fa.item()),
                    fpk[0].cpu().numpy(),
                    fsp[0].cpu().numpy(),
                    fpm[0].cpu().numpy(),
                    float(flp.item()),
                    src_name,
                )

        # 3. Unforced Rust solve_combat proposal arms (full & fast-score) if requested
        if c.include_solver and len(arms) < c.max_arms:
            gpk_valid = tuple(int(p) for p in gpk_np if int(p) >= 0)
            vmap_np = model.sel_vmap.detach().cpu().numpy()
            for fc_flag, src_name in ((True, "solver_full"), (False, "solver_fast")):
                if len(arms) >= c.max_arms:
                    break
                sol = snap.solve_combat(ga_i, gpk_valid, full_combat=fc_flag)
                if sol is None:
                    continue
                sa, spk, _ = sol
                sa_i = int(sa)
                if not bool(root_mask[sa_i]):
                    continue
                key = canon_picks_key(sa_i, spk)
                if key in seen:
                    continue
                pk5 = _pad_picks5(spk)
                vi_i = int(vmap_np[sa_i])
                lo_i, hi_i, el_i = (int(v) for v in root_specs[max(0, vi_i)])
                if vi_i < 0:
                    hi_i = -1
                sp_row = np.array([vi_i, lo_i, hi_i, el_i], dtype=np.int32)
                pm_np = np.full(5, HS.STOP_BIT, dtype=np.int32)
                avail_bits = el_i
                for step_i in range(5):
                    pk_v = int(pk5[step_i])
                    if pk_v < 0:
                        pm_np[step_i] = HS.STOP_BIT
                        break
                    pm_np[step_i] = avail_bits | (HS.STOP_BIT if step_i >= lo_i else 0)
                    avail_bits &= ~(1 << pk_v)
                sa_t = torch.tensor([sa_i], device=dev, dtype=torch.long)
                slp, _, _ = model.evaluate_actions(
                    x_t,
                    m_t,
                    sa_t,
                    torch.from_numpy(sp_row[None]).to(dev, dtype=torch.long),
                    torch.from_numpy(pk5[None].astype(np.int64)).to(dev),
                    torch.from_numpy(pm_np[None]).to(dev),
                    amp=amp,
                    pick_fn=net.pick_roll,
                    return_extras=False,
                )
                _try_add(sa_i, pk5, sp_row, pm_np, float(slp.item()), src_name)

        # 4. Stochastic policy arms exploring alternative action types & 5-card subsets
        if c.n_stoch > 0 and len(arms) < c.max_arms:
            k_s = int(c.n_stoch)
            sx = x_t.expand(k_s, -1)
            sm = m_t.expand(k_s, -1)
            ssp = sp_t.expand(k_s, -1, -1)
            shctx = hctx_t.expand(k_s, -1)
            shctx_np = np.broadcast_to(hctx_np, (k_s, hctx_np.shape[1])).copy()
            sa_b, slp_b, _, spk_b, ssp_b, spm_b = model.act(
                sx, sm, ssp, shctx, shctx_np, amp=amp, pick_fn=net.pick_roll, greedy=False, action_temp=float(c.stoch_temp)
            )
            sa_cpu = sa_b.cpu().numpy()
            slp_cpu = slp_b.cpu().numpy()
            spk_cpu = spk_b.cpu().numpy()
            ssp_cpu = ssp_b.cpu().numpy()
            spm_cpu = spm_b.cpu().numpy()
            for bi in range(k_s):
                if len(arms) >= c.max_arms:
                    break
                _try_add(
                    int(sa_cpu[bi]),
                    spk_cpu[bi],
                    ssp_cpu[bi],
                    spm_cpu[bi],
                    float(slp_cpu[bi]),
                    "stoch",
                )

    return arms


@torch.no_grad()
def evaluate_combat_probes_crn(
    root_envs: Sequence[BalatroEnv],
    probe_meta: Sequence[tuple[int, int, str]],  # (seed, ante, deck)
    net: Any,
    dev: torch.device,
    *,
    branch_vec: BalatroVecEnv | None = None,
    cfg: CombatVineConfig | None = None,
    rng: np.random.Generator | None = None,
    amp: bool = False,
) -> list[CombatProbeResult]:
    """Evaluates SelectingHand probes over K paired CRN 1-blind completions.

    Every arm in a probe shares the exact same K deck determinization seeds via
    `branch_vec.load_slots`, advancing leaves out of `RoundEval` via `CASH_OUT`
    and scoring `0.0` on death or `V(post_cashout)` on blind clear.
    """
    c = cfg or CombatVineConfig()
    g = rng or np.random.default_rng(12345)
    model = net.model
    was_training = model.training
    model.eval()

    probes_raw: list[tuple[np.ndarray, np.ndarray, int, int, str, list[CombatArm], list[int]]] = []
    for snap, (p_seed, ante, deck) in zip(root_envs, probe_meta):
        arms = build_combat_candidates(snap, net, dev, cfg=c, amp=amp)
        if len(arms) < 2:
            for ar in arms:
                if ar.child_env is not None:
                    ar.child_env.close()
            continue
        snap.write_obs()
        r_obs = snap.full_obs.astype(np.float32).copy()
        r_mask = snap.action_masks().astype(bool).copy()
        w_seeds = [int(g.integers(1, 2**31 - 1)) for _ in range(int(c.k_worlds))]
        probes_raw.append((r_obs, r_mask, int(p_seed), int(ante), str(deck), arms, w_seeds))

    if not probes_raw:
        if was_training:
            model.train()
        return []

    # Prepare evaluation vector slots
    k_w = int(c.k_worlds)
    arms_total = sum(len(p[5]) for p in probes_raw)
    returns_per_probe = [np.zeros((len(p[5]), k_w), dtype=np.float32) for p in probes_raw]
    cleared_per_probe = [np.zeros((len(p[5]), k_w), dtype=np.float32) for p in probes_raw]

    # Pre-score any arms whose immediate root step already ended the blind
    live_tasks: list[tuple[int, int, int, int, BalatroEnv]] = []  # (pi, ai, wi, w_seed, env)
    leaf_eval_obs: list[np.ndarray] = []
    leaf_eval_loc: list[tuple[int, int, int]] = []  # (pi, ai, wi)

    for pi, (_, _, _, _, _, arms, w_seeds) in enumerate(probes_raw):
        for ai, ar in enumerate(arms):
            if ar.child_env is None:
                if ar.child_done and not ar.child_won:
                    # Died on this move across all worlds
                    returns_per_probe[pi][ai, :] = 0.0
                    cleared_per_probe[pi][ai, :] = 0.0
                else:
                    # Cleared blind on root action itself! Evaluate post-cashout child_obs
                    cleared_per_probe[pi][ai, :] = 1.0
                    for wi in range(k_w):
                        leaf_eval_obs.append(ar.child_obs)
                        leaf_eval_loc.append((pi, ai, wi))
            else:
                st_name, _, _, _, _, _, term_now = ar.child_env.status()
                if term_now:
                    returns_per_probe[pi][ai, :] = 0.0
                    cleared_per_probe[pi][ai, :] = 0.0
                elif st_name != "SelectingHand":
                    # Already exited combat (Shop / BlindSelect / RoundEval->Shop)
                    cleared_per_probe[pi][ai, :] = 1.0
                    for wi in range(k_w):
                        leaf_eval_obs.append(ar.child_obs)
                        leaf_eval_loc.append((pi, ai, wi))
                else:
                    for wi, ws in enumerate(w_seeds):
                        live_tasks.append((pi, ai, wi, ws, ar.child_env))

    own_vec = branch_vec is None
    if live_tasks:
        n_vec = len(live_tasks) if own_vec else branch_vec.num_envs
        if own_vec:
            n_vec = min(max(len(live_tasks), 8), 512)
            branch_vec = BalatroVecEnv(
                n_vec,
                deck=DECKS[0],
                stake=8,
                max_steps=2000,
                endless_ante=8,
                threads=min(8, n_vec),
                seed_start=int(g.integers(1, 2**31 - 1)),
                reorder_mask=True,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
            branch_vec.reset(seeds=g.integers(1, 2**31 - 1, size=n_vec, dtype=np.uint64))

        assert branch_vec is not None
        b_cap = branch_vec.num_envs
        task_cursor = 0
        slot_meta: list[tuple[int, int, int] | None] = [None] * b_cap
        slot_steps = np.zeros(b_cap, dtype=np.int32)
        active = np.zeros(b_cap, dtype=np.uint8)

        def _refill() -> None:
            nonlocal task_cursor
            free = [si for si in range(b_cap) if slot_meta[si] is None]
            if not free or task_cursor >= len(live_tasks):
                return
            idxs: list[int] = []
            envs: list[BalatroEnv] = []
            seeds: list[int] = []
            for si in free:
                if task_cursor >= len(live_tasks):
                    break
                pi, ai, wi, ws, c_env = live_tasks[task_cursor]
                task_cursor += 1
                slot_meta[si] = (pi, ai, wi)
                slot_steps[si] = 0
                active[si] = 1
                idxs.append(si)
                envs.append(c_env)
                seeds.append(ws)
            if idxs:
                branch_vec.load_slots(idxs, envs, seeds)

        _refill()
        while bool(active.any()) or task_cursor < len(live_tasks):
            _refill()
            act_slots = np.flatnonzero((active > 0) & (branch_vec._masks.sum(axis=1) > 0))
            if len(act_slots) == 0:
                break
            bx_np = np.concatenate([branch_vec.obs_buffer[act_slots], branch_vec._sel[act_slots]], axis=1)
            bm_np = branch_vec._masks[act_slots].astype(bool)
            ba_sub, _, _, bpk_sub, _, _ = model.act(
                torch.from_numpy(bx_np).to(dev, non_blocking=True),
                torch.from_numpy(bm_np).to(dev, non_blocking=True),
                torch.from_numpy(branch_vec._specs[act_slots]).to(dev, non_blocking=True),
                torch.from_numpy(branch_vec._hctx[act_slots]).to(dev, non_blocking=True),
                branch_vec._hctx[act_slots],
                amp=amp,
                pick_fn=net.pick_roll,
                greedy=True,
            )
            ba_np = np.zeros(b_cap, dtype=np.int32)
            bpk_np = np.full((b_cap, 5), -1, dtype=np.int32)
            idle = np.flatnonzero(active == 0)
            if len(idle) > 0:
                ba_np[idle] = np.argmax(branch_vec._masks[idle], axis=1).astype(np.int32)
            ba_np[act_slots] = ba_sub.cpu().numpy().astype(np.int32)
            bpk_np[act_slots] = bpk_sub.cpu().numpy().astype(np.int32)
            branch_vec.apply_combat_solver(ba_np, bpk_np, active, full_combat=False, fast_guard=True)
            b_o, _, b_term, b_trunc, b_info = branch_vec.step(ba_np, bpk_np)
            slot_steps += 1

            # Blind ends as soon as slot leaves SelectingHand (RoundEval/Shop/BlindSelect/GameOver)
            # Note: state_id 1 == SelectingHand, 2 == RoundEval
            st_ids = branch_vec._state_ids if hasattr(branch_vec, "_state_ids") else None
            # Step RoundEval -> CASH_OUT deterministically via snapshot_slot if needed, or detect RoundEval via CASH_OUT mask
            cashout_legal = branch_vec._masks[:, _CASH_OUT_ID].astype(bool)
            if st_ids is not None:
                left_combat = (st_ids != 1)
            else:
                left_combat = (~branch_vec._masks[:, _PLAY_ID].astype(bool)) & (~branch_vec._masks[:, _DISCARD_ID].astype(bool))

            # Advance any live RoundEval slots cleanly via one CASH_OUT step before reading leaf obs
            need_cashout = (active > 0) & (~b_term) & (~b_trunc) & cashout_legal
            if bool(need_cashout.any()):
                co_idxs = np.flatnonzero(need_cashout)
                for si in co_idxs:
                    meta = slot_meta[int(si)]
                    if meta is None:
                        continue
                    pi, ai, wi = meta
                    s_env = branch_vec.snapshot_slot(int(si))
                    done_co, won_co = _advance_post_blind(s_env)
                    if done_co and not won_co:
                        returns_per_probe[pi][ai, wi] = 0.0
                        cleared_per_probe[pi][ai, wi] = 0.0
                    elif done_co and won_co:
                        returns_per_probe[pi][ai, wi] = 1.0
                        cleared_per_probe[pi][ai, wi] = 1.0
                    else:
                        s_env.write_obs()
                        cleared_per_probe[pi][ai, wi] = 1.0
                        leaf_eval_obs.append(s_env.full_obs.astype(np.float32).copy())
                        leaf_eval_loc.append((pi, ai, wi))
                    s_env.close()
                    slot_meta[int(si)] = None
                    active[int(si)] = 0

            done_now = (active > 0) & (b_term | b_trunc | left_combat | (slot_steps >= int(c.max_blind_steps)))
            for si in np.flatnonzero(done_now):
                meta = slot_meta[int(si)]
                if meta is None:
                    continue
                pi, ai, wi = meta
                won_i = bool(b_info["won"][int(si)] or int(b_info["ante"][int(si)]) > 8)
                dead_i = bool((b_term[int(si)] or b_trunc[int(si)]) and not won_i)
                if dead_i:
                    returns_per_probe[pi][ai, wi] = 0.0
                    cleared_per_probe[pi][ai, wi] = 0.0
                elif won_i:
                    returns_per_probe[pi][ai, wi] = 1.0
                    cleared_per_probe[pi][ai, wi] = 1.0
                else:
                    lx = np.concatenate([branch_vec.obs_buffer[int(si)], b_o["selection"][int(si)]], axis=0).astype(np.float32)
                    cleared_per_probe[pi][ai, wi] = 1.0
                    leaf_eval_obs.append(lx)
                    leaf_eval_loc.append((pi, ai, wi))
                slot_meta[int(si)] = None
                active[int(si)] = 0
            _refill()

        if own_vec and branch_vec is not None:
            branch_vec.close()

    # Batch evaluate V(post_cashout) on all surviving blind leaves
    if leaf_eval_obs:
        dc = getattr(model, "_detached_critic", None)
        dc_beta = float(getattr(model, "_detached_critic_lcb_beta", 0.5))
        val_fn = model.predict_value_oof if hasattr(model, "predict_value_oof") else model.predict_value
        for i0 in range(0, len(leaf_eval_obs), 512):
            bx = torch.from_numpy(np.stack(leaf_eval_obs[i0 : i0 + 512])).to(dev)
            if dc is not None:
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    ro = model(bx, extra=True)[3][:, 0].float()
                vals = dc.predict_lcb(ro, bx, lcb_beta=dc_beta).float().clamp(0.0, 1.0).cpu().numpy()
            else:
                vals = val_fn(bx, amp=amp).float().clamp(0.0, 1.0).cpu().numpy()
            for j, v_j in enumerate(vals):
                pi, ai, wi = leaf_eval_loc[i0 + j]
                returns_per_probe[pi][ai, wi] = float(v_j)

    # Close child envs cleanly now that rollouts finished
    results: list[CombatProbeResult] = []
    for pi, (r_obs, r_mask, p_seed, ante, deck, arms, _) in enumerate(probes_raw):
        for ar in arms:
            if ar.child_env is not None:
                ar.child_env.close()
                ar.child_env = None
        arm_ret = returns_per_probe[pi]
        clr_frac = cleared_per_probe[pi].mean(axis=1).astype(np.float32)
        best_idx, q_means, margin, se_diff, override = paired_crn_select(
            arm_ret, min_margin=c.min_margin, se_mult=c.se_mult
        )
        chosen = arms[best_idx]
        results.append(
            CombatProbeResult(
                root_obs=r_obs,
                root_mask=r_mask,
                seed=p_seed,
                ante=ante,
                deck=deck,
                arms=arms,
                arm_returns=arm_ret,
                cleared_fracs=clr_frac,
                q_means=q_means,
                best_idx=best_idx,
                margin=margin,
                se_diff=se_diff,
                override=override,
                best_action=chosen.action_id,
                best_picks=chosen.picks,
                best_spec=chosen.sel_spec,
                best_pick_mask=chosen.pick_mask,
            )
        )

    if was_training:
        model.train()
    return results


def combat_vine_loss(
    model: Any,
    net: Any,
    probes: Sequence[CombatProbeResult],
    dev: torch.device,
    *,
    anchor: Any | None = None,
    anchor_kl_coef: float = 0.0,
    ent_coef: float = 0.0,
    dpo_beta: float = 0.5,
    override_only: bool = False,
    amp: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference-anchored pairwise DPO + set-invariant KL regularization on CombatProbeResults."""
    del override_only  # All roots participate in anchor KL; verified override pairs drive DPO.
    all_rows = list(probes)
    if not all_rows:
        z = torch.zeros((), device=dev, dtype=torch.float32)
        return z, {"n_rows": 0.0, "n_overrides": 0.0, "dpo_loss": 0.0, "dpo_acc": 0.0, "combat_ent": 0.0, "anchor_kl": 0.0}

    ov_rows = [p for p in all_rows if p.override and len(p.arms) >= 2 and p.best_idx != 0]
    loss = torch.zeros((), device=dev, dtype=torch.float32)
    dpo_loss_val = 0.0
    dpo_acc_val = 0.0

    if ov_rows:
        ox = torch.from_numpy(np.stack([p.root_obs for p in ov_rows])).to(dev)
        om = torch.from_numpy(np.stack([p.root_mask for p in ov_rows])).to(dev)
        b_act = torch.tensor([p.best_action for p in ov_rows], device=dev, dtype=torch.long)
        b_sp = torch.from_numpy(np.stack([p.best_spec for p in ov_rows])).to(dev, dtype=torch.long)
        b_pk = torch.from_numpy(np.stack([p.best_picks for p in ov_rows])).to(dev, dtype=torch.long)
        b_pm = torch.from_numpy(np.stack([p.best_pick_mask for p in ov_rows])).to(dev, dtype=torch.int32)
        g_act = torch.tensor([p.arms[0].action_id for p in ov_rows], device=dev, dtype=torch.long)
        g_sp = torch.from_numpy(np.stack([p.arms[0].sel_spec for p in ov_rows])).to(dev, dtype=torch.long)
        g_pk = torch.from_numpy(np.stack([p.arms[0].picks for p in ov_rows])).to(dev, dtype=torch.long)
        g_pm = torch.from_numpy(np.stack([p.arms[0].pick_mask for p in ov_rows])).to(dev, dtype=torch.int32)

        lp_b_cur, _, _ = model.evaluate_actions(
            ox, om, b_act, b_sp, b_pk, b_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
        )
        lp_0_cur, _, _ = model.evaluate_actions(
            ox, om, g_act, g_sp, g_pk, g_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
        )
        if anchor is not None:
            with torch.no_grad():
                lp_b_ref, _, _ = anchor.model.evaluate_actions(
                    ox, om, b_act, b_sp, b_pk, b_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
                )
                lp_0_ref, _, _ = anchor.model.evaluate_actions(
                    ox, om, g_act, g_sp, g_pk, g_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
                )
        else:
            lp_b_ref = lp_b_cur.detach()
            lp_0_ref = lp_0_cur.detach()

        delta_b = (lp_b_cur.float() - lp_b_ref.float()).clamp(-6.0, 6.0)
        delta_0 = (lp_0_cur.float() - lp_0_ref.float()).clamp(-6.0, 6.0)
        dpo_logits = float(dpo_beta) * (delta_b - delta_0)
        wt_ov = torch.tensor([1.0 + 4.0 * p.margin for p in ov_rows], device=dev, dtype=torch.float32)
        wt_ov = wt_ov / wt_ov.mean().clamp(min=1e-6)
        loss_dpo = -(wt_ov * F.logsigmoid(dpo_logits)).mean()
        loss = loss + loss_dpo
        dpo_loss_val = float(loss_dpo.detach().item())
        dpo_acc_val = float((dpo_logits > 0.0).float().mean().item())

    ent_mean_val = 0.0
    akl_val = 0.0
    if (anchor is not None and anchor_kl_coef > 0.0) or ent_coef > 0.0:
        xb = torch.from_numpy(np.stack([p.root_obs for p in all_rows])).to(dev)
        mb = torch.from_numpy(np.stack([p.root_mask for p in all_rows])).to(dev)
        a0_act = torch.tensor([p.arms[0].action_id for p in all_rows], device=dev, dtype=torch.long)
        a0_sp = torch.from_numpy(np.stack([p.arms[0].sel_spec for p in all_rows])).to(dev, dtype=torch.long)
        a0_pk = torch.from_numpy(np.stack([p.arms[0].picks for p in all_rows])).to(dev, dtype=torch.long)
        a0_pm = torch.from_numpy(np.stack([p.arms[0].pick_mask for p in all_rows])).to(dev, dtype=torch.int32)

        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(xb, extra=True)
            lp_act, ent_a = model.action_dist(out[0], out[3], mb)
        lp_a0_cur, _, ent_sum = model.evaluate_actions(
            xb, mb, a0_act, a0_sp, a0_pk, a0_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
        )
        ent_mean = ent_sum.float() / float(max(1, len(all_rows)))
        ent_mean_val = float(ent_mean.detach().item())
        if ent_coef > 0.0:
            loss = loss - float(ent_coef) * ent_mean
        if anchor is not None and anchor_kl_coef > 0.0:
            akl_a, akl_a_val = anchor.action_kl(xb, mb, lp_act.float(), amp=amp)
            with torch.no_grad():
                lp_a0_ref, _, _ = anchor.model.evaluate_actions(
                    xb, mb, a0_act, a0_sp, a0_pk, a0_pm, amp=amp, pick_fn=net.pick_train, return_extras=False, set_invariant=True
                )
            dk = (lp_a0_ref.float() - lp_a0_cur.float()).clamp(-3.0, 3.0)
            kl_j = (dk.exp() - 1.0 - dk).mean()
            loss = loss + float(anchor_kl_coef) * (akl_a + kl_j)
            akl_val = float(0.5 * (akl_a_val + kl_j.detach().item()))

    return loss, {
        "n_rows": float(len(all_rows)),
        "n_overrides": float(len(ov_rows)),
        "dpo_loss": dpo_loss_val,
        "dpo_acc": dpo_acc_val,
        "combat_ent": ent_mean_val,
        "anchor_kl": akl_val,
    }
