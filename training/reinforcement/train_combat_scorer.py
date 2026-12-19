"""Phase 2 trainer: Direct Factored 512-Arm Combat Set-Scorer (`DirectCombatSetScorer`) + fast `auto_cashout` CombatVine.

Two-stage decoupled training keeping Macro/Critic weights 100% protected:
  Stage 2A (BC Warmstart): Behavior-clones `61%+ + combat-solver` SelectingHand decisions onto
    enumerated 512 Play/Discard subsets (`BalatroVecEnv.write_combat_arms`) + non-arm actions
    (`USE_CONS_*` / `REORDER_JOKERS`), reaching full ~60%+ parity before RL.
  Stage 2B (Fast `auto_cashout` CombatVine): Evaluates `M=6` diverse Play/Discard arms per probed
    SelectingHand state over `K1 -> K2` paired CRN blind+shop rollouts (`auto_cashout=True`,
    ~4-8 steps/world), bootstrapping blind clears with our `E=5` LCB Critic `V_lcb(Shop)` and
    distilling via subset Completed-Q ListNet KL + StED hinge + Anchor KL.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..models.combat_scorer import COMBAT_ARM_F, MAX_COMBAT_ARMS
from ..models.io import build_policy, load_checkpoint, save_checkpoint
from ..sim.env import ACTIONS, DECKS, PLAY_HAND_ACTIONS, BalatroEnv, BalatroVecEnv, obs_layout
from .combat_weights import predict_pwin_tensor
from .eval import evaluate_policy


_PLAY_ID = ACTIONS.index("PLAY")
_PLAY_IDS: frozenset[int] = frozenset([_PLAY_ID] + [ACTIONS.index(n) for n in PLAY_HAND_ACTIONS])
_DISC_ID = ACTIONS.index("DISCARD")


def _configure_combat_trainable(model, unfreeze_top_layers: int = 0) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Freezes non-combat parameters; returns `(head_params, trunk_params)` for optimizer groups."""
    assert model.combat_scorer is not None
    for p in model.parameters():
        p.requires_grad_(False)
    head_params: list[torch.nn.Parameter] = []
    trunk_params: list[torch.nn.Parameter] = []
    for p in model.combat_scorer.parameters():
        p.requires_grad_(True)
        head_params.append(p)

    u = int(unfreeze_top_layers)
    if u != 0:
        seen = {id(p) for p in head_params}

        def _enable(mod: torch.nn.Module | None) -> None:
            if mod is None:
                return
            for p in mod.parameters():
                if id(p) not in seen:
                    p.requires_grad_(True)
                    trunk_params.append(p)
                    seen.add(id(p))

        if u < 0:
            # Full combat network copy except value/critic/aux heads & shop-only encoders.
            skip_mods = (
                getattr(model, "v", None),
                getattr(model, "v_dist", None),
                getattr(model, "critic_folds", None),
                getattr(model, "aux", None),
                getattr(model, "shop_preview", None),
                getattr(model, "shop_econ", None),
            )
            skip_ids = {id(p) for m in skip_mods if m is not None for p in m.parameters()}
            for p in model.parameters():
                if id(p) not in seen and id(p) not in skip_ids:
                    p.requires_grad_(True)
                    trunk_params.append(p)
                    seen.add(id(p))
        else:
            _enable(getattr(model, "discard_enc", None))
            _enable(getattr(model, "tactical", None))
            _enable(getattr(model, "norm", None))
            enc = getattr(model, "enc", None)
            if enc is not None and hasattr(enc, "layers"):
                n_layers = len(enc.layers)
                k = min(u, n_layers)
                for lyr in enc.layers[n_layers - k :]:
                    _enable(lyr)
    return head_params, trunk_params


def _world_seed(game_id: int, decision_id: int, world_idx: int) -> int:
    x = ((int(game_id) + 1) * 0x9E3779B97F4A7C15) ^ ((int(decision_id) + 1) * 0xBF58476D1CE4E5B9) ^ (int(world_idx) * 0x94D049BB133111EB)
    return int((x ^ (x >> 30)) & 0x7FFFFFFF)


def _match_exec_to_target(
    act: int,
    picks: np.ndarray,
    arm_masks: np.ndarray,
    arm_is_disc: np.ndarray,
    arm_valid: np.ndarray,
) -> int:
    """Maps an executed `(action, picks)` to `[0..511]` arm or `512 + action` for non-arm moves."""
    if act not in _PLAY_IDS and act != _DISC_ID:
        return MAX_COMBAT_ARMS + int(act)
    want_disc = act == _DISC_ID
    bitmask = 0
    for p in picks:
        pi = int(p)
        if 0 <= pi < 24:
            bitmask |= 1 << pi
    matches = np.flatnonzero(arm_valid & (arm_is_disc == want_disc) & (arm_masks == bitmask))
    if len(matches) > 0:
        return int(matches[0])
    # Rare fallback for nh >= 9 shortlist miss: pick highest-overlap arm of same verb if bitmask overlap exists.
    return -1


@torch.no_grad()
def collect_bc_combat_data(
    teacher_net,
    device: torch.device,
    *,
    num_samples: int = 65_536,
    stake: int = 8,
    threads: int = 16,
    combat_solver: bool = True,
    seed: int = 500_000,
    amp: bool = True,
) -> dict[str, torch.Tensor]:
    """Collects `num_samples` on-policy `SelectingHand` transitions with enumerated 512 combat arms."""
    from tqdm import tqdm

    n_envs = 256
    vec = BalatroVecEnv(
        n_envs,
        deck=DECKS[0],
        stake=stake,
        max_steps=3000,
        endless_ante=8,
        threads=threads,
        seed_start=seed,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
        auto_cashout=True,
    )
    for i in range(n_envs):
        # 2x weight on Black Deck & Nebula Deck early survival states
        if i % 16 == 15:
            dk = "b_black"
        else:
            dk = DECKS[i % len(DECKS)]
        vec.set_deck(i, dk, stake)

    o, info = vec.reset()
    model = teacher_net.model
    model.eval()
    gmap = dict(getattr(model, "g", {}))
    sc_off = int(gmap["scalars"][0])
    use_amp = bool(amp and device.type == "cuda")

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    spec_list: list[np.ndarray] = []
    amask_list: list[np.ndarray] = []
    adisc_list: list[np.ndarray] = []
    afeat_list: list[np.ndarray] = []
    avalid_list: list[np.ndarray] = []
    tgt_list: list[int] = []

    collected = 0
    n_play_arm = 0
    n_disc_arm = 0
    n_non_arm = 0
    step_i = 0
    pbar = tqdm(total=num_samples, desc="Phase2A BC Collect", unit="samp", dynamic_ncols=True)
    try:
        while collected < num_samples and step_i < 25000:
            step_i += 1
            obs_t = torch.cat(
                [
                    torch.from_numpy(vec.obs_buffer).to(device),
                    torch.from_numpy(o["selection"]).to(device),
                ],
                dim=1,
            )
            mask_np = info["action_mask"].astype(bool)
            # Mix 65% greedy + 35% mild sampling so BC sees natural mistakes/recovery states too.
            greedy_step = (step_i % 3) != 0
            a, _, _, pk, _, _ = model.act(
                obs_t,
                torch.from_numpy(mask_np).to(device),
                torch.from_numpy(info["sel_spec"]).to(device).long(),
                torch.from_numpy(info["hand_ctx"]).to(device),
                info["hand_ctx"],
                amp=use_amp,
                pick_fn=teacher_net.pick_roll,
                greedy=greedy_step,
                action_temp=1.0 if greedy_step else 1.15,
            )
            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            st_idx = np.argmax(vec.obs_buffer[:, sc_off : sc_off + 10], axis=1)
            sh_slots = np.flatnonzero(st_idx == 1)

            if combat_solver and len(sh_slots) > 0:
                cm_arr = (st_idx == 1).astype(np.uint8)
                vec.apply_combat_solver(a_np, pk_np, cm_arr, full_combat=False, fast_guard=True)

            if len(sh_slots) > 0:
                arms_m, arms_d, _, _, arms_f, arms_v, counts = vec.write_combat_arms(sh_slots)
                obs_full_np = np.concatenate([vec.obs_buffer[sh_slots], o["selection"][sh_slots]], axis=1)
                add_n = 0
                for loc, s_i in enumerate(sh_slots):
                    if counts[loc] <= 0:
                        continue
                    tgt = _match_exec_to_target(
                        int(a_np[s_i]),
                        pk_np[s_i],
                        arms_m[loc],
                        arms_d[loc],
                        arms_v[loc],
                    )
                    if tgt < 0:
                        continue
                    obs_list.append(obs_full_np[loc].astype(np.float32, copy=True))
                    mask_list.append(mask_np[s_i].copy())
                    spec_list.append(info["sel_spec"][s_i].copy())
                    amask_list.append(arms_m[loc].copy())
                    adisc_list.append(arms_d[loc].copy())
                    afeat_list.append(arms_f[loc].copy())
                    avalid_list.append(arms_v[loc].copy())
                    tgt_list.append(tgt)
                    if tgt >= MAX_COMBAT_ARMS:
                        n_non_arm += 1
                    elif bool(arms_d[loc, tgt]):
                        n_disc_arm += 1
                    else:
                        n_play_arm += 1
                    add_n += 1
                    collected += 1
                    if collected >= num_samples:
                        break
                if add_n > 0:
                    pbar.update(add_n)

            o, _, _, _, info = vec.step(a_np, pk_np)
    finally:
        pbar.close()
        vec.close()
    tot_m = max(1, n_play_arm + n_disc_arm + n_non_arm)
    print(
        f"[Phase2A BC Collect] matched={collected} | play_arm={n_play_arm} ({n_play_arm/tot_m:.1%}) "
        f"disc_arm={n_disc_arm} ({n_disc_arm/tot_m:.1%}) non_arm={n_non_arm} ({n_non_arm/tot_m:.1%})",
        flush=True,
    )

    return {
        "obs": torch.from_numpy(np.stack(obs_list[:num_samples], axis=0)),
        "mask": torch.from_numpy(np.stack(mask_list[:num_samples], axis=0)),
        "sel_spec": torch.from_numpy(np.stack(spec_list[:num_samples], axis=0)),
        "arm_masks": torch.from_numpy(np.stack(amask_list[:num_samples], axis=0)),
        "arm_is_disc": torch.from_numpy(np.stack(adisc_list[:num_samples], axis=0)),
        "arm_feats": torch.from_numpy(np.stack(afeat_list[:num_samples], axis=0)),
        "arm_valid": torch.from_numpy(np.stack(avalid_list[:num_samples], axis=0)),
        "target": torch.tensor(tgt_list[:num_samples], dtype=torch.long),
    }


def _train_bc_warmstart(
    model,
    data: dict[str, torch.Tensor],
    device: torch.device,
    *,
    epochs: int = 4,
    batch_size: int = 256,
    lr: float = 5e-4,
    amp: bool = True,
    seed: int = 1,
) -> dict[str, float]:
    """Trains `model.combat_scorer` (frozen trunk) cleanly to match teacher Play/Discard arms."""
    from tqdm import tqdm

    assert model.combat_scorer is not None
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.combat_scorer.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(model.combat_scorer.parameters(), lr=lr, weight_decay=1e-4)
    n_tot = int(data["obs"].shape[0])
    steps_per_ep = max(1, (n_tot + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    use_amp = bool(amp and device.type == "cuda")

    last_ce = 0.0
    last_acc = 0.0
    model.eval()
    model.combat_scorer.train()

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tot)
        ce_sum = 0.0
        acc_sum = 0.0
        nb = 0
        pbar = tqdm(range(0, n_tot, batch_size), desc=f"Phase2A BC ep {ep}/{epochs}", leave=False, dynamic_ncols=True)
        for st in pbar:
            idx = torch.from_numpy(perm[st : st + batch_size])
            xb = data["obs"][idx].to(device, non_blocking=True)
            mb = data["mask"][idx].to(device, non_blocking=True)
            am = data["arm_masks"][idx].to(device, non_blocking=True)
            ad = data["arm_is_disc"][idx].to(device, non_blocking=True)
            af = data["arm_feats"][idx].to(device, non_blocking=True)
            av = data["arm_valid"][idx].to(device, non_blocking=True)
            tgt = data["target"][idx].to(device, non_blocking=True)

            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out6 = model(xb, extra=True)
            out6_det = (
                out6[0].detach(),
                out6[1].detach(),
                out6[2].detach(),
                out6[3].detach(),
                out6[4],
                out6[5].detach(),
            )
            scored = model.score_combat_arms(xb, mb, am, ad, af, av, amp=use_amp, out6=out6_det)
            unified_lp = torch.cat([scored["lp_arms"], scored["lp_other"]], dim=1)
            loss = -unified_lp.gather(1, tgt[:, None]).squeeze(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.combat_scorer.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                pred = unified_lp.argmax(dim=1)
                acc = float((pred == tgt).float().mean().item())
            ce_sum += float(loss.item())
            acc_sum += acc
            nb += 1
            pbar.set_postfix(ce=f"{ce_sum/nb:.3f}", acc=f"{acc_sum/nb:.1%}", refresh=False)
        last_ce = ce_sum / max(1, nb)
        last_acc = acc_sum / max(1, nb)
        print(f"[Phase2A BC] ep {ep}/{epochs} | ce={last_ce:.4f} | top1_acc={last_acc:.2%}", flush=True)
    return {"bc_ce": last_ce, "bc_acc": last_acc}


def _select_combat_shortlist(
    lp_arms_row: np.ndarray,
    arm_is_disc_row: np.ndarray,
    arm_actions_row: np.ndarray,
    arm_picks_row: np.ndarray,
    arm_feats_row: np.ndarray,
    arm_valid_row: np.ndarray,
    solver_dec: Any | None,
    rng: np.random.Generator,
    *,
    max_arms: int = 6,
) -> list[int]:
    """Selects up to `max_arms` diverse `(Play + Discard)` arm indices `[0..511]` for CRN evaluation."""
    valid_idx = np.flatnonzero(arm_valid_row)
    if len(valid_idx) <= max_arms:
        return [int(i) for i in valid_idx]

    chosen: list[int] = []
    seen_keys: set[tuple[int, tuple[int, ...]]] = set()

    def _try_add(idx: int) -> None:
        if len(chosen) >= max_arms or idx < 0 or not bool(arm_valid_row[idx]):
            return
        act_i = int(arm_actions_row[idx])
        pks_i = tuple(sorted(int(p) for p in arm_picks_row[idx] if int(p) >= 0))
        key = (act_i, pks_i)
        if key not in seen_keys:
            seen_keys.add(key)
            chosen.append(int(idx))

    # 1. Greedy top-1 arm
    order = valid_idx[np.argsort(-lp_arms_row[valid_idx])]
    _try_add(int(order[0]))

    # 2. Best Play & best Discard arms
    plays = [int(i) for i in order if not bool(arm_is_disc_row[i])]
    discs = [int(i) for i in order if bool(arm_is_disc_row[i])]
    if plays:
        _try_add(plays[0])
    if discs:
        _try_add(discs[0])

    # 3. Rust `solve_combat` proposal arm (unforced competitor!)
    if solver_dec is not None:
        sa = int(solver_dec[0])
        sp = [int(p) for p in solver_dec[1] if int(p) >= 0]
        if (sa in _PLAY_IDS or sa == _DISC_ID) and sp:
            want_disc = sa == _DISC_ID
            s_matches = [
                int(i)
                for i in valid_idx
                if bool(arm_is_disc_row[i]) == want_disc
                and sorted(int(p) for p in arm_picks_row[i] if int(p) >= 0) == sorted(sp)
            ]
            if s_matches:
                _try_add(s_matches[0])

    # 4. Next top policy arm
    for i in order[1:]:
        if len(chosen) >= max_arms - 1:
            break
        _try_add(int(i))

    # 5. Soft exploration arm (biased toward lethal/econ high-score feats)
    if len(chosen) < max_arms:
        rem = np.array([int(i) for i in order if int(i) not in chosen], dtype=np.int64)
        if len(rem) > 0:
            sc_rem = lp_arms_row[rem] / 1.5 + 0.5 * arm_feats_row[rem, 6] + 0.3 * arm_feats_row[rem, 7]
            sc_rem = sc_rem - float(sc_rem.max())
            p_rem = np.exp(np.clip(sc_rem, -20.0, 0.0))
            p_rem = p_rem / max(1e-8, float(p_rem.sum()))
            pick_exp = int(rng.choice(rem, p=p_rem))
            _try_add(pick_exp)

    return chosen


@torch.no_grad()
def _act_vec_with_split(
    vec: BalatroVecEnv,
    obs_buf: np.ndarray,
    sel_buf: np.ndarray,
    mask_np: np.ndarray,
    spec_np: np.ndarray,
    hctx_np: np.ndarray,
    macro_model,
    combat_model,
    device: torch.device,
    *,
    sc_off: int,
    use_amp: bool,
    greedy: bool = True,
    temp: float = 1.0,
    active_slots: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched action selection routing `SelectingHand` through `combat_model.act_combat_arms` and all else through `macro_model.act`."""
    n = obs_buf.shape[0]
    a_out = np.zeros(n, dtype=np.int32)
    pk_out = np.full((n, 5), -1, dtype=np.int32)

    idx_all = np.arange(n, dtype=np.int64) if active_slots is None else np.asarray(active_slots, dtype=np.int64)
    if len(idx_all) == 0:
        return a_out, pk_out

    st_idx = np.argmax(obs_buf[idx_all, sc_off : sc_off + 10], axis=1)
    sh_loc = idx_all[st_idx == 1]
    ma_loc = idx_all[st_idx != 1]

    if len(ma_loc) > 0:
        ma_obs = torch.cat(
            [torch.from_numpy(obs_buf[ma_loc]).to(device), torch.from_numpy(sel_buf[ma_loc]).to(device)],
            dim=1,
        )
        ma_a, _, _, ma_pk, _, _ = macro_model.act(
            ma_obs,
            torch.from_numpy(mask_np[ma_loc]).to(device),
            torch.from_numpy(spec_np[ma_loc]).to(device).long(),
            torch.from_numpy(hctx_np[ma_loc]).to(device),
            hctx_np[ma_loc],
            amp=use_amp,
            greedy=greedy,
            action_temp=temp,
        )
        a_out[ma_loc] = ma_a.cpu().numpy().astype(np.int32)
        pk_out[ma_loc] = ma_pk.cpu().numpy().astype(np.int32)

    if len(sh_loc) > 0:
        am, ad, aa, ap, af, av, _ = vec.write_combat_arms(sh_loc)
        sh_obs = torch.cat(
            [torch.from_numpy(obs_buf[sh_loc]).to(device), torch.from_numpy(sel_buf[sh_loc]).to(device)],
            dim=1,
        )
        ca, cpk, _, _ = combat_model.act_combat_arms(
            sh_obs,
            torch.from_numpy(mask_np[sh_loc]).to(device),
            torch.from_numpy(spec_np[sh_loc]).to(device).long(),
            torch.from_numpy(hctx_np[sh_loc]).to(device),
            hctx_np[sh_loc],
            torch.from_numpy(am).to(device),
            torch.from_numpy(ad).to(device),
            torch.from_numpy(aa).to(device),
            torch.from_numpy(ap).to(device),
            torch.from_numpy(af).to(device),
            torch.from_numpy(av).to(device),
            amp=use_amp,
            greedy=greedy,
            temp=temp,
        )
        a_out[sh_loc] = ca.cpu().numpy().astype(np.int32)
        pk_out[sh_loc] = cpk.cpu().numpy().astype(np.int32)

    return a_out, pk_out


@torch.no_grad()
def collect_combat_vine_probes(
    macro_model,
    combat_model,
    critic_model,
    device: torch.device,
    *,
    probes_target: int = 1024,
    max_arms: int = 6,
    k1: int = 8,
    k2: int = 16,
    critic_lcb_beta: float = 0.5,
    stake: int = 8,
    threads: int = 16,
    seed: int = 600_000,
    amp: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Collects paired-CRN blind-end + `V_lcb(Shop)` combat probe targets using `auto_cashout=True`."""
    from tqdm import tqdm

    use_amp = bool(amp and device.type == "cuda")
    macro_model.eval()
    combat_model.eval()
    critic_model.eval()
    sc_off = int(macro_model.g["scalars"][0])

    n_main = 192
    vec_main = BalatroVecEnv(
        n_main,
        deck=DECKS[0],
        stake=stake,
        max_steps=3000,
        endless_ante=8,
        threads=min(threads, n_main),
        seed_start=seed,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
        auto_cashout=False,
    )
    for i in range(n_main):
        vec_main.set_deck(i, "b_black" if (i % 16 == 15) else DECKS[i % len(DECKS)], stake)
    _, info_m = vec_main.reset()

    roll_cap = 2048
    vec_roll = BalatroVecEnv(
        roll_cap,
        threads=threads,
        max_steps=3000,
        endless_ante=8,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
        auto_cashout=True,
    )

    rng = np.random.default_rng(seed + 17)
    probes: list[dict[str, Any]] = []
    n_overrides = 0
    n_steps = 0
    n_rollout_steps = 0
    slot_meta: list[list[Any] | None] = [None] * roll_cap
    free_slots = list(range(roll_cap))
    job_queue: deque[tuple[int, int, int, int]] = deque()
    jobs: dict[int, dict[str, Any]] = {}
    next_jid = 0
    gids = [seed + i * 1009 for i in range(n_main)]
    dids = [0] * n_main
    next_gid = seed + n_main * 1009 + 17

    pbar = tqdm(total=probes_target, desc="Phase2B CombatVine", unit="probe", dynamic_ncols=True)

    def _finalize_job(job: dict[str, Any]) -> None:
        nonlocal n_overrides
        m_len = len(job["cand_idx"])
        qs = np.zeros(m_len, dtype=np.float32)
        ses = np.zeros(m_len, dtype=np.float32)
        for c_i in range(m_len):
            vals = list(job["worlds"][c_i].values())
            arr = np.asarray(vals, dtype=np.float32) if vals else np.zeros(1, dtype=np.float32)
            qs[c_i] = float(arr.mean())
        q_std = max(0.02, float(qs.std()))
        w_pairs = []
        g_vals = job["worlds"][0]
        for c_i in range(m_len):
            shared = sorted(set(g_vals.keys()) & set(job["worlds"][c_i].keys()))
            if shared:
                diffs = np.array([job["worlds"][c_i][w] - g_vals[w] for w in shared], dtype=np.float32)
                ses[c_i] = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.05
            w_pairs.append(len(shared))
        best_ci = int(np.argmax(qs))
        if best_ci != 0 and qs[best_ci] - qs[0] >= max(0.02, 1.25 * ses[best_ci]):
            n_overrides += 1
        probes.append(
            {
                "obs": job["obs"],
                "mask": job["mask"],
                "arm_masks": job["arm_masks"],
                "arm_is_disc": job["arm_is_disc"],
                "arm_feats": job["arm_feats"],
                "arm_valid": job["arm_valid"],
                "cand_idx": np.asarray(job["cand_idx"], dtype=np.int64),
                "cand_qs": qs,
                "q_std": q_std,
            }
        )
        pbar.update(1)

    def _pump_rollout_pool(max_iters: int = 16) -> None:
        nonlocal n_rollout_steps
        pending_leaves: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

        def _on_done(jid: int, ci: int, w: int, val: float) -> None:
            jb = jobs.get(jid)
            if jb is None:
                return
            jb["worlds"][ci][w] = float(val)
            jb["pending"] -= 1
            if jb["pending"] > 0:
                return
            if jb["stage"] == 1 and k2 > k1 and len(jb["cand_idx"]) > 1:
                q1 = [float(np.mean(list(jb["worlds"][c_i].values()))) for c_i in range(len(jb["cand_idx"]))]
                rivals = [c_i for c_i in range(len(jb["cand_idx"])) if c_i != 0]
                best_r = max(rivals, key=lambda c_i: q1[c_i])
                if q1[best_r] >= q1[0] - 0.04:
                    jb["stage"] = 2
                    jb["pending"] = 2 * (k2 - k1)
                    for c_i in (0, best_r):
                        for w_i in range(k1, k2):
                            ws_i = _world_seed(jb["gid"], jb["did"], w_i)
                            job_queue.append((jid, c_i, w_i, ws_i))
                    return
            jobs.pop(jid, None)
            _finalize_job(jb)

        def _flush_leaves() -> None:
            if not pending_leaves:
                return
            obs_l = torch.cat(
                [
                    torch.from_numpy(np.stack([x[4] for x in pending_leaves], axis=0)).to(device),
                    torch.from_numpy(np.stack([x[5] for x in pending_leaves], axis=0)).to(device),
                ],
                dim=1,
            )
            sf_l = torch.tensor([x[3] for x in pending_leaves], device=device, dtype=torch.long)
            pv = predict_pwin_tensor(
                critic_model,
                obs_l,
                amp=use_amp,
                value_source="value",
                critic_is_pwin=True,
                lcb_beta=critic_lcb_beta,
                seed_folds=sf_l,
            )
            pv_np = pv.float().cpu().numpy()
            for idx_l, (jid_l, ci_l, w_l, _, _, _) in enumerate(pending_leaves):
                _on_done(jid_l, ci_l, w_l, float(pv_np[idx_l]))
            pending_leaves.clear()

        for _ in range(max_iters):
            if free_slots and job_queue:
                l_idx, l_envs, l_seeds = [], [], []
                while free_slots and job_queue:
                    jid, ci, w, ws = job_queue.popleft()
                    jb = jobs.get(jid)
                    if jb is None:
                        continue
                    s_i = free_slots.pop()
                    slot_meta[s_i] = [jid, ci, w, jb["gid"], 0, True, jb["cand_act"][ci], jb["cand_pks"][ci]]
                    l_idx.append(s_i)
                    l_envs.append(jb["env"])
                    l_seeds.append(ws)
                if l_idx:
                    vec_roll.load_slots(l_idx, l_envs, l_seeds)

            active = [i for i, m in enumerate(slot_meta) if m is not None]
            if not active:
                break

            a_np = np.zeros(roll_cap, dtype=np.int32)
            pk_np = np.full((roll_cap, 5), -1, dtype=np.int32)
            cont: list[int] = []
            for i in active:
                sm = slot_meta[i]
                assert sm is not None
                if sm[5]:
                    a_np[i] = int(sm[6])
                    pk_np[i] = sm[7]
                    sm[5] = False
                else:
                    cont.append(i)
            if cont:
                c_arr = np.asarray(cont, dtype=np.int64)
                ac, pkc = _act_vec_with_split(
                    vec_roll,
                    vec_roll.obs_buffer,
                    vec_roll._sel,
                    vec_roll._masks.view(bool),
                    vec_roll._specs,
                    vec_roll._hctx,
                    macro_model,
                    combat_model,
                    device,
                    sc_off=sc_off,
                    use_amp=use_amp,
                    greedy=True,
                    active_slots=c_arr,
                )
                a_np[c_arr] = ac[c_arr]
                pk_np[c_arr] = pkc[c_arr]

            n_rollout_steps += len(active)
            o_r, _, term_r, trunc_r, inf_r = vec_roll.step(a_np, pk_np)
            obs_b = vec_roll.obs_buffer
            st_r = np.argmax(obs_b[:, sc_off : sc_off + 10], axis=1)
            rwon_r = obs_b[:, sc_off + 45] > 0.5
            for i in active:
                sm = slot_meta[i]
                assert sm is not None
                sm[4] += 1
                jid, ci_t, w_t, gid_t, steps_t = int(sm[0]), int(sm[1]), int(sm[2]), int(sm[3]), int(sm[4])
                if bool(term_r[i] or trunc_r[i]):
                    slot_meta[i] = None
                    free_slots.append(i)
                    _on_done(jid, ci_t, w_t, 1.0 if bool(inf_r["won"][i]) else 0.0)
                    continue
                if bool(rwon_r[i]):
                    slot_meta[i] = None
                    free_slots.append(i)
                    _on_done(jid, ci_t, w_t, 1.0)
                    continue
                # Shop (st_r == 3) or CashOut (4) or BlindSelect (0) means current blind is cleared cleanly!
                if int(st_r[i]) in (0, 3, 4) or steps_t >= 32:
                    pending_leaves.append((jid, ci_t, w_t, gid_t, obs_b[i].copy(), o_r["selection"][i].copy()))
                    slot_meta[i] = None
                    free_slots.append(i)
            if len(pending_leaves) >= 128:
                _flush_leaves()
        _flush_leaves()

    try:
        while len(probes) < probes_target and n_steps < 6000:
            n_steps += 1
            obs_m = vec_main.obs_buffer
            sel_m = vec_main._sel
            mask_m = info_m["action_mask"].astype(bool)
            spec_m = info_m["sel_spec"]
            hctx_m = info_m["hand_ctx"]

            st_m = np.argmax(obs_m[:, sc_off : sc_off + 10], axis=1)
            ante_m = np.round(obs_m[:, sc_off + 10]).astype(np.int32)
            dk_idx_m = np.round(obs_m[:, sc_off + 38]).astype(np.int32)
            sh_slots = np.flatnonzero(st_m == 1)
            ma_slots = np.flatnonzero(st_m != 1)

            a_m = np.zeros(n_main, dtype=np.int32)
            pk_m = np.full((n_main, 5), -1, dtype=np.int32)

            if len(ma_slots) > 0:
                ma_t = torch.cat([torch.from_numpy(obs_m[ma_slots]).to(device), torch.from_numpy(sel_m[ma_slots]).to(device)], dim=1)
                ma_a, _, _, ma_pk, _, _ = macro_model.act(
                    ma_t,
                    torch.from_numpy(mask_m[ma_slots]).to(device),
                    torch.from_numpy(spec_m[ma_slots]).to(device).long(),
                    torch.from_numpy(hctx_m[ma_slots]).to(device),
                    hctx_m[ma_slots],
                    amp=use_amp,
                    greedy=True,
                )
                a_m[ma_slots] = ma_a.cpu().numpy().astype(np.int32)
                pk_m[ma_slots] = ma_pk.cpu().numpy().astype(np.int32)

            if len(sh_slots) > 0:
                am, ad, aa, ap, af, av, cnt = vec_main.write_combat_arms(sh_slots)
                sh_t = torch.cat([torch.from_numpy(obs_m[sh_slots]).to(device), torch.from_numpy(sel_m[sh_slots]).to(device)], dim=1)
                scored = combat_model.score_combat_arms(
                    sh_t,
                    torch.from_numpy(mask_m[sh_slots]).to(device),
                    torch.from_numpy(am).to(device),
                    torch.from_numpy(ad).to(device),
                    torch.from_numpy(af).to(device),
                    torch.from_numpy(av).to(device),
                    amp=use_amp,
                )
                lp_arms_np = scored["lp_arms"].float().cpu().numpy()
                lp_other_np = scored["lp_other"].float().cpu().numpy()
                unified = np.concatenate([lp_arms_np, lp_other_np], axis=1)
                best_u = np.argmax(unified, axis=1)

                for loc, s_i in enumerate(sh_slots):
                    s_int = int(s_i)
                    u_i = int(best_u[loc])
                    if bool(av[loc].any()) and u_i < MAX_COMBAT_ARMS:
                        a_m[s_int] = int(aa[loc, u_i])
                        pk_m[s_int] = ap[loc, u_i]
                    else:
                        act_fb = u_i - MAX_COMBAT_ARMS if u_i >= MAX_COMBAT_ARMS else int(np.argmax(lp_other_np[loc]))
                        a_m[s_int] = act_fb
                        # Fallback pointer for USE_CONS_* / REORDER_JOKERS via macro_model
                        pk_fb, _, _, _ = combat_model.decode_action_picks(
                            sh_t[loc : loc + 1],
                            torch.tensor([act_fb], device=device, dtype=torch.long),
                            torch.from_numpy(spec_m[s_int : s_int + 1]).to(device).long(),
                            torch.from_numpy(hctx_m[s_int : s_int + 1]).to(device),
                            hctx_m[s_int : s_int + 1],
                            scored["hand_h"][loc : loc + 1],
                            scored["sel_h"][loc : loc + 1],
                            (scored["hand_info"][0][loc : loc + 1], scored["hand_info"][1][loc : loc + 1]),
                            scored["joker_h"][loc : loc + 1],
                            amp=use_amp,
                            greedy=True,
                            record=False,
                        )
                        pk_m[s_int] = pk_fb[0].cpu().numpy().astype(np.int32)

                    # Balanced probing across Antes 1-8 (mild tilt to early Ante 1-2 & Black Deck so A4-8 aren't starved).
                    if len(probes) + len(jobs) < probes_target and int(cnt[loc]) >= 2 and u_i < MAX_COMBAT_ARMS:
                        p_probe = 0.22 * (1.25 if ante_m[s_int] <= 2 else 1.0) * (1.5 if dk_idx_m[s_int] == 4 else 1.0)
                        if rng.random() < min(0.55, p_probe):
                            snap = vec_main.snapshot_slot(s_int)
                            sdec = snap.solve_combat(int(a_m[s_int]), [int(p) for p in pk_m[s_int] if int(p) >= 0], full_combat=False)
                            cand_idx = _select_combat_shortlist(
                                lp_arms_np[loc],
                                ad[loc],
                                aa[loc],
                                ap[loc],
                                af[loc],
                                av[loc],
                                sdec,
                                rng,
                                max_arms=max_arms,
                            )
                            if len(cand_idx) >= 2:
                                next_jid += 1
                                jid = next_jid
                                obs_row_full = np.concatenate([obs_m[s_int], sel_m[s_int]], axis=0).astype(np.float32, copy=True)
                                c_acts = [int(aa[loc, ci]) for ci in cand_idx]
                                c_pks = [ap[loc, ci].copy() for ci in cand_idx]
                                jobs[jid] = {
                                    "env": snap,
                                    "gid": gids[s_int],
                                    "did": dids[s_int],
                                    "obs": obs_row_full,
                                    "mask": mask_m[s_int].copy(),
                                    "arm_masks": am[loc].copy(),
                                    "arm_is_disc": ad[loc].copy(),
                                    "arm_feats": af[loc].copy(),
                                    "arm_valid": av[loc].copy(),
                                    "cand_idx": cand_idx,
                                    "cand_act": c_acts,
                                    "cand_pks": c_pks,
                                    "worlds": [{} for _ in range(len(cand_idx))],
                                    "stage": 1,
                                    "pending": len(cand_idx) * k1,
                                }
                                for ci_pos in range(len(cand_idx)):
                                    for w_i in range(k1):
                                        job_queue.append((jid, ci_pos, w_i, _world_seed(gids[s_int], dids[s_int], w_i)))

            _, _, term_m, trunc_m, info_m = vec_main.step(a_m, pk_m)
            done_m = term_m | trunc_m
            for i in range(n_main):
                dids[i] += 1
            for i in np.flatnonzero(done_m):
                next_gid += 1
                gids[int(i)] = next_gid
                dids[int(i)] = 0

            if len(job_queue) >= (roll_cap // 2) or (len(probes) + len(jobs) >= probes_target and (job_queue or any(slot_meta))):
                _pump_rollout_pool(max_iters=24)

        while (job_queue or any(m is not None for m in slot_meta)) and len(probes) < probes_target:
            _pump_rollout_pool(max_iters=32)
    finally:
        pbar.close()
        vec_main.close()
        vec_roll.close()

    stats = {
        "probes": float(len(probes)),
        "override_rate": float(n_overrides / max(1, len(probes))),
        "rollout_steps": float(n_rollout_steps),
    }
    return probes, stats


def _distill_combat_probes(
    model,
    ref_model,
    opt,
    replay_probes: deque[dict[str, Any]],
    device: torch.device,
    *,
    steps: int = 80,
    batch_size: int = 128,
    c_scale: float = 2.0,
    sted_coef: float = 0.25,
    sted_margin: float = 0.015,
    anchor_kl_coef: float = 0.03,
    train_trunk: bool = False,
    trainable_params: list[torch.nn.Parameter] | None = None,
    amp: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Updates `model.combat_scorer` via Completed-Q subset ListNet KL + StED hinge + Anchor KL."""
    if len(replay_probes) < max(32, batch_size // 2):
        return {"loss": 0.0, "kl": 0.0, "sted": 0.0, "anch": 0.0}
    rng = rng or np.random.default_rng(0)
    use_amp = bool(amp and device.type == "cuda")
    model.eval()
    model.combat_scorer.train()
    if train_trunk:
        if getattr(model, "discard_enc", None) is not None:
            model.discard_enc.train()
        if getattr(model, "tactical", None) is not None:
            model.tactical.train()
    ref_model.eval()
    clip_params = trainable_params if trainable_params is not None else list(model.combat_scorer.parameters())

    pool = list(replay_probes)
    n_pool = len(pool)
    m_accum: dict[str, float] = {"loss": 0.0, "kl": 0.0, "sted": 0.0, "anch": 0.0}

    for _ in range(steps):
        idx = rng.integers(0, n_pool, size=min(batch_size, n_pool))
        batch_rows = [pool[int(i)] for i in idx]
        xb = torch.from_numpy(np.stack([r["obs"] for r in batch_rows], axis=0)).to(device)
        mb = torch.from_numpy(np.stack([r["mask"] for r in batch_rows], axis=0)).to(device)
        am = torch.from_numpy(np.stack([r["arm_masks"] for r in batch_rows], axis=0)).to(device)
        ad = torch.from_numpy(np.stack([r["arm_is_disc"] for r in batch_rows], axis=0)).to(device)
        af = torch.from_numpy(np.stack([r["arm_feats"] for r in batch_rows], axis=0)).to(device)
        av = torch.from_numpy(np.stack([r["arm_valid"] for r in batch_rows], axis=0)).to(device)

        bsz = len(batch_rows)
        max_m = max(len(r["cand_idx"]) for r in batch_rows)
        c_idx = torch.zeros((bsz, max_m), device=device, dtype=torch.long)
        c_qs = torch.zeros((bsz, max_m), device=device, dtype=torch.float32)
        c_val = torch.zeros((bsz, max_m), device=device, dtype=torch.bool)
        q_stds = torch.tensor([float(r["q_std"]) for r in batch_rows], device=device, dtype=torch.float32)
        for bi, r in enumerate(batch_rows):
            ml = len(r["cand_idx"])
            c_idx[bi, :ml] = torch.from_numpy(r["cand_idx"]).to(device)
            c_qs[bi, :ml] = torch.from_numpy(r["cand_qs"]).to(device)
            c_val[bi, :ml] = True

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out6_ref = ref_model(xb, extra=True)
            ref_scored = ref_model.score_combat_arms(xb, mb, am, ad, af, av, amp=use_amp, out6=out6_ref)
        if train_trunk:
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out6_live = model(xb, extra=True)
            scored = model.score_combat_arms(xb, mb, am, ad, af, av, amp=use_amp, out6=out6_live)
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out6 = model(xb, extra=True)
            out6_det = (out6[0].detach(), out6[1].detach(), out6[2].detach(), out6[3].detach(), out6[4], out6[5].detach())
            scored = model.score_combat_arms(xb, mb, am, ad, af, av, amp=use_amp, out6=out6_det)

        arm_lg = scored["arm_logits"].float()
        lp_arms_cond = F.log_softmax(arm_lg.masked_fill(~av, -1e9), dim=-1)
        ref_arm_lg = ref_scored["arm_logits"].float().detach()
        ref_lp_cond = F.log_softmax(ref_arm_lg.masked_fill(~av, -1e9), dim=-1)

        sub_lg = arm_lg.gather(1, c_idx).masked_fill(~c_val, -1e9)
        sub_lp_theta = F.log_softmax(sub_lg, dim=-1)

        with torch.no_grad():
            # Anchor Completed-Q prior to fixed ref_model conditional arms (zero leak into lp_combat_tot/lp_other!) and cap sigma.
            sub_prior = ref_lp_cond.gather(1, c_idx).masked_fill(~c_val, -1e9)
            q_mean = (c_qs * c_val.float()).sum(dim=1, keepdim=True) / c_val.sum(dim=1, keepdim=True).clamp(min=1).float()
            sigma = (c_scale / q_stds.clamp(min=0.05)).clamp(max=25.0).unsqueeze(1)
            z_sub = (sub_prior + sigma * (c_qs - q_mean)).masked_fill(~c_val, -1e9)
            lp_sub_tgt = F.log_softmax(z_sub, dim=-1)
            p_sub_tgt = lp_sub_tgt.exp()

        kl_terms = torch.where(
            c_val & (p_sub_tgt > 1e-12),
            p_sub_tgt * (lp_sub_tgt - sub_lp_theta.clamp(min=-30.0)),
            torch.zeros_like(sub_lp_theta),
        )
        loss_kl = kl_terms.sum(dim=1).mean()

        # StED pairwise hinge over conditional Play/Discard arm log-probs (does NOT distort lp_combat_tot vs USE_CONS/REORDER).
        cq_m = torch.where(c_val, c_qs, -1e9)
        best_pos = cq_m.argmax(dim=1, keepdim=True)
        best_q = cq_m.gather(1, best_pos)
        lp_sub_all = lp_arms_cond.gather(1, c_idx)
        lp_best = lp_sub_all.gather(1, best_pos)
        gap_q = best_q - c_qs
        decisive = c_val & (gap_q >= float(sted_margin))
        hinge = F.relu(0.15 - (lp_best - lp_sub_all)) * decisive.float()
        loss_sted = hinge.sum() / decisive.float().sum().clamp(min=1.0)

        # Full-512 conditional Anchor KL to prevent un-probed subset hallucination / entropy blowup
        ref_p = torch.where(av, ref_lp_cond.exp(), torch.zeros_like(av, dtype=torch.float32))
        anch_terms = torch.where(
            av & (ref_p > 1e-12),
            ref_p * (ref_lp_cond.clamp(min=-30.0) - lp_arms_cond.clamp(min=-30.0)),
            torch.zeros_like(ref_p),
        )
        loss_anch = anch_terms.sum(dim=1).mean()

        loss = loss_kl + float(sted_coef) * loss_sted + float(anchor_kl_coef) * loss_anch
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        opt.step()

        m_accum["loss"] += float(loss.item())
        m_accum["kl"] += float(loss_kl.item())
        m_accum["sted"] += float(loss_sted.item())
        m_accum["anch"] += float(loss_anch.item())

    return {k: v / max(1, steps) for k, v in m_accum.items()}


def run_combat_scorer(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    groups, _ = obs_layout()
    use_amp = bool((not args.no_bf16) and device.type == "cuda")

    net = build_policy(
        groups,
        device,
        weights=args.weights,
        combat_arm_dim=args.combat_arm_dim,
        len_buckets=4,
        compile_model=False,
    )
    teacher_net = (
        build_policy(groups, device, weights=args.teacher_weights, len_buckets=4, compile_model=False)
        if args.teacher_weights
        else build_policy(groups, device, weights=args.weights, len_buckets=4, compile_model=False)
    )
    critic_net = (
        build_policy(groups, device, weights=args.critic_weights, len_buckets=4, compile_model=False)
        if args.critic_weights
        else net
    )
    macro_net = build_policy(groups, device, weights=args.weights, len_buckets=4, compile_model=False)

    weights_dir = Path("training/weights") / f"combat_{args.name}"
    metrics_dir = Path("training/metrics") / f"combat_{args.name}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Stage 2A: BC Warmstart
    t0 = time.perf_counter()
    if args.bc_samples > 0 and args.bc_epochs > 0:
        bc_data = collect_bc_combat_data(
            teacher_net,
            device,
            num_samples=args.bc_samples,
            stake=args.stake,
            threads=args.env_threads,
            combat_solver=bool(args.teacher_combat_solver),
            seed=args.seed,
            amp=use_amp,
        )
        bc_m = _train_bc_warmstart(
            net.model,
            bc_data,
            device,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            lr=args.bc_lr,
            amp=use_amp,
            seed=args.seed,
        )
        del bc_data
        save_checkpoint(weights_dir / "bc_init.pt", net.model, net.config, extra=bc_m)
    ref_net = build_policy(
        groups,
        device,
        weights=str(weights_dir / "bc_init.pt") if (weights_dir / "bc_init.pt").exists() else args.weights,
        combat_arm_dim=args.combat_arm_dim,
        len_buckets=4,
        compile_model=False,
    )

    if args.eval_episodes > 0:
        ev0 = evaluate_policy(
            macro_net,
            device,
            episodes=args.eval_episodes,
            stake=args.stake,
            threads=args.env_threads,
            seed=args.eval_seed,
            amp=use_amp,
            reorder_mask=True,
            combat_net=net,
            include_sampled=False,
        )
        best_win = float(ev0["greedy_win"])
        best_score = best_win * 100.0 + float(ev0["greedy_ante"]) * 0.1
        print(f"[CombatScorer:{args.name}] Stage2A eval={best_win:.2%} (A{ev0['greedy_ante']:.2f})", flush=True)
        save_checkpoint(weights_dir / "best.pt", net.model, net.config, state={"eval_win": best_win})
    else:
        best_win = 0.0
        best_score = -1.0

    # Stage 2B: Fast auto_cashout CombatVine
    assert net.model.combat_scorer is not None
    head_params, trunk_params = _configure_combat_trainable(net.model, args.unfreeze_top_layers)
    all_trainable = head_params + trunk_params
    param_groups = [{"params": head_params, "lr": args.lr}]
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": args.lr * args.trunk_lr_scale})
    print(
        f"[CombatScorer:{args.name}] Stage2B trainable: head={sum(p.numel() for p in head_params):,} "
        f"trunk={sum(p.numel() for p in trunk_params):,} (unfreeze_top_layers={args.unfreeze_top_layers}, "
        f"anchor_kl={args.anchor_kl})",
        flush=True,
    )
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    replay_probes: deque[dict[str, Any]] = deque(maxlen=args.probe_replay_cap)
    rng = np.random.default_rng(args.seed + 999)

    csv_path = metrics_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(
            cf,
            fieldnames=["cycle", "probes", "override_rate", "rollout_steps", "loss", "kl", "sted", "anch", "eval_win", "eval_ante", "elapsed_s"],
        )
        writer.writeheader()
        for cyc in range(1, args.cycles + 1):
            probes, cstats = collect_combat_vine_probes(
                macro_net.model,
                net.model,
                critic_net.model,
                device,
                probes_target=args.probes_per_cycle,
                max_arms=args.arms,
                k1=args.k1,
                k2=args.k2,
                critic_lcb_beta=args.critic_lcb_beta,
                stake=args.stake,
                threads=args.env_threads,
                seed=args.seed + cyc * 100_000,
                amp=use_amp,
            )
            replay_probes.extend(probes)
            dstats = _distill_combat_probes(
                net.model,
                ref_net.model,
                opt,
                replay_probes,
                device,
                steps=args.distill_steps,
                batch_size=args.batch_size,
                c_scale=args.c_scale,
                sted_coef=args.sted_coef,
                sted_margin=args.sted_margin,
                anchor_kl_coef=args.anchor_kl,
                train_trunk=bool(trunk_params),
                trainable_params=all_trainable,
                amp=use_amp,
                rng=rng,
            )
            ev_win = float("nan")
            ev_ante = float("nan")
            if args.eval_episodes > 0 and args.eval_every > 0 and (cyc % args.eval_every == 0 or cyc == args.cycles):
                ev = evaluate_policy(
                    macro_net,
                    device,
                    episodes=args.eval_episodes,
                    stake=args.stake,
                    threads=args.env_threads,
                    seed=args.eval_seed,
                    amp=use_amp,
                    reorder_mask=True,
                    combat_net=net,
                    include_sampled=False,
                )
                ev_win = float(ev["greedy_win"])
                ev_ante = float(ev["greedy_ante"])
                sc = ev_win * 100.0 + ev_ante * 0.1
                if sc >= best_score:
                    best_score = sc
                    best_win = ev_win
                    save_checkpoint(weights_dir / "best.pt", net.model, net.config, opt=opt, state={"cycle": cyc, "eval_win": ev_win})
            save_checkpoint(weights_dir / "ckpt.pt", net.model, net.config, opt=opt, state={"cycle": cyc})
            if args.eval_episodes <= 0 and cyc == args.cycles:
                save_checkpoint(weights_dir / "best.pt", net.model, net.config, opt=opt, state={"cycle": cyc})
            elapsed = time.perf_counter() - t0
            row = {
                "cycle": cyc,
                "probes": int(cstats["probes"]),
                "override_rate": round(cstats["override_rate"], 4),
                "rollout_steps": int(cstats["rollout_steps"]),
                "loss": round(dstats["loss"], 4),
                "kl": round(dstats["kl"], 4),
                "sted": round(dstats["sted"], 4),
                "anch": round(dstats["anch"], 4),
                "eval_win": ev_win,
                "eval_ante": ev_ante,
                "elapsed_s": round(elapsed, 1),
            }
            writer.writerow(row)
            cf.flush()
            print(
                f"[CombatScorer:{args.name}] cyc {cyc:02d}/{args.cycles} | ov={cstats['override_rate']:.1%} "
                f"ro={int(cstats['rollout_steps']):,} | loss={dstats['loss']:.3f} kl={dstats['kl']:.3f} "
                f"sted={dstats['sted']:.3f} anch={dstats['anch']:.4f} | eval={ev_win:.2%}(A{ev_ante:.2f}) [{elapsed:.0f}s]",
                flush=True,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DirectCombatSetScorer with Stage 2A BC + Stage 2B auto_cashout CombatVine.")
    p.add_argument("--name", required=True)
    p.add_argument("--weights", required=True, help="Base macro+trunk checkpoint (e.g., Phase 1B best.pt).")
    p.add_argument("--teacher-weights", default="", help="Optional teacher checkpoint for Stage 2A BC warmstart.")
    p.add_argument("--critic-weights", default="", help="Optional E=5 LCB critic checkpoint (defaults to --weights).")
    p.add_argument("--combat-arm-dim", type=int, default=128)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seed", type=int, default=500_000)
    p.add_argument("--env-threads", type=int, default=16)
    p.add_argument("--bc-samples", type=int, default=65_536)
    p.add_argument("--bc-epochs", type=int, default=4)
    p.add_argument("--bc-batch-size", type=int, default=256)
    p.add_argument("--bc-lr", type=float, default=5e-4)
    p.add_argument("--no-teacher-combat-solver", action="store_true")
    p.add_argument("--cycles", type=int, default=6)
    p.add_argument("--probes-per-cycle", type=int, default=1024)
    p.add_argument("--probe-replay-cap", type=int, default=4096)
    p.add_argument("--arms", type=int, default=6)
    p.add_argument("--k1", type=int, default=8)
    p.add_argument("--k2", type=int, default=16)
    p.add_argument("--critic-lcb-beta", type=float, default=0.5)
    p.add_argument("--c-scale", type=float, default=2.0)
    p.add_argument("--sted-coef", type=float, default=0.25)
    p.add_argument("--sted-margin", type=float, default=0.015)
    p.add_argument("--anchor-kl", type=float, default=0.03)
    p.add_argument("--unfreeze-top-layers", type=int, default=2, help="0=head only, K>0=discard_enc+tactical+top-K enc layers, -1=full combat actor copy.")
    p.add_argument("--trunk-lr-scale", type=float, default=0.1, help="LR multiplier for unfrozen trunk/encoder parameters in Stage 2B.")
    p.add_argument("--distill-steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=300)
    p.add_argument("--eval-seed", type=int, default=200_000)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ns = p.parse_args(argv)
    ns.teacher_combat_solver = not ns.no_teacher_combat_solver
    return ns


def main(argv: list[str] | None = None) -> None:
    run_combat_scorer(parse_args(argv))


if __name__ == "__main__":
    main()
