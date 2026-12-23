"""Track 2: Decoupled CombatVine CRN Distillation Trainer.

Collects paired CRN blind-completion probes (`K=16`) on hard Ante 1-4 `SelectingHand`
states (oversampling `b_black` 3x and `b_nebula`/`b_anaglyph`/`b_plasma` 2x) while Macro
decisions remain frozen, then trains a decoupled Combat network via `combat_vine_loss`
with `AnchorPolicy` KL protection and EMA weight tracking.

Usage:
    python -m tools.train_combat_vine \
      --name combat_vine_v1 \
      --weights training/weights/rl_mgt_dapo_v1/best.pt \
      --critic-weights training/weights/critic_detached_v3/best.pt --critic-blend 0.5 \
      --cycles 10 --probes-per-cycle 128 --k-worlds 16 --max-ante 4
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from training.models.io import build_policy, save_checkpoint
from training.models.optim import build_optimizer
from training.reinforcement.anchor import AnchorPolicy
from training.reinforcement.combat_vine import (
    CombatProbeResult,
    CombatVineConfig,
    combat_vine_loss,
    evaluate_combat_probes_crn,
)
from training.sim.env import BalatroEnv, BalatroVecEnv, DECKS, obs_layout


def _collect_combat_snapshots(
    vec: BalatroVecEnv,
    macro_net: Any,
    combat_net: Any,
    dev: torch.device,
    *,
    target_n: int,
    max_ante: int,
    tc_off: int,
    sc_off: int,
    rng: np.random.Generator,
    deck_pool: list[str],
    amp: bool,
    cur_decks: list[str],
    ep_steps: np.ndarray,
    seed_cursor: list[int],
    anchor_ring: deque[tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[BalatroEnv], list[tuple[int, int, str]]]:
    snaps: list[BalatroEnv] = []
    meta: list[tuple[int, int, str]] = []
    cap = vec.n
    pbar = tqdm(total=target_n, desc="Harvest Combat", unit="st", dynamic_ncols=True, leave=False)
    try:
        guard_steps = 0
        while len(snaps) < target_n and guard_steps < 1200:
            guard_steps += 1
            obs_raw = vec.obs_buffer
            sel_raw = vec._sel
            masks = vec._masks.view(bool)
            st_ids = np.argmax(obs_raw[:, sc_off : sc_off + 10], axis=1)
            antes = np.rint(obs_raw[:, sc_off + 10]).astype(np.int32)
            is_combat = st_ids == 1

            # Harvest non-trivial hard combat states before stepping
            for si in range(cap):
                if len(snaps) >= target_n:
                    break
                if not is_combat[si] or int(antes[si]) > max_ante or int(masks[si].sum()) <= 1:
                    continue
                lethal = bool(tc_off >= 0 and float(obs_raw[si, tc_off]) > 0.5)
                if lethal:
                    continue
                hands_left = float(obs_raw[si, sc_off + 13]) if sc_off >= 0 else 4.0
                dk = cur_decks[si]
                p_take = 0.08
                if dk == "b_black":
                    p_take *= 3.0
                elif dk in ("b_nebula", "b_anaglyph", "b_plasma"):
                    p_take *= 2.0
                if hands_left <= 2.5:
                    p_take *= 2.0
                if float(rng.random()) < min(0.85, p_take):
                    snaps.append(vec.snapshot_slot(si))
                    meta.append((int(seed_cursor[0] + si), int(antes[si]), dk))
                    pbar.update(1)

            x_t = torch.cat(
                [torch.from_numpy(obs_raw).to(dev, non_blocking=True), torch.from_numpy(sel_raw).to(dev, non_blocking=True)],
                dim=1,
            )
            m_t = torch.from_numpy(masks).to(dev, non_blocking=True)
            sp_t = torch.from_numpy(vec._specs).to(dev, non_blocking=True)
            hctx_np = vec._hctx
            hctx_t = torch.from_numpy(hctx_np).to(dev, non_blocking=True)

            with torch.inference_mode():
                am, _, _, pkm, _, _ = macro_net.model.act(
                    x_t, m_t, sp_t, hctx_t, hctx_np, amp=amp, pick_fn=macro_net.pick_roll, greedy=True
                )
                ac, _, _, pkc, _, _ = combat_net.model.act(
                    x_t, m_t, sp_t, hctx_t, hctx_np, amp=amp, pick_fn=combat_net.pick_roll, greedy=True
                )
            a_np = am.cpu().numpy().astype(np.int32)
            pk_np = pkm.cpu().numpy().astype(np.int32)
            a_c_np = ac.cpu().numpy().astype(np.int32)
            pk_c_np = pkc.cpu().numpy().astype(np.int32)
            a_np[is_combat] = a_c_np[is_combat]
            pk_np[is_combat] = pk_c_np[is_combat]
            if anchor_ring is not None:
                vmap_np = combat_net.model.sel_vmap.detach().cpu().numpy()
                for si in range(cap):
                    if not is_combat[si] or int(masks[si].sum()) <= 1:
                        continue
                    if float(rng.random()) < 0.06:
                        obs_f = np.concatenate([obs_raw[si], sel_raw[si]], axis=0).astype(np.float32)
                        ai_c = int(a_c_np[si])
                        vi_c = int(vmap_np[ai_c])
                        lo_c, hi_c, el_c = (int(v) for v in vec._specs[si, max(0, vi_c)])
                        if vi_c < 0:
                            hi_c = -1
                        sp_c = np.array([vi_c, lo_c, hi_c, el_c], dtype=np.int32)
                        pk5 = pk_c_np[si].copy().astype(np.int64)
                        pm_c = np.full(5, 1 << 24, dtype=np.int32)
                        avail_b = el_c
                        for st_i in range(5):
                            pv = int(pk5[st_i])
                            if pv < 0:
                                pm_c[st_i] = 1 << 24
                                break
                            pm_c[st_i] = avail_b | ((1 << 24) if st_i >= lo_c else 0)
                            avail_b &= ~(1 << pv)
                        anchor_ring.append((obs_f, masks[si].copy(), ai_c, sp_c, pk5, pm_c))
            _, _, term, trunc, _ = vec.step(a_np, pk_np)
            ep_steps += 1
            done = term | trunc | (ep_steps >= 600)
            refill_idxs: list[int] = []
            refill_envs: list[BalatroEnv] = []
            refill_seeds: list[int] = []
            for si in np.flatnonzero(done):
                s_i = int(si)
                seed_cursor[0] += 1
                ndk = deck_pool[seed_cursor[0] % len(deck_pool)]
                cur_decks[s_i] = ndk
                ep_steps[s_i] = 0
                vec.set_deck(s_i, ndk, 8)
                ev_r = BalatroEnv(deck=ndk, stake=8, max_steps=600, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
                ev_r.reset(seed=seed_cursor[0])
                refill_idxs.append(s_i)
                refill_envs.append(ev_r)
                refill_seeds.append(seed_cursor[0])
            if refill_idxs:
                vec.load_slots(refill_idxs, refill_envs, refill_seeds)
                for ev_r in refill_envs:
                    ev_r.close()
    finally:
        pbar.close()
    return snaps, meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Decoupled CombatVine CRN Distillation Trainer.")
    p.add_argument("--name", default="combat_vine_v1")
    p.add_argument("--weights", required=True, help="Starting checkpoint for Combat (and default Macro).")
    p.add_argument("--macro-weights", default="", help="Optional separate frozen Macro checkpoint.")
    p.add_argument("--critic-weights", default="", help="Optional DetachedEnsembleCritic checkpoint.")
    p.add_argument("--critic-blend", type=float, default=0.5)
    p.add_argument("--critic-lcb-beta", type=float, default=0.5)
    p.add_argument("--cycles", type=int, default=10)
    p.add_argument("--probes-per-cycle", type=int, default=128)
    p.add_argument("--k-worlds", type=int, default=16)
    p.add_argument("--max-ante", type=int, default=4)
    p.add_argument("--max-arms", type=int, default=6)
    p.add_argument("--min-margin", type=float, default=0.020)
    p.add_argument("--se-mult", type=float, default=1.5)
    p.add_argument("--ring-cap", type=int, default=1024)
    p.add_argument("--opt-steps", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--anchor-kl-coef", type=float, default=0.50)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--dpo-beta", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--override-only", action="store_true")
    p.add_argument("--seed", type=int, default=55000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    rng = np.random.default_rng(args.seed)
    groups, _ = obs_layout()
    gmap = {str(g[0]): (int(g[1]), int(g[2]) * int(g[3])) for g in groups}
    sc_off = gmap["scalars"][0]
    tc_off = gmap["tactical_ctx"][0] if "tactical_ctx" in gmap else -1

    combat_net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=False)
    macro_path = args.macro_weights or args.weights
    macro_net = build_policy(groups, dev, weights=macro_path, len_buckets=4, compile_model=False)
    macro_net.model.eval()
    macro_net.model.requires_grad_(False)
    if args.critic_weights:
        from training.models.critic import load_detached_critic
        dc = load_detached_critic(args.critic_weights, device=dev)
        combat_net.model._detached_critic = dc
        combat_net.model._detached_critic_blend = float(args.critic_blend)
        combat_net.model._detached_critic_lcb_beta = float(args.critic_lcb_beta)
        print(f"[CombatVine] Loaded DetachedEnsembleCritic (blend={args.critic_blend:.2f}) from {args.critic_weights}", flush=True)

    anchor = AnchorPolicy.from_model(combat_net.model)
    pick_new_params = [
        p
        for n, p in combat_net.model.named_parameters()
        if p.requires_grad and (n.startswith("pick_pair_mlp.") or n.startswith("pick_set_") or n.startswith("pick_lookahead_mlp."))
    ]
    pick_new_ids = {id(p) for p in pick_new_params}
    base_params = [p for p in combat_net.model.parameters() if p.requires_grad and id(p) not in pick_new_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": float(args.lr), "weight_decay": 0.01},
            {"params": pick_new_params, "lr": float(args.lr) * 5.0, "weight_decay": 0.01},
        ],
        eps=1e-6,
    )
    ema_state = {
        k: v.detach().float().clone()
        for k, v in combat_net.model.state_dict().items()
        if torch.is_floating_point(v)
    }

    out_dir = Path("training/weights") / str(args.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ring: deque[CombatProbeResult] = deque(maxlen=int(args.ring_cap))
    anchor_ring: deque[tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=4096)
    cv_cfg = CombatVineConfig(
        max_ante=int(args.max_ante),
        k_worlds=int(args.k_worlds),
        max_arms=int(args.max_arms),
        min_margin=float(args.min_margin),
        se_mult=float(args.se_mult),
    )

    deck_pool = list(DECKS) + ["b_black", "b_black", "b_nebula", "b_anaglyph", "b_plasma"]
    cap_vec = 64
    col_vec = BalatroVecEnv(cap_vec, stake=8, threads=args.threads, reorder_mask=True, endless_ante=8)
    branch_vec = BalatroVecEnv(512, stake=8, threads=args.threads, reorder_mask=True, endless_ante=8)
    cur_decks = [deck_pool[i % len(deck_pool)] for i in range(cap_vec)]
    for i, dk in enumerate(cur_decks):
        col_vec.set_deck(i, dk, 8)
    col_vec.reset(seeds=np.arange(args.seed, args.seed + cap_vec, dtype=np.uint64))
    branch_vec.reset(seeds=rng.integers(1, 2**31 - 1, size=512, dtype=np.uint64))
    ep_steps = np.zeros(cap_vec, dtype=np.int32)
    seed_cursor = [int(args.seed + cap_vec)]
    history: list[dict[str, float]] = []

    try:
        for cyc in range(1, args.cycles + 1):
            t_c = time.perf_counter()
            combat_net.model.eval()
            snaps, meta = _collect_combat_snapshots(
                col_vec,
                macro_net,
                combat_net,
                dev,
                target_n=args.probes_per_cycle,
                max_ante=args.max_ante,
                tc_off=tc_off,
                sc_off=sc_off,
                rng=rng,
                deck_pool=deck_pool,
                amp=amp,
                cur_decks=cur_decks,
                ep_steps=ep_steps,
                seed_cursor=seed_cursor,
                anchor_ring=anchor_ring,
            )
            probes = evaluate_combat_probes_crn(
                snaps,
                meta,
                combat_net,
                dev,
                branch_vec=branch_vec,
                cfg=cv_cfg,
                rng=rng,
                amp=amp,
            )
            for ev in snaps:
                ev.close()
            n_ov = sum(1 for pr in probes if pr.override)
            for pr in probes:
                if pr.override or (not args.override_only):
                    ring.append(pr)

            combat_net.model.train()
            m_acc: dict[str, list[float]] = {}
            ring_list = list(ring)
            if len(ring_list) >= min(16, args.batch_size):
                for _ in range(args.opt_steps):
                    bs = min(args.batch_size, len(ring_list))
                    idx = rng.choice(len(ring_list), size=bs, replace=False)
                    batch_p = [ring_list[int(j)] for j in idx]
                    loss, m = combat_vine_loss(
                        combat_net.model,
                        combat_net,
                        batch_p,
                        dev,
                        anchor=anchor,
                        anchor_kl_coef=args.anchor_kl_coef,
                        ent_coef=args.ent_coef,
                        dpo_beta=args.dpo_beta,
                        override_only=args.override_only,
                        amp=amp,
                    )
                    # Explicit A1-8 + lethal SelectingHand anchor KL protection so lethal/endgame combat never drifts
                    if len(anchor_ring) >= 32 and args.anchor_kl_coef > 0.0:
                        an_list = list(anchor_ring)
                        an_idx = rng.choice(len(an_list), size=min(64, len(an_list)), replace=False)
                        ax_b = torch.from_numpy(np.stack([an_list[int(j)][0] for j in an_idx])).to(dev)
                        am_b = torch.from_numpy(np.stack([an_list[int(j)][1] for j in an_idx])).to(dev)
                        aa_b = torch.tensor([an_list[int(j)][2] for j in an_idx], device=dev, dtype=torch.long)
                        asp_b = torch.from_numpy(np.stack([an_list[int(j)][3] for j in an_idx])).to(dev, dtype=torch.long)
                        apk_b = torch.from_numpy(np.stack([an_list[int(j)][4] for j in an_idx])).to(dev, dtype=torch.long)
                        apm_b = torch.from_numpy(np.stack([an_list[int(j)][5] for j in an_idx])).to(dev, dtype=torch.int32)
                        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                            out_an = combat_net.model(ax_b, extra=True)
                            lp_an_a, _ = combat_net.model.action_dist(out_an[0], out_an[3], am_b)
                        akl_an, akl_an_v = anchor.action_kl(ax_b, am_b, lp_an_a.float(), amp=amp)
                        lp_an_j, _, _ = combat_net.model.evaluate_actions(
                            ax_b, am_b, aa_b, asp_b, apk_b, apm_b, amp=amp, pick_fn=combat_net.pick_train, return_extras=False, set_invariant=True
                        )
                        with torch.no_grad():
                            lp_ref_j, _, _ = anchor.model.evaluate_actions(
                                ax_b, am_b, aa_b, asp_b, apk_b, apm_b, amp=amp, pick_fn=combat_net.pick_train, return_extras=False, set_invariant=True
                            )
                        dk = (lp_ref_j.float() - lp_an_j.float()).clamp(-3.0, 3.0)
                        kl_pk_an = (dk.exp() - 1.0 - dk).mean()
                        loss = loss + float(args.anchor_kl_coef) * (akl_an + 0.5 * kl_pk_an)
                        m["anchor_kl"] = float(0.5 * (m.get("anchor_kl", 0.0) + akl_an_v))
                    if loss.requires_grad:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(combat_net.model.parameters(), 1.5)
                        opt.step()
                        with torch.no_grad():
                            d_ema = float(args.ema_decay)
                            for ek, p_cur in combat_net.model.named_parameters():
                                if ek in ema_state:
                                    ema_state[ek].mul_(d_ema).add_(p_cur.detach().float(), alpha=(1.0 - d_ema))
                    for k, v in m.items():
                        m_acc.setdefault(k, []).append(float(v))

            row = {
                "cycle": float(cyc),
                "probes": float(len(probes)),
                "overrides": float(n_ov),
                "ov_rate": float(n_ov / max(1, len(probes))),
                "ring": float(len(ring)),
                "dpo": float(np.mean(m_acc.get("dpo_loss", [0.0]))),
                "acc": float(np.mean(m_acc.get("dpo_acc", [0.0]))),
                "ent": float(np.mean(m_acc.get("combat_ent", [0.0]))),
                "anch_kl": float(np.mean(m_acc.get("anchor_kl", [0.0]))),
                "sec": float(time.perf_counter() - t_c),
            }
            history.append(row)
            print(
                f"[CombatVine cyc {cyc:02d}/{args.cycles}] probes={len(probes)} ov={n_ov} ({row['ov_rate']:.1%}) "
                f"ring={len(ring)} | dpo={row['dpo']:.3f} acc={row['acc']:.1%} ent={row['ent']:.3f} anch={row['anch_kl']:.5f} | {row['sec']:.1f}s",
                flush=True,
            )

        # Save EMA weights to best.pt and raw to last.pt
        save_checkpoint(out_dir / "last.pt", combat_net.model, combat_net.config, state={"cycles": args.cycles})
        with torch.no_grad():
            for ek, p_cur in combat_net.model.named_parameters():
                if ek in ema_state:
                    p_cur.copy_(ema_state[ek].to(p_cur.dtype))
        save_checkpoint(out_dir / "best.pt", combat_net.model, combat_net.config, state={"cycles": args.cycles, "ema": True})
        (out_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[CombatVine] Done in {time.perf_counter() - t0:.1f}s -> {out_dir / 'best.pt'}", flush=True)
    finally:
        col_vec.close()
        branch_vec.close()


if __name__ == "__main__":
    main()
