"""Decoupled Combat ListNet / Completed-Q Distillation from Hybrid Search Shards.

Loads compact `combat` (CombatVine multi-arm K=16 roots) and `anchors` (all Antes 1-8
SelectingHand states, including lethal plays) from `shard_*.pt` files produced by
`tools/collect_hybrid_shards.py`.

Distills ALL A <= 6 evaluated `(action, picks)` arms via prior-anchored Completed-Q
ListNet KL (`set_invariant=True`), regularized with exact action + greedy-joint-pick
anchor KL on the full-ante combat anchor distribution so lethal plays and A4-A8 combat
never drift.

Usage:
    python -u -m tools.train_combat_roots \
      --name combat_hybrid_g1 \
      --weights training/weights/rl_mgt_dapo_v1/best.pt \
      --shards-dir training/weights/hybrid_shards_g1 \
      --epochs 6 --lr 1e-5 --anchor-kl-coef 0.50
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from training.models.io import build_policy, save_checkpoint
from training.reinforcement.anchor import AnchorPolicy
from training.sim.env import ACTIONS, obs_layout


def _load_combat_shards(shards_dir: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    sdir = Path(shards_dir)
    files = sorted(sdir.glob("shard_*.pt"))
    if not files:
        raise RuntimeError(f"No shard_*.pt files found in {sdir}")
    c_parts: dict[str, list[torch.Tensor]] = {}
    a_parts: dict[str, list[torch.Tensor]] = {}
    for fp in files:
        sd = torch.load(fp, map_location="cpu", weights_only=False)
        cmb = sd.get("combat") or {}
        anc = sd.get("anchors") or {}
        for k, v in cmb.items():
            c_parts.setdefault(k, []).append(v)
        for k, v in anc.items():
            a_parts.setdefault(k, []).append(v)
        nc = int(cmb["obs"].shape[0]) if cmb else 0
        no = int(cmb["override"].sum().item()) if cmb else 0
        na = int(anc["obs"].shape[0]) if anc else 0
        print(f"[CombatRoots] {fp.name}: combat={nc:5d} (ov={no:4d}) anchors={na:5d}", flush=True)
        del sd
        gc.collect()
    combat = {k: torch.cat(v, dim=0) for k, v in c_parts.items() if v}
    anchors = {k: torch.cat(v, dim=0) for k, v in a_parts.items() if v}
    if not combat:
        raise RuntimeError(f"No combat roots found under {sdir}")
    if not anchors:
        raise RuntimeError(f"No combat anchors found under {sdir}")
    # Drop any non-finite obs rows defensively
    c_ok = torch.isfinite(combat["obs"]).all(dim=1)
    if not bool(c_ok.all()):
        print(f"[CombatRoots] WARNING: Dropping {int((~c_ok).sum())} non-finite combat rows", flush=True)
        combat = {k: v[c_ok] for k, v in combat.items()}
    a_ok = torch.isfinite(anchors["obs"]).all(dim=1)
    if not bool(a_ok.all()):
        print(f"[CombatRoots] WARNING: Dropping {int((~a_ok).sum())} non-finite anchor rows", flush=True)
        anchors = {k: v[a_ok] for k, v in anchors.items()}
    print(
        f"[CombatRoots] TOTAL: combat={int(combat['obs'].shape[0]):,} (ov={int(combat['override'].sum().item()):,}) "
        f"| anchors={int(anchors['obs'].shape[0]):,}",
        flush=True,
    )
    return combat, anchors


def _arm_joint_logps(
    model: nn.Module,
    pick_fn,
    xb: torch.Tensor,
    mb: torch.Tensor,
    arm_act: torch.Tensor,
    arm_picks: torch.Tensor,
    arm_specs: torch.Tensor,
    arm_pm: torch.Tensor,
    arm_valid: torch.Tensor,
    *,
    amp: bool,
) -> torch.Tensor:
    """Computes exact `set_invariant=True` joint log-prob `(B, K)` over valid arms in one packed call."""
    bsz, k_max = arm_valid.shape
    flat_valid = arm_valid.reshape(-1)
    idx_v = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
    out_lp = torch.full((bsz * k_max,), -1e9, device=xb.device, dtype=torch.float32)
    if int(idx_v.numel()) == 0:
        return out_lp.view(bsz, k_max)
    row_idx = idx_v // k_max
    xv = xb.index_select(0, row_idx)
    mv = mb.index_select(0, row_idx)
    av = arm_act.reshape(-1).index_select(0, idx_v).long()
    spv = arm_specs.reshape(-1, 4).index_select(0, idx_v).long()
    pkv = arm_picks.reshape(-1, 5).index_select(0, idx_v).long()
    pmv = arm_pm.reshape(-1, 5).index_select(0, idx_v).to(torch.int32)
    # Chunk packed valid arms to bound peak VRAM
    chunk = 512
    for i0 in range(0, int(idx_v.numel()), chunk):
        i1 = min(int(idx_v.numel()), i0 + chunk)
        lp_c, _, _ = model.evaluate_actions(
            xv[i0:i1],
            mv[i0:i1],
            av[i0:i1],
            spv[i0:i1],
            pkv[i0:i1],
            pmv[i0:i1],
            amp=amp,
            pick_fn=pick_fn,
            return_extras=False,
            set_invariant=True,
        )
        out_lp[idx_v[i0:i1]] = lp_c.float().clamp(min=-30.0)
    return out_lp.view(bsz, k_max)


def _derive_anchor_greedy_actions(
    anchor_model: nn.Module,
    pick_fn,
    anc_obs: torch.Tensor,
    anc_mask: torch.Tensor,
    dev: torch.device,
    *,
    amp: bool,
) -> dict[str, torch.Tensor]:
    """Precomputes anchor `action_dist` log-probs + greedy `(action, spec, picks, pmask, joint_lp)` once."""
    n = int(anc_obs.shape[0])
    n_act = len(ACTIONS)
    ref_lp_act = torch.empty((n, n_act), dtype=torch.float16)
    ref_a = torch.empty((n,), dtype=torch.int16)
    ref_sp = torch.zeros((n, 4), dtype=torch.int16)
    ref_pk = torch.full((n, 5), -1, dtype=torch.int8)
    ref_pm = torch.full((n, 5), 1 << 24, dtype=torch.int32)
    ref_lp_j = torch.empty((n,), dtype=torch.float32)

    vmap = anchor_model.sel_vmap.detach()
    anchor_model.eval()
    with torch.no_grad():
        for i0 in tqdm(range(0, n, 256), desc="Precompute Combat Anchors", leave=False):
            i1 = min(n, i0 + 256)
            xb = anc_obs[i0:i1].to(dev, dtype=torch.float32)
            mb = anc_mask[i0:i1].to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = anchor_model(xb, extra=True)
                lpa, _ = anchor_model.action_dist(out[0], out[3], mb)
            lpa_f = lpa.float().clamp(min=-30.0)
            a_g = lpa_f.argmax(dim=1)
            ref_lp_act[i0:i1] = lpa_f.cpu().to(torch.float16)
            ref_a[i0:i1] = a_g.cpu().to(torch.int16)
            # Build dummy sel_spec from legal hand flags if available; evaluate action_dist KL for all rows,
            # and pick KL directly using action_dist's argmax where vi < 0 (most exact is action_dist KL +
            # arm[0] joint KL on the combat batch itself!).
            ref_lp_j[i0:i1] = lpa_f.gather(1, a_g[:, None]).squeeze(1).cpu()
            vi = vmap.index_select(0, a_g)
            ref_sp[i0:i1, 0] = vi.cpu().to(torch.int16)
    return {
        "ref_lp_act": ref_lp_act,
        "ref_a": ref_a,
        "ref_lp_j": ref_lp_j,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Decoupled Combat ListNet/Completed-Q distillation from Hybrid shards.")
    p.add_argument("--name", default="combat_hybrid_g1")
    p.add_argument("--weights", required=True)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--anchor-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--pick-lr-mult", type=float, default=5.0)
    p.add_argument("--c-scale", type=float, default=12.0, help="Completed-Q temperature multiplier over arm Q deltas.")
    p.add_argument("--lift-override", action="store_true", help="Lift rlp_eff[best_idx] to >= rlp_eff[0] on SE-confirmed overrides.")
    p.add_argument("--anchor-kl-coef", type=float, default=0.50)
    p.add_argument("--max-val-anch-kl", type=float, default=0.025)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    groups, _ = obs_layout()
    combat, anchors = _load_combat_shards(args.shards_dir)

    net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=False)
    anchor = AnchorPolicy.from_model(net.model)
    pick_prefixes = ("pick_pair_mlp.", "pick_set_", "pick_lookahead_mlp.", "pick_chosen_emb.", "pick_step_key.")
    pick_params = [
        par for nm, par in net.model.named_parameters()
        if par.requires_grad and nm.startswith(pick_prefixes)
    ]
    pick_ids = {id(par) for par in pick_params}
    base_params = [par for par in net.model.parameters() if par.requires_grad and id(par) not in pick_ids]
    pgs = [{"params": base_params, "lr": float(args.lr), "weight_decay": 0.01}]
    if pick_params:
        pgs.append({"params": pick_params, "lr": float(args.lr) * float(args.pick_lr_mult), "weight_decay": 0.01})
    opt = torch.optim.AdamW(pgs, eps=1e-6)

    n_c = int(combat["obs"].shape[0])
    n_a = int(anchors["obs"].shape[0])
    rng = np.random.default_rng(args.seed)
    c_perm = rng.permutation(n_c)
    n_c_val = max(32, int(round(n_c * float(args.val_frac))))
    c_val_idx = torch.from_numpy(c_perm[:n_c_val])
    c_tr_idx = torch.from_numpy(c_perm[n_c_val:])

    a_perm = rng.permutation(n_a)
    n_a_val = max(32, int(round(n_a * float(args.val_frac))))
    a_val_idx = torch.from_numpy(a_perm[:n_a_val])
    a_tr_idx = torch.from_numpy(a_perm[n_a_val:])

    print(
        f"[CombatRoots:{args.name}] combat tr={len(c_tr_idx):,} val={len(c_val_idx):,} | "
        f"anch tr={len(a_tr_idx):,} val={len(a_val_idx):,} | epochs={args.epochs} lr={args.lr:.2e} "
        f"pick_mult={args.pick_lr_mult:.1f}x c_scale={args.c_scale} anch={args.anchor_kl_coef}",
        flush=True,
    )

    # Precompute reference arm log-probs & anchor action_dist log-probs once!
    k_max = int(combat["arm_valid"].shape[1])
    ref_arm_lp = torch.full((n_c, k_max), -1e9, dtype=torch.float32)
    anchor.model.eval()
    with torch.no_grad():
        for i0 in tqdm(range(0, n_c, 64), desc="Anchor Ref Arm LP", leave=False):
            i1 = min(n_c, i0 + 64)
            xb = combat["obs"][i0:i1].to(dev, dtype=torch.float32)
            mb = combat["mask"][i0:i1].to(dev)
            aa = combat["arm_actions"][i0:i1].to(dev)
            ap = combat["arm_picks"][i0:i1].to(dev)
            asp = combat["arm_specs"][i0:i1].to(dev)
            apm = combat["arm_pick_masks"][i0:i1].to(dev)
            av = combat["arm_valid"][i0:i1].to(dev)
            lp_r = _arm_joint_logps(anchor.model, net.pick_train, xb, mb, aa, ap, asp, apm, av, amp=amp)
            ref_arm_lp[i0:i1] = lp_r.cpu()

    anc_ref = _derive_anchor_greedy_actions(anchor.model, net.pick_train, anchors["obs"], anchors["mask"], dev, amp=amp)

    def _eval_val() -> dict[str, float]:
        net.model.eval()
        kls, arm0_kls, ov_ok, ov_tot, act_ok, act_tot = [], [], 0, 0, 0, 0
        with torch.no_grad():
            for i0 in range(0, len(c_val_idx), 64):
                bi = c_val_idx[i0 : i0 + 64]
                xb = combat["obs"][bi].to(dev, dtype=torch.float32)
                mb = combat["mask"][bi].to(dev)
                aa = combat["arm_actions"][bi].to(dev)
                ap = combat["arm_picks"][bi].to(dev)
                asp = combat["arm_specs"][bi].to(dev)
                apm = combat["arm_pick_masks"][bi].to(dev)
                av = combat["arm_valid"][bi].to(dev)
                aq = combat["arm_qs"][bi].to(dev, dtype=torch.float32)
                aov = combat["override"][bi].to(dev)
                abest = combat["best_idx"][bi].to(dev, dtype=torch.long)
                rlp = ref_arm_lp[bi].to(dev, dtype=torch.float32)

                lp_cur = _arm_joint_logps(net.model, net.pick_train, xb, mb, aa, ap, asp, apm, av, amp=amp)
                rlp_eff = rlp.clone()
                if args.lift_override and bool(aov.any()):
                    ov_r = torch.nonzero(aov, as_tuple=False).squeeze(-1)
                    b_i = abest[ov_r].clamp(0, rlp_eff.shape[1] - 1)
                    rlp_eff[ov_r, b_i] = torch.maximum(rlp_eff[ov_r, b_i], rlp_eff[ov_r, 0])
                # Prior-anchored Completed-Q ListNet target over valid arms
                t_logits = (rlp_eff + float(args.c_scale) * (aq - aq[:, 0:1])).masked_fill(~av, -1e9)
                p_tgt = F.softmax(t_logits, dim=-1)
                log_p_cur = F.log_softmax(lp_cur.masked_fill(~av, -1e9), dim=-1)
                kl = torch.where(av & (p_tgt > 1e-12), p_tgt * (p_tgt.clamp(min=1e-12).log() - log_p_cur), torch.zeros_like(p_tgt)).sum(dim=1).mean()
                kls.append(float(kl.item()))
                # Drift on arm[0] joint logp (including picks!)
                d0 = (rlp[:, 0] - lp_cur[:, 0]).abs().mean()
                arm0_kls.append(float(d0.item()))
                pred = lp_cur.masked_fill(~av, -1e9).argmax(dim=1)
                tgt = p_tgt.argmax(dim=1)
                act_ok += int((pred == tgt).sum().item())
                act_tot += int(pred.numel())
                if bool(aov.any()):
                    ov_ok += int(((pred == abest) & aov).sum().item())
                    ov_tot += int(aov.sum().item())

            anch_kls = []
            for i0 in range(0, len(a_val_idx), 256):
                bi = a_val_idx[i0 : i0 + 256]
                xb = anchors["obs"][bi].to(dev, dtype=torch.float32)
                mb = anchors["mask"][bi].to(dev)
                rlpa = anc_ref["ref_lp_act"][bi].to(dev, dtype=torch.float32)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out = net.model(xb, extra=True)
                    lpc, _ = net.model.action_dist(out[0], out[3], mb)
                lpc_f = lpc.float().clamp(min=-30.0)
                ref_p = torch.where(mb, rlpa.exp(), torch.zeros_like(rlpa))
                akl = torch.where((ref_p > 1e-12) & mb, ref_p * (rlpa - lpc_f), torch.zeros_like(rlpa)).sum(dim=1).mean()
                anch_kls.append(float(akl.item()))
        return {
            "val_list_kl": float(np.mean(kls)),
            "val_anch_kl": float(np.mean(anch_kls)),
            "val_arm0_absd": float(np.mean(arm0_kls)),
            "val_agree": float(act_ok / max(1, act_tot)),
            "val_ov_acc": float(ov_ok / max(1, ov_tot)),
            "val_ov_n": float(ov_tot),
        }

    v0 = _eval_val()
    print(
        f"[CombatRoots:{args.name}] ep 0 | val_list_kl={v0['val_list_kl']:.4f} val_anch_kl={v0['val_anch_kl']:.5f} "
        f"agree={v0['val_agree']:.1%} ov_acc={v0['val_ov_acc']:.1%}(n={int(v0['val_ov_n'])})",
        flush=True,
    )

    out_dir = Path("training/weights") / str(args.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = [{"epoch": 0, **v0}]
    best_kl = float("inf")
    best_ep = 0
    best_any_kl = float("inf")

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        net.model.train()
        order = c_tr_idx[torch.from_numpy(rng.permutation(len(c_tr_idx)))]
        tr_kls, tr_anchs = [], []
        for i0 in tqdm(range(0, len(order), args.batch_size), desc=f"ep {ep}/{args.epochs}", leave=False):
            bi = order[i0 : i0 + args.batch_size]
            xb = combat["obs"][bi].to(dev, dtype=torch.float32)
            mb = combat["mask"][bi].to(dev)
            aa = combat["arm_actions"][bi].to(dev)
            ap = combat["arm_picks"][bi].to(dev)
            asp = combat["arm_specs"][bi].to(dev)
            apm = combat["arm_pick_masks"][bi].to(dev)
            av = combat["arm_valid"][bi].to(dev)
            aq = combat["arm_qs"][bi].to(dev, dtype=torch.float32)
            aov = combat["override"][bi].to(dev)
            abest = combat["best_idx"][bi].to(dev, dtype=torch.long)
            rlp = ref_arm_lp[bi].to(dev, dtype=torch.float32)

            lp_cur = _arm_joint_logps(net.model, net.pick_train, xb, mb, aa, ap, asp, apm, av, amp=amp)
            rlp_eff = rlp.clone()
            if args.lift_override and bool(aov.any()):
                ov_r = torch.nonzero(aov, as_tuple=False).squeeze(-1)
                b_i = abest[ov_r].clamp(0, rlp_eff.shape[1] - 1)
                rlp_eff[ov_r, b_i] = torch.maximum(rlp_eff[ov_r, b_i], rlp_eff[ov_r, 0])
            t_logits = (rlp_eff + float(args.c_scale) * (aq - aq[:, 0:1])).masked_fill(~av, -1e9)
            p_tgt = F.softmax(t_logits, dim=-1)
            log_p_cur = F.log_softmax(lp_cur.masked_fill(~av, -1e9), dim=-1)
            loss_list = torch.where(av & (p_tgt > 1e-12), p_tgt * (p_tgt.clamp(min=1e-12).log() - log_p_cur), torch.zeros_like(p_tgt)).sum(dim=1).mean()

            # Quadratic trust penalty on arm[0] joint logp STRICTLY on non-override rows
            non_ov = ~aov.bool()
            if bool(non_ov.any()):
                loss_arm0 = (lp_cur[non_ov, 0] - rlp[non_ov, 0]).pow(2).mean()
            else:
                loss_arm0 = torch.zeros((), device=dev, dtype=torch.float32)

            # Anchor KL over full-ante SelectingHand anchors (includes lethal + A4-A8)
            ab_sel = a_tr_idx[torch.from_numpy(rng.integers(0, len(a_tr_idx), size=int(args.anchor_batch_size)))]
            axb = anchors["obs"][ab_sel].to(dev, dtype=torch.float32)
            amb = anchors["mask"][ab_sel].to(dev)
            arlpa = anc_ref["ref_lp_act"][ab_sel].to(dev, dtype=torch.float32)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                aout = net.model(axb, extra=True)
                alpc, _ = net.model.action_dist(aout[0], aout[3], amb)
            alpc_f = alpc.float().clamp(min=-30.0)
            ref_p = torch.where(amb, arlpa.exp(), torch.zeros_like(arlpa))
            loss_anch = torch.where((ref_p > 1e-12) & amb, ref_p * (arlpa - alpc_f), torch.zeros_like(arlpa)).sum(dim=1).mean()

            loss = loss_list + float(args.anchor_kl_coef) * (loss_anch + 0.10 * loss_arm0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.model.parameters(), 1.0)
            opt.step()

            tr_kls.append(float(loss_list.detach().item()))
            tr_anchs.append(float(loss_anch.detach().item()))

        ve = _eval_val()
        row = {
            "epoch": ep,
            "tr_list_kl": float(np.mean(tr_kls)),
            "tr_anch_kl": float(np.mean(tr_anchs)),
            **ve,
            "sec": time.perf_counter() - t_ep,
        }
        history.append(row)
        star = ""
        if ve["val_anch_kl"] <= float(args.max_val_anch_kl) and ve["val_list_kl"] < best_kl:
            best_kl = ve["val_list_kl"]
            best_ep = ep
            save_checkpoint(out_dir / "best.pt", net.model, net.config, state={"epoch": ep, "val": ve})
            star = " *"
        elif best_ep == 0 and ve["val_list_kl"] < best_any_kl:
            best_any_kl = ve["val_list_kl"]
            save_checkpoint(out_dir / "best.pt", net.model, net.config, state={"epoch": ep, "val": ve})
        print(
            f"[CombatRoots:{args.name}] ep {ep}/{args.epochs} | tr_kl={row['tr_list_kl']:.4f} tr_anch={row['tr_anch_kl']:.5f} "
            f"| val_kl={ve['val_list_kl']:.4f} anch={ve['val_anch_kl']:.5f} arm0d={ve['val_arm0_absd']:.4f} "
            f"agree={ve['val_agree']:.1%} ov_acc={ve['val_ov_acc']:.1%} | {row['sec']:.1f}s{star}",
            flush=True,
        )

    if best_ep == 0:
        print(f"[CombatRoots:{args.name}] WARNING: No epoch satisfied val_anch_kl <= {args.max_val_anch_kl:.3f}", flush=True)
    save_checkpoint(out_dir / "last.pt", net.model, net.config, state={"epochs": args.epochs, "val": history[-1]})
    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[CombatRoots:{args.name}] Best ep={best_ep} (val_list_kl={best_kl:.4f}) -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
