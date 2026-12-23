"""Offline Merged Completed-Q + StED Distillation from Saved Macro-Vine Replays.

Extracts ONLY clean macro (`BlindSelect`, `Shop`, `*_Pack`) full-search `cand_valid >= 2`
roots from multiple `exit_*/replay.pt` buffers (~700 MB total in RAM), recomputes exact
bug-fixed `chosen_action`-lifted Completed-Q targets directly from `(cand_actions, cand_qs,
cand_priors, cand_valid)`, and trains with anchor KL protection + StED margin loss.

Usage:
    python -m tools.train_merged_completed_q \
      --name merged_cq_dapo_v1 \
      --weights training/weights/rl_mgt_dapo_v1/best.pt \
      --replays training/weights/exit_decoupled_macro_g2/replay.pt,training/weights/exit_macro_exit_v4_econ/replay.pt,training/weights/exit_phase3a_bu_macro_exit_v2/replay.pt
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
from training.models.optim import build_optimizer
from training.reinforcement.anchor import AnchorPolicy
from training.sim.env import ACTIONS, obs_layout

_SKIP_BLIND_ID = ACTIONS.index("SKIP_BLIND")
_SELECT_BLIND_ID = ACTIONS.index("SELECT_BLIND")


def _extract_macro_roots(
    replay_paths: list[str],
    sc_off: int,
    *,
    min_dq: float = 0.0,
    max_skip_dq: float = 0.50,
    drop_skip_ov: bool = False,
    filter_action_eq_cand: bool = True,
) -> dict[str, torch.Tensor]:
    parts: dict[str, list[torch.Tensor]] = {
        k: []
        for k in ("obs", "mask", "action", "cand_actions", "cand_qs", "cand_priors", "cand_valid", "v_prior", "overrode", "z_win")
    }
    for rp in replay_paths:
        p = Path(rp)
        if not p.exists():
            print(f"[Merge] SKIP missing: {p}", flush=True)
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        sz = int(d["size"])
        obs = d["obs"][:sz]
        if int(obs.shape[1]) < sc_off + 10:
            del d
            continue
        fs = d.get("is_full_search")
        cv = d.get("cand_valid")
        if fs is None or cv is None:
            print(f"[Merge] SKIP {p.parent.name}: lacks is_full_search/cand_valid", flush=True)
            del d
            continue
        st = obs[:, sc_off : sc_off + 10]
        is_mac = (st[:, 0] > 0.5) | (st[:, 3] > 0.5) | (st[:, 4:9].max(dim=1).values > 0.5)
        is_bs = st[:, 0] > 0.5
        cv_cnt = cv[:sz].sum(dim=1)
        keep = fs[:sz].bool() & is_mac & (cv_cnt >= 2)
        if "actor_mask" in d and d["actor_mask"] is not None:
            keep = keep & d["actor_mask"][:sz].bool()
        idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
        if int(idx.numel()) == 0:
            del d
            continue

        ca = d["cand_actions"][idx].long()
        cq = d["cand_qs"][idx].float()
        cp = d["cand_priors"][idx].float()
        cv_s = d["cand_valid"][idx].bool()
        ov_s = d["overrode"][idx].bool()
        act_s = d["action"][idx].long()

        # Check decisive gap
        cq_m = torch.where(cv_s, cq, torch.full_like(cq, -1e9))
        q_max, best_slot = cq_m.max(dim=1)
        cq_min_m = torch.where(cv_s, cq, torch.full_like(cq, 1e9))
        q_min = cq_min_m.min(dim=1).values
        best_aid = ca.gather(1, best_slot[:, None]).squeeze(1)
        dq = q_max - q_min

        # Remove corrupt/all-NaN rows and optional extreme SKIP outliers
        finite_ok = torch.isfinite(q_max) & torch.isfinite(q_min) & (dq >= float(min_dq))
        is_skip_best = (best_aid == _SKIP_BLIND_ID) & is_bs[idx]
        if drop_skip_ov:
            finite_ok = finite_ok & ~is_skip_best
        else:
            finite_ok = finite_ok & ~(is_skip_best & (dq > float(max_skip_dq)))
        if filter_action_eq_cand:
            # Keep rows where best candidate matches executed or is a valid legal action
            m_s = d["mask"][idx].bool()
            best_ok = (best_aid >= 0) & (best_aid < m_s.shape[1]) & m_s.gather(1, best_aid.clamp(0, m_s.shape[1] - 1)[:, None]).squeeze(1)
            finite_ok = finite_ok & best_ok

        sub = torch.nonzero(finite_ok, as_tuple=False).squeeze(-1)
        idx = idx[sub]
        n_k = int(idx.numel())
        n_ov = int(ov_s[sub].sum().item())
        n_bs = int(is_bs[idx].sum().item())
        n_skip_best = int(is_skip_best[sub].sum().item())
        mean_dq = float(dq[sub].mean().item()) if n_k else 0.0
        p90_dq = float(torch.quantile(dq[sub], 0.90).item()) if n_k else 0.0
        n_ov_dq03 = int((ov_s[sub] & (dq[sub] >= 0.03)).sum().item())
        print(
            f"[Merge] {p.parent.name:30s}: kept={n_k:5d} (BS={n_bs:4d}, skip_best={n_skip_best:3d}) "
            f"ov={n_ov:4d} (dQ>=0.03: {n_ov_dq03:4d}) mean_dQ={mean_dq:.4f} p90_dQ={p90_dq:.4f}",
            flush=True,
        )

        parts["obs"].append(obs[idx].clone())
        parts["mask"].append(d["mask"][idx].bool().clone())
        parts["action"].append(act_s[sub].clone())
        parts["cand_actions"].append(ca[sub].clone())
        parts["cand_qs"].append(cq[sub].clone())
        parts["cand_priors"].append(cp[sub].clone())
        parts["cand_valid"].append(cv_s[sub].clone())
        parts["v_prior"].append(d["v_prior"][idx].float().clone())
        parts["overrode"].append(ov_s[sub].clone())
        parts["z_win"].append(d["z_win"][idx].float().clone())
        del d
        gc.collect()

    out = {k: torch.cat(v, dim=0) for k, v in parts.items() if v}
    if not out:
        raise RuntimeError("No valid macro roots extracted!")
    print(f"[Merge] TOTAL clean macro roots: {int(out['obs'].shape[0]):,} (ov={int(out['overrode'].sum().item()):,})", flush=True)
    return out


def _load_macro_shards(shards_dir: str) -> dict[str, torch.Tensor]:
    sdir = Path(shards_dir)
    files = sorted(sdir.glob("shard_*.pt"))
    if not files:
        raise RuntimeError(f"No shard_*.pt files found in {sdir}")
    parts: dict[str, list[torch.Tensor]] = {}
    for fp in files:
        sd = torch.load(fp, map_location="cpu", weights_only=False)
        mac = sd.get("macro") or {}
        if not mac:
            del sd
            continue
        for k, v in mac.items():
            parts.setdefault(k, []).append(v)
        m = sd.get("meta", {})
        print(
            f"[Merge] {fp.name}: macro={int(mac['obs'].shape[0]):5d} ov={int(mac['overrode'].sum().item()):4d} "
            f"(win={m.get('search_win', 0.0):.1%}, bb={m.get('b_black_win', 0.0):.1%})",
            flush=True,
        )
        del sd
        gc.collect()
    out = {k: torch.cat(v, dim=0) for k, v in parts.items() if v}
    if not out:
        raise RuntimeError(f"No macro roots found in shards under {sdir}")
    m_ok = torch.isfinite(out["obs"]).all(dim=1)
    if not bool(m_ok.all()):
        print(f"[Merge] WARNING: Dropping {int((~m_ok).sum())} non-finite macro rows", flush=True)
        out = {k: v[m_ok] for k, v in out.items()}
    print(f"[Merge] TOTAL shard macro roots: {int(out['obs'].shape[0]):,} (ov={int(out['overrode'].sum().item()):,})", flush=True)
    return out


def _recompute_completed_q_batch(
    lp_ref: torch.Tensor,
    mask: torch.Tensor,
    ca: torch.Tensor,
    cq: torch.Tensor,
    cv: torch.Tensor,
    v_base: torch.Tensor,
    overrode: torch.Tensor,
    *,
    c_scale: float = 3.0,
    lift_override: bool = True,
    min_ov_dq: float = 0.03,
    use_se_ov_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuilds exact Completed-Q target distribution `(B, A)` + best-arm mask using anchor prior `lp_ref`."""
    bsz, n_act = lp_ref.shape
    lp_eff = lp_ref.float().clamp(min=-30.0).clone()
    q_comp = v_base[:, None].float().expand(bsz, n_act).clone()
    ca_c = ca.clamp(min=0, max=n_act - 1)
    # Scatter cand Qs onto full action table
    for k in range(ca.shape[1]):
        vk = cv[:, k]
        if bool(vk.any()):
            ak = ca_c[:, k]
            rk = torch.nonzero(vk, as_tuple=False).squeeze(-1)
            q_comp[rk, ak[rk]] = cq[rk, k]

    # Floor prior mass on strictly positive-advantage searched arms
    n_legal = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    floor_lp = torch.log(0.005 / n_legal)
    for k in range(ca.shape[1]):
        vk = cv[:, k] & (cq[:, k] > v_base + 1e-6)
        if bool(vk.any()):
            rk = torch.nonzero(vk, as_tuple=False).squeeze(-1)
            ak = ca_c[rk, k]
            lp_eff[rk, ak] = torch.maximum(lp_eff[rk, ak], floor_lp[rk, 0])

    # Bug-fixed top-1 lifting for decisive winning arms (search.py:4512-4519)
    cq_m = torch.where(cv, cq, torch.full_like(cq, -1e9))
    q_best, best_slot = cq_m.max(dim=1)
    best_aid = ca_c.gather(1, best_slot[:, None]).squeeze(1)
    greedy_aid = lp_ref.masked_fill(~mask, -1e9).argmax(dim=1)
    greedy_lp = lp_eff.gather(1, greedy_aid[:, None]).squeeze(1)
    decisive_ov = (q_best - v_base >= float(min_ov_dq)) & (best_aid != greedy_aid) & mask.gather(1, best_aid[:, None]).squeeze(1)
    if use_se_ov_only:
        decisive_ov = decisive_ov & overrode.bool()
    if lift_override and bool(decisive_ov.any()):
        rk = torch.nonzero(decisive_ov, as_tuple=False).squeeze(-1)
        lp_eff[rk, best_aid[rk]] = torch.maximum(lp_eff[rk, best_aid[rk]], greedy_lp[rk])

    logits_imp = (lp_eff + float(c_scale) * 2.5 * (q_comp - v_base[:, None])).masked_fill(~mask, -1e9)
    pi_tgt = F.softmax(logits_imp, dim=-1)
    return pi_tgt, decisive_ov


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Merged offline Completed-Q + StED distillation over saved replays.")
    p.add_argument("--name", default="merged_cq_v1")
    p.add_argument("--weights", required=True)
    p.add_argument(
        "--replays",
        default="training/weights/exit_decoupled_macro_g2/replay.pt,training/weights/exit_macro_exit_v4_econ/replay.pt,training/weights/exit_phase3a_bu_macro_exit_v2/replay.pt",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cache-out", default="training/weights/merged_cq_cache.pt")
    p.add_argument("--cache-in", default="")
    p.add_argument("--shards-dir", default="", help="Optional directory of shard_*.pt files from collect_hybrid_shards.py.")
    p.add_argument("--use-se-ov-only", action="store_true", help="Only lift top-1 mass on SE-confirmed overrode==True roots.")
    p.add_argument("--ov-weight", type=float, default=1.0, help="Row weight multiplier on override KL loss (1.0 on non-ov).")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-6)
    p.add_argument("--c-scale", type=float, default=3.0)
    p.add_argument("--anchor-kl-coef", type=float, default=1.0)
    p.add_argument("--sted-coef", type=float, default=0.10)
    p.add_argument("--sted-margin", type=float, default=0.03)
    p.add_argument("--min-ov-dq", type=float, default=0.03)
    p.add_argument("--drop-skip-ov", action="store_true")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    groups, _ = obs_layout()
    gmap = {str(g[0]): int(g[1]) for g in groups}
    sc_off = gmap["scalars"]

    if args.shards_dir:
        print(f"[Merge] Loading macro shards from: {args.shards_dir}", flush=True)
        data = _load_macro_shards(args.shards_dir)
    elif args.cache_in and Path(args.cache_in).exists():
        print(f"[Merge] Loading compact cache: {args.cache_in}", flush=True)
        data = torch.load(args.cache_in, map_location="cpu", weights_only=False)
    else:
        rpaths = [s.strip() for s in args.replays.split(",") if s.strip()]
        data = _extract_macro_roots(rpaths, sc_off, drop_skip_ov=args.drop_skip_ov)
        if args.cache_out:
            Path(args.cache_out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, args.cache_out)
            print(f"[Merge] Saved compact cache -> {args.cache_out}", flush=True)

    if args.dry_run:
        return

    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=False)
    anchor = AnchorPolicy.from_model(net.model)
    opt, _ = build_optimizer(net.model, optimizer="muon", lr=float(args.lr), muon_wd=0.05, dev=dev, emb_params=net.emb_params)

    n_tot = int(data["obs"].shape[0])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_tot)
    n_val = max(256, int(round(n_tot * float(args.val_frac))))
    val_idx = torch.from_numpy(perm[:n_val])
    tr_idx = torch.from_numpy(perm[n_val:])
    print(f"[MergedCQ:{args.name}] train={len(tr_idx):,} val={len(val_idx):,} epochs={args.epochs} lr={args.lr:.2e} anch={args.anchor_kl_coef} sted={args.sted_coef}", flush=True)

    # Precompute anchor reference log-probs once (zero extra forward pass per epoch!)
    ref_lp_all = torch.empty((n_tot, len(ACTIONS)), dtype=torch.float16)
    net.model.eval()
    with torch.no_grad():
        for i0 in tqdm(range(0, n_tot, 512), desc="Anchor Ref LP", leave=False):
            i1 = min(n_tot, i0 + 512)
            xb = data["obs"][i0:i1].to(dev, dtype=torch.float32)
            mb = data["mask"][i0:i1].to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = anchor.model(xb, extra=True)
                lpa, _ = anchor.model.action_dist(out[0], out[3], mb)
            ref_lp_all[i0:i1] = lpa.float().clamp(min=-30.0).cpu().to(torch.float16)

    def _eval_val() -> dict[str, float]:
        net.model.eval()
        kls, anchs, flips_ok, flips_tot, ov_ok, ov_tot, agrees = [], [], 0, 0, 0, 0, []
        with torch.no_grad():
            for i0 in range(0, len(val_idx), 512):
                bi = val_idx[i0 : i0 + 512]
                xb = data["obs"][bi].to(dev, dtype=torch.float32)
                mb = data["mask"][bi].to(dev)
                ca = data["cand_actions"][bi].to(dev, dtype=torch.long)
                cq = data["cand_qs"][bi].to(dev, dtype=torch.float32)
                cv = data["cand_valid"][bi].to(dev)
                vp = data["v_prior"][bi].to(dev, dtype=torch.float32)
                ov = data["overrode"][bi].to(dev)
                act_s = data["action"][bi].to(dev, dtype=torch.long)
                rlp = ref_lp_all[bi].to(dev, dtype=torch.float32)
                # Use greedy arm's Q as v_base when present
                g_aid = rlp.masked_fill(~mb, -1e9).argmax(dim=1)
                cq_g = vp.clone()
                for k in range(ca.shape[1]):
                    mk = cv[:, k] & (ca[:, k] == g_aid)
                    cq_g = torch.where(mk, cq[:, k], cq_g)
                pi_t, dec_ov = _recompute_completed_q_batch(
                    rlp, mb, ca, cq, cv, cq_g, ov,
                    c_scale=args.c_scale, lift_override=True, min_ov_dq=args.min_ov_dq,
                    use_se_ov_only=bool(args.use_se_ov_only),
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    out = net.model(xb, extra=True)
                    lp_cur, _ = net.model.action_dist(out[0], out[3], mb)
                lp_f = lp_cur.float().clamp(min=-30.0)
                pos = (pi_t > 1e-12) & mb
                kl = torch.where(pos, pi_t * (pi_t.clamp(min=1e-12).log() - lp_f), torch.zeros_like(pi_t)).sum(dim=1).mean()
                ref_p = torch.where(mb, rlp.exp(), torch.zeros_like(rlp))
                akl = torch.where((ref_p > 1e-12) & mb, ref_p * (rlp - lp_f), torch.zeros_like(rlp)).sum(dim=1).mean()
                pred_a = lp_f.argmax(dim=1)
                tgt_a = pi_t.argmax(dim=1)
                kls.append(float(kl.item()))
                anchs.append(float(akl.item()))
                agrees.append(float((pred_a == tgt_a).float().mean().item()))
                if bool(dec_ov.any()):
                    flips_ok += int(((pred_a == tgt_a) & dec_ov).sum().item())
                    flips_tot += int(dec_ov.sum().item())
                if bool(ov.any()):
                    ov_ok += int(((pred_a == act_s) & ov).sum().item())
                    ov_tot += int(ov.sum().item())
        return {
            "val_kl": float(np.mean(kls)),
            "val_anch": float(np.mean(anchs)),
            "val_agree": float(np.mean(agrees)),
            "val_flip_acc": float(flips_ok / max(1, flips_tot)),
            "val_flips": float(flips_tot),
            "val_ov_acc": float(ov_ok / max(1, ov_tot)),
            "val_ov_n": float(ov_tot),
        }

    v0 = _eval_val()
    print(
        f"[MergedCQ:{args.name}] ep 0 | val_kl={v0['val_kl']:.4f} anch={v0['val_anch']:.5f} "
        f"agree={v0['val_agree']:.1%} flip_acc={v0['val_flip_acc']:.1%}(n={int(v0['val_flips'])}) "
        f"ov_acc={v0['val_ov_acc']:.1%}(n={int(v0['val_ov_n'])})",
        flush=True,
    )

    out_dir = Path("training/weights") / str(args.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = [{"epoch": 0, **v0}]
    best_val_kl = float("inf")
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        net.model.train()
        order = tr_idx[torch.from_numpy(rng.permutation(len(tr_idx)))]
        tr_kls, tr_anchs, tr_steds = [], [], []
        for i0 in tqdm(range(0, len(order), args.batch_size), desc=f"ep {ep}/{args.epochs}", leave=False):
            bi = order[i0 : i0 + args.batch_size]
            xb = data["obs"][bi].to(dev, dtype=torch.float32)
            mb = data["mask"][bi].to(dev)
            ca = data["cand_actions"][bi].to(dev, dtype=torch.long)
            cq = data["cand_qs"][bi].to(dev, dtype=torch.float32)
            cv = data["cand_valid"][bi].to(dev)
            vp = data["v_prior"][bi].to(dev, dtype=torch.float32)
            ov = data["overrode"][bi].to(dev)
            rlp = ref_lp_all[bi].to(dev, dtype=torch.float32)

            g_aid = rlp.masked_fill(~mb, -1e9).argmax(dim=1)
            cq_g = vp.clone()
            for k in range(ca.shape[1]):
                mk = cv[:, k] & (ca[:, k] == g_aid)
                cq_g = torch.where(mk, cq[:, k], cq_g)
            pi_t, _ = _recompute_completed_q_batch(
                rlp, mb, ca, cq, cv, cq_g, ov,
                c_scale=args.c_scale, lift_override=True, min_ov_dq=args.min_ov_dq,
                use_se_ov_only=bool(args.use_se_ov_only),
            )

            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = net.model(xb, extra=True)
                lp_cur, _ = net.model.action_dist(out[0], out[3], mb)
            lp_f = lp_cur.float().clamp(min=-30.0)
            pos = (pi_t > 1e-12) & mb
            kl_per_row = torch.where(pos, pi_t * (pi_t.clamp(min=1e-12).log() - lp_f), torch.zeros_like(pi_t)).sum(dim=1)
            row_w = torch.where(ov.bool(), torch.full_like(kl_per_row, float(args.ov_weight)), torch.ones_like(kl_per_row))
            loss_kl = (kl_per_row * row_w).sum() / row_w.sum().clamp(min=1e-6)

            non_ov = ~ov.bool()
            if bool(non_ov.any()):
                ref_p = torch.where(mb, rlp.exp(), torch.zeros_like(rlp))
                anch_per_row = torch.where((ref_p > 1e-12) & mb, ref_p * (rlp - lp_f), torch.zeros_like(rlp)).sum(dim=1)
                loss_anch = anch_per_row[non_ov].mean()
            else:
                loss_anch = torch.zeros((), device=dev, dtype=torch.float32)

            loss_sted = torch.zeros((), device=dev, dtype=torch.float32)
            if args.sted_coef > 0.0:
                cq_m = torch.where(cv, cq, torch.full_like(cq, -1e9))
                b_q, b_slot = cq_m.max(dim=1, keepdim=True)
                b_act = ca.gather(1, b_slot).clamp(min=0)
                lp_best = lp_f.gather(1, b_act)
                lp_arms = lp_f.gather(1, ca.clamp(min=0))
                q_gap = (b_q - cq).clamp(min=0.0)
                dec = cv & (q_gap >= float(args.sted_margin))
                if bool(dec.any()):
                    margin_tgt = (0.15 + 2.5 * q_gap).clamp(max=1.5)
                    hinge = F.softplus(margin_tgt - (lp_best - lp_arms))
                    pw = torch.where(dec, q_gap, torch.zeros_like(q_gap))
                    loss_sted = (hinge * pw).sum() / pw.sum().clamp(min=1e-6)

            loss = loss_kl + float(args.sted_coef) * loss_sted + float(args.anchor_kl_coef) * loss_anch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opts = getattr(opt, "opts", None)
            if opts is not None and len(opts) >= 2:
                nn.utils.clip_grad_norm_([p for g in opts[0].param_groups for p in g["params"] if p.grad is not None], 2.0)
                nn.utils.clip_grad_norm_([p for o in opts[1:] for g in o.param_groups for p in g["params"] if p.grad is not None], 1.0)
            else:
                nn.utils.clip_grad_norm_(net.model.parameters(), 1.0)
            opt.step()

            tr_kls.append(float(loss_kl.detach().item()))
            tr_anchs.append(float(loss_anch.detach().item()))
            tr_steds.append(float(loss_sted.detach().item()))

        ve = _eval_val()
        row = {"epoch": ep, "tr_kl": float(np.mean(tr_kls)), "tr_anch": float(np.mean(tr_anchs)), "tr_sted": float(np.mean(tr_steds)), **ve, "sec": time.perf_counter() - t_ep}
        history.append(row)
        star = ""
        if ve["val_kl"] < best_val_kl:
            best_val_kl = ve["val_kl"]
            best_ep = ep
            save_checkpoint(out_dir / "best.pt", net.model, net.config, state={"epoch": ep, "val": ve})
            star = " *"
        print(
            f"[MergedCQ:{args.name}] ep {ep}/{args.epochs} | tr_kl={row['tr_kl']:.4f} tr_anch={row['tr_anch']:.5f} "
            f"| val_kl={ve['val_kl']:.4f} anch={ve['val_anch']:.5f} agree={ve['val_agree']:.1%} "
            f"flip_acc={ve['val_flip_acc']:.1%} ov_acc={ve['val_ov_acc']:.1%} | {row['sec']:.1f}s{star}",
            flush=True,
        )

    save_checkpoint(out_dir / "last.pt", net.model, net.config, state={"epochs": args.epochs, "val": history[-1]})
    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[MergedCQ:{args.name}] Best ep={best_ep} (val_kl={best_val_kl:.4f}) -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
