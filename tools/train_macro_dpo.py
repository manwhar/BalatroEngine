"""Offline MacroLoRA DPO on SE-confirmed K=32 CRN override pairs from IBRL Macro-Vine replays.

Trains ONLY State-Gated `MacroLoRA` (`is_macro == True`) adapters, keeping `SelectingHand`
combat, `v_dist`, `critic_folds`, and `aux` 100.000% bitwise identical to the reference checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.models.io import build_policy, save_checkpoint
from training.sim.env import ACTIONS, obs_layout


def _extract_from_replay(
    path: str,
    sc_off: int,
    *,
    min_dq: float = 0.03,
    keep_per_file: int = 8000,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extracts (ov_pairs, keep_rows) from a single replay.pt and frees it immediately."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    n = int(d["size"])
    obs = d["obs"][:n]
    sc_x = obs[:, sc_off : sc_off + 10].numpy()
    is_mac = (sc_x[:, 1] < 0.5) & (sc_x[:, 9] < 0.5)
    ifs = d["is_full_search"][:n].numpy().astype(bool)
    ov = d["overrode"][:n].numpy().astype(bool)
    mask = d["mask"][:n].numpy().astype(bool)
    ca = d["cand_actions"][:n].numpy()
    cq = d["cand_qs"][:n].numpy()
    cp = d["cand_priors"][:n].numpy()
    cv = d["cand_valid"][:n].numpy().astype(bool)
    seeds = d["ep_seed"][:n].numpy()

    ov_idx_cand = np.flatnonzero(ifs & is_mac & ov)
    o_obs, o_mask, o_win, o_lose, o_dq, o_seed = [], [], [], [], [], []
    for i in ov_idx_cand:
        v = cv[i]
        if int(v.sum()) < 2:
            continue
        acts_i = ca[i, v]
        qs_i = cq[i, v]
        ps_i = cp[i, v]
        b_pos = int(np.argmax(qs_i))
        g_pos = int(np.argmax(ps_i))
        a_win = int(acts_i[b_pos])
        a_lose = int(acts_i[g_pos])
        dq = float(qs_i[b_pos] - qs_i[g_pos])
        if a_win == a_lose or dq < min_dq:
            continue
        if not (0 <= a_win < mask.shape[1] and 0 <= a_lose < mask.shape[1]):
            continue
        if not (mask[i, a_win] and mask[i, a_lose]):
            continue
        o_obs.append(obs[i].numpy())
        o_mask.append(mask[i])
        o_win.append(a_win)
        o_lose.append(a_lose)
        o_dq.append(dq)
        o_seed.append(int(seeds[i]))

    keep_cand = np.flatnonzero(ifs & is_mac & (~ov))
    if len(keep_cand) > keep_per_file:
        keep_cand = rng.choice(keep_cand, size=keep_per_file, replace=False)
    k_obs = obs[torch.from_numpy(keep_cand)].numpy() if len(keep_cand) else np.zeros((0, obs.shape[1]), dtype=np.float32)
    k_mask = mask[keep_cand] if len(keep_cand) else np.zeros((0, mask.shape[1]), dtype=bool)
    k_seed = seeds[keep_cand] if len(keep_cand) else np.zeros((0,), dtype=np.int64)

    cmb_cand = np.flatnonzero(~is_mac)
    cmb_pick = rng.choice(cmb_cand, size=min(256, len(cmb_cand)), replace=False)
    c_obs = obs[torch.from_numpy(cmb_pick)].numpy()
    c_mask = mask[cmb_pick]

    print(
        f"[Extract] {Path(path).parent.name}: size={n:,} ifs&mac={int((ifs & is_mac).sum()):,} "
        f"ov_pairs={len(o_win)} keep={len(k_obs)}",
        flush=True,
    )
    del d, obs
    ov_dict = {
        "obs": np.stack(o_obs, axis=0) if o_obs else np.zeros((0, 1), dtype=np.float32),
        "mask": np.stack(o_mask, axis=0) if o_mask else np.zeros((0, 1), dtype=bool),
        "a_win": np.asarray(o_win, dtype=np.int64),
        "a_lose": np.asarray(o_lose, dtype=np.int64),
        "dq": np.asarray(o_dq, dtype=np.float32),
        "seed": np.asarray(o_seed, dtype=np.int64),
    }
    keep_dict = {"obs": k_obs, "mask": k_mask, "seed": k_seed, "cmb_obs": c_obs, "cmb_mask": c_mask}
    return ov_dict, keep_dict


def _concat_dicts(items: list[dict[str, np.ndarray]], keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([x[k] for x in items if x[k].shape[0] > 0], axis=0) for k in keys}


def _compute_ref_logprobs(model, obs_np: np.ndarray, mask_np: np.ndarray, device: torch.device, bs: int = 512) -> torch.Tensor:
    out_lps = []
    with torch.no_grad():
        for s0 in range(0, len(obs_np), bs):
            xb = torch.from_numpy(obs_np[s0 : s0 + bs]).to(device)
            mb = torch.from_numpy(mask_np[s0 : s0 + bs]).to(device)
            with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _, _, glob_h, _, _ = model(xb, extra=True)
            # Exact fp32 log-softmax for numerical stability (even at -65 logits!)
            lp, _ = model.action_dist(logits.float(), glob_h[:, 0].float(), mb)
            out_lps.append(lp.float().cpu())
    return torch.cat(out_lps, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--replays", required=True, help="Comma-separated replay.pt paths.")
    ap.add_argument("--name", default="dpo_ibrl_macrolora_v1")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--min-dq", type=float, default=0.03)
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--keep-kl-coef", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()

    ref_net = build_policy(groups, device, weights=args.weights, len_buckets=4, compile_model=False)
    ref_model = ref_net.model.eval()
    ref_model.requires_grad_(False)
    sc_off = ref_model.g["scalars"][0]

    replay_paths = [p.strip() for p in args.replays.split(",") if p.strip()]
    ov_list, kp_list = [], []
    for rp in replay_paths:
        ov_d, kp_d = _extract_from_replay(rp, sc_off, min_dq=args.min_dq, keep_per_file=8000, rng=rng)
        ov_list.append(ov_d)
        kp_list.append(kp_d)

    ov_all = _concat_dicts(ov_list, ("obs", "mask", "a_win", "a_lose", "dq", "seed"))
    kp_all = _concat_dicts(kp_list, ("obs", "mask", "seed"))
    cmb_obs = kp_list[0]["cmb_obs"]
    cmb_mask = kp_list[0]["cmb_mask"]
    n_ov = len(ov_all["a_win"])
    n_kp = len(kp_all["obs"])
    skip_id = ACTIONS.index("SKIP_BLIND")
    is_skip_ov = (ov_all["a_win"] == skip_id)
    print(
        f"[DPO] Combined: ov_pairs={n_ov:,} (SKIP_BLIND={int(is_skip_ov.sum())}, shop/pack={int((~is_skip_ov).sum())}) "
        f"| keep_rows={n_kp:,} | mean_dq={float(ov_all['dq'].mean()):.4f}",
        flush=True,
    )

    # Split 80/20 by unique ep_seed hash so train/val games never overlap
    ov_is_val = (np.abs(ov_all["seed"]) % 5 == 0)
    kp_is_val = (np.abs(kp_all["seed"]) % 5 == 0)
    tr_ov = np.flatnonzero(~ov_is_val)
    va_ov = np.flatnonzero(ov_is_val)
    tr_kp = np.flatnonzero(~kp_is_val)
    va_kp = np.flatnonzero(kp_is_val)
    print(f"[DPO] Split: train_ov={len(tr_ov)} val_ov={len(va_ov)} | train_kp={len(tr_kp)} val_kp={len(va_kp)}", flush=True)

    # Precompute exact reference log-probs on GPU
    t0 = time.perf_counter()
    ov_ref_lp = _compute_ref_logprobs(ref_model, ov_all["obs"], ov_all["mask"], device)
    kp_ref_lp = _compute_ref_logprobs(ref_model, kp_all["obs"], kp_all["mask"], device)
    with torch.no_grad():
        c_xb = torch.from_numpy(cmb_obs).to(device)
        c_mb = torch.from_numpy(cmb_mask).to(device)
        ref_c_logits, ref_c_v, _, _, _, _ = ref_model(c_xb, extra=True)
        ref_c_logits = ref_c_logits.detach().float().clone()
        ref_c_v = ref_c_v.detach().float().clone()
    del ref_model, ref_net
    torch.cuda.empty_cache()
    print(f"[DPO] Reference log-probs computed in {time.perf_counter() - t0:.1f}s", flush=True)

    # Build trainable MacroLoRA policy from exact same weights
    net = build_policy(
        groups,
        device,
        weights=args.weights,
        macro_lora_rank=args.lora_rank,
        len_buckets=4,
        compile_model=False,
    )
    model = net.model
    trainable = []
    n_params = 0
    for pname, param in model.named_parameters():
        keep_g = ("_lora." in pname) or ("lora_" in pname)
        param.requires_grad_(keep_g)
        if keep_g:
            trainable.append(param)
            n_params += int(param.numel())
    print(f"[DPO] MacroLoRA rank={args.lora_rank} trainable={n_params:,} params (combat/critic 100% frozen)", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)

    def eval_split(ov_idx: np.ndarray, kp_idx: np.ndarray) -> dict[str, float]:
        model.eval()
        margins, raw_wins, is_skips = [], [], []
        with torch.no_grad():
            for s0 in range(0, len(ov_idx), 256):
                ii = ov_idx[s0 : s0 + 256]
                xb = torch.from_numpy(ov_all["obs"][ii]).to(device)
                mb = torch.from_numpy(ov_all["mask"][ii]).to(device)
                aw = torch.from_numpy(ov_all["a_win"][ii]).to(device)
                al = torch.from_numpy(ov_all["a_lose"][ii]).to(device)
                rlp = ov_ref_lp[torch.from_numpy(ii)].to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                    lg, _, _, gh, _, _ = model(xb, extra=True)
                lp, _ = model.action_dist(lg.float(), gh[:, 0].float(), mb)
                lp_w = lp.gather(1, aw[:, None]).squeeze(1)
                lp_l = lp.gather(1, al[:, None]).squeeze(1)
                rp_w = rlp.gather(1, aw[:, None]).squeeze(1)
                rp_l = rlp.gather(1, al[:, None]).squeeze(1)
                margins.append(((lp_w - rp_w) - (lp_l - rp_l)).cpu())
                raw_wins.append((lp_w > lp_l).float().cpu())
                is_skips.append((aw == skip_id).cpu())
            m_t = torch.cat(margins)
            rw_t = torch.cat(raw_wins)
            sk_t = torch.cat(is_skips)
            kls, ags = [], []
            for s0 in range(0, len(kp_idx), 512):
                ii = kp_idx[s0 : s0 + 512]
                xb = torch.from_numpy(kp_all["obs"][ii]).to(device)
                mb = torch.from_numpy(kp_all["mask"][ii]).to(device)
                rlp = kp_ref_lp[torch.from_numpy(ii)].to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                    lg, _, _, gh, _, _ = model(xb, extra=True)
                lp, _ = model.action_dist(lg.float(), gh[:, 0].float(), mb)
                rp = torch.where(mb, rlp.exp(), torch.zeros_like(rlp))
                kl = torch.where(mb & (rp > 1e-12), rp * (rlp.clamp(min=-30.0) - lp.clamp(min=-30.0)), torch.zeros_like(rp)).sum(1)
                kls.append(kl.cpu())
                ags.append((rlp.argmax(1) == lp.argmax(1)).float().cpu())
        return {
            "dpo_acc": float((m_t > 0.0).float().mean().item()),
            "dpo_margin": float(m_t.mean().item()),
            "raw_flip_acc": float(rw_t.mean().item()),
            "skip_flip_acc": float(rw_t[sk_t].mean().item()) if bool(sk_t.any()) else 0.0,
            "shop_flip_acc": float(rw_t[~sk_t].mean().item()) if bool((~sk_t).any()) else 0.0,
            "keep_kl": float(torch.cat(kls).mean().item()),
            "keep_agree": float(torch.cat(ags).mean().item()),
        }

    base_ev = eval_split(va_ov, va_kp)
    print(f"[DPO] ep 00 | val {base_ev}", flush=True)

    out_dir = Path("training/weights") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1e9
    hist = [{"epoch": 0, **base_ev}]

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_ov)
        ep_losses, ep_kls, ep_dpos = [], [], []
        for s0 in range(0, len(perm), args.batch_size):
            ii = perm[s0 : s0 + args.batch_size]
            ki = rng.choice(tr_kp, size=min(len(tr_kp), max(len(ii), args.batch_size)), replace=False)

            xb = torch.from_numpy(ov_all["obs"][ii]).to(device)
            mb = torch.from_numpy(ov_all["mask"][ii]).to(device)
            aw = torch.from_numpy(ov_all["a_win"][ii]).to(device)
            al = torch.from_numpy(ov_all["a_lose"][ii]).to(device)
            dq = torch.from_numpy(ov_all["dq"][ii]).to(device)
            rlp = ov_ref_lp[torch.from_numpy(ii)].to(device)

            kxb = torch.from_numpy(kp_all["obs"][ki]).to(device)
            kmb = torch.from_numpy(kp_all["mask"][ki]).to(device)
            krlp = kp_ref_lp[torch.from_numpy(ki)].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                lg, _, _, gh, _, _ = model(xb, extra=True)
            lp, _ = model.action_dist(lg.float(), gh[:, 0].float(), mb)
            lp_w = lp.gather(1, aw[:, None]).squeeze(1)
            lp_l = lp.gather(1, al[:, None]).squeeze(1)
            rp_w = rlp.gather(1, aw[:, None]).squeeze(1)
            rp_l = rlp.gather(1, al[:, None]).squeeze(1)
            margin = (lp_w - rp_w) - (lp_l - rp_l)
            w_pair = torch.clamp(dq / 0.05, 0.5, 3.0)
            loss_dpo = (-F.logsigmoid(args.beta * margin) * w_pair).sum() / w_pair.sum().clamp(min=1e-6)

            with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                klg, _, _, kgh, _, _ = model(kxb, extra=True)
            klp, _ = model.action_dist(klg.float(), kgh[:, 0].float(), kmb)
            krp = torch.where(kmb, krlp.exp(), torch.zeros_like(krlp))
            kl_vec = torch.where(kmb & (krp > 1e-12), krp * (krlp.clamp(min=-30.0) - klp.clamp(min=-30.0)), torch.zeros_like(krp)).sum(1)
            loss_kl = kl_vec.mean()

            loss = loss_dpo + args.keep_kl_coef * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            opt.step()

            ep_losses.append(float(loss.item()))
            ep_dpos.append(float(loss_dpo.item()))
            ep_kls.append(float(loss_kl.item()))
        sched.step()

        ev = eval_split(va_ov, va_kp)
        # Prefer high val_dpo_acc with keep_kl well-bounded
        score = ev["dpo_acc"] + 0.25 * ev["raw_flip_acc"] - 5.0 * max(0.0, ev["keep_kl"] - 0.02)
        print(
            f"[DPO] ep {ep:02d}/{args.epochs} | loss={np.mean(ep_losses):.4f} dpo={np.mean(ep_dpos):.4f} "
            f"val_dpo={ev['dpo_acc']:.3f} margin={ev['dpo_margin']:+.3f} "
            f"flip={ev['raw_flip_acc']:.3f} (skip={ev['skip_flip_acc']:.3f} shop={ev['shop_flip_acc']:.3f}) "
            f"keep_kl={ev['keep_kl']:.5f} agree={ev['keep_agree']:.3f}",
            flush=True,
        )
        hist.append({"epoch": ep, **ev})
        if score >= best_score:
            best_score = score
            save_checkpoint(
                out_dir / "best.pt",
                model,
                net.config,
                state={"epoch": ep, "val": ev, "args": vars(args)},
                extra={"pwin_mode": True},
            )

    save_checkpoint(
        out_dir / "last.pt",
        model,
        net.config,
        state={"epoch": args.epochs, "val": hist[-1], "args": vars(args)},
        extra={"pwin_mode": True},
    )

    # Verify strict bitwise combat & critic invariance
    model.eval()
    with torch.no_grad():
        c_lg, c_v, _, _, _, _ = model(c_xb, extra=True)
        max_lg_diff = float((c_lg.float() - ref_c_logits).abs().max().item())
        max_v_diff = float((c_v.float() - ref_c_v).abs().max().item())
    print(f"[DPO] COMBAT INVARIANCE CHECK: max|d_logits|={max_lg_diff:.2e} max|d_V|={max_v_diff:.2e}", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"history": hist, "combat_max_lg_diff": max_lg_diff, "combat_max_v_diff": max_v_diff}, indent=2))


if __name__ == "__main__":
    main()
