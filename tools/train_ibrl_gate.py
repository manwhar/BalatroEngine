"""Train a lightweight binary ΔQ(s, a_RL, a_BU) gate on all K=32 CRN evaluations in IBRL replays.

Tests whether a pure neural gate (0 rollouts at test time, 0% combat drift) can predict
when `bc_bu_macro_v2`'s top-1 macro action beats `v4_econ`'s top-1 by >= +0.02 in K=32 CRN Q.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.models.io import build_policy
from training.sim.env import ACTIONS, obs_layout


class IBRLDeltaQGate(nn.Module):
    def __init__(self, d_ro: int, n_actions: int, d_hidden: int = 256, d_act: int = 32):
        super().__init__()
        self.act_emb = nn.Embedding(n_actions, d_act)
        # Inputs: ro (d_ro) + emb(a_rl) + emb(a_bu) + 8 scalar features
        # [lp_rl(a_rl), lp_rl(a_bu), lp_bu(a_rl), lp_bu(a_bu), p_rl(a_rl), p_bu(a_bu), ent_rl, v_rl]
        self.net = nn.Sequential(
            nn.LayerNorm(d_ro + 2 * d_act + 8),
            nn.Linear(d_ro + 2 * d_act + 8, d_hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(d_hidden // 2, 2),  # [pred_dq, win_logit]
        )

    def forward(self, ro: torch.Tensor, a_rl: torch.Tensor, a_bu: torch.Tensor, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([ro, self.act_emb(a_rl), self.act_emb(a_bu), feats], dim=-1)
        out = self.net(x)
        return out[:, 0], out[:, 1]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _extract_bu_vs_rl_rows(
    replay_paths: list[str],
    m_rl,
    m_bu,
    device: torch.device,
) -> dict[str, np.ndarray]:
    sc_off = m_rl.g["scalars"][0]
    ro_list, a_rl_list, a_bu_list, feat_list, dq_list, seed_list, is_skip_list = [], [], [], [], [], [], []
    skip_id = ACTIONS.index("SKIP_BLIND")

    for rp in replay_paths:
        d = torch.load(rp, map_location="cpu", weights_only=False)
        n = int(d["size"])
        obs = d["obs"][:n]
        sc_x = obs[:, sc_off : sc_off + 10].numpy()
        is_mac = (sc_x[:, 1] < 0.5) & (sc_x[:, 9] < 0.5)
        ifs = d["is_full_search"][:n].numpy().astype(bool)
        idx = np.flatnonzero(ifs & is_mac)
        mask = d["mask"][:n].numpy().astype(bool)
        ca = d["cand_actions"][:n].numpy()
        cq = d["cand_qs"][:n].numpy()
        cv = d["cand_valid"][:n].numpy().astype(bool)
        seeds = d["ep_seed"][:n].numpy()

        matched = 0
        with torch.no_grad():
            for s0 in range(0, len(idx), 512):
                ii = idx[s0 : s0 + 512]
                xb = obs[torch.from_numpy(ii)].to(device)
                mb = torch.from_numpy(mask[ii]).to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=(device.type == "cuda")):
                    l_rl, v_rl, _, g_rl, _, _ = m_rl(xb, extra=True)
                    l_bu, _, _, g_bu, _, _ = m_bu(xb, extra=True)
                lp_rl, ent_rl = m_rl.action_dist(l_rl.float(), g_rl[:, 0].float(), mb)
                lp_bu, _ = m_bu.action_dist(l_bu.float(), g_bu[:, 0].float(), mb)
                p_rl = torch.where(mb, lp_rl.exp(), torch.zeros_like(lp_rl))
                p_bu = torch.where(mb, lp_bu.exp(), torch.zeros_like(lp_bu))

                a_rl_np = lp_rl.argmax(1).cpu().numpy()
                a_bu_np = lp_bu.argmax(1).cpu().numpy()
                lp_rl_np = lp_rl.cpu().numpy()
                lp_bu_np = lp_bu.cpu().numpy()
                p_rl_np = p_rl.cpu().numpy()
                p_bu_np = p_bu.cpu().numpy()
                ent_np = ent_rl.cpu().numpy()
                v_np = v_rl.float().cpu().numpy()
                ro_np = g_rl[:, 0].float().cpu().numpy()

                for j, orig_i in enumerate(ii):
                    arl = int(a_rl_np[j])
                    abu = int(a_bu_np[j])
                    if arl == abu:
                        continue
                    v = cv[orig_i]
                    acts_i = ca[orig_i, v]
                    qs_i = cq[orig_i, v]
                    m_rl_i = np.flatnonzero(acts_i == arl)
                    m_bu_i = np.flatnonzero(acts_i == abu)
                    if m_rl_i.size == 0 or m_bu_i.size == 0:
                        continue
                    dq = float(qs_i[m_bu_i[0]] - qs_i[m_rl_i[0]])
                    matched += 1
                    ro_list.append(ro_np[j])
                    a_rl_list.append(arl)
                    a_bu_list.append(abu)
                    feat_list.append(
                        [
                            float(np.clip(lp_rl_np[j, arl], -30.0, 0.0)) / 10.0,
                            float(np.clip(lp_rl_np[j, abu], -30.0, 0.0)) / 10.0,
                            float(np.clip(lp_bu_np[j, arl], -30.0, 0.0)) / 10.0,
                            float(np.clip(lp_bu_np[j, abu], -30.0, 0.0)) / 10.0,
                            float(p_rl_np[j, arl]),
                            float(p_bu_np[j, abu]),
                            float(ent_np[j]),
                            float(v_np[j]),
                        ]
                    )
                    dq_list.append(dq)
                    seed_list.append(int(seeds[orig_i]))
                    is_skip_list.append(1 if abu == skip_id else 0)
        print(f"[Gate] {Path(rp).parent.name}: ifs&mac={len(idx):,} matched_(a_RL!=a_BU)={matched:,}", flush=True)
        del d, obs

    return {
        "ro": np.asarray(ro_list, dtype=np.float32),
        "a_rl": np.asarray(a_rl_list, dtype=np.int64),
        "a_bu": np.asarray(a_bu_list, dtype=np.int64),
        "feats": np.asarray(feat_list, dtype=np.float32),
        "dq": np.asarray(dq_list, dtype=np.float32),
        "seed": np.asarray(seed_list, dtype=np.int64),
        "is_skip": np.asarray(is_skip_list, dtype=np.int64),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-weights", default="training/weights/exit_macro_exit_v4_econ/best.pt")
    ap.add_argument("--bu-weights", default="training/weights/bc_bu_macro_v2/best.pt")
    ap.add_argument("--replays", required=True)
    ap.add_argument("--out-pt", default="training/weights/ibrl_delta_q_gate_v1.pt")
    ap.add_argument("--out-json", default="tools/ibrl_delta_q_gate_v1.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    m_rl = build_policy(groups, device, weights=args.rl_weights, len_buckets=4, compile_model=False).model.eval()
    m_bu = build_policy(groups, device, weights=args.bu_weights, len_buckets=4, compile_model=False).model.eval()

    data = _extract_bu_vs_rl_rows([p.strip() for p in args.replays.split(",") if p.strip()], m_rl, m_bu, device)
    del m_rl, m_bu
    torch.cuda.empty_cache()

    n = len(data["dq"])
    dq_all = data["dq"]
    print(
        f"[Gate] Total pairs={n:,} | SKIP_BLIND={int(data['is_skip'].sum())} | "
        f"mean_dq={dq_all.mean():+.4f} | frac(dq>0)={(dq_all>0).mean():.3f} | "
        f"frac(dq>=0.03)={(dq_all>=0.03).mean():.3f} | frac(dq<=-0.03)={(dq_all<=-0.03).mean():.3f}",
        flush=True,
    )
    print(
        f"[Gate] By type: SKIP mean_dq={dq_all[data['is_skip']==1].mean():+.4f} (n={int((data['is_skip']==1).sum())}) | "
        f"SHOP/PACK mean_dq={dq_all[data['is_skip']==0].mean():+.4f} (n={int((data['is_skip']==0).sum())})",
        flush=True,
    )

    is_val = (np.abs(data["seed"]) % 5 == 0)
    tr = np.flatnonzero(~is_val)
    va = np.flatnonzero(is_val)
    print(f"[Gate] Split: train={len(tr):,} val={len(va):,}", flush=True)

    gate = IBRLDeltaQGate(data["ro"].shape[1], len(ACTIONS), d_hidden=256, d_act=32).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=0.05)

    ro_t = torch.from_numpy(data["ro"]).to(device)
    arl_t = torch.from_numpy(data["a_rl"]).to(device)
    abu_t = torch.from_numpy(data["a_bu"]).to(device)
    ft_t = torch.from_numpy(data["feats"]).to(device)
    dq_t = torch.from_numpy(data["dq"]).to(device)
    y_bin_t = (dq_t >= 0.02).float()
    tr_t = torch.from_numpy(tr).to(device)
    va_t = torch.from_numpy(va).to(device)

    best_auc = -1.0
    best_state = None
    best_info = {}
    for ep in range(1, args.epochs + 1):
        gate.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for s0 in range(0, len(perm), 256):
            ii = perm[s0 : s0 + 256]
            opt.zero_grad(set_to_none=True)
            pdq, wlg = gate(ro_t[ii], arl_t[ii], abu_t[ii], ft_t[ii])
            loss = F.smooth_l1_loss(pdq, dq_t[ii], beta=0.05) + 0.25 * F.binary_cross_entropy_with_logits(wlg, y_bin_t[ii])
            loss.backward()
            opt.step()

        gate.eval()
        with torch.no_grad():
            pdq_v, wlg_v = gate(ro_t[va_t], arl_t[va_t], abu_t[va_t], ft_t[va_t])
            p_win = torch.sigmoid(wlg_v).cpu().numpy()
            pdq_np = pdq_v.cpu().numpy()
            dq_v = data["dq"][va]
            y_v = (dq_v >= 0.02).astype(np.float32)
            auc = _roc_auc(y_v, pdq_np)
            auc_bin = _roc_auc(y_v, p_win)
            top10 = pdq_np >= np.percentile(pdq_np, 90)
            top20 = pdq_np >= np.percentile(pdq_np, 80)
            pos_pred = pdq_np >= 0.02
            m10 = float(dq_v[top10].mean())
            m20 = float(dq_v[top20].mean())
            mp = float(dq_v[pos_pred].mean()) if pos_pred.any() else 0.0
            np_ = int(pos_pred.sum())
            sk_v = data["is_skip"][va] == 1
            auc_shop = _roc_auc(y_v[~sk_v], pdq_np[~sk_v]) if (~sk_v).sum() > 20 else 0.5
        if ep in (1, 5, 10, 15, 20, 25, 30) or auc > best_auc:
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
                best_info = {
                    "epoch": ep,
                    "auc_dq": auc,
                    "auc_bin": auc_bin,
                    "auc_shop": auc_shop,
                    "top10_mean_dq": m10,
                    "top20_mean_dq": m20,
                    "pred_ge_002_n": np_,
                    "pred_ge_002_mean_dq": mp,
                    "base_mean_dq": float(dq_v.mean()),
                }
            print(
                f"[Gate] ep {ep:02d} | auc_dq={auc:.3f} (shop={auc_shop:.3f}, bin={auc_bin:.3f}) | "
                f"base={dq_v.mean():+.4f} top20={m20:+.4f} top10={m10:+.4f} pred>=.02(n={np_})={mp:+.4f}",
                flush=True,
            )

    print(f"\n[Gate] BEST: {best_info}", flush=True)
    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "d_ro": int(data["ro"].shape[1]), "n_actions": len(ACTIONS), "best": best_info}, args.out_pt)
    Path(args.out_json).write_text(json.dumps(best_info, indent=2))


if __name__ == "__main__":
    main()
