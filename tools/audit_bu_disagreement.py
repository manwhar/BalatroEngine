"""Step A Zero-Training Disagreement Audit: Best Policy vs Held-Out Balatro University Macro Decisions.

Evaluates a trained checkpoint on the compiled `OBS=9343` (`9387` full) BU validation split
across clean `Shop` / `Pack` / `BlindSelect` macro steps (`shop_clean=True`), quantifying:
- Per-action-family agreement (`top1`, `top3`, NLL `-log p(a_BU)`, `p(a_BU)`)
- `$25+` interest-hold gap, reroll rate divergence, skip rate & per-tag skip divergence
- `b_black` Ante 1-2 breakdown
- Top-20 highest-NLL macro disagreements and critic `V(s)` distribution on BU runs

Usage:
    python -m tools.audit_bu_disagreement \
      --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
      --out-json tools/bu_disagreement_audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.behavior_clone.dataset import ACTION_FAMILIES, ACTION_TO_FAMILY_ID, build_bc_datasets
from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, DECKS, IDS

MACRO_FAMILIES: tuple[str, ...] = (
    "SELECT_BLIND",
    "SKIP_BLIND",
    "REROLL_BOSS",
    "BUY",
    "BUY_USE",
    "REROLL_SHOP",
    "END_SHOP",
    "REDEEM",
    "OPEN_PACK",
    "PICK_PACK",
    "SKIP_PACK",
    "SELL",
    "USE_CONS",
)
_MACRO_FAM_IDS = np.array([ACTION_FAMILIES.index(f) for f in MACRO_FAMILIES], dtype=np.int64)

_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_TAG_BY_ID = {int(v) + 1: k for k, v in IDS["tag"].items()}


def run_audit(
    *,
    weights: str,
    val_only: bool = True,
    batch_size: int = 1024,
    max_runs: int | None = None,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    out_json: str = "",
) -> dict[str, Any]:
    dev = torch.device(device_str)
    amp = bool(dev.type == "cuda")
    train_ds, val_ds, summary = build_bc_datasets(max_runs=max_runs, pin_memory=(dev.type == "cuda"))
    ds = val_ds if val_only else train_ds

    env = BalatroEnv(reorder_mask=True)
    groups = env.groups
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    sc_off = gmap["scalars"][0]
    bt_off = gmap["blind_tags"][0]
    env.close()

    net = build_policy(groups, dev, weights=weights, len_buckets=4, compile_model=False)
    model = net.model
    model.eval()

    fid_np = ds.family_id.numpy()
    sc_clean_np = ds.shop_clean.numpy()
    is_macro = np.isin(fid_np, _MACRO_FAM_IDS) & sc_clean_np
    macro_idx = np.flatnonzero(is_macro)
    if len(macro_idx) == 0:
        raise RuntimeError("No clean macro samples found in dataset split.")

    n_mac = len(macro_idx)
    bu_actions = ds.action.numpy()[macro_idx]
    antes = ds.ante.numpy()[macro_idx]
    fids = fid_np[macro_idx]
    deck_ids = ds.deck_id.numpy()[macro_idx]

    preds = np.empty(n_mac, dtype=np.int64)
    top3_ok = np.empty(n_mac, dtype=bool)
    nlls = np.empty(n_mac, dtype=np.float32)
    p_tgts = np.empty(n_mac, dtype=np.float32)
    ents = np.empty(n_mac, dtype=np.float32)
    vals = np.empty(n_mac, dtype=np.float32)

    all_masks = ds.mask.numpy()[macro_idx]
    x_cpu = ds.x

    with torch.no_grad():
        for start in range(0, n_mac, batch_size):
            end = min(start + batch_size, n_mac)
            idx_t = torch.from_numpy(macro_idx[start:end]).long()
            xb = x_cpu[idx_t].to(dev, non_blocking=True)
            mb = ds.mask[idx_t].to(dev, non_blocking=True)
            ab = ds.action[idx_t].to(dev, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = model(xb, extra=True)
                logits, v = out[0], out[1]
                ro = out[3][:, 0]
                lp_all, ent = model.action_dist(logits, ro, mb)
            lp_f = lp_all.float()
            tgt_lp = lp_f.gather(1, ab[:, None]).squeeze(1)
            pred = lp_f.argmax(dim=-1)
            k3 = min(3, lp_f.shape[1])
            t3 = (lp_f.topk(k3, dim=-1).indices == ab[:, None]).any(dim=-1)

            preds[start:end] = pred.cpu().numpy()
            top3_ok[start:end] = t3.cpu().numpy()
            nlls[start:end] = (-tgt_lp).clamp(max=30.0).cpu().numpy()
            p_tgts[start:end] = tgt_lp.exp().cpu().numpy()
            ents[start:end] = ent.float().cpu().numpy()
            vals[start:end] = v.float().cpu().numpy()

    x_np = x_cpu.numpy()[macro_idx]
    dollars = x_np[:, sc_off + 12]
    st_shop = x_np[:, sc_off + 3] > 0.5
    st_bs = x_np[:, sc_off + 0] > 0.5
    on_deck = np.rint(x_np[:, sc_off + 26]).astype(np.int32)
    tag_ids = np.where(on_deck == 1, np.rint(x_np[:, bt_off]).astype(np.int32), np.rint(x_np[:, bt_off + 1]).astype(np.int32))

    agree_1 = preds == bu_actions
    fam_stats: dict[str, dict[str, Any]] = {}
    for fam in MACRO_FAMILIES:
        fid = ACTION_FAMILIES.index(fam)
        m = fids == fid
        cnt = int(m.sum())
        if cnt == 0:
            continue
        fam_stats[fam] = {
            "count": cnt,
            "top1_acc": float(agree_1[m].mean()),
            "top3_acc": float(top3_ok[m].mean()),
            "mean_nll": float(nlls[m].mean()),
            "mean_prob": float(p_tgts[m].mean()),
            "mean_ent": float(ents[m].mean()),
        }

    # Behavioral gaps: $25+ discipline, rerolls, BlindSelect skips, Black Deck A1-2
    shop_25 = st_shop & (dollars >= 25.0) & all_masks[:, _END_SHOP_ID]
    bu_end25 = float((bu_actions[shop_25] == _END_SHOP_ID).mean()) if shop_25.any() else float("nan")
    rl_end25 = float((preds[shop_25] == _END_SHOP_ID).mean()) if shop_25.any() else float("nan")

    shop_rr = st_shop & all_masks[:, _REROLL_ID]
    bu_rr = float((bu_actions[shop_rr] == _REROLL_ID).mean()) if shop_rr.any() else float("nan")
    rl_rr = float((preds[shop_rr] == _REROLL_ID).mean()) if shop_rr.any() else float("nan")

    bs_skip_ok = st_bs & all_masks[:, _SKIP_BLIND_ID] & all_masks[:, _SELECT_BLIND_ID]
    bu_skip = float((bu_actions[bs_skip_ok] == _SKIP_BLIND_ID).mean()) if bs_skip_ok.any() else float("nan")
    rl_skip = float((preds[bs_skip_ok] == _SKIP_BLIND_ID).mean()) if bs_skip_ok.any() else float("nan")

    tag_divs: list[dict[str, Any]] = []
    for tid in sorted(set(tag_ids[bs_skip_ok].tolist())):
        if tid <= 0:
            continue
        tm = bs_skip_ok & (tag_ids == tid)
        n_t = int(tm.sum())
        if n_t < 3:
            continue
        b_sr = float((bu_actions[tm] == _SKIP_BLIND_ID).mean())
        r_sr = float((preds[tm] == _SKIP_BLIND_ID).mean())
        tag_divs.append(
            {
                "tag": _TAG_BY_ID.get(tid, f"tag_{tid}"),
                "opps": n_t,
                "bu_skip_rate": b_sr,
                "rl_skip_rate": r_sr,
                "abs_gap": abs(b_sr - r_sr),
            }
        )
    tag_divs.sort(key=lambda d: -d["abs_gap"])

    b_black_id = DECKS.index("b_black")
    bb_early = (deck_ids == b_black_id) & (antes <= 2)
    bb_stats = {
        "count": int(bb_early.sum()),
        "top1_acc": float(agree_1[bb_early].mean()) if bb_early.any() else float("nan"),
        "top3_acc": float(top3_ok[bb_early].mean()) if bb_early.any() else float("nan"),
        "mean_nll": float(nlls[bb_early].mean()) if bb_early.any() else float("nan"),
    }

    pair_counts: Counter[str] = Counter()
    for b_a, r_a in zip(bu_actions[~agree_1].tolist(), preds[~agree_1].tolist()):
        bf = ACTION_FAMILIES[int(ACTION_TO_FAMILY_ID[b_a])]
        rf = ACTION_FAMILIES[int(ACTION_TO_FAMILY_ID[r_a])]
        pair_counts[f"{bf} -> {rf}"] += 1

    # Top-20 highest-NLL divergences
    top_k = np.argsort(-nlls)[:20]
    top_cases = [
        {
            "ante": int(antes[i]),
            "deck": DECKS[int(deck_ids[i])] if 0 <= int(deck_ids[i]) < len(DECKS) else "unk",
            "dollars": float(dollars[i]),
            "bu_action": ACTIONS[int(bu_actions[i])],
            "rl_action": ACTIONS[int(preds[i])],
            "p_bu": float(p_tgts[i]),
            "nll": float(nlls[i]),
            "v_pred": float(vals[i]),
        }
        for i in top_k
    ]

    v_by_ante = {
        str(a): {
            "count": int((antes == a).sum()),
            "v_mean": float(vals[antes == a].mean()),
            "v_p10": float(np.percentile(vals[antes == a], 10)),
            "v_p50": float(np.percentile(vals[antes == a], 50)),
            "v_p90": float(np.percentile(vals[antes == a], 90)),
        }
        for a in range(1, 9)
        if (antes == a).any()
    }

    report: dict[str, Any] = {
        "weights": str(weights),
        "split": "val" if val_only else "train",
        "vods_in_split": summary.val_vods if val_only else summary.train_vods,
        "clean_macro_samples": int(n_mac),
        "overall": {
            "top1_acc": float(agree_1.mean()),
            "top3_acc": float(top3_ok.mean()),
            "mean_nll": float(nlls.mean()),
            "mean_target_prob": float(p_tgts.mean()),
            "mean_entropy": float(ents.mean()),
            "v_mean": float(vals.mean()),
        },
        "behavioral_gaps": {
            "shop_25plus_count": int(shop_25.sum()),
            "bu_end_shop_25plus": bu_end25,
            "rl_end_shop_25plus": rl_end25,
            "shop_reroll_count": int(shop_rr.sum()),
            "bu_reroll_rate": bu_rr,
            "rl_reroll_rate": rl_rr,
            "blind_skip_opps": int(bs_skip_ok.sum()),
            "bu_skip_rate": bu_skip,
            "rl_skip_rate": rl_skip,
            "top_tag_divergences": tag_divs[:10],
            "b_black_ante1_2": bb_stats,
        },
        "family_stats": fam_stats,
        "top_family_confusion_pairs": pair_counts.most_common(12),
        "v_by_ante_on_bu": v_by_ante,
        "top_20_divergences": top_cases,
    }

    print(
        f"\n=== STEP A: BU MACRO DISAGREEMENT AUDIT ({report['split']}, {report['vods_in_split']} VODs, {n_mac:,} clean macro steps) ==="
    )
    ov = report["overall"]
    print(
        f"Overall: top1={ov['top1_acc']:.2%} | top3={ov['top3_acc']:.2%} | mean_nll={ov['mean_nll']:.3f} | p_tgt={ov['mean_target_prob']:.3f} | v_mean={ov['v_mean']:.3f}"
    )
    bg = report["behavioral_gaps"]
    print(
        f"Gaps: END_SHOP@$25+: BU={bg['bu_end_shop_25plus']:.1%} vs RL={bg['rl_end_shop_25plus']:.1%} ({bg['shop_25plus_count']}) | "
        f"Reroll: BU={bg['bu_reroll_rate']:.1%} vs RL={bg['rl_reroll_rate']:.1%} | "
        f"Skip: BU={bg['bu_skip_rate']:.2%} vs RL={bg['rl_skip_rate']:.2%} ({bg['blind_skip_opps']}) | "
        f"b_black A1-2 top1={bb_stats['top1_acc']:.1%} (n={bb_stats['count']})"
    )
    print("\nPer-Family Breakdown:")
    for fam, st in fam_stats.items():
        print(
            f"  {fam:<14s} n={st['count']:5d}  top1={st['top1_acc']:6.2%}  top3={st['top3_acc']:6.2%}  nll={st['mean_nll']:.3f}  ent={st['mean_ent']:.2f}"
        )
    print("\nTop Macro Confusion Pairs (BU -> RL):")
    for pair, cnt in report["top_family_confusion_pairs"][:8]:
        print(f"  {pair:<28s}: {cnt:4d}")
    if tag_divs:
        print("\nTop Skip-Tag Divergences:")
        for td in tag_divs[:6]:
            print(f"  {td['tag']:<18s} opps={td['opps']:3d}  BU={td['bu_skip_rate']:5.1%}  RL={td['rl_skip_rate']:5.1%}")

    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved audit JSON: {p}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Step A zero-training BU macro disagreement audit.")
    p.add_argument("--weights", required=True)
    p.add_argument("--all-train", action="store_true", help="Audit train split instead of 50-VOD held-out val split.")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-runs", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="")
    ns = p.parse_args(argv)
    run_audit(
        weights=ns.weights,
        val_only=not ns.all_train,
        batch_size=ns.batch_size,
        max_runs=ns.max_runs,
        device_str=ns.device,
        out_json=ns.out_json,
    )


if __name__ == "__main__":
    main()
