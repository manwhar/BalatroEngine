"""Fast (~30s) before-vs-after probe for mechanic-exposure wake-up gates.

Evaluates a checkpoint on deterministic subsets of `training/weights/mechanic_start_pool`:
1. `SELECTING_HAND` states with `j_dna`, `j_trading`, `j_sixth_sense`, `j_square`, `j_obelisk`,
   `j_wee`, `j_hit_the_road`: mean/median `P(TRIGGER_JOKER)`, `jmove_gate(ro)`, and 1-step greedy
   activation rate.
2. `SHOP` states with `j_red_card` (opens first affordable booster pack -> checks `SKIP_PACK` prob
   and greedy skip choice).
3. `SELECTING_HAND` active Boss Blind states with non-eternal `j_luchador` (checks `SELL_JOKER`
   prob and greedy sell choice).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.sim.env import ACTIONS, BalatroEnv, IDS, obs_layout

DEFAULT_POOL_JSONL = Path("training/weights/mechanic_start_pool/pool_states.jsonl")
JF_JOKERS: tuple[str, ...] = (
    "j_dna",
    "j_trading",
    "j_sixth_sense",
    "j_faceless",
    "j_hit_the_road",
    "j_superposition",
    "j_obelisk",
)
JOKER_FRONT_IDS = [ACTIONS.index(f"JOKER_FRONT_{i}") for i in range(16)]
SKIP_PACK_ID = ACTIONS.index("SKIP_PACK")
OPEN_IDS = [ACTIONS.index(f"OPEN_{i}") for i in range(4)]
SELL_JOKER_IDS = [ACTIONS.index(f"SELL_JOKER_{i}") for i in range(20)]


def _flat_obs(obs_dict: dict[str, np.ndarray], groups) -> np.ndarray:
    return np.concatenate([obs_dict[g[0]].ravel() for g in groups] + [obs_dict["selection"].ravel()]).astype(
        np.float32
    )


def _joker_keys(st: dict[str, Any]) -> list[str]:
    return [str(j.get("center") or j.get("key") or j.get("kind") or "") for j in (st.get("jokers") or [])]


def probe_checkpoint(
    weights: str | Path,
    pool_jsonl: Path = DEFAULT_POOL_JSONL,
    *,
    max_per_joker: int = 40,
    max_red_card: int = 60,
    max_luchador: int = 40,
    device_str: str = "cuda",
) -> dict[str, Any]:
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=weights, compile_model=False)
    model = net.model.eval()
    use_jf = bool(getattr(model, "joker_filters", False))
    use_jfd = bool(getattr(model, "joker_filter_direct", False))
    env = BalatroEnv(reorder_mask=True, joker_filters=use_jf, obs_hide_face_down=True, disable_softlocks=True)

    # Deduplicate pool rows deterministically so upsampled rows aren't double-counted.
    seen_keys: set[tuple[Any, Any]] = set()
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    with pool_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rk = (row.get("run_id"), row.get("step_idx"))
            if rk in seen_keys:
                continue
            seen_keys.add(rk)
            rows.append((row, json.loads(row["state_json"])))

    jf_stats: dict[str, dict[str, Any]] = {
        jk: {"n": 0, "gate": [], "p_jf": [], "greedy_jf": 0, "sample_jf": 0, "n_sample_trials": 0}
        for jk in JF_JOKERS
    }
    rc_stats: dict[str, Any] = {"n": 0, "p_skip": [], "greedy_skip": 0, "sample_skip": 0}
    luch_stats: dict[str, Any] = {"n": 0, "p_sell": [], "greedy_sell": 0}

    rng = np.random.default_rng(123)
    rc_skip_gate_on = getattr(model, "rc_skip_gate", None) is not None
    luch_sell_gate_on = getattr(model, "luch_sell_gate", None) is not None

    with torch.no_grad():
        for row, st in rows:
            jks = _joker_keys(st)
            jk_set = set(jks)
            loc = row.get("location")

            if loc == "SELECTING_HAND":
                need_jks = [jk for jk in JF_JOKERS if jk in jk_set and jf_stats[jk]["n"] < max_per_joker]
                if need_jks:
                    try:
                        obs, info = env.load_state_json(row["state_json"])
                    except ValueError:
                        continue
                    msk_np = np.asarray(info["action_mask"], dtype=bool)
                    if not msk_np.any():
                        continue
                    x = torch.from_numpy(_flat_obs(obs, groups)).unsqueeze(0).to(dev)
                    mask = torch.from_numpy(msk_np).unsqueeze(0).to(dev)
                    if bool((mask & model.jfront_mask).any().item()):
                        out = model(x, extra=True)
                        ro = out[3][:, 0]
                        lp, _ = model.action_dist(out[0], ro, mask)
                        greedy_a = int(lp[0].argmax().item())
                        g_shared = float(model.jmove_gate(ro).item())
                        for jk in need_jks:
                            # Probe the exact slot(s) holding `jk` so co-occurring jokers never blur stats.
                            jk_aids = [
                                JOKER_FRONT_IDS[j_i]
                                for j_i, j_key in enumerate(jks)
                                if j_key == jk and j_i < len(JOKER_FRONT_IDS) and msk_np[JOKER_FRONT_IDS[j_i]]
                            ]
                            if not jk_aids:
                                continue
                            aid0 = jk_aids[0]
                            p_jf_k = float(sum(lp[0, aid].exp().item() for aid in jk_aids))
                            g_val = float(out[0][0, aid0].item()) if use_jfd else g_shared
                            is_greedy_jf = greedy_a in jk_aids
                            n_s = int(rng.binomial(10, min(1.0, max(0.0, p_jf_k))))
                            s = jf_stats[jk]
                            s["n"] += 1
                            s["gate"].append(g_val)
                            s["p_jf"].append(p_jf_k)
                            s["greedy_jf"] += int(is_greedy_jf)
                            s["sample_jf"] += n_s
                            s["n_sample_trials"] += 10

                # Luchador active-boss probe: check live SELL_JOKER probability when facing Boss Blind
                if "j_luchador" in jk_set and luch_stats["n"] < max_luchador:
                    luch_idxs = [
                        i
                        for i, jd in enumerate(st.get("jokers") or [])
                        if str(jd.get("center") or jd.get("key") or jd.get("kind") or "") == "j_luchador"
                        and not bool(jd.get("eternal", False))
                        and not bool(jd.get("debuff", False))
                    ]
                    if luch_idxs and str((st.get("blind") or {}).get("name", "")).lower() not in ("", "small blind", "big blind"):
                        try:
                            obs, info = env.load_state_json(row["state_json"])
                        except ValueError:
                            continue
                        msk_np = np.asarray(info["action_mask"], dtype=bool)
                        sell_id = SELL_JOKER_IDS[luch_idxs[0]]
                        if msk_np[sell_id]:
                            x = torch.from_numpy(_flat_obs(obs, groups)).unsqueeze(0).to(dev)
                            mask = torch.from_numpy(msk_np).unsqueeze(0).to(dev)
                            out = model(x, extra=True)
                            lp, _ = model.action_dist(out[0], out[3][:, 0], mask)
                            p_sell = float(lp[0, sell_id].exp().item())
                            greedy_a = int(lp[0].argmax().item())
                            luch_stats["n"] += 1
                            luch_stats["p_sell"].append(p_sell)
                            luch_stats["greedy_sell"] += int(greedy_a == sell_id)

            elif loc == "SHOP" and "j_red_card" in jk_set and rc_stats["n"] < max_red_card:
                try:
                    obs, info = env.load_state_json(row["state_json"])
                except ValueError:
                    continue
                msk_np = np.asarray(info["action_mask"], dtype=bool)
                for oid in OPEN_IDS:
                    if msk_np[oid]:
                        obs2, _, _, _, info2 = env.step(oid)
                        msk2 = np.asarray(info2["action_mask"], dtype=bool)
                        if msk2[SKIP_PACK_ID]:
                            x = torch.from_numpy(_flat_obs(obs2, groups)).unsqueeze(0).to(dev)
                            mask = torch.from_numpy(msk2).unsqueeze(0).to(dev)
                            out = model(x, extra=True)
                            lp, _ = model.action_dist(out[0], out[3][:, 0], mask)
                            p_sk = float(lp[0, SKIP_PACK_ID].exp().item())
                            greedy_a = int(lp[0].argmax().item())
                            rc_stats["n"] += 1
                            rc_stats["p_skip"].append(p_sk)
                            rc_stats["greedy_skip"] += int(greedy_a == SKIP_PACK_ID)
                            rc_stats["sample_skip"] += int(rng.random() < p_sk)
                        break

    jf_summary: dict[str, Any] = {}
    all_p_jf: list[float] = []
    all_gate: list[float] = []
    jf_bias_mod = getattr(model, "jf_joker_bias", None)
    for jk, s in jf_stats.items():
        cid = int(IDS["center"][jk]) + 1 if jk in IDS["center"] else 0
        jfb = float(jf_bias_mod.weight[cid, 0].item()) if (jf_bias_mod is not None and cid > 0) else 0.0
        if s["n"] == 0:
            jf_summary[jk] = {"n": 0, "gate_mean": 0.0, "jf_bias": jfb, "p_jf_mean": 0.0, "p_jf_median": 0.0, "greedy_rate": 0.0, "sample_rate": 0.0}
            continue
        all_p_jf.extend(s["p_jf"])
        all_gate.extend(s["gate"])
        jf_summary[jk] = {
            "n": s["n"],
            "gate_mean": float(np.mean(s["gate"])),
            "jf_bias": jfb,
            "p_jf_mean": float(np.mean(s["p_jf"])),
            "p_jf_median": float(np.median(s["p_jf"])),
            "greedy_rate": s["greedy_jf"] / float(s["n"]),
            "sample_rate": s["sample_jf"] / float(max(1, s["n_sample_trials"])),
        }

    return {
        "weights": str(weights),
        "joker_filters": use_jf,
        "joker_filter_direct": use_jfd,
        "rc_skip_gate": rc_skip_gate_on,
        "luch_sell_gate": luch_sell_gate_on,
        "overall_jf": {
            "n_obs": len(all_p_jf),
            "gate_mean": float(np.mean(all_gate)) if all_gate else 0.0,
            "p_jf_mean": float(np.mean(all_p_jf)) if all_p_jf else 0.0,
            "p_jf_median": float(np.median(all_p_jf)) if all_p_jf else 0.0,
        },
        "joker_filters_by_joker": jf_summary,
        "red_card_skip_pack": {
            "n": rc_stats["n"],
            "p_skip_mean": float(np.mean(rc_stats["p_skip"])) if rc_stats["p_skip"] else 0.0,
            "p_skip_median": float(np.median(rc_stats["p_skip"])) if rc_stats["p_skip"] else 0.0,
            "p_skip_max": float(np.max(rc_stats["p_skip"])) if rc_stats["p_skip"] else 0.0,
            "greedy_rate": rc_stats["greedy_skip"] / float(max(1, rc_stats["n"])),
            "sample_rate": rc_stats["sample_skip"] / float(max(1, rc_stats["n"])),
        },
        "luchador_boss_sell": {
            "n": luch_stats["n"],
            "p_sell_mean": float(np.mean(luch_stats["p_sell"])) if luch_stats["p_sell"] else 0.0,
            "p_sell_median": float(np.median(luch_stats["p_sell"])) if luch_stats["p_sell"] else 0.0,
            "greedy_rate": luch_stats["greedy_sell"] / float(max(1, luch_stats["n"])),
        },
    }


def _print_summary(res: dict[str, Any]) -> None:
    oj = res["overall_jf"]
    gate_lbl = "logit" if res.get("joker_filter_direct") else "gate"
    print(f"\n[Probe] {res['weights']} | jf={res['joker_filters']} direct={res.get('joker_filter_direct', False)} rc_skip_gate={res['rc_skip_gate']} luch_sell_gate={res.get('luch_sell_gate', False)}")
    print(f"  Overall TRIGGER_JOKER (n={oj['n_obs']}): {gate_lbl}={oj['gate_mean']:.3f}  p_mean={oj['p_jf_mean']:.5f}  p_med={oj['p_jf_median']:.5f}")
    for jk, s in res["joker_filters_by_joker"].items():
        print(
            f"    {jk:<16s} n={s['n']:>2d} | {gate_lbl}={s['gate_mean']:>6.2f} jfb={s.get('jf_bias', 0.0):>+5.2f} | "
            f"p_mean={s['p_jf_mean']:.5f} p_med={s['p_jf_median']:.5f} | "
            f"greedy={s['greedy_rate']*100:5.1f}% samp={s['sample_rate']*100:5.1f}%"
        )
    rc = res["red_card_skip_pack"]
    print(
        f"  RedCard SKIP_PACK (n={rc['n']}): p_mean={rc['p_skip_mean']:.5f} p_med={rc['p_skip_median']:.5f} "
        f"max={rc['p_skip_max']:.5f} | greedy={rc['greedy_rate']*100:5.1f}% samp={rc['sample_rate']*100:5.1f}%"
    )
    lc = res["luchador_boss_sell"]
    print(
        f"  Luchador BOSS_SELL (n={lc['n']}): p_mean={lc['p_sell_mean']:.5f} p_med={lc['p_sell_median']:.5f} "
        f"| greedy={lc['greedy_rate']*100:5.1f}%"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Probe mechanic wake-up probabilities and greedy triggers.")
    p.add_argument("--weights", required=True)
    p.add_argument("--pool-jsonl", type=Path, default=DEFAULT_POOL_JSONL)
    p.add_argument("--max-per-joker", type=int, default=40)
    p.add_argument("--max-red-card", type=int, default=60)
    p.add_argument("--max-luchador", type=int, default=40)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    ns = p.parse_args()
    res = probe_checkpoint(
        ns.weights,
        ns.pool_jsonl,
        max_per_joker=ns.max_per_joker,
        max_red_card=ns.max_red_card,
        max_luchador=ns.max_luchador,
        device_str=ns.device,
    )
    _print_summary(res)
    if ns.out_json is not None:
        ns.out_json.parent.mkdir(parents=True, exist_ok=True)
        ns.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved: {ns.out_json}")


if __name__ == "__main__":
    main()
