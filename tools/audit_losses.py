"""Loss Replay Audit across target Gold Stake decks.

Evaluates a checkpoint under greedy policy execution and captures rich failure
snapshots and 12-step terminal traces for every losing run, highlighting:
- Per-deck win rate, loss-Ante distribution, and BlindType (Small/Big/Boss)
- Score-ratio buckets (`chips / blind_target`) distinguishing crushed builds
  from close tactical misses / lethal throws
- Economy (`dollars_at_death`, `max_dollars`, `$25+` exits), joker counts, hand
  levels, shop actions (`buys`, `packs`, `rerolls`, `sells`, `skips`), and Ante 1
  shop-1 empty-exit with cash (`>= $4`, `0` jokers)
- Top lethal Boss blinds and representative 12-step death traces (`b_black`
  Antes 1-2 and `b_nebula`/`b_plasma`/`b_anaglyph` Antes 4-6)

Usage:
    python -m tools.audit_losses \\
      --weights training/weights/vine_vine_stage2_h0_v1/last.pt \\
      --out-json tools/loss_audit_stage2_h0_v1.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroVecEnv, DECKS, IDS, obs_layout

_CENTER = IDS["center"]
_BLIND = IDS["blind"]
_JOKER_KEY_BY_OBS = {int(v) + 1: k for k, v in _CENTER.items() if k.startswith("j_")}
_BLIND_KEY_BY_OBS = {int(v) + 1: k for k, v in _BLIND.items()}

_STATE_NAMES = (
    "BlindSelect",
    "SelectingHand",
    "RoundEval",
    "Shop",
    "TarotPack",
    "PlanetPack",
    "SpectralPack",
    "StandardPack",
    "BuffoonPack",
    "GameOver",
)

_PLAY_ID = ACTION_INDEX["PLAY"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_BUY_START = ACTION_INDEX["BUY_0"]
_BUY_USE_START = ACTION_INDEX["BUY_USE_0"]
_REDEEM_START = ACTION_INDEX["REDEEM_0"]
_OPEN_BOOST_START = ACTION_INDEX["OPEN_0"]
_SELL_JOKER_START = ACTION_INDEX["SELL_JOKER_0"]
_PLAY_ANY_IDS = frozenset({_PLAY_ID} | {ACTION_INDEX[a] for a in ACTIONS if a.startswith("PLAY_")})
_BUY_IDS = frozenset(
    list(range(_BUY_START, _BUY_START + 8))
    + list(range(_BUY_USE_START, _BUY_USE_START + 8))
    + list(range(_REDEEM_START, _REDEEM_START + 4))
)


def _parse_deck_counts(spec: str) -> list[tuple[str, int]]:
    """Parses `deck:count,...` specs into validated `(deck, count)` pairs."""
    pairs: list[tuple[str, int]] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Expected deck:count token, got {tok!r}")
        deck, cnt_s = tok.split(":", 1)
        deck = deck.strip()
        if deck not in DECKS:
            raise ValueError(f"Unknown deck {deck!r}; valid: {DECKS}")
        cnt = int(cnt_s.strip())
        if cnt <= 0:
            continue
        pairs.append((deck, cnt))
    if not pairs:
        raise ValueError("No valid deck quotas supplied.")
    return pairs


def _score_bucket(ratio: float) -> str:
    if ratio < 0.30:
        return "<0.30"
    if ratio < 0.70:
        return "0.30-0.70"
    if ratio < 1.00:
        return "0.70-0.99"
    return ">=1.0"


def _decode_jokers(jokers_mat: np.ndarray) -> list[str]:
    out: list[str] = []
    for row in jokers_mat:
        if row[0] <= 0.5:
            continue
        if row[7] > 0.5:
            out.append("face_down")
            continue
        jid = int(round(float(row[1])))
        out.append(_JOKER_KEY_BY_OBS.get(jid, f"j_{jid}"))
    return out


def _format_step_action(aid: int, picks_row: np.ndarray) -> str:
    aname = ACTIONS[aid]
    if aid in _PLAY_ANY_IDS or aid == _DISCARD_ID:
        k = int(np.sum(picks_row >= 0))
        return f"{aname}({k}c)"
    return aname


def audit_losses(
    weights_path: str,
    *,
    deck_spec: str = "b_black:120,b_nebula:60,b_plasma:60,b_anaglyph:60",
    stake: int = 8,
    seed: int = 300_000,
    threads: int = 16,
    device_str: str = "cuda",
    stochastic: bool = False,
    combat_solver: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Runs greedy evaluation on specified decks and collects detailed loss diagnostics."""
    deck_counts = _parse_deck_counts(deck_spec)
    total_target = sum(c for _, c in deck_counts)
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    groups, _ = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    net = build_policy(groups, dev, weights=weights_path, len_buckets=4)
    net.model.eval()
    amp = dev.type == "cuda"

    # Build proportional slot layout so slow/fast decks complete together.
    n_envs = min(max(len(deck_counts) * 4, 60), max(total_target, 1), 240)
    env_decks: list[str] = []
    for deck, cnt in deck_counts:
        slots_for_deck = max(1, round(n_envs * cnt / total_target))
        env_decks.extend([deck] * slots_for_deck)
    env_decks = env_decks[:n_envs]
    while len(env_decks) < n_envs:
        env_decks.append(deck_counts[len(env_decks) % len(deck_counts)][0])

    deck_slots: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(env_decks):
        deck_slots[d].append(i)
    slot_target = [0] * n_envs
    for deck, cnt in deck_counts:
        slots = deck_slots[deck]
        qb, qr = divmod(cnt, len(slots))
        for rnk, si in enumerate(slots):
            slot_target[si] = qb + (1 if rnk < qr else 0)
    slot_done = [0] * n_envs

    vec = BalatroVecEnv(
        n_envs,
        deck=deck_counts[0][0],
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=seed,
        reward_blind=0.0,
        reward_win=0.0,
        reward_lose=0.0,
        reward_lose_partial=True,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    o, info = vec.reset()

    sc_off = gmap["scalars"][0]
    hl_off, hl_r, hl_c = gmap["hand_levels"]
    jk_off, jk_r, jk_c = gmap["jokers"]
    tc_off = gmap.get("tactical_ctx", (0, 0, 0))[0]

    # Per-slot episode accumulators
    ep_max_dollars = np.zeros(n_envs, dtype=np.float64)
    ep_rerolls = np.zeros(n_envs, dtype=np.int32)
    ep_buys = np.zeros(n_envs, dtype=np.int32)
    ep_packs = np.zeros(n_envs, dtype=np.int32)
    ep_skips = np.zeros(n_envs, dtype=np.int32)
    ep_sells = np.zeros(n_envs, dtype=np.int32)
    ep_shops_ge25 = np.zeros(n_envs, dtype=np.int32)
    ep_shops_lt25 = np.zeros(n_envs, dtype=np.int32)
    ep_round_had_lethal = np.zeros(n_envs, dtype=bool)
    ep_seen_a1_shop_exit = np.zeros(n_envs, dtype=bool)
    ep_a1_shop1_empty_cash = np.zeros(n_envs, dtype=bool)
    ep_traces: list[deque[str]] = [deque(maxlen=12) for _ in range(n_envs)]

    deck_games: Counter[str] = Counter()
    deck_wins: Counter[str] = Counter()
    losses: list[dict[str, Any]] = []

    done_games = 0
    done_wins = 0
    step_i = 0

    pbar = None
    if progress:
        try:
            from tqdm import tqdm

            pbar = tqdm(total=total_target, desc=f"LossAudit (S{stake})", unit="game", dynamic_ncols=True)
        except ImportError:
            pbar = None

    try:
        while done_games < total_target and step_i < 15000:
            step_i += 1
            buf = vec.obs_buffer
            obs_t = torch.cat(
                [torch.from_numpy(buf).to(dev), torch.from_numpy(o["selection"]).to(dev)],
                dim=1,
            )
            a_t, _, _, pk_t, _, _ = net.model.act(
                obs_t,
                torch.from_numpy(info["action_mask"]).to(dev),
                torch.from_numpy(info["sel_spec"]).to(dev).long(),
                torch.from_numpy(info["hand_ctx"]).to(dev),
                info["hand_ctx"],
                amp=amp,
                pick_fn=net.pick_roll,
                greedy=not stochastic,
            )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
            if combat_solver:
                active_u8 = np.fromiter(
                    (1 if slot_done[i] < slot_target[i] else 0 for i in range(n_envs)),
                    dtype=np.uint8,
                    count=n_envs,
                )
                vec.apply_combat_solver(a_np, pk_np, active_u8)

            pre_snap: list[dict[str, Any] | None] = [None] * n_envs
            for i in range(n_envs):
                if slot_done[i] >= slot_target[i]:
                    continue
                row = buf[i]
                sc = row[sc_off : sc_off + 48]
                st_idx = int(np.argmax(sc[:10]))
                ante = int(round(float(sc[10])))
                dollars = float(sc[12])
                if dollars > ep_max_dollars[i]:
                    ep_max_dollars[i] = dollars
                interest_cap = float(sc[24])
                blind_chips = float(sc[16])
                blind_obs_id = int(round(float(sc[17])))
                is_boss = bool(sc[18] > 0.5)
                joker_slots = int(round(float(sc[21])))
                jokers_mat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                jokers_list = _decode_jokers(jokers_mat)
                hl_mat = row[hl_off : hl_off + hl_r * hl_c].reshape(hl_r, hl_c)
                top_hand_lvl = int(round(float(hl_mat[:, 0].max())))

                bname = _BLIND_KEY_BY_OBS.get(blind_obs_id, "")
                if st_idx == 1:
                    blind_type = "Boss" if is_boss else ("Big" if bname == "bl_big" else "Small")
                else:
                    blind_type = _STATE_NAMES[st_idx]
                boss_name = bname if is_boss else ""

                aid = int(a_np[i])
                act_str = _format_step_action(aid, pk_np[i])
                ep_traces[i].append(
                    f"A{ante} {_STATE_NAMES[st_idx]} ${int(round(dollars))} J{len(jokers_list)} -> {act_str}"
                )

                if aid == _REROLL_ID:
                    ep_rerolls[i] += 1
                elif aid in _BUY_IDS:
                    ep_buys[i] += 1
                elif _OPEN_BOOST_START <= aid < _OPEN_BOOST_START + 4:
                    ep_packs[i] += 1
                elif aid == _SKIP_BLIND_ID:
                    ep_skips[i] += 1
                elif _SELL_JOKER_START <= aid < _SELL_JOKER_START + 20:
                    ep_sells[i] += 1

                if st_idx == 3 and aid == _END_SHOP_ID:
                    if ante >= 2:
                        if dollars >= min(25.0, interest_cap):
                            ep_shops_ge25[i] += 1
                        else:
                            ep_shops_lt25[i] += 1
                    if ante == 1 and not ep_seen_a1_shop_exit[i]:
                        ep_seen_a1_shop_exit[i] = True
                        if len(jokers_list) == 0 and dollars >= 4.0:
                            ep_a1_shop1_empty_cash[i] = True

                if st_idx == 1 and tc_off > 0 and row[tc_off] > 0.5:
                    ep_round_had_lethal[i] = True

                pre_snap[i] = {
                    "ante": ante,
                    "blind_type": blind_type,
                    "boss_name": boss_name,
                    "blind_chips": blind_chips,
                    "dollars": dollars,
                    "jokers": jokers_list,
                    "joker_slots": joker_slots,
                    "top_hand_level": top_hand_lvl,
                }

            o, rew, term, trunc, info = vec.step(a_np, pk_np)
            done = term | trunc

            for i in range(n_envs):
                if slot_done[i] >= slot_target[i]:
                    continue
                if int(info["blinds"][i]) > 0:
                    ep_round_had_lethal[i] = False

            newly_done = 0
            for i in np.flatnonzero(done):
                if slot_done[i] < slot_target[i]:
                    d = env_decks[i]
                    won = bool(info["won"][i])
                    deck_games[d] += 1
                    if won:
                        deck_wins[d] += 1
                    else:
                        snap = pre_snap[i] or {}
                        bchips = float(snap.get("blind_chips", 0.0))
                        # With reward_lose_partial=True and all other rewards=0, rew[i] equals exact final chips/blind_chips
                        score_ratio = float(rew[i])
                        if bchips > 0.0 and float(info["score"][i]) > 0.0:
                            score_ratio = float(info["score"][i]) / bchips
                        score_ratio = max(0.0, score_ratio)
                        losses.append(
                            {
                                "deck": d,
                                "ante": int(snap.get("ante", int(info["ante"][i]))),
                                "blind_type": str(snap.get("blind_type", "Unknown")),
                                "boss_name": str(snap.get("boss_name", "")),
                                "blind_chips": bchips,
                                "score_ratio": round(score_ratio, 4),
                                "score_bucket": _score_bucket(score_ratio),
                                "dollars_at_death": round(float(snap.get("dollars", float(info["dollars"][i]))), 1),
                                "max_dollars": round(float(ep_max_dollars[i]), 1),
                                "jokers_at_death": snap.get("jokers", []),
                                "joker_count": len(snap.get("jokers", [])),
                                "joker_slots": int(snap.get("joker_slots", 5)),
                                "top_hand_level": int(snap.get("top_hand_level", 1)),
                                "rerolls": int(ep_rerolls[i]),
                                "buys": int(ep_buys[i]),
                                "packs": int(ep_packs[i]),
                                "skips": int(ep_skips[i]),
                                "sells": int(ep_sells[i]),
                                "shops_exited_ge25": int(ep_shops_ge25[i]),
                                "shops_exited_lt25": int(ep_shops_lt25[i]),
                                "had_lethal_final_round": bool(ep_round_had_lethal[i]),
                                "exited_a1_shop1_empty_with_cash": bool(ep_a1_shop1_empty_cash[i]),
                                "trace": list(ep_traces[i]),
                            }
                        )
                    slot_done[i] += 1
                    done_games += 1
                    done_wins += 1 if won else 0
                    newly_done += 1

                ep_max_dollars[i] = 0.0
                ep_rerolls[i] = 0
                ep_buys[i] = 0
                ep_packs[i] = 0
                ep_skips[i] = 0
                ep_sells[i] = 0
                ep_shops_ge25[i] = 0
                ep_shops_lt25[i] = 0
                ep_round_had_lethal[i] = False
                ep_seen_a1_shop_exit[i] = False
                ep_a1_shop1_empty_cash[i] = False
                ep_traces[i].clear()

            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", losses=len(losses), refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()

    per_deck_summary: dict[str, Any] = {}
    for d, _ in deck_counts:
        g = deck_games[d]
        w = deck_wins[d]
        d_losses = [x for x in losses if x["deck"] == d]
        ante_hist = Counter(x["ante"] for x in d_losses)
        bucket_hist = Counter(x["score_bucket"] for x in d_losses)
        per_deck_summary[d] = {
            "games": g,
            "wins": w,
            "losses": len(d_losses),
            "win_rate": w / max(1, g),
            "mean_loss_ante": float(np.mean([x["ante"] for x in d_losses])) if d_losses else 0.0,
            "loss_ante_hist": dict(sorted(ante_hist.items())),
            "score_bucket_hist": dict(bucket_hist),
        }

    return {
        "weights": weights_path,
        "stake": stake,
        "seed": seed,
        "combat_solver": combat_solver,
        "stochastic": stochastic,
        "total_games": done_games,
        "total_wins": done_wins,
        "total_losses": len(losses),
        "win_rate": done_wins / max(1, done_games),
        "per_deck": per_deck_summary,
        "losses": losses,
    }


def _summarize_subset(rows: list[dict[str, Any]], label: str) -> None:
    if not rows:
        print(f"  [{label}] n=0")
        return
    n = len(rows)
    bhist = Counter(r["score_bucket"] for r in rows)
    blhist = Counter(r["blind_type"] for r in rows)
    mean_d = float(np.mean([r["dollars_at_death"] for r in rows]))
    mean_maxd = float(np.mean([r["max_dollars"] for r in rows]))
    mean_j = float(np.mean([r["joker_count"] for r in rows]))
    mean_jslots = float(np.mean([r["joker_slots"] for r in rows]))
    mean_hl = float(np.mean([r["top_hand_level"] for r in rows]))
    mean_buys = float(np.mean([r["buys"] for r in rows]))
    mean_packs = float(np.mean([r["packs"] for r in rows]))
    mean_rerolls = float(np.mean([r["rerolls"] for r in rows]))
    leth_throws = sum(1 for r in rows if r["had_lethal_final_round"])
    a1_empty = sum(1 for r in rows if r["exited_a1_shop1_empty_with_cash"])
    ge25_tot = sum(r["shops_exited_ge25"] for r in rows)
    lt25_tot = sum(r["shops_exited_lt25"] for r in rows)
    j0 = sum(1 for r in rows if r["joker_count"] == 0)
    j_le1 = sum(1 for r in rows if r["joker_count"] <= 1)
    print(f"  [{label}] n={n}")
    print(
        f"    score_ratio: <0.30={bhist['<0.30']} ({bhist['<0.30']/n:.1%}), "
        f"0.30-0.70={bhist['0.30-0.70']} ({bhist['0.30-0.70']/n:.1%}), "
        f"0.70-0.99={bhist['0.70-0.99']} ({bhist['0.70-0.99']/n:.1%}), "
        f">=1.0={bhist['>=1.0']}"
    )
    print(
        f"    blind_type: Small={blhist['Small']} Big={blhist['Big']} Boss={blhist['Boss']} | "
        f"lethal_throw={leth_throws}/{n} ({leth_throws/n:.1%}) | "
        f"a1_shop1_empty_cash={a1_empty}/{n} ({a1_empty/n:.1%})"
    )
    print(
        f"    jokers={mean_j:.2f}/{mean_jslots:.2f} (0j={j0}/{n}={j0/n:.1%}, <=1j={j_le1}/{n}={j_le1/n:.1%}) | "
        f"death_$={mean_d:.1f} (max_$={mean_maxd:.1f}) | top_hl={mean_hl:.1f}"
    )
    print(
        f"    actions/loss: buys={mean_buys:.2f} packs={mean_packs:.2f} rerolls={mean_rerolls:.2f} | "
        f"A2+_shop_exits >=$25: {ge25_tot}/{ge25_tot + lt25_tot} ({ge25_tot/max(1, ge25_tot + lt25_tot):.1%})"
    )


def print_report(rep: dict[str, Any], *, max_traces: int = 10) -> None:
    print("=" * 80)
    print(
        f"LOSS AUDIT: {rep['weights']} | Stake={rep['stake']} | "
        f"Games={rep['total_games']} Wins={rep['total_wins']} ({rep['win_rate']:.2%}) Losses={rep['total_losses']}"
    )
    print("=" * 80)
    print("\n1. Per-Deck Summary:")
    for d, s in rep["per_deck"].items():
        print(
            f"  {d:<12} win={s['win_rate']:6.2%} ({s['wins']:3d}/{s['games']:3d}) "
            f"mean_loss_ante={s['mean_loss_ante']:.2f} antes={s['loss_ante_hist']} buckets={s['score_bucket_hist']}"
        )

    losses = rep["losses"]
    print("\n2. Cohort Breakdown:")
    _summarize_subset(losses, "All Losses")
    _summarize_subset([r for r in losses if r["deck"] == "b_black" and r["ante"] <= 2], "b_black Antes 1-2")
    _summarize_subset([r for r in losses if r["deck"] == "b_black" and r["ante"] >= 3], "b_black Antes 3-8")
    _summarize_subset(
        [r for r in losses if r["deck"] in ("b_nebula", "b_plasma", "b_anaglyph") and 4 <= r["ante"] <= 6],
        "b_nebula/b_plasma/b_anaglyph Antes 4-6",
    )

    boss_counts = Counter(r["boss_name"] for r in losses if r["blind_type"] == "Boss" and r["boss_name"])
    print("\n3. Top Lethal Boss Blinds:")
    for bname, cnt in boss_counts.most_common(12):
        print(f"  {bname:<18} {cnt}")

    print(f"\n4. Representative Failure Traces (up to {max_traces}):")
    half = max(1, max_traces // 2)
    b_black_a12 = [r for r in losses if r["deck"] == "b_black" and r["ante"] <= 2][:half]
    a46 = [r for r in losses if r["deck"] in ("b_nebula", "b_plasma", "b_anaglyph") and 4 <= r["ante"] <= 6][
        : max_traces - len(b_black_a12)
    ]
    for idx, r in enumerate(b_black_a12 + a46, 1):
        print(
            f"\n  Trace {idx}: {r['deck']} died A{r['ante']} {r['blind_type']}"
            + (f"({r['boss_name']})" if r["boss_name"] else "")
            + f" | ratio={r['score_ratio']:.2f} ({r['score_bucket']}) | "
            + f"death_$={r['dollars_at_death']} max_$={r['max_dollars']} | "
            + f"top_hl={r['top_hand_level']} buys={r['buys']} packs={r['packs']} rerolls={r['rerolls']} | "
            + f"a1_empty={r['exited_a1_shop1_empty_with_cash']} | jokers={r['jokers_at_death']}"
        )
        for st in r["trace"]:
            print(f"      {st}")


def main() -> None:
    p = argparse.ArgumentParser(description="Audit losing trajectories across target Gold Stake decks.")
    p.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    p.add_argument("--decks", default="b_black:120,b_nebula:60,b_plasma:60,b_anaglyph:60")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seed", type=int, default=300_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--combat-solver", action="store_true")
    p.add_argument("--max-traces", type=int, default=10)
    p.add_argument("--out-json", default="tools/loss_audit_stage2_h0_v1.json")
    args = p.parse_args()

    rep = audit_losses(
        args.weights,
        deck_spec=args.decks,
        stake=args.stake,
        seed=args.seed,
        threads=args.threads,
        device_str=args.device,
        stochastic=args.stochastic,
        combat_solver=args.combat_solver,
    )
    print_report(rep, max_traces=args.max_traces)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nSaved loss audit JSON: {out_p}")


if __name__ == "__main__":
    main()
