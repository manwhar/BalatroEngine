"""Step 3 Pre-Build Diagnostics: Mid-Combat SELL_JOKER Blunder Audit & Frontier Pass@K Solvability.

1. Deterministic Greedy Pass (`seed=300000`) across target decks (`b_black:140,b_nebula:70,b_plasma:70,b_anaglyph:70`):
   - Logs every `SELL_JOKER_*` during `State::SelectingHand` with exact joker key, `hands_left`,
     `discards_left`, round score ratio, Boss blind, `bl_final_leaf`/`j_campfire`/utility-sell status,
     and whether the round or game was subsequently lost.
   - Captures exact losing `(deck, seed)` pairs.
2. Frontier `Pass@K` Solvability Pass (default `K=16`):
   - Re-runs up to `--black-lost 100` `b_black` losing seeds + `--other-lost 100` other losing seeds
     across `K` independent stochastic policy rollouts (`T=1.0`, or `--macro-temp`).
   - Measures exact fraction of greedy-lost runs solvable within the policy's existing support.

Usage:
    python -m tools.audit_step3_gates \\
      --weights training/weights/vine_vine_stage2_h0_v1/last.pt \\
      --out-json tools/step3_gates_stage2_h0_v1.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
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
_SELL_JOKER_START = ACTION_INDEX["SELL_JOKER_0"]
_UTILITY_SELL_JOKERS = frozenset({"j_luchador", "j_diet_cola", "j_invisible"})


def _parse_deck_counts(spec: str) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        deck, cnt_s = tok.split(":", 1)
        deck = deck.strip()
        if deck not in DECKS:
            raise ValueError(f"Unknown deck {deck!r}")
        cnt = int(cnt_s.strip())
        if cnt > 0:
            pairs.append((deck, cnt))
    return pairs


def _build_slot_queues(
    deck_tasks: dict[str, list[int]],
    max_envs: int,
) -> tuple[list[str], list[list[int]]]:
    """Assigns fixed decks to slots and distributes exact seed queues per slot."""
    total = sum(len(v) for v in deck_tasks.values())
    n_envs = min(max_envs, max(len(deck_tasks), total))
    env_decks: list[str] = []
    for deck, seeds in deck_tasks.items():
        k = max(1, round(n_envs * len(seeds) / max(1, total)))
        env_decks.extend([deck] * k)
    env_decks = env_decks[:n_envs]
    active_decks = [d for d, s in deck_tasks.items() if s]
    while len(env_decks) < n_envs:
        env_decks.append(active_decks[len(env_decks) % len(active_decks)])

    deck_slots: dict[str, list[int]] = defaultdict(list)
    for si, d in enumerate(env_decks):
        deck_slots[d].append(si)

    slot_queues: list[list[int]] = [[] for _ in range(n_envs)]
    for deck, seeds in deck_tasks.items():
        slots = deck_slots[deck]
        for idx, sd in enumerate(seeds):
            slot_queues[slots[idx % len(slots)]].append(int(sd))
    return env_decks, slot_queues


def run_greedy_and_sell_audit(
    net,
    dev: torch.device,
    *,
    deck_spec: str,
    stake: int,
    base_seed: int,
    threads: int,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Runs deterministic greedy games with exact seed tracking and logs mid-combat SELL_JOKER events."""
    deck_counts = _parse_deck_counts(deck_spec)
    deck_tasks: dict[str, list[int]] = {}
    cur_seed = int(base_seed)
    for d, cnt in deck_counts:
        deck_tasks[d] = list(range(cur_seed, cur_seed + cnt))
        cur_seed += cnt

    env_decks, slot_queues = _build_slot_queues(deck_tasks, max_envs=256)
    n_envs = len(env_decks)
    total_target = sum(len(q) for q in slot_queues)
    groups, _ = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    sc_off = gmap["scalars"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]

    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=base_seed,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] if q else int(base_seed) for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)

    ep_sell_events: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    deck_games: Counter[str] = Counter()
    deck_wins: Counter[str] = Counter()
    lost_seeds: dict[str, list[int]] = defaultdict(list)
    all_sell_events: list[dict[str, Any]] = []
    ep_records: list[dict[str, Any]] = []

    done_games = 0
    done_wins = 0
    amp = dev.type == "cuda"
    step_i = 0

    try:
        from tqdm import tqdm

        pbar = tqdm(total=total_target, desc="Greedy+SellAudit", unit="game", dynamic_ncols=True)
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
            with torch.no_grad():
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t,
                    torch.from_numpy(info["action_mask"]).to(dev),
                    torch.from_numpy(info["sel_spec"]).to(dev).long(),
                    torch.from_numpy(info["hand_ctx"]).to(dev),
                    info["hand_ctx"],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=True,
                )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)

            last_round_info: list[tuple[int, int]] = [(0, 0)] * n_envs
            for i in range(n_envs):
                if slot_ptr[i] >= len(slot_queues[i]):
                    continue
                row = buf[i]
                sc = row[sc_off : sc_off + 48]
                st_idx = int(np.argmax(sc[:10]))
                ante = int(round(float(sc[10])))
                rnd = int(round(float(sc[11])))
                last_round_info[i] = (ante, rnd)
                aid = int(a_np[i])

                if st_idx == 1 and _SELL_JOKER_START <= aid < _SELL_JOKER_START + 20:
                    j_slot = aid - _SELL_JOKER_START
                    jokers_mat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                    all_jkeys = []
                    for jr in jokers_mat:
                        if jr[0] > 0.5:
                            jid = int(round(float(jr[1])))
                            all_jkeys.append("face_down" if jr[7] > 0.5 else _JOKER_KEY_BY_OBS.get(jid, f"j_{jid}"))
                    sold_key = all_jkeys[j_slot] if j_slot < len(all_jkeys) else "unknown"
                    blind_obs_id = int(round(float(sc[17])))
                    boss_name = _BLIND_KEY_BY_OBS.get(blind_obs_id, "") if sc[18] > 0.5 else ""
                    chips = float(sc[15])
                    blind_chips = float(sc[16])
                    hands_left = int(round(float(sc[13])))
                    discards_left = int(round(float(sc[14])))
                    dollars = float(sc[12])
                    justified = (
                        (boss_name == "bl_final_leaf")
                        or ("j_campfire" in all_jkeys)
                        or (sold_key in _UTILITY_SELL_JOKERS)
                    )
                    ev = {
                        "deck": env_decks[i],
                        "seed": int(slot_queues[i][slot_ptr[i]]),
                        "ante": ante,
                        "round": rnd,
                        "hands_left": hands_left,
                        "discards_left": discards_left,
                        "dollars": round(dollars, 1),
                        "score_ratio": round(chips / max(1.0, blind_chips), 4),
                        "boss_name": boss_name,
                        "sold_joker": sold_key,
                        "jokers_before": all_jkeys,
                        "justified": justified,
                    }
                    ep_sell_events[i].append(ev)

            next_seeds = np.array(
                [
                    slot_queues[i][slot_ptr[i] + 1] if slot_ptr[i] + 1 < len(slot_queues[i]) else int(base_seed + i)
                    for i in range(n_envs)
                ],
                dtype=np.uint64,
            )
            o, _, term, trunc, info = vec.step(a_np, pk_np, reset_seeds=next_seeds)
            done = term | trunc

            newly_done = 0
            for i in np.flatnonzero(done):
                if slot_ptr[i] < len(slot_queues[i]):
                    d = env_decks[i]
                    sd = int(slot_queues[i][slot_ptr[i]])
                    won = bool(info["won"][i])
                    death_ante, death_rnd = last_round_info[i]
                    deck_games[d] += 1
                    if won:
                        deck_wins[d] += 1
                    else:
                        lost_seeds[d].append(sd)

                    evs = ep_sell_events[i]
                    for ev in evs:
                        ev["ep_won"] = won
                        ev["same_round_loss"] = (not won) and (ev["round"] == death_rnd)
                        all_sell_events.append(ev)
                    ep_records.append(
                        {
                            "deck": d,
                            "seed": sd,
                            "won": won,
                            "death_ante": death_ante,
                            "n_mid_sells": len(evs),
                            "n_unjustified_mid_sells": sum(1 for e in evs if not e["justified"]),
                            "unjustified_hl_ge2": sum(1 for e in evs if not e["justified"] and e["hands_left"] >= 2),
                            "unjustified_hl_1": sum(1 for e in evs if not e["justified"] and e["hands_left"] == 1),
                        }
                    )
                    slot_ptr[i] += 1
                    done_games += 1
                    done_wins += 1 if won else 0
                    newly_done += 1
                ep_sell_events[i] = []

            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()

    unjust = [e for e in all_sell_events if not e["justified"]]
    unjust_lost = [e for e in unjust if not e["ep_won"]]
    unjust_same_round = [e for e in unjust if e["same_round_loss"]]
    losses_only = [r for r in ep_records if not r["won"]]
    wins_only = [r for r in ep_records if r["won"]]

    sell_summary = {
        "games": done_games,
        "wins": done_wins,
        "losses": len(losses_only),
        "per_deck": {
            d: {"games": deck_games[d], "wins": deck_wins[d], "win_rate": deck_wins[d] / max(1, deck_games[d])}
            for d, _ in deck_counts
        },
        "total_mid_combat_sells": len(all_sell_events),
        "justified_mid_sells": len(all_sell_events) - len(unjust),
        "unjustified_mid_sells": len(unjust),
        "unjustified_in_losses": len(unjust_lost),
        "unjustified_same_round_loss": len(unjust_same_round),
        "unjustified_hands_left_hist": dict(sorted(Counter(e["hands_left"] for e in unjust).items())),
        "unjustified_top_jokers_sold": dict(Counter(e["sold_joker"] for e in unjust).most_common(15)),
        "losses_with_unjustified_mid_sell": sum(1 for r in losses_only if r["n_unjustified_mid_sells"] > 0),
        "losses_with_unjustified_hl_ge2": sum(1 for r in losses_only if r["unjustified_hl_ge2"] > 0),
        "losses_with_unjustified_hl_1_only": sum(
            1 for r in losses_only if r["unjustified_hl_ge2"] == 0 and r["unjustified_hl_1"] > 0
        ),
        "wins_with_unjustified_mid_sell": sum(1 for r in wins_only if r["n_unjustified_mid_sells"] > 0),
        "sample_unjustified_events": unjust[:25],
    }
    return sell_summary, dict(lost_seeds)


def run_pass_at_k(
    net,
    dev: torch.device,
    *,
    target_seeds: dict[str, list[int]],
    k_rollouts: int = 16,
    macro_temp: float = 1.0,
    stake: int = 8,
    threads: int = 16,
) -> dict[str, Any]:
    """Evaluates K independent stochastic rollouts on exact greedy-lost `(deck, seed)` pairs."""
    deck_tasks: dict[str, list[int]] = {}
    for deck, seeds in target_seeds.items():
        deck_tasks[deck] = [int(sd) for sd in seeds for _ in range(k_rollouts)]

    env_decks, slot_queues = _build_slot_queues(deck_tasks, max_envs=384)
    n_envs = len(env_decks)
    total_target = sum(len(q) for q in slot_queues)
    groups, _ = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    sc_off = gmap["scalars"][0]

    vec = BalatroVecEnv(
        n_envs,
        deck=env_decks[0],
        stake=stake,
        max_steps=2500,
        endless_ante=8,
        threads=min(threads, n_envs),
        seed_start=1,
        reorder_mask=True,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    for i, d in enumerate(env_decks):
        vec.set_deck(i, d, stake)

    slot_ptr = [0] * n_envs
    init_seeds = np.array([q[0] if q else 1 for q in slot_queues], dtype=np.uint64)
    o, info = vec.reset(seeds=init_seeds)

    wins_by_pair: dict[tuple[str, int], int] = {(d, int(sd)): 0 for d, sds in target_seeds.items() for sd in sds}
    runs_by_pair: dict[tuple[str, int], int] = {(d, int(sd)): 0 for d, sds in target_seeds.items() for sd in sds}
    done_games = 0
    done_wins = 0
    amp = dev.type == "cuda"
    step_i = 0

    try:
        from tqdm import tqdm

        pbar = tqdm(total=total_target, desc=f"Pass@{k_rollouts}(Tm={macro_temp:.2f})", unit="game", dynamic_ncols=True)
    except ImportError:
        pbar = None

    try:
        while done_games < total_target and step_i < 25000:
            step_i += 1
            buf = vec.obs_buffer
            obs_t = torch.cat(
                [torch.from_numpy(buf).to(dev), torch.from_numpy(o["selection"]).to(dev)],
                dim=1,
            )
            if macro_temp != 1.0:
                is_macro = (
                    (buf[:, sc_off + 0] > 0.5)
                    | (buf[:, sc_off + 3] > 0.5)
                    | (buf[:, sc_off + 4 : sc_off + 9].max(axis=1) > 0.5)
                )
                temp_t: torch.Tensor | float = torch.where(
                    torch.from_numpy(is_macro).to(dev),
                    float(macro_temp),
                    1.0,
                )
            else:
                temp_t = 1.0

            with torch.no_grad():
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t,
                    torch.from_numpy(info["action_mask"]).to(dev),
                    torch.from_numpy(info["sel_spec"]).to(dev).long(),
                    torch.from_numpy(info["hand_ctx"]).to(dev),
                    info["hand_ctx"],
                    amp=amp,
                    pick_fn=net.pick_roll,
                    greedy=False,
                    action_temp=temp_t,
                )
            a_np = np.ascontiguousarray(a_t.cpu().numpy(), dtype=np.int32)
            pk_np = np.ascontiguousarray(pk_t.cpu().numpy(), dtype=np.int32)
            next_seeds = np.array(
                [
                    slot_queues[i][slot_ptr[i] + 1] if slot_ptr[i] + 1 < len(slot_queues[i]) else (i + 1)
                    for i in range(n_envs)
                ],
                dtype=np.uint64,
            )
            o, _, term, trunc, info = vec.step(a_np, pk_np, reset_seeds=next_seeds)
            done = term | trunc

            newly_done = 0
            for i in np.flatnonzero(done):
                if slot_ptr[i] < len(slot_queues[i]):
                    d = env_decks[i]
                    sd = int(slot_queues[i][slot_ptr[i]])
                    won = bool(info["won"][i])
                    runs_by_pair[(d, sd)] += 1
                    if won:
                        wins_by_pair[(d, sd)] += 1
                        done_wins += 1
                    slot_ptr[i] += 1
                    done_games += 1
                    newly_done += 1

            if pbar is not None and newly_done > 0:
                pbar.update(newly_done)
                pbar.set_postfix(win=f"{done_wins / max(1, done_games):.1%}", refresh=False)
    finally:
        if pbar is not None:
            pbar.close()
        vec.close()

    def _cohort(decks_filter: list[str]) -> dict[str, Any]:
        items = [(d, sd, wins_by_pair[(d, sd)]) for d, sds in target_seeds.items() if d in decks_filter for sd in sds]
        n = len(items)
        solv1 = sum(1 for _, _, w in items if w >= 1)
        solv2 = sum(1 for _, _, w in items if w >= 2)
        solv4 = sum(1 for _, _, w in items if w >= 4)
        mean_stoch_wr = sum(w for _, _, w in items) / max(1, n * k_rollouts)
        return {
            "seeds": n,
            "pass_at_1_mean": mean_stoch_wr,
            "solvable_ge1": solv1,
            "solvable_ge1_rate": solv1 / max(1, n),
            "solvable_ge2": solv2,
            "solvable_ge2_rate": solv2 / max(1, n),
            "solvable_ge4": solv4,
            "solvable_ge4_rate": solv4 / max(1, n),
            "win_count_hist": dict(sorted(Counter(w for _, _, w in items).items())),
        }

    all_decks = list(target_seeds.keys())
    non_black = [d for d in all_decks if d != "b_black"]
    return {
        "k_rollouts": k_rollouts,
        "macro_temp": macro_temp,
        "overall": _cohort(all_decks),
        "b_black": _cohort(["b_black"]),
        "non_black": _cohort(non_black),
        "per_deck": {d: _cohort([d]) for d in all_decks},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit mid-combat SELL_JOKER blunders and Pass@K frontier solvability.")
    p.add_argument("--weights", default="training/weights/vine_vine_stage2_h0_v1/last.pt")
    p.add_argument("--decks", default="b_black:140,b_nebula:70,b_plasma:70,b_anaglyph:70")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seed", type=int, default=300_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--black-lost", type=int, default=100)
    p.add_argument("--other-lost", type=int, default=100)
    p.add_argument("--k-rollouts", type=int, default=16)
    p.add_argument("--macro-temp", type=float, default=1.0)
    p.add_argument("--out-json", default="tools/step3_gates_stage2_h0_v1.json")
    args = p.parse_args()

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4)
    net.model.eval()

    sell_rep, lost_seeds = run_greedy_and_sell_audit(
        net,
        dev,
        deck_spec=args.decks,
        stake=args.stake,
        base_seed=args.seed,
        threads=args.threads,
    )

    # Select balanced losing seeds: up to black_lost for b_black and other_lost evenly across remaining decks
    chosen_lost: dict[str, list[int]] = {}
    if "b_black" in lost_seeds:
        chosen_lost["b_black"] = lost_seeds["b_black"][: args.black_lost]
    other_decks = [d for d in lost_seeds if d != "b_black"]
    if other_decks and args.other_lost > 0:
        q, rem = divmod(args.other_lost, len(other_decks))
        for idx, d in enumerate(other_decks):
            chosen_lost[d] = lost_seeds[d][: q + (1 if idx < rem else 0)]

    pass_rep = run_pass_at_k(
        net,
        dev,
        target_seeds=chosen_lost,
        k_rollouts=args.k_rollouts,
        macro_temp=args.macro_temp,
        stake=args.stake,
        threads=args.threads,
    )

    full = {
        "weights": args.weights,
        "stake": args.stake,
        "seed": args.seed,
        "sell_audit": sell_rep,
        "pass_at_k": pass_rep,
    }
    print("\n" + "=" * 80)
    print(f"TEST 2 — MID-COMBAT SELL_JOKER AUDIT ({sell_rep['games']}g greedy, WR={sell_rep['wins']/max(1,sell_rep['games']):.2%})")
    print("=" * 80)
    print(
        f"  total_mid_sells={sell_rep['total_mid_combat_sells']} "
        f"(justified[Leaf/Campfire/Util]={sell_rep['justified_mid_sells']}, "
        f"UNJUSTIFIED={sell_rep['unjustified_mid_sells']})"
    )
    print(
        f"  unjustified in losses={sell_rep['unjustified_in_losses']} | "
        f"same_round_loss={sell_rep['unjustified_same_round_loss']} | "
        f"hands_left={sell_rep['unjustified_hands_left_hist']}"
    )
    print(
        f"  lost games w/ unjustified mid-sell: {sell_rep['losses_with_unjustified_mid_sell']}/{sell_rep['losses']} "
        f"({sell_rep['losses_with_unjustified_mid_sell']/max(1,sell_rep['losses']):.1%}) | "
        f"hl>=2: {sell_rep['losses_with_unjustified_hl_ge2']} | hl==1 only: {sell_rep['losses_with_unjustified_hl_1_only']}"
    )
    print(
        f"  won games w/ unjustified mid-sell:  {sell_rep['wins_with_unjustified_mid_sell']}/{sell_rep['wins']} "
        f"({sell_rep['wins_with_unjustified_mid_sell']/max(1,sell_rep['wins']):.1%})"
    )
    print(f"  top sold jokers (unjustified): {sell_rep['unjustified_top_jokers_sold']}")

    print("\n" + "=" * 80)
    print(f"TEST 1 — FRONTIER PASS@{args.k_rollouts} SOLVABILITY (Greedy-Lost Seeds, macro_temp={args.macro_temp:.2f})")
    print("=" * 80)
    for key in ("overall", "b_black", "non_black"):
        c = pass_rep[key]
        print(
            f"  [{key:<9}] seeds={c['seeds']:3d} | Pass@{args.k_rollouts} (>=1 win): "
            f"{c['solvable_ge1']:3d}/{c['seeds']:3d} ({c['solvable_ge1_rate']:6.2%}) | "
            f">=2 wins: {c['solvable_ge2']:3d} ({c['solvable_ge2_rate']:6.2%}) | "
            f">=4 wins: {c['solvable_ge4']:3d} ({c['solvable_ge4_rate']:6.2%}) | "
            f"mean_stoch_WR={c['pass_at_1_mean']:6.2%}"
        )
    print("  Per-deck Pass@K:")
    for d, c in pass_rep["per_deck"].items():
        print(
            f"    {d:<12} seeds={c['seeds']:3d} | Pass@{args.k_rollouts}={c['solvable_ge1_rate']:6.2%} "
            f"(>=2: {c['solvable_ge2_rate']:6.2%}, mean_stoch={c['pass_at_1_mean']:6.2%})"
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full, indent=2), encoding="utf-8")
        print(f"\nSaved Step 3 gates audit JSON: {out_p}")


if __name__ == "__main__":
    main()
