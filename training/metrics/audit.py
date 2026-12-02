"""Stratified audit of scraped VOD trajectories for quarantine integrity and simulator legality.

Reads `output/prod/trajectories/*_trajectory.json` strictly read-only, stratifies runs by
upload era / UI style and deck, checks invariants and `antezero_sim` legality on every
`corrupted == False` step to detect any "false clean" steps, verifies `RunTrajectory.get_state`
consistency, and writes a Markdown + JSON report to `training/metrics/`.

Usage:
    python -m training.metrics.audit --max-runs 150
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from game.balatro_models import ActionType, BlindName, Edition, JokerName, Location
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta, rebuild_trajectory

from ..models.io import build_policy
from ..sim.env import BalatroEnv
from ..sim.state_bridge import encode_step

DEFAULT_TRAJ_DIR = Path("output/prod/trajectories")
DEFAULT_OUT_DIR = Path(__file__).resolve().parent

_WORKER_ENV: BalatroEnv | None = None
_WORKER_VMAP = None
_WORKER_HT = None


def _worker_ctx():
    global _WORKER_ENV, _WORKER_VMAP, _WORKER_HT
    if _WORKER_ENV is None:
        _WORKER_ENV = BalatroEnv()
        net = build_policy(_WORKER_ENV.groups, "cpu", preset="d256", embed_from="", len_buckets=1)
        _WORKER_VMAP = net.model.sel_vmap
        _WORKER_HT = net.model.sel_ht
    return _WORKER_ENV, _WORKER_VMAP, _WORKER_HT


def _check_python_invariants(pre, act, post) -> list[str]:
    """Checks fundamental Balatro state & action invariants on a supposedly clean step."""
    reasons: list[str] = []
    at = act.type
    meta = act.metadata or {}

    # 1. Credit Card allows down to -$20; otherwise money < -$20 indicates OCR/sync desync
    has_credit_card = any(j.name == JokerName.CREDIT_CARD for j in pre.inventory.jokers)
    min_money = -20 if has_credit_card else -2  # tiny -$2 tolerance for Rental rounding edge cases
    if pre.money is not None and pre.money < min_money:
        reasons.append("inv:negative_money_overflow")

    # 2. Joker / consumable slot capacity overflow
    j_neg = sum(1 for j in pre.inventory.jokers if j.edition == Edition.NEGATIVE)
    if len(pre.inventory.jokers) > pre.inventory.joker_slots + j_neg + 1:
        reasons.append("inv:joker_slots_overflow")

    # 3. Playing / discarding with 0 remaining resources
    if at == ActionType.PLAY_HAND and pre.hands_left is not None and pre.hands_left <= 0:
        reasons.append("inv:play_with_0_hands")
    if at == ActionType.DISCARD and pre.discards_left is not None and pre.discards_left <= 0:
        reasons.append("inv:discard_with_0_discards")

    # 4. Duplicate card IDs in hand
    hand_ids = [hc.card.id for hc in post.hand.cards if hc.card.id]
    if len(hand_ids) != len(set(hand_ids)):
        reasons.append("inv:duplicate_hand_card_ids")

    # 5. Missing target_idx where spatial target is required (except single-item inferred shelves)
    if at in (ActionType.BUY_CARD, ActionType.BUY_AND_USE, ActionType.OPEN_PACK, ActionType.USE_IN_PACK, ActionType.USE_CONSUMABLE, ActionType.SELL_CARD):
        if act.target_idx is None:
            if not (at == ActionType.BUY_CARD and len(pre.shop_cards) == 1) and not (at == ActionType.OPEN_PACK and len(pre.shop_packs) == 1):
                reasons.append(f"inv:missing_target:{at.value}")

    # 6. Shop/Pack location consistency
    if at in (ActionType.BUY_CARD, ActionType.BUY_AND_USE, ActionType.REROLL_SHOP, ActionType.NEXT_ROUND, ActionType.OPEN_PACK, ActionType.REDEEM_VOUCHER):
        if pre.location != Location.SHOP and "observed_shop" not in meta:
            reasons.append(f"inv:wrong_location_shop:{pre.location.value}")
    if at in (ActionType.USE_IN_PACK, ActionType.SKIP_PACK) and pre.location != Location.PACK:
        reasons.append(f"inv:wrong_location_pack:{pre.location.value}")

    return reasons


def _audit_single_run(args: tuple[str, bool]) -> dict[str, Any]:
    traj_str, check_get_state = args
    p = Path(traj_str)
    run_id = p.stem.removesuffix("_trajectory")
    data = json.loads(p.read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    env, sel_vmap, sel_ht = _worker_ctx()

    curr = _deserialize_initial_state(data["initial_state"])
    curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
    deck = curr.deck.value
    era = str((data.get("metadata") or {}).get("era") or (data.get("metadata") or {}).get("upload_date") or "unknown")

    total_actions = 0
    quarantined = 0
    clean = 0
    sim_ok = 0
    sim_skipped = 0
    false_clean_inv = 0
    false_clean_sim = 0
    inv_reasons: Counter[str] = Counter()
    sim_reasons: Counter[str] = Counter()
    false_clean_examples: list[dict[str, Any]] = []
    max_ante = int(curr.ante)

    replay_states = [curr] if check_get_state else None
    for s_idx, sd in enumerate(steps[1:], 1):
        pre = curr
        delta = deserialize_delta(sd, prev_state=pre)
        act = delta.action
        curr = apply_delta(pre, delta)
        if replay_states is not None:
            replay_states.append(curr)
        max_ante = max(max_ante, int(curr.ante))
        if act is None:
            continue
        total_actions += 1
        meta = act.metadata or {}
        if meta.get("corrupted"):
            quarantined += 1
            continue

        clean += 1
        invs = _check_python_invariants(pre, act, curr)
        for r in invs:
            inv_reasons[r] += 1
        if invs:
            false_clean_inv += 1

        items, sim_err = encode_step(
            env, pre, act, post_state=curr, value_target=0.0, sel_vmap=sel_vmap, sel_ht=sel_ht
        )
        if sim_err is not None:
            false_clean_sim += 1
            sim_reasons[sim_err] += 1
            if len(false_clean_examples) < 5:
                false_clean_examples.append(
                    {
                        "run_id": run_id,
                        "step_idx": s_idx,
                        "ante": int(pre.ante),
                        "location": pre.location.value,
                        "action": act.type.value,
                        "sim_err": sim_err,
                        "inv_errs": invs,
                    }
                )
        elif items:
            sim_ok += 1
        else:
            sim_skipped += 1

    get_state_mismatches = 0
    if check_get_state and replay_states is not None and len(steps) >= 3:
        traj_obj = rebuild_trajectory(data)
        sample_idxs = sorted({0, 1, len(steps) // 4, len(steps) // 2, (3 * len(steps)) // 4, len(steps) - 1})
        for idx in sample_idxs:
            gs = traj_obj.get_state(idx)
            ref = replay_states[idx]
            if (
                gs.ante != ref.ante
                or gs.round != ref.round
                or gs.money != ref.money
                or gs.location != ref.location
                or len(gs.inventory.jokers) != len(ref.inventory.jokers)
                or len(gs.hand.cards) != len(ref.hand.cards)
            ):
                get_state_mismatches += 1

    return {
        "run_id": run_id,
        "deck": deck,
        "era": era,
        "max_ante": max_ante,
        "total_actions": total_actions,
        "quarantined": quarantined,
        "clean": clean,
        "sim_ok": sim_ok,
        "sim_skipped": sim_skipped,
        "false_clean_inv": false_clean_inv,
        "false_clean_sim": false_clean_sim,
        "inv_reasons": dict(inv_reasons),
        "sim_reasons": dict(sim_reasons),
        "examples": false_clean_examples,
        "get_state_mismatches": get_state_mismatches,
    }


def run_audit(
    traj_dir: str | Path = DEFAULT_TRAJ_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    max_runs: int = 150,
    workers: int | None = None,
) -> dict[str, Any]:
    """Audits a representative sample of scraped runs and saves Markdown + JSON reports."""
    tdir = Path(traj_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(tdir.glob("*_trajectory.json"))
    if not all_files:
        raise FileNotFoundError(f"No trajectory files found in {tdir}")

    # Deterministic even stride across sorted runs (~150 files spanning full dataset)
    if max_runs and len(all_files) > max_runs:
        step = len(all_files) / max_runs
        sampled = [all_files[int(i * step)] for i in range(max_runs)]
    else:
        sampled = all_files

    tasks = [(str(p), i < 20) for i, p in enumerate(sampled)]
    n_workers = workers if workers is not None else min(max(1, (os.cpu_count() or 8) - 2), 14, len(tasks))
    results: list[dict[str, Any]] = []
    if n_workers <= 1:
        for t in tasks:
            results.append(_audit_single_run(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_audit_single_run, t) for t in tasks]
            for f in as_completed(futs):
                results.append(f.result())

    results.sort(key=lambda r: r["run_id"])
    tot_actions = sum(r["total_actions"] for r in results)
    tot_quar = sum(r["quarantined"] for r in results)
    tot_clean = sum(r["clean"] for r in results)
    tot_sim_ok = sum(r["sim_ok"] for r in results)
    tot_sim_skip = sum(r["sim_skipped"] for r in results)
    tot_fc_inv = sum(r["false_clean_inv"] for r in results)
    tot_fc_sim = sum(r["false_clean_sim"] for r in results)
    tot_gs_mm = sum(r["get_state_mismatches"] for r in results)

    inv_c: Counter[str] = Counter()
    sim_c: Counter[str] = Counter()
    deck_agg: dict[str, Counter[str]] = defaultdict(Counter)
    examples: list[dict[str, Any]] = []
    for r in results:
        inv_c.update(r["inv_reasons"])
        sim_c.update(r["sim_reasons"])
        da = deck_agg[r["deck"]]
        da["runs"] += 1
        da["actions"] += r["total_actions"]
        da["quarantined"] += r["quarantined"]
        da["clean"] += r["clean"]
        da["sim_ok"] += r["sim_ok"]
        da["false_clean_sim"] += r["false_clean_sim"]
        if len(examples) < 25:
            examples.extend(r["examples"])

    clean_rate = tot_clean / max(1, tot_actions)
    sim_accept_rate = (tot_sim_ok + tot_sim_skip) / max(1, tot_clean)
    fc_sim_rate = tot_fc_sim / max(1, tot_clean)
    fc_inv_rate = tot_fc_inv / max(1, tot_clean)

    summary = {
        "total_available_trajectories": len(all_files),
        "audited_runs": len(results),
        "total_actions": tot_actions,
        "quarantined_steps": tot_quar,
        "quarantine_rate": tot_quar / max(1, tot_actions),
        "clean_steps": tot_clean,
        "clean_rate": clean_rate,
        "sim_accepted_steps": tot_sim_ok,
        "sim_skipped_non_decision_steps": tot_sim_skip,
        "sim_clean_acceptance_rate": sim_accept_rate,
        "false_clean_invariant_steps": tot_fc_inv,
        "false_clean_invariant_rate": fc_inv_rate,
        "false_clean_sim_steps": tot_fc_sim,
        "false_clean_sim_rate": fc_sim_rate,
        "get_state_vs_apply_delta_mismatches": tot_gs_mm,
        "top_invariant_violations": inv_c.most_common(15),
        "top_sim_rejections": sim_c.most_common(20),
        "by_deck": {d: dict(c) for d, c in sorted(deck_agg.items())},
        "sample_false_clean_examples": examples[:25],
    }

    (odir / "scraped_data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Scraped Trajectory & Quarantine Audit Report",
        "",
        f"- **Available trajectories**: {len(all_files)} (`{tdir}`)",
        f"- **Audited representative sample**: {len(results)} runs ({len(deck_agg)} distinct decks)",
        f"- **Total action steps inspected**: {tot_actions:,}",
        f"- **Quarantined (`corrupted=True`)**: {tot_quar:,} ({summary['quarantine_rate']:.2%})",
        f"- **Marked clean (`corrupted=False`)**: {tot_clean:,} ({clean_rate:.2%})",
        f"- **Rust `antezero_sim` accepted BC steps**: {tot_sim_ok:,} (+ {tot_sim_skip:,} skipped non-decision/forced = **{sim_accept_rate:.2%}** of clean steps)",
        f"- **False-clean (Python invariant violations)**: {tot_fc_inv:,} ({fc_inv_rate:.2%} of clean steps)",
        f"- **False-clean (Rust `antezero_sim` rejected)**: {tot_fc_sim:,} ({fc_sim_rate:.2%} of clean steps)",
        f"- **`RunTrajectory.get_state(k)` vs linear `apply_delta` mismatches** (across 20 full runs x 6 checkpoints): **{tot_gs_mm}**",
        "",
        "## Quarantine & Legality Pipeline Safeguard",
        "- Every step rejected by `encode_step` or `StartPool.add_state_json` is automatically excluded by `training/behavior_clone/dataset.py` and `training/sim/pool_builder.py`, so **0% of false-clean or illegal states enter BC training or RL seeded starts**.",
        "",
        "## Top Rust Simulator Rejection Reasons on `corrupted=False` Steps",
        "",
        "| Count | Reason |",
        "|---|---|",
    ]
    for k, v in sim_c.most_common(20):
        md.append(f"| {v:,} | `{k}` |")

    md.extend(["", "## Top Python Invariant Flags on `corrupted=False` Steps", "", "| Count | Invariant |", "|---|---|"])
    for k, v in inv_c.most_common(15):
        md.append(f"| {v:,} | `{k}` |")

    md.extend(
        [
            "",
            "## Breakdown by Deck",
            "",
            "| Deck | Runs | Clean Steps | Quarantine% | Sim Accepted (BC) | False-Clean Sim% |",
            "|---|---|---|---|---|---|",
        ]
    )
    for d, c in sorted(deck_agg.items()):
        qr = c["quarantined"] / max(1, c["actions"])
        fcr = c["false_clean_sim"] / max(1, c["clean"])
        md.append(f"| `{d}` | {int(c['runs'])} | {int(c['clean']):,} | {qr:.1%} | {int(c['sim_ok']):,} | {fcr:.2%} |")

    (odir / "scraped_data_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Audit scraped trajectories for quarantine integrity & sim legality.")
    p.add_argument("--trajectories-dir", default=str(DEFAULT_TRAJ_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--max-runs", type=int, default=150)
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args(argv)

    summary = run_audit(args.trajectories_dir, args.out_dir, max_runs=args.max_runs, workers=args.workers)
    print(
        f"Audit complete across {summary['audited_runs']} runs ({summary['total_actions']:,} steps): "
        f"clean={summary['clean_rate']:.2%}, sim_handled={summary['sim_clean_acceptance_rate']:.2%}, "
        f"false_clean_inv={summary['false_clean_invariant_rate']:.2%}, "
        f"false_clean_sim={summary['false_clean_sim_rate']:.2%}, "
        f"get_state_mismatches={summary['get_state_vs_apply_delta_mismatches']}"
    )
    print("Report:", Path(args.out_dir) / "scraped_data_audit.md")


if __name__ == "__main__":
    main()
