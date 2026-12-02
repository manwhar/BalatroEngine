"""Simulation-verified trajectory repair and quarantine tool.

Replays every `*_trajectory.json` in `output/prod/trajectories/` against both Balatro 1.0.1o
Lua ground-truth invariants and the vendored Rust simulator (`antezero_sim.BalatroEnv`), fixing
deterministic state-tracking bugs in place and quarantining unfixable false-clean steps:

1. **Balatro Lua `CASH_OUT` / `SHOP` / `BLIND_SELECT` counter parity**
   (`balatro_source/functions/button_callbacks.lua:2929-2930, 2948`):
   Ensures `hands_left = max(1, base_hands)`, `discards_left = max(0, base_discards)`, and
   `current_chips = 0` whenever entering or stepping through `SHOP` or `BLIND_SELECT`.
2. **Post-Boss `played_cards_this_ante` reset**
   (`balatro_source/functions/state_events.lua:265-267`):
   Clears `played_cards_this_ante` upon defeating a Boss Blind.
3. **Deterministic first-shop-action shelf reconstruction**:
   When a clean `BUY_CARD` / `BUY_AND_USE` / `OPEN_PACK` / `REDEEM_VOUCHER` step lacks
   `observed_shop` and `pre.shop_*` is empty, reconstructs `observed_shop` from
   `(post_state.shop_*, action.target_idx, action.metadata["target_card"])` when verified legal
   inside `antezero_sim`.
4. **Consumable slot index alignment**:
   When `USE_CONSUMABLE` specifies `target_card` matching a held consumable at another index in
   `pre.inventory.consumables`, aligns `target_idx` when verified legal inside `antezero_sim`.
5. **False-clean quarantine**:
   Any remaining non-corrupted decision step that fails Python invariants (e.g., duplicate
   `SKIP_PACK` / `USE_IN_PACK` in `SHOP`, impossible money `< bankrupt_at`, inferred `SKIP_PACK`
   with empty pack) or fails Rust `antezero_sim` legality validation (e.g., unobserved pack hand
   for targeted Arcana/Spectral cards) is explicitly marked `corrupted = True` with a descriptive
   `corruption_reason = "sim_audit:<reason>"` so downstream BC / RL pools never see invalid steps.

Safe to run while `run_vod_pipeline.py` is active: skips recently modified files (`--min-age-sec`)
and writes atomically via temporary file + `os.replace`. Completely idempotent.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any

from game.balatro_models import (
    ActionType,
    BlindName,
    BoosterPack,
    Joker,
    Location,
    Planet,
    PlayingCard,
    Spectral,
    Tarot,
    Voucher,
)
from game.trajectory_codec import (
    _deserialize_initial_state,
    apply_delta,
    deserialize_delta,
)
from training.models.io import build_policy
from training.sim.env import BalatroEnv
from training.sim.state_bridge import _parse_target_card, encode_step

_SKIP_ACTION_TYPES = frozenset(
    {
        ActionType.END_ROUND,
        ActionType.SORT_RANK,
        ActionType.SORT_SUIT,
        ActionType.RUN_INFO,
        ActionType.OPEN_OPTIONS,
        ActionType.PLAY_GAME,
        ActionType.SETUP_TEST_SUITE,
    }
)

_WORKER_ENV: BalatroEnv | None = None
_WORKER_SEL_VMAP = None
_WORKER_SEL_HT = None


def _init_worker() -> None:
    global _WORKER_ENV, _WORKER_SEL_VMAP, _WORKER_SEL_HT
    _WORKER_ENV = BalatroEnv()
    net = build_policy(_WORKER_ENV.groups, "cpu", preset="d256", embed_from="", len_buckets=1)
    _WORKER_SEL_VMAP = net.model.sel_vmap
    _WORKER_SEL_HT = net.model.sel_ht


def _card_to_observed_dict(card: Any) -> dict[str, Any]:
    """Serializes a shop card / voucher / booster into the `observed_shop` schema."""
    if isinstance(card, Joker):
        d: dict[str, Any] = {
            "type": "joker",
            "name": card.name.value,
            "edition": card.edition.value,
            "eternal": bool(card.eternal),
            "perishable": bool(card.perishable),
            "perish_tally": int(card.perish_tally),
            "rental": bool(card.rental),
        }
        if card.state:
            d["state"] = dict(card.state)
        return d
    if isinstance(card, Tarot):
        return {"type": "tarot", "name": card.name.value, "edition": card.edition.value, "rental": bool(card.rental)}
    if isinstance(card, Planet):
        return {"type": "planet", "name": card.name.value, "edition": card.edition.value, "rental": bool(card.rental)}
    if isinstance(card, Spectral):
        return {"type": "spectral", "name": card.name.value, "edition": card.edition.value, "rental": bool(card.rental)}
    if isinstance(card, PlayingCard):
        return {
            "type": "playing_card",
            "rank": card.rank.value,
            "suit": card.suit.value,
            "enhancement": card.enhancement.value,
            "edition": card.edition.value,
            "seal": card.seal.value,
            "rental": bool(card.rental),
        }
    if isinstance(card, Voucher):
        return {"type": "voucher", "name": card.name.value}
    if isinstance(card, BoosterPack):
        return {
            "type": "booster_pack",
            "booster_type": card.booster_type.value,
            "size": card.size.value,
            "cost": int(card.cost),
            "choose": int(card.choose),
            "extra": int(card.extra),
            "couponed": bool(card.couponed),
        }
    raise TypeError(f"Unsupported shop item type: {type(card)}")


def _check_python_invariant(pre_state, act) -> str | None:
    """Checks basic Python-side state invariants that indicate a genuine false-clean step."""
    at = act.type
    meta = act.metadata or {}
    if at in (ActionType.PLAY_HAND, ActionType.DISCARD):
        if pre_state.location != Location.BLIND or pre_state.round_won:
            return f"wrong_location_round:{pre_state.location.value}"
        if not act.selected_cards:
            return "empty_selection"
        if at == ActionType.DISCARD and (pre_state.discards_left or 0) <= 0:
            return "discard_with_zero_discards"
    elif at in (
        ActionType.BUY_CARD,
        ActionType.BUY_AND_USE,
        ActionType.REROLL_SHOP,
        ActionType.REDEEM_VOUCHER,
        ActionType.OPEN_PACK,
        ActionType.NEXT_ROUND,
    ):
        if pre_state.location != Location.SHOP:
            return f"wrong_location_shop:{pre_state.location.value}"
    elif at in (ActionType.USE_IN_PACK, ActionType.SKIP_PACK):
        if pre_state.location != Location.PACK:
            return f"wrong_location_pack:{pre_state.location.value}"
        if at == ActionType.SKIP_PACK and not pre_state.pack_cards and not meta.get("observed_pack"):
            return "skip_pack_unobserved_empty"
    elif at in (ActionType.SELECT_BLIND, ActionType.SKIP_BLIND, ActionType.REROLL_BOSS):
        if pre_state.location != Location.SELECT:
            return f"wrong_location_select:{pre_state.location.value}"
    elif at == ActionType.CASH_OUT:
        if pre_state.location != Location.BLIND or not pre_state.round_won:
            return f"wrong_location_cashout:{pre_state.location.value}:won={pre_state.round_won}"

    bankrupt_floor = min(
        int(pre_state.bankrupt_at),
        -20 * sum(1 for j in pre_state.inventory.jokers if j.name.value == "Credit Card" and not j.debuffed),
    )
    if pre_state.money is not None and int(pre_state.money) < bankrupt_floor - 50:
        return f"impossible_money:{pre_state.money}"
    return None


def repair_trajectory_file(
    traj_path: str,
    *,
    dry_run: bool = False,
    min_age_sec: float = 15.0,
) -> dict[str, Any]:
    """Repairs and audits a single `*_trajectory.json` file. Returns per-run counts."""
    path = Path(traj_path)
    stats: dict[str, Any] = {
        "file": path.name,
        "skipped_recent": False,
        "modified": False,
        "clean_steps_before": 0,
        "clean_steps_after": 0,
        "fixes": Counter(),
        "quarantined": Counter(),
        "error": None,
    }
    try:
        mtime = path.stat().st_mtime
        if min_age_sec > 0.0 and (time.time() - mtime) < min_age_sec:
            stats["skipped_recent"] = True
            return stats

        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        steps = data.get("steps") or []
        if len(steps) < 2:
            return stats

        env = _WORKER_ENV
        sel_vmap = _WORKER_SEL_VMAP
        sel_ht = _WORKER_SEL_HT
        if env is None:
            _init_worker()
            env = _WORKER_ENV
            sel_vmap = _WORKER_SEL_VMAP
            sel_ht = _WORKER_SEL_HT
        assert env is not None

        curr = _deserialize_initial_state(data["initial_state"])
        curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
        modified = False

        # Pass 1: Deterministic Balatro 1.0.1o Lua ground-truth state field repairs
        # (`hands_left`, `discards_left`, `current_chips` in SHOP/SELECT, and Boss `played_cards_this_ante`).
        rebuilt_states = [curr]
        for sd in steps[1:]:
            pre = curr
            delta = deserialize_delta(sd, prev_state=pre)
            act = delta.action
            post = apply_delta(pre, delta)

            step_changed = False
            # Fix 1: Balatro Lua button_callbacks.lua:2929-2930, 2948
            if post.location in (Location.SHOP, Location.SELECT):
                want_h = max(1, int(post.base_hands))
                want_d = max(0, int(post.base_discards))
                if int(post.hands_left or 0) != want_h:
                    sd.setdefault("field_diffs", {})["hands_left"] = want_h
                    post.hands_left = want_h
                    stats["fixes"]["lua_reset_hands_left"] += 1
                    step_changed = True
                if int(post.discards_left or 0) != want_d:
                    sd.setdefault("field_diffs", {})["discards_left"] = want_d
                    post.discards_left = want_d
                    stats["fixes"]["lua_reset_discards_left"] += 1
                    step_changed = True
                if int(post.current_chips or 0) != 0:
                    sd["current_chips"] = 0
                    post.current_chips = 0
                    stats["fixes"]["lua_reset_current_chips"] += 1
                    step_changed = True

            # Fix 2: Balatro Lua state_events.lua:265-267 (clear played_cards_this_ante on Boss defeat)
            if (
                act is not None
                and act.type in (ActionType.END_ROUND, ActionType.CASH_OUT)
                and pre.current_blind not in (BlindName.SMALL, BlindName.BIG)
                and post.played_cards_this_ante
            ):
                sd.setdefault("field_diffs", {})["played_cards_this_ante"] = []
                post.played_cards_this_ante = []
                stats["fixes"]["lua_clear_played_ante"] += 1
                step_changed = True

            if step_changed:
                modified = True
            curr = post
            rebuilt_states.append(curr)

        # Pass 2: Validate every non-corrupted decision step against Python invariants + Rust simulator,
        # applying deterministic action-level repairs (missing `observed_shop`, misaligned consumable index)
        # and quarantining unfixable false-clean steps.
        for idx in range(1, len(steps)):
            sd = steps[idx]
            pre = rebuilt_states[idx - 1]
            post = rebuilt_states[idx]
            delta = deserialize_delta(sd, prev_state=pre)
            act = delta.action
            if act is None or act.type in _SKIP_ACTION_TYPES:
                continue
            meta = act.metadata or {}
            if meta.get("corrupted"):
                continue

            stats["clean_steps_before"] += 1

            # Fix 3: Persist reconstructed `observed_shop` onto first-shop-action steps when missing
            if (
                pre.location == Location.SHOP
                and act.type
                in (ActionType.BUY_CARD, ActionType.BUY_AND_USE, ActionType.OPEN_PACK, ActionType.REDEEM_VOUCHER)
                and not meta.get("observed_shop")
                and (not pre.shop_cards and not pre.shop_vouchers and not pre.shop_packs)
                and (post.shop_cards or post.shop_vouchers or post.shop_packs or meta.get("target_card") is not None)
            ):
                tc = _parse_target_card(meta.get("target_card"))
                tgt = int(act.target_idx) if act.target_idx is not None and act.target_idx >= 0 else 0
                s_cards = list(post.shop_cards)
                s_vouch = list(post.shop_vouchers)
                s_packs = list(post.shop_packs)
                if act.type in (ActionType.BUY_CARD, ActionType.BUY_AND_USE) and isinstance(
                    tc, (Joker, Tarot, Planet, Spectral, PlayingCard)
                ):
                    s_cards.insert(min(tgt, len(s_cards)), tc)
                elif act.type == ActionType.REDEEM_VOUCHER and isinstance(tc, Voucher):
                    s_vouch.insert(min(tgt, len(s_vouch)), tc)
                elif act.type == ActionType.OPEN_PACK and isinstance(tc, BoosterPack):
                    s_packs.insert(min(tgt, len(s_packs)), tc)
                obs_shop_dict: dict[str, Any] = {}
                if s_cards:
                    obs_shop_dict["cards"] = [_card_to_observed_dict(c) for c in s_cards]
                if s_vouch:
                    obs_shop_dict["vouchers"] = [_card_to_observed_dict(v) for v in s_vouch]
                if s_packs:
                    obs_shop_dict["packs"] = [_card_to_observed_dict(p) for p in s_packs]
                if obs_shop_dict:
                    act.metadata = dict(meta)
                    act.metadata["observed_shop"] = obs_shop_dict
                    # Only commit if Rust simulator accepts the hydrated step
                    _, probe_err = encode_step(
                        env,
                        pre,
                        act,
                        post_state=post,
                        value_target=0.0,
                        sel_vmap=sel_vmap,
                        sel_ht=sel_ht,
                        skip_forced=False,
                    )
                    if probe_err is None:
                        sd["action"].setdefault("metadata", {})["observed_shop"] = obs_shop_dict
                        meta = sd["action"]["metadata"]
                        stats["fixes"]["reconstructed_observed_shop"] += 1
                        modified = True
                    else:
                        act.metadata = meta

            # Fix 4: Align `USE_CONSUMABLE` target_idx with `target_card` name if off-by-one
            if act.type == ActionType.USE_CONSUMABLE and pre.inventory.consumables:
                tc = _parse_target_card(meta.get("target_card"))
                tc_name = getattr(tc, "name", None)
                if tc_name is not None:
                    cur_t = act.target_idx
                    cur_ok = (
                        cur_t is not None
                        and 0 <= cur_t < len(pre.inventory.consumables)
                        and pre.inventory.consumables[cur_t].name == tc_name
                    )
                    if not cur_ok:
                        for c_i, c_obj in enumerate(pre.inventory.consumables):
                            if c_obj.name == tc_name:
                                act.target_idx = c_i
                                _, probe_err = encode_step(
                                    env,
                                    pre,
                                    act,
                                    post_state=post,
                                    value_target=0.0,
                                    sel_vmap=sel_vmap,
                                    sel_ht=sel_ht,
                                    skip_forced=False,
                                )
                                if probe_err is None:
                                    sd["action"]["target_idx"] = c_i
                                    stats["fixes"]["aligned_consumable_idx"] += 1
                                    modified = True
                                else:
                                    act.target_idx = cur_t
                                break

            # Check Python invariants first, then Rust simulator legality
            inv_err = _check_python_invariant(pre, act)
            if inv_err is not None:
                sd["action"].setdefault("metadata", {})["corrupted"] = True
                sd["action"]["metadata"]["corruption_reason"] = f"sim_audit:{inv_err}"
                stats["quarantined"][inv_err.split(":")[0]] += 1
                modified = True
                continue

            _, sim_err = encode_step(
                env,
                pre,
                act,
                post_state=post,
                value_target=0.0,
                sel_vmap=sel_vmap,
                sel_ht=sel_ht,
                skip_forced=False,
            )
            if sim_err is not None:
                cat = sim_err.split("(")[0]
                sd["action"].setdefault("metadata", {})["corrupted"] = True
                sd["action"]["metadata"]["corruption_reason"] = f"sim_audit:{sim_err}"
                stats["quarantined"][cat] += 1
                modified = True
                continue

            stats["clean_steps_after"] += 1

        if modified and not dry_run:
            # Re-verify file mtime wasn't bumped concurrently before atomic swap
            if path.stat().st_mtime != mtime:
                stats["skipped_recent"] = True
                return stats
            tmp_path = path.with_suffix(path.suffix + ".repair_tmp")
            tmp_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_path, path)
            stats["modified"] = True
        elif modified and dry_run:
            stats["modified"] = True

    except Exception as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation-verified Balatro trajectory repair & quarantine")
    parser.add_argument("--trajectories-dir", type=Path, default=Path("output/prod/trajectories"))
    parser.add_argument("--max-runs", type=int, default=0, help="0 = process all trajectories")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) // 3)))
    parser.add_argument("--min-age-sec", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    files = sorted(args.trajectories_dir.glob("*_trajectory.json"))
    if args.max_runs > 0:
        files = files[: args.max_runs]

    print(
        f"[repair] Scanning {len(files)} trajectories in {args.trajectories_dir} "
        f"(workers={args.workers}, dry_run={args.dry_run}, min_age_sec={args.min_age_sec})",
        flush=True,
    )

    total_fixes: Counter[str] = Counter()
    total_quar: Counter[str] = Counter()
    total_clean_before = 0
    total_clean_after = 0
    n_modified = 0
    n_skipped_recent = 0
    errors: list[tuple[str, str]] = []

    if args.workers <= 1:
        _init_worker()
        results = [
            repair_trajectory_file(str(p), dry_run=args.dry_run, min_age_sec=args.min_age_sec)
            for p in files
        ]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futs = [
                pool.submit(
                    repair_trajectory_file,
                    str(p),
                    dry_run=args.dry_run,
                    min_age_sec=args.min_age_sec,
                )
                for p in files
            ]
            done = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done += 1
                if done % 50 == 0 or done == len(files):
                    print(f"[repair] Progress: {done}/{len(files)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    for r in results:
        if r["skipped_recent"]:
            n_skipped_recent += 1
            continue
        if r["error"]:
            errors.append((r["file"], r["error"]))
            continue
        if r["modified"]:
            n_modified += 1
        total_clean_before += r["clean_steps_before"]
        total_clean_after += r["clean_steps_after"]
        total_fixes.update(r["fixes"])
        total_quar.update(r["quarantined"])

    dt = time.perf_counter() - t0
    print(f"\n=== Trajectory Repair Summary ({dt:.1f}s, dry_run={args.dry_run}) ===")
    print(f"Files processed : {len(files) - n_skipped_recent - len(errors)} (modified={n_modified}, skipped_recent={n_skipped_recent}, errors={len(errors)})")
    print(f"Clean steps     : {total_clean_before:,} before -> {total_clean_after:,} after ({total_clean_before - total_clean_after:,} quarantined)")
    print("Deterministic Lua-parity & action fixes applied:")
    for k, v in total_fixes.most_common():
        print(f"  {v:8,d}  {k}")
    print("Unfixable false-clean steps quarantined:")
    for k, v in total_quar.most_common(20):
        print(f"  {v:8,d}  {k}")
    if errors:
        print("Errors:")
        for fn, err in errors[:10]:
            print(f"  {fn}: {err}")


if __name__ == "__main__":
    main()
