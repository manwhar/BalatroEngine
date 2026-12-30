"""Builds and caches a `StartPool` of mid-run states from scraped VOD trajectories.

Scrapes non-corrupted, decision-boundary states (`SELECTING_HAND`, `SHOP`, `BLIND_SELECT` for
Ante >= 1 and prior to winning Ante 8 boss) from `output/prod/trajectories/*_trajectory.json`,
validates each via `antezero_sim.StartPool.add_state_json`, and writes a compact cache under
`training/weights/scraped_start_pool/` so RL runs can seed ~20% of starts with `reseed=True`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from game.balatro_models import Location
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta

from .env import StartPool
from .state_bridge import DECK_TO_KEY, STAKE_TO_INT, build_state_dump, hydrate_state_with_action_obs

DEFAULT_TRAJECTORIES_DIR = Path("output/prod/trajectories")
DEFAULT_POOL_CACHE_DIR = Path("training/weights/scraped_start_pool")
POOL_SCHEMA_VERSION = 3


def extract_pool_entries_from_trajectory(
    traj_path: Path,
    *,
    min_ante: int = 1,
    max_ante: int = 8,
    max_points_per_run: int = 16,
) -> list[dict[str, Any]]:
    """Extracts up to `max_points_per_run` evenly spaced clean mid-run state dumps from one VOD."""
    data = json.loads(traj_path.read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    if len(steps) < 4:
        return []

    curr = _deserialize_initial_state(data["initial_state"])
    curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
    candidates: list[dict[str, Any]] = []
    run_id = traj_path.stem.removesuffix("_trajectory")

    for step_idx, sdict in enumerate(steps[1:], 1):
        pre = curr
        delta = deserialize_delta(sdict, prev_state=pre)
        act = delta.action
        curr = apply_delta(pre, delta)
        if act is None:
            continue
        meta = act.metadata or {}
        if meta.get("corrupted"):
            continue
        if pre.ante < min_ante or pre.ante > max_ante:
            continue
        if pre.location not in (Location.SELECT, Location.SHOP, Location.BLIND):
            continue
        # Only include ROUND_EVAL (`round_won=True`) when the player has real end-of-round choices
        if pre.round_won and not (pre.inventory.jokers or pre.inventory.consumables):
            continue
        # Skip initial ante-1 blind select (fresh games already start here)
        if step_idx <= 1 and pre.ante == 1 and pre.location == Location.SELECT:
            continue

        hydrated = hydrate_state_with_action_obs(pre, act, post_state=curr)
        try:
            dump = build_state_dump(hydrated)
        except Exception:
            continue
        candidates.append(
            {
                "run_id": run_id,
                "step_idx": int(step_idx),
                "ante": int(pre.ante),
                "round": int(pre.round),
                "deck": DECK_TO_KEY.get(pre.deck, "b_red"),
                "stake": STAKE_TO_INT.get(pre.stake, 8),
                "location": dump["state"],
                "state_json": json.dumps(dump, separators=(",", ":")),
            }
        )

    if len(candidates) <= max_points_per_run:
        return candidates
    # Evenly sample across the run so late-game builds (Antes 3..8) are well represented
    step = len(candidates) / max_points_per_run
    return [candidates[int(i * step)] for i in range(max_points_per_run)]


def build_scraped_start_pool(
    trajectories_dir: str | Path = DEFAULT_TRAJECTORIES_DIR,
    cache_dir: str | Path = DEFAULT_POOL_CACHE_DIR,
    *,
    min_ante: int = 1,
    max_ante: int = 8,
    max_points_per_run: int = 16,
    max_runs: int | None = None,
    force_rebuild: bool = False,
) -> tuple[StartPool, list[dict[str, Any]]]:
    """Builds (or loads cached) verified `StartPool` + metadata list from scraped trajectories."""
    tdir = Path(trajectories_dir)
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_jsonl = cdir / "pool_states.jsonl"
    manifest_json = cdir / "manifest.json"

    tfiles = sorted(tdir.glob("*_trajectory.json"))
    if max_runs is not None:
        tfiles = tfiles[: int(max_runs)]

    sig = [[p.name, int(p.stat().st_mtime_ns), int(p.stat().st_size)] for p in tfiles]
    pool = StartPool()
    metas: list[dict[str, Any]] = []

    if (
        not force_rebuild
        and cache_jsonl.exists()
        and manifest_json.exists()
    ):
        try:
            man = json.loads(manifest_json.read_text(encoding="utf-8"))
            is_custom = man.get("schema_version") == POOL_SCHEMA_VERSION and man.get("custom") is True
            if is_custom or (
                man.get("schema_version") == POOL_SCHEMA_VERSION
                and man.get("files") == sig
                and man.get("min_ante") == min_ante
                and man.get("max_ante") == max_ante
            ):
                with cache_jsonl.open("r", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        sid = pool.add_state_json(row["state_json"])
                        row_meta = {k: v for k, v in row.items() if k != "state_json"}
                        row_meta["sid"] = sid
                        metas.append(row_meta)
                if len(pool) > 0:
                    return pool, metas
        except Exception:
            pool = StartPool()
            metas = []

    valid_rows: list[dict[str, Any]] = []
    for p in tfiles:
        for entry in extract_pool_entries_from_trajectory(
            p,
            min_ante=min_ante,
            max_ante=max_ante,
            max_points_per_run=max_points_per_run,
        ):
            try:
                sid = pool.add_state_json(entry["state_json"])
            except ValueError:
                continue
            valid_rows.append(entry)
            row_meta = {k: v for k, v in entry.items() if k != "state_json"}
            row_meta["sid"] = sid
            metas.append(row_meta)

    with cache_jsonl.open("w", encoding="utf-8") as f:
        for row in valid_rows:
            f.write(json.dumps(row) + "\n")
    manifest_json.write_text(
        json.dumps(
            {
                "schema_version": POOL_SCHEMA_VERSION,
                "min_ante": min_ante,
                "max_ante": max_ante,
                "count": len(valid_rows),
                "files": sig,
            }
        ),
        encoding="utf-8",
    )
    return pool, metas
