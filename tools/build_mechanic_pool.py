"""Builds a category-balanced mechanic-exposure StartPool from `scraped_start_pool`.

Focuses ~8% reseeded RL starts on rare/under-triggered high-leverage mechanics:
- Filterable 1-card / scaling jokers (`j_dna`, `j_trading`, `j_sixth_sense`, `j_square`,
  `j_obelisk`, `j_wee`, `j_hit_the_road`)
- Pack-skip / placement / boss / copier jokers (`j_red_card`, `j_ceremonial`,
  `j_brainstorm`, `j_certificate`, `j_perkeo`, `j_luchador`)
- Background pivot & economy setups (`4oak_lvl4plus`, `anaglyph_2plus_dbl`)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any

from training.sim.env import StartPool
from training.sim.pool_builder import DEFAULT_POOL_CACHE_DIR, POOL_SCHEMA_VERSION

DEFAULT_OUT_DIR = Path("training/weights/mechanic_start_pool")

TARGET_JOKERS: tuple[str, ...] = (
    "j_dna",
    "j_trading",
    "j_sixth_sense",
    "j_square",
    "j_obelisk",
    "j_red_card",
    "j_ceremonial",
    "j_brainstorm",
    "j_wee",
    "j_hit_the_road",
    "j_certificate",
    "j_perkeo",
    "j_luchador",
    "j_faceless",
    "j_todo_list",
    "j_runner",
    "j_castle",
    "j_burnt",
    "j_superposition",
    "j_vagabond",
    "j_diet_cola",
    "j_invisible",
)


def row_buckets(row: dict[str, Any]) -> list[str]:
    """Returns all target mechanic bucket names matching a serialized pool row."""
    st = json.loads(row["state_json"])
    hits: list[str] = []
    jok_keys = {
        str(j.get("center") or j.get("key") or j.get("kind") or "")
        for j in (st.get("jokers") or [])
    }
    for jk in TARGET_JOKERS:
        if jk in jok_keys:
            hits.append(jk)

    tag_info = st.get("tag_info") or []
    if row.get("deck") == "b_anaglyph":
        n_double = 0
        for ti in tag_info:
            key = str(ti.get("key", "") if isinstance(ti, dict) else ti).lower()
            triggered = bool(ti.get("triggered", False)) if isinstance(ti, dict) else False
            if (not triggered) and ("double" in key):
                n_double += 1
        if n_double >= 2:
            hits.append("anaglyph_2plus_dbl")

    hands = st.get("hands") or {}
    if isinstance(hands, dict):
        fk = hands.get("Four of a Kind")
        lvl = int(fk.get("level", 1)) if isinstance(fk, dict) else 1
        if lvl >= 4:
            hits.append("4oak_lvl4plus")
    return hits


def build_mechanic_pool(
    src_dir: Path = DEFAULT_POOL_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    cap: int = 320,
    min_count: int = 220,
    seed: int = 42,
) -> dict[str, Any]:
    src_jsonl = Path(src_dir) / "pool_states.jsonl"
    if not src_jsonl.exists():
        raise FileNotFoundError(f"Source pool not found: {src_jsonl}")

    rows: list[dict[str, Any]] = []
    buckets: dict[str, list[int]] = defaultdict(list)
    with src_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bks = row_buckets(row)
            if not bks:
                continue
            idx = len(rows)
            rows.append(row)
            for bk in bks:
                buckets[bk].append(idx)

    # Validate every unique candidate state once via StartPool.add_state_json
    pool = StartPool()
    valid_idx: set[int] = set()
    invalid_cnt = 0
    for idx, row in enumerate(rows):
        try:
            pool.add_state_json(row["state_json"])
            valid_idx.add(idx)
        except ValueError:
            invalid_cnt += 1

    rng = random.Random(int(seed))
    selected_entries: list[dict[str, Any]] = []
    raw_bucket_counts: dict[str, int] = {}
    balanced_bucket_counts: dict[str, int] = {}

    for bk in sorted(buckets.keys()):
        idxs = [i for i in buckets[bk] if i in valid_idx]
        raw_bucket_counts[bk] = len(idxs)
        if not idxs:
            balanced_bucket_counts[bk] = 0
            continue
        rng.shuffle(idxs)
        if len(idxs) > cap:
            chosen = idxs[:cap]
        elif len(idxs) < min_count:
            reps, rem = divmod(min_count, len(idxs))
            chosen = idxs * reps + idxs[:rem]
        else:
            chosen = idxs
        balanced_bucket_counts[bk] = len(chosen)
        for i in chosen:
            entry = dict(rows[i])
            entry["mechanic_bucket"] = bk
            selected_entries.append(entry)

    rng.shuffle(selected_entries)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "pool_states.jsonl"
    out_manifest = out_dir / "manifest.json"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for entry in selected_entries:
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")

    unique_selected = len({(e.get("run_id"), e.get("step_idx")) for e in selected_entries})
    manifest = {
        "schema_version": POOL_SCHEMA_VERSION,
        "custom": True,
        "source": str(src_jsonl),
        "count": len(selected_entries),
        "unique_states": unique_selected,
        "invalid_skipped": invalid_cnt,
        "cap": int(cap),
        "min_count": int(min_count),
        "seed": int(seed),
        "raw_bucket_counts": raw_bucket_counts,
        "bucket_counts": balanced_bucket_counts,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build category-balanced mechanic-exposure StartPool.")
    p.add_argument("--src-dir", type=Path, default=DEFAULT_POOL_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--cap", type=int, default=320)
    p.add_argument("--min-count", type=int, default=220)
    p.add_argument("--seed", type=int, default=42)
    ns = p.parse_args()
    man = build_mechanic_pool(ns.src_dir, ns.out_dir, cap=ns.cap, min_count=ns.min_count, seed=ns.seed)
    print(f"[MechanicPool] Wrote {man['count']} entries ({man['unique_states']} unique, {man['invalid_skipped']} invalid skipped) to {ns.out_dir}")
    for bk, cnt in man["bucket_counts"].items():
        print(f"  {bk:<20s} raw={man['raw_bucket_counts'][bk]:>4d} -> balanced={cnt:>4d}")


if __name__ == "__main__":
    main()
