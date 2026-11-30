"""CLI tool to sample `n` random VOD URLs and process them into `output/prod/`."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vod_pipeline.metadata import extract_video_id
from vod_pipeline.runner import PipelineConfig, load_processed_runs, run_batch_pipeline


def _load_urls_from_file(urls_file: Path) -> list[str]:
    urls: list[str] = []
    with urls_file.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                urls.append(stripped)
    return urls


def select_random_urls(
    urls: Sequence[str],
    n: int,
    *,
    processed_ids: set[str] | None = None,
    reprocess: bool = False,
    rng_seed: int | None = None,
) -> list[str]:
    """Deduplicates `urls` by video ID, filters processed IDs unless `reprocess=True`, and samples `n`."""
    if n <= 0:
        return []
    seen_ids: set[str] = set()
    candidates: list[str] = []
    blocked = set() if reprocess else (processed_ids or set())
    for raw in urls:
        url = raw.strip()
        if not url or url.startswith("#"):
            continue
        vid = extract_video_id(url)
        if vid in seen_ids or vid in blocked:
            continue
        seen_ids.add(vid)
        candidates.append(url)
    k = min(max(0, int(n)), len(candidates))
    if k == 0:
        return []
    return random.Random(rng_seed).sample(candidates, k)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Randomly sample n VOD URLs from assets/urls.txt and run the full pipeline into output/prod/."
    )
    p.add_argument("n", type=int, help="Number of randomly selected videos to process")
    p.add_argument("--urls-file", type=str, default="assets/urls.txt")
    p.add_argument("--output-dir", type=str, default="output/prod")
    p.add_argument("--rng-seed", type=int, default=None, help="Optional RNG seed for reproducible sampling")
    p.add_argument(
        "--reprocess",
        action="store_true",
        help="Include and reprocess videos already present in processed_runs.json / trajectories",
    )
    p.add_argument(
        "--min-duration-minutes",
        type=float,
        default=30.0,
        help="Skip videos shorter than this duration in minutes (default: 30; set 0 to disable)",
    )
    p.add_argument("--stage1-workers", type=int, default=2)
    p.add_argument("--download-workers", type=int, default=3)
    p.add_argument("--max-backlog", type=int, default=5)
    p.add_argument("--keep-videos", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--allow-ocr-seed-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--expressive", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    urls_path = Path(args.urls_file)
    output_dir = Path(args.output_dir)
    all_urls = _load_urls_from_file(urls_path)

    registry = load_processed_runs(output_dir / "processed_runs.json")
    processed_ids: set[str] = set(registry.keys())
    traj_dir = output_dir / "trajectories"
    if traj_dir.exists():
        for tp in traj_dir.glob("*_trajectory.json"):
            if tp.is_file() and tp.stat().st_size > 0:
                processed_ids.add(tp.name.removesuffix("_trajectory.json"))

    selected = select_random_urls(
        all_urls,
        args.n,
        processed_ids=processed_ids,
        reprocess=bool(args.reprocess),
        rng_seed=args.rng_seed,
    )
    print(
        f"[run_random_vods] Sampled {len(selected)}/{args.n} URLs from {urls_path} "
        f"(excluded {len(processed_ids) if not args.reprocess else 0} already processed) -> {output_dir}"
    )
    if not selected:
        return 0

    cfg = PipelineConfig(
        work_dir=output_dir,
        max_backlog=max(1, int(args.max_backlog)),
        download_workers=max(1, int(args.download_workers)),
        stage1_workers=max(1, int(args.stage1_workers)),
        keep_videos=bool(args.keep_videos),
        resume=not bool(args.reprocess),
        dry_run=bool(args.dry_run),
        allow_ocr_seed_fallback=bool(args.allow_ocr_seed_fallback),
        min_duration_sec=max(0.0, float(args.min_duration_minutes) * 60.0),
        expressive=bool(args.expressive),
    )
    run_batch_pipeline(selected, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
