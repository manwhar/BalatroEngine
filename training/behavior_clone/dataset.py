"""Incremental per-VOD compiler, cache, and run-level train/val splitter for Behavior Cloning.

Reads scraped `*_trajectory.json` files strictly read-only, validates every non-corrupted
decision step inside `antezero_sim.BalatroEnv`, caches compiled feature tensors per VOD under
`training/behavior_clone/cache/`, and splits runs deterministically (~90% train / ~10% val by
default) so steps from the same video never leak across splits.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from game.balatro_models import ActionType, BlindName
from game.trajectory_codec import _deserialize_initial_state, apply_delta, deserialize_delta

from ..models.io import build_policy
from ..sim.env import ACTIONS, BalatroEnv, DECKS, SEL_FEATURES, obs_layout
from ..sim.state_bridge import BLIND_NAME_TO_KEY, DECK_TO_KEY, EncodedTransition, encode_step

CACHE_SCHEMA_VERSION = 10
DEFAULT_TRAJECTORIES_DIR = Path("output/prod/trajectories")
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def _full_obs_dim() -> int:
    _, obs_sz = obs_layout()
    return int(obs_sz + len(SEL_FEATURES))

ACTION_FAMILIES: tuple[str, ...] = (
    "PLAY_DECLARED",
    "PLAY_GENERIC",
    "DISCARD",
    "SELECT_BLIND",
    "SKIP_BLIND",
    "REROLL_BOSS",
    "CASH_OUT",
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
    "REORDER_JOKERS",
    "OTHER",
)
_FAM_INDEX = {name: i for i, name in enumerate(ACTION_FAMILIES)}


def classify_action_family(action_name: str) -> str:
    """Maps an AnteZero 152-action name to an interpretable strategic action family."""
    if action_name == "PLAY":
        return "PLAY_GENERIC"
    if action_name.startswith("PLAY_"):
        return "PLAY_DECLARED"
    if action_name == "DISCARD":
        return "DISCARD"
    if action_name == "SELECT_BLIND":
        return "SELECT_BLIND"
    if action_name == "SKIP_BLIND":
        return "SKIP_BLIND"
    if action_name == "REROLL_BOSS":
        return "REROLL_BOSS"
    if action_name == "CASH_OUT":
        return "CASH_OUT"
    if action_name.startswith("BUY_USE_"):
        return "BUY_USE"
    if action_name.startswith("BUY_"):
        return "BUY"
    if action_name == "REROLL":
        return "REROLL_SHOP"
    if action_name == "END_SHOP":
        return "END_SHOP"
    if action_name.startswith("REDEEM_"):
        return "REDEEM"
    if action_name.startswith("OPEN_"):
        return "OPEN_PACK"
    if action_name.startswith("PICK_"):
        return "PICK_PACK"
    if action_name == "SKIP_PACK":
        return "SKIP_PACK"
    if action_name.startswith("SELL_"):
        return "SELL"
    if action_name.startswith("USE_CONS_"):
        return "USE_CONS"
    if action_name == "REORDER_JOKERS" or action_name.startswith("JOKER_"):
        return "REORDER_JOKERS"
    return "OTHER"


ACTION_TO_FAMILY_ID = np.array([_FAM_INDEX[classify_action_family(a)] for a in ACTIONS], dtype=np.int32)


def action_family_name(action_id: int) -> str:
    return ACTION_FAMILIES[int(ACTION_TO_FAMILY_ID[action_id])]


@dataclass(frozen=True, slots=True)
class CompiledVOD:
    """Compiled numpy arrays + accounting stats for a single scraped VOD."""

    video_id: str
    cache_path: Path
    num_samples: int
    raw_steps: int
    clean_steps: int
    skipped_steps: int
    error_steps: int
    error_counts: dict[str, int]
    deck: str
    max_ante: int


# Per-worker singletons initialized inside ProcessPoolExecutor workers
_WORKER_ENV: BalatroEnv | None = None
_WORKER_VMAP: torch.Tensor | None = None
_WORKER_HT: torch.Tensor | None = None


def _get_worker_ctx() -> tuple[BalatroEnv, torch.Tensor, torch.Tensor]:
    global _WORKER_ENV, _WORKER_VMAP, _WORKER_HT
    if _WORKER_ENV is None:
        _WORKER_ENV = BalatroEnv(reorder_mask=True)
        net = build_policy(_WORKER_ENV.groups, "cpu", preset="d256", embed_from="", len_buckets=1)
        _WORKER_VMAP = net.model.sel_vmap
        _WORKER_HT = net.model.sel_ht
    return _WORKER_ENV, _WORKER_VMAP, _WORKER_HT  # type: ignore[return-value]


def _empty_vod_arrays() -> dict[str, np.ndarray]:
    return {
        "x": np.zeros((0, _full_obs_dim()), dtype=np.float32),
        "mask": np.zeros((0, len(ACTIONS)), dtype=np.bool_),
        "action": np.zeros((0,), dtype=np.int32),
        "specs": np.zeros((0, 32, 3), dtype=np.int32),
        "picks": np.zeros((0, 5), dtype=np.int32),
        "pick_masks": np.zeros((0, 5), dtype=np.int32),
        "action_sp": np.zeros((0, 4), dtype=np.int32),
        "ante": np.zeros((0,), dtype=np.int32),
        "family_id": np.zeros((0,), dtype=np.int32),
        "value_target": np.zeros((0,), dtype=np.float32),
        "shop_clean": np.zeros((0,), dtype=np.bool_),
        "deck_id": np.zeros((0,), dtype=np.int32),
    }


def _compile_single_vod(args: tuple[str, str, bool]) -> CompiledVOD:
    traj_str, cache_dir_str, force_rebuild = args
    traj_path = Path(traj_str)
    cache_dir = Path(cache_dir_str)
    video_id = traj_path.stem.removesuffix("_trajectory")
    cache_path = cache_dir / f"{video_id}.npz"
    st = traj_path.stat()
    file_size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)

    if not force_rebuild and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if (
                    int(z["schema_version"][0]) == CACHE_SCHEMA_VERSION
                    and int(z["file_size"][0]) == file_size
                    and int(z["mtime_ns"][0]) == mtime_ns
                    and int(z["x"].shape[1]) == _full_obs_dim()
                ):
                    meta = json.loads(str(z["meta_json"][0]))
                    return CompiledVOD(
                        video_id=video_id,
                        cache_path=cache_path,
                        num_samples=int(z["action"].shape[0]),
                        raw_steps=int(meta["raw_steps"]),
                        clean_steps=int(meta["clean_steps"]),
                        skipped_steps=int(meta["skipped_steps"]),
                        error_steps=int(meta["error_steps"]),
                        error_counts=dict(meta["error_counts"]),
                        deck=str(meta["deck"]),
                        max_ante=int(meta["max_ante"]),
                    )
        except Exception:
            pass

    data = json.loads(traj_path.read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    env, sel_vmap, sel_ht = _get_worker_ctx()

    # Pass 1: replay sequentially to compute forward blind-win return targets
    curr = _deserialize_initial_state(data["initial_state"])
    curr = apply_delta(curr, deserialize_delta(steps[0], prev_state=curr))
    deck_name = curr.deck.value

    transitions_raw: list[tuple[Any, Any, Any]] = []
    blind_win_events: list[int] = [0] * max(1, len(steps))
    ante8_won_bonus = 0.0
    max_ante = int(curr.ante)

    for idx, sd in enumerate(steps[1:], 1):
        pre = curr
        delta = deserialize_delta(sd, prev_state=pre)
        act = delta.action
        curr = apply_delta(pre, delta)
        max_ante = max(max_ante, int(curr.ante))
        transitions_raw.append((pre, act, curr))
        if (act is not None and act.type == ActionType.END_ROUND) or (curr.round_won and not pre.round_won):
            blind_win_events[idx] = 1
            if pre.ante == 8 and pre.current_blind not in (BlindName.SMALL, BlindName.BIG):
                ante8_won_bonus = math.log10(max(10.0, float(curr.current_chips or 10.0)))

    # Suffix sum of blinds won after each step index
    suffix_returns = [0.0] * (len(steps) + 1)
    running = ante8_won_bonus
    for idx in range(len(steps) - 1, -1, -1):
        suffix_returns[idx] = running
        running += float(blind_win_events[idx])

    # Pass 2: validate & encode clean steps against antezero_sim
    encoded: list[EncodedTransition] = []
    err_counts: Counter[str] = Counter()
    clean_steps = 0
    skipped_steps = 0
    error_steps = 0
    seen_bosses: dict[str, int] = {}
    last_boss_ante = -1

    for idx, (pre, act, post) in enumerate(transitions_raw, 1):
        if pre.boss_blind is not None and int(pre.ante) != last_boss_ante:
            bkey = BLIND_NAME_TO_KEY.get(pre.boss_blind)
            if bkey:
                seen_bosses[bkey] = seen_bosses.get(bkey, 0) + 1
            last_boss_ante = int(pre.ante)
        if act is None:
            continue
        if (act.metadata or {}).get("corrupted"):
            continue
        clean_steps += 1
        items, err = encode_step(
            env,
            pre,
            act,
            post_state=post,
            value_target=suffix_returns[idx - 1],
            sel_vmap=sel_vmap,
            sel_ht=sel_ht,
            bosses_used=dict(seen_bosses),
        )
        if err is not None:
            error_steps += 1
            err_counts[err] += 1
        elif items:
            encoded.extend(items)
        else:
            skipped_steps += 1

    deck_key = DECK_TO_KEY.get(curr.deck, "b_red")
    deck_idx = DECKS.index(deck_key) if deck_key in DECKS else 0
    if encoded:
        arrays = {
            "x": np.stack([t.x for t in encoded]).astype(np.float32),
            "mask": np.stack([t.mask for t in encoded]).astype(np.bool_),
            "action": np.array([t.action for t in encoded], dtype=np.int32),
            "specs": np.stack([t.specs for t in encoded]).astype(np.int32),
            "picks": np.stack([t.picks for t in encoded]).astype(np.int32),
            "pick_masks": np.stack([t.pick_masks for t in encoded]).astype(np.int32),
            "action_sp": np.stack([t.action_vec_sp for t in encoded]).astype(np.int32),
            "ante": np.array([t.ante for t in encoded], dtype=np.int32),
            "family_id": ACTION_TO_FAMILY_ID[np.array([t.action for t in encoded], dtype=np.int32)],
            "value_target": np.array([t.value_target for t in encoded], dtype=np.float32),
            "shop_clean": np.array([bool(t.shop_clean) for t in encoded], dtype=np.bool_),
            "deck_id": np.full((len(encoded),), deck_idx, dtype=np.int32),
        }
    else:
        arrays = _empty_vod_arrays()

    meta_payload = {
        "raw_steps": max(0, len(steps) - 1),
        "clean_steps": clean_steps,
        "skipped_steps": skipped_steps,
        "error_steps": error_steps,
        "error_counts": dict(err_counts),
        "deck": deck_name,
        "max_ante": max_ante,
    }

    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        **arrays,
        schema_version=np.array([CACHE_SCHEMA_VERSION], dtype=np.int64),
        file_size=np.array([file_size], dtype=np.int64),
        mtime_ns=np.array([mtime_ns], dtype=np.int64),
        meta_json=np.array([json.dumps(meta_payload)]),
    )
    os.replace(tmp_path, cache_path)
    return CompiledVOD(
        video_id=video_id,
        cache_path=cache_path,
        num_samples=int(arrays["action"].shape[0]),
        raw_steps=meta_payload["raw_steps"],
        clean_steps=clean_steps,
        skipped_steps=skipped_steps,
        error_steps=error_steps,
        error_counts=dict(err_counts),
        deck=deck_name,
        max_ante=max_ante,
    )


@dataclass(frozen=True, slots=True)
class BCBatch:
    """Single minibatch on the target device."""

    x: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    picks: torch.Tensor
    pick_masks: torch.Tensor
    action_sp: torch.Tensor
    ante: torch.Tensor
    family_id: torch.Tensor
    value_target: torch.Tensor
    shop_clean: torch.Tensor
    deck_id: torch.Tensor


def _alloc_cpu_tensor(shape: tuple[int, ...], dtype: torch.dtype, *, pin: bool = False) -> torch.Tensor:
    """Allocates a CPU tensor, falling back to pageable RAM if WSL2/CUDA pinned allocation OOMs."""
    if pin and torch.cuda.is_available():
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except Exception:
            pass
    return torch.empty(shape, dtype=dtype)


class BCDataset:
    """In-memory Behavior Cloning dataset backed by CPU tensors (pinned when requested & available)."""

    def __init__(self, vods: list[CompiledVOD], *, pin_memory: bool = False) -> None:
        self.vods = [v for v in vods if v.num_samples > 0]
        total = sum(v.num_samples for v in self.vods)
        self.n = total
        n_act = len(ACTIONS)
        obs_dim = _full_obs_dim()

        pin = bool(pin_memory and torch.cuda.is_available())
        self.x = _alloc_cpu_tensor((total, obs_dim), torch.float32, pin=pin)
        self.mask = torch.empty((total, n_act), dtype=torch.bool)
        self.action = torch.empty((total,), dtype=torch.long)
        self.picks = torch.empty((total, 5), dtype=torch.long)
        self.pick_masks = torch.empty((total, 5), dtype=torch.int32)
        self.action_sp = torch.empty((total, 4), dtype=torch.long)
        self.ante = torch.empty((total,), dtype=torch.long)
        self.family_id = torch.empty((total,), dtype=torch.long)
        self.value_target = torch.empty((total,), dtype=torch.float32)
        self.shop_clean = torch.ones((total,), dtype=torch.bool)
        self.deck_id = torch.zeros((total,), dtype=torch.long)

        off = 0
        for v in self.vods:
            with np.load(v.cache_path, allow_pickle=False) as z:
                m = int(z["action"].shape[0])
                if m == 0:
                    continue
                self.x[off : off + m].copy_(torch.from_numpy(z["x"]))
                self.mask[off : off + m].copy_(torch.from_numpy(z["mask"]))
                self.action[off : off + m].copy_(torch.from_numpy(z["action"].astype(np.int64)))
                self.picks[off : off + m].copy_(torch.from_numpy(z["picks"].astype(np.int64)))
                self.pick_masks[off : off + m].copy_(torch.from_numpy(z["pick_masks"]))
                self.action_sp[off : off + m].copy_(torch.from_numpy(z["action_sp"].astype(np.int64)))
                self.ante[off : off + m].copy_(torch.from_numpy(z["ante"].astype(np.int64)))
                self.family_id[off : off + m].copy_(torch.from_numpy(z["family_id"].astype(np.int64)))
                self.value_target[off : off + m].copy_(torch.from_numpy(z["value_target"]))
                if "shop_clean" in z:
                    self.shop_clean[off : off + m].copy_(torch.from_numpy(z["shop_clean"].astype(np.bool_)))
                if "deck_id" in z:
                    self.deck_id[off : off + m].copy_(torch.from_numpy(z["deck_id"].astype(np.int64)))
                off += m

    def __len__(self) -> int:
        return self.n

    def save_binary(self, bundle_dir: Path, prefix: str) -> None:
        """Writes all tensors as raw contiguous binary files for zero-pickle fast reload."""
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "x",
            "mask",
            "action",
            "picks",
            "pick_masks",
            "action_sp",
            "ante",
            "family_id",
            "value_target",
            "shop_clean",
            "deck_id",
        ):
            t: torch.Tensor = getattr(self, name)
            tmp = bundle_dir / f"{prefix}_{name}.bin.tmp"
            dst = bundle_dir / f"{prefix}_{name}.bin"
            t.contiguous().numpy().tofile(tmp)
            os.replace(tmp, dst)

    @classmethod
    def load_binary(cls, bundle_dir: Path, prefix: str, n: int, *, pin_memory: bool = False) -> "BCDataset":
        """Loads a pre-merged binary split directly into CPU memory via sequential `readinto`."""
        obj = cls.__new__(cls)
        obj.vods = []
        obj.n = int(n)
        n_act = len(ACTIONS)
        obs_dim = _full_obs_dim()
        pin = bool(pin_memory and torch.cuda.is_available())
        specs: tuple[tuple[str, tuple[int, ...], torch.dtype, bool], ...] = (
            ("x", (obj.n, obs_dim), torch.float32, pin),
            ("mask", (obj.n, n_act), torch.bool, False),
            ("action", (obj.n,), torch.long, False),
            ("picks", (obj.n, 5), torch.long, False),
            ("pick_masks", (obj.n, 5), torch.int32, False),
            ("action_sp", (obj.n, 4), torch.long, False),
            ("ante", (obj.n,), torch.long, False),
            ("family_id", (obj.n,), torch.long, False),
            ("value_target", (obj.n,), torch.float32, False),
            ("shop_clean", (obj.n,), torch.bool, False),
            ("deck_id", (obj.n,), torch.long, False),
        )
        for name, shape, dtype, use_pin in specs:
            t = _alloc_cpu_tensor(shape, dtype, pin=use_pin)
            if obj.n > 0:
                fpath = bundle_dir / f"{prefix}_{name}.bin"
                nbytes = t.numel() * t.element_size()
                buf = memoryview(t.numpy()).cast("B")
                with fpath.open("rb") as fh:
                    got = fh.readinto(buf)
                if got != nbytes:
                    raise IOError(f"Short read on {fpath}: expected {nbytes} bytes, got {got}")
            setattr(obj, name, t)
        return obj

    def slice_to(self, idx: torch.Tensor, device: torch.device, *, pgather=None) -> BCBatch:
        """Transfers minibatch `idx` (CPU long tensor) to `device` using pinned gather if available."""
        idx_cpu = idx.cpu() if idx.device.type != "cpu" else idx
        if pgather is not None and device.type == "cuda":
            xb = pgather(self.x, idx_cpu)
        else:
            xb = self.x[idx_cpu].to(device, non_blocking=True)
        return BCBatch(
            x=xb,
            mask=self.mask[idx_cpu].to(device, non_blocking=True),
            action=self.action[idx_cpu].to(device, non_blocking=True),
            picks=self.picks[idx_cpu].to(device, non_blocking=True),
            pick_masks=self.pick_masks[idx_cpu].to(device, non_blocking=True),
            action_sp=self.action_sp[idx_cpu].to(device, non_blocking=True),
            ante=self.ante[idx_cpu].to(device, non_blocking=True),
            family_id=self.family_id[idx_cpu].to(device, non_blocking=True),
            value_target=self.value_target[idx_cpu].to(device, non_blocking=True),
            shop_clean=self.shop_clean[idx_cpu].to(device, non_blocking=True),
            deck_id=self.deck_id[idx_cpu].to(device, non_blocking=True),
        )


@dataclass(frozen=True, slots=True)
class BCDatasetSummary:
    total_vods: int
    train_vods: int
    val_vods: int
    train_samples: int
    val_samples: int
    clean_steps: int
    error_steps: int
    skipped_steps: int
    top_errors: list[tuple[str, int]]
    val_video_ids: tuple[str, ...]


def _dataset_fingerprint(
    tfiles: list[Path],
    *,
    val_split: float,
    seed: int,
    max_runs: int | None,
) -> str:
    """Computes a fast SHA-256 fingerprint over schema, obs dim, reorder_mask, split config, and trajectories."""
    h = hashlib.sha256()
    h.update(f"v={CACHE_SCHEMA_VERSION}|obs={_full_obs_dim()}|rm=1|val={val_split:.6f}|seed={int(seed)}|max={max_runs}\n".encode("utf-8"))
    for p in tfiles:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def build_bc_datasets(
    trajectories_dir: str | Path = DEFAULT_TRAJECTORIES_DIR,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    val_split: float = 0.10,
    seed: int = 42,
    max_runs: int | None = None,
    workers: int | None = None,
    force_rebuild: bool = False,
    pin_memory: bool = False,
) -> tuple[BCDataset, BCDataset, BCDatasetSummary]:
    """Compiles all trajectories into incremental cache + fast merged binary bundle (~1-3s reload)."""
    tdir = Path(trajectories_dir)
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    tfiles = sorted(tdir.glob("*_trajectory.json"))
    if max_runs is not None:
        tfiles = tfiles[: int(max_runs)]
    if not tfiles:
        raise FileNotFoundError(f"No *_trajectory.json files found in {tdir}")

    # Fast path: load pre-merged raw binary bundle directly into pinned RAM (~1-3s for 500 VODs)
    fp = _dataset_fingerprint(tfiles, val_split=val_split, seed=seed, max_runs=max_runs)
    bundle_dir = cdir / "merged_bundle"
    manifest_path = bundle_dir / "manifest.json"
    if not force_rebuild and manifest_path.exists():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                man.get("fingerprint") == fp
                and man.get("schema_version") == CACHE_SCHEMA_VERSION
                and man.get("obs_dim") == _full_obs_dim()
            ):
                s = man["summary"]
                summary = BCDatasetSummary(
                    total_vods=int(s["total_vods"]),
                    train_vods=int(s["train_vods"]),
                    val_vods=int(s["val_vods"]),
                    train_samples=int(s["train_samples"]),
                    val_samples=int(s["val_samples"]),
                    clean_steps=int(s["clean_steps"]),
                    error_steps=int(s["error_steps"]),
                    skipped_steps=int(s["skipped_steps"]),
                    top_errors=[(str(k), int(v)) for k, v in s["top_errors"]],
                    val_video_ids=tuple(str(v) for v in s["val_video_ids"]),
                )
                train_ds = BCDataset.load_binary(bundle_dir, "train", summary.train_samples, pin_memory=pin_memory)
                val_ds = BCDataset.load_binary(bundle_dir, "val", summary.val_samples, pin_memory=pin_memory)
                return train_ds, val_ds, summary
        except Exception:
            pass  # fall through to incremental compile and refresh the bundle cleanly

    n_workers = workers if workers is not None else min(max(1, (os.cpu_count() or 8) - 2), 14, len(tfiles))
    tasks = [(str(p), str(cdir), bool(force_rebuild)) for p in tfiles]
    compiled: list[CompiledVOD] = []
    if n_workers <= 1 or len(tasks) <= 4:
        for t in tasks:
            compiled.append(_compile_single_vod(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futs = [pool.submit(_compile_single_vod, t) for t in tasks]
            for f in as_completed(futs):
                compiled.append(f.result())

    compiled.sort(key=lambda v: v.video_id)
    nonempty = [v for v in compiled if v.num_samples > 0]
    if len(nonempty) < 2 and len(compiled) >= 2:
        raise RuntimeError("Insufficient valid VODs with >0 encoded steps")

    rng = random.Random(int(seed))
    shuffled = list(nonempty)
    rng.shuffle(shuffled)
    if len(shuffled) >= 2 and val_split > 0:
        n_val = max(1, int(round(len(shuffled) * float(val_split))))
        n_val = min(n_val, len(shuffled) - 1)
    else:
        n_val = 0
    val_vods = sorted(shuffled[:n_val], key=lambda v: v.video_id)
    train_vods = sorted(shuffled[n_val:], key=lambda v: v.video_id)

    train_ds = BCDataset(train_vods, pin_memory=pin_memory)
    val_ds = BCDataset(val_vods, pin_memory=pin_memory)

    agg_errs: Counter[str] = Counter()
    for v in compiled:
        agg_errs.update(v.error_counts)

    summary = BCDatasetSummary(
        total_vods=len(compiled),
        train_vods=len(train_vods),
        val_vods=len(val_vods),
        train_samples=len(train_ds),
        val_samples=len(val_ds),
        clean_steps=sum(v.clean_steps for v in compiled),
        error_steps=sum(v.error_steps for v in compiled),
        skipped_steps=sum(v.skipped_steps for v in compiled),
        top_errors=agg_errs.most_common(12),
        val_video_ids=tuple(v.video_id for v in val_vods),
    )

    # Persist merged binary bundle atomically so subsequent runs load in ~1-3s instead of ~2 min
    try:
        train_ds.save_binary(bundle_dir, "train")
        val_ds.save_binary(bundle_dir, "val")
        tmp_man = manifest_path.with_suffix(".json.tmp")
        tmp_man.write_text(
            json.dumps(
                {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "obs_dim": _full_obs_dim(),
                    "fingerprint": fp,
                    "summary": asdict(summary),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_man, manifest_path)
    except Exception:
        pass

    return train_ds, val_ds, summary


def main() -> None:
    """Standalone CLI to precompile trajectories into the fast binary BC bundle."""
    p = argparse.ArgumentParser(description="Precompile scraped VOD trajectories into the fast BC binary bundle.")
    p.add_argument("--trajectories-dir", default=str(DEFAULT_TRAJECTORIES_DIR))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--val-split", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-runs", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--force-rebuild", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    train_ds, val_ds, summary = build_bc_datasets(
        args.trajectories_dir,
        args.cache_dir,
        val_split=args.val_split,
        seed=args.seed,
        max_runs=args.max_runs,
        workers=args.workers,
        force_rebuild=args.force_rebuild,
        pin_memory=False,
    )
    dt = time.perf_counter() - t0
    print(
        f"[BC-Cache] Ready in {dt:.2f}s | {summary.total_vods} VODs | "
        f"Train: {summary.train_vods} ({len(train_ds):,}) | Val: {summary.val_vods} ({len(val_ds):,}) | "
        f"Bundle: {Path(args.cache_dir) / 'merged_bundle'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
