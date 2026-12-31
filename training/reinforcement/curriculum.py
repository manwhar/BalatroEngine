"""Curriculum and scraped start-pool mixer for RL and Critic Warmup.

Maintains two-step ahead scheduling (`cur` active episode, `nxt` queued in `BalatroVecEnv`)
so Rust auto-resets seamlessly choose between fresh Gold Stake runs (~80%) and random
scraped trajectory mid-run states (~20%) with fresh random seeds (`reseed=True` ->
`resample_hidden`), preventing seed memorization while reporting Fresh vs Pool stats
independently.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..sim.env import BalatroVecEnv, DECKS, StartPool
from ..sim.pool_builder import build_scraped_start_pool
from .config import DEFAULT_STAKE_WEIGHTS, STAKE_NAMES, combo_weight_table, default_combo_weights


@dataclass(frozen=True, slots=True)
class EpisodeMeta:
    deck: str
    stake: int
    is_pool: bool
    start_ante: int


class TaskCurriculum:
    """Mixes all-15-deck multi-stake runs (weighted toward Gold) with `start_frac` reseeded scraped states."""

    def __init__(
        self,
        env: BalatroVecEnv,
        *,
        seed: int = 0,
        stake: int = 8,
        stake_only: int = 0,
        stake_weights: Sequence[float] = DEFAULT_STAKE_WEIGHTS,
        emphasize_hard_decks: bool = True,
        decks: Sequence[str] | str | None = None,
        start_frac: float = 0.20,
        start_reseed: bool = True,
        trajectories_dir: str | None = None,
        pool_cache_dir: str | None = None,
        start_min_ante: int = 1,
        start_max_ante: int = 8,
        max_points_per_run: int = 16,
        max_pool_runs: int | None = None,
        pool_override: tuple[StartPool, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.env = env
        self.n = env.n
        self.rng = np.random.default_rng(int(seed) + 17)
        self.stake = int(stake)
        self.stake_only = int(stake_only)
        self.stake_weights = tuple(float(w) for w in stake_weights)
        self.start_frac = float(start_frac)
        self.start_reseed = bool(start_reseed)

        cw = default_combo_weights(stake_weights=self.stake_weights, emphasize_hard_decks=emphasize_hard_decks)
        table = combo_weight_table(cw, stake_only=self.stake_only)
        allow_d: set[str] = set()
        if decks:
            raw_d = [x.strip() for x in decks.split(",")] if isinstance(decks, str) else [str(x).strip() for x in decks]
            allow_d = {x for x in raw_d if x}
            if allow_d:
                unknown = sorted(allow_d - set(DECKS))
                if unknown:
                    raise ValueError(f"Unknown deck(s) in --decks: {unknown} (expected subset of {list(DECKS)})")
                table = [row for row in table if row[0][0] in allow_d]
        self.combos = [c for c, _ in table]
        w = np.array([wt for _, wt in table], dtype=np.float64)
        self.combo_probs = w / w.sum()

        self.pool: StartPool | None = None
        self.points: list[dict[str, Any]] = []
        if self.start_frac > 0.0:
            if pool_override is not None:
                self.pool, self.points = pool_override
            elif trajectories_dir is not None and pool_cache_dir is not None:
                self.pool, self.points = build_scraped_start_pool(
                    trajectories_dir=trajectories_dir,
                    cache_dir=pool_cache_dir,
                    min_ante=start_min_ante,
                    max_ante=start_max_ante,
                    max_points_per_run=max_points_per_run,
                    max_runs=max_pool_runs,
                )
            if self.points and allow_d:
                self.points = [pt for pt in self.points if str(pt.get("deck", "")) in allow_d]
            if self.points and self.stake_only > 0:
                self.points = [pt for pt in self.points if int(pt.get("stake", self.stake)) == self.stake_only]
            if not self.points:
                print("[Curriculum] Warning: empty StartPool; falling back to 100% fresh starts.", flush=True)
                self.start_frac = 0.0

        self.cur: list[EpisodeMeta] = [EpisodeMeta(DECKS[0], self.stake, False, 1) for _ in range(self.n)]
        self.nxt: list[EpisodeMeta] = [EpisodeMeta(DECKS[0], self.stake, False, 1) for _ in range(self.n)]
        self._is_pool = np.zeros(self.n, dtype=bool)

        # Rolling statistics split cleanly between Fresh Ante-1 starts and Pool-Seeded starts
        self.fresh_recent: deque[tuple[int, int, str, int]] = deque(maxlen=2000)
        self.pool_recent: deque[tuple[int, int, int]] = deque(maxlen=2000)
        self.deck_recent: dict[str, deque[int]] = {d: deque(maxlen=400) for d in DECKS}
        self.stake_recent: dict[int, deque[int]] = {s: deque(maxlen=600) for s in range(1, 9)}
        self.stake_games_total: dict[int, int] = {s: 0 for s in range(1, 9)}
        self.total_fresh_games = 0
        self.total_pool_games = 0

    @property
    def cur_is_pool_mask(self) -> np.ndarray:
        return self._is_pool

    def _assign_next(self, i: int) -> None:
        if self.pool is not None and self.points and self.rng.random() < self.start_frac:
            pt = self.points[int(self.rng.integers(len(self.points)))]
            self.env.set_start(i, self.pool, int(pt["sid"]), self.start_reseed)
            self.nxt[i] = EpisodeMeta(
                deck=str(pt.get("deck", "b_red")),
                stake=int(pt.get("stake", self.stake)),
                is_pool=True,
                start_ante=int(pt.get("ante", 1)),
            )
        else:
            c_idx = int(self.rng.choice(len(self.combos), p=self.combo_probs))
            deck, st = self.combos[c_idx]
            self.env.set_start(i, None, -1, self.start_reseed)
            self.env.set_deck(i, deck, st)
            self.nxt[i] = EpisodeMeta(deck=deck, stake=st, is_pool=False, start_ante=1)

    def set_start_frac(self, frac: float) -> None:
        self.start_frac = float(frac) if (self.pool is not None and self.points) else 0.0

    def start(self) -> None:
        """Schedules episode 0 for every env before the initial `env.reset()`."""
        for i in range(self.n):
            self._assign_next(i)
            self.cur[i] = self.nxt[i]
            self._is_pool[i] = self.cur[i].is_pool

    def after_reset(self) -> None:
        """Schedules episode 1 (`nxt`) immediately after initial `env.reset()`."""
        for i in range(self.n):
            self._assign_next(i)

    def random_seeds(self, seed_rng: np.random.Generator) -> np.ndarray:
        """Draws fresh random 64-bit RNG seeds so neither fresh nor pooled runs repeat."""
        return seed_rng.integers(1, np.iinfo(np.uint64).max // 2, size=self.n, dtype=np.uint64)

    def game_over(self, i: int, won: bool, end_ante: int) -> EpisodeMeta:
        """Records finished episode for env `i`, promotes `nxt` -> `cur`, and queues next."""
        finished = self.cur[i]
        if finished.is_pool:
            self.total_pool_games += 1
            self.pool_recent.append((1 if won else 0, int(end_ante), finished.start_ante))
        else:
            self.total_fresh_games += 1
            w_int = 1 if won else 0
            st_i = max(1, min(8, int(finished.stake)))
            self.fresh_recent.append((w_int, int(end_ante), finished.deck, st_i))
            if finished.deck in self.deck_recent:
                self.deck_recent[finished.deck].append(w_int)
            self.stake_recent[st_i].append(w_int)
            self.stake_games_total[st_i] += 1
        self.cur[i] = self.nxt[i]
        self._is_pool[i] = self.cur[i].is_pool
        self._assign_next(i)
        return finished

    def rolling_stats(self) -> dict[str, Any]:
        """Returns uninflated fresh-Ante-1 metrics, per-stake breakdown, and pooled-start metrics."""
        fw = sum(w for w, _, _, _ in self.fresh_recent)
        fa = sum(a for _, a, _, _ in self.fresh_recent)
        nf = len(self.fresh_recent)

        gold_recent = [(w, a) for w, a, _, st in self.fresh_recent if st == 8]
        ng = len(gold_recent)

        pw = sum(w for w, _, _ in self.pool_recent)
        pa = sum(a for _, a, _ in self.pool_recent)
        pgain = sum(max(0, a - sa) for _, a, sa in self.pool_recent)
        np_ = len(self.pool_recent)

        total_recent = nf + np_
        deck_wr = {d: (sum(q) / len(q)) for d, q in self.deck_recent.items() if len(q) > 0}
        stake_wr = {
            STAKE_NAMES[s - 1]: (sum(self.stake_recent[s]) / len(self.stake_recent[s]))
            for s in range(1, 9)
            if len(self.stake_recent[s]) > 0
        }
        stake_shares = {
            STAKE_NAMES[s - 1]: (self.stake_games_total[s] / max(1, self.total_fresh_games))
            for s in range(1, 9)
        }
        return {
            "win_fresh": (fw / nf) if nf > 0 else float("nan"),
            "win_fresh_gold": (sum(w for w, _ in gold_recent) / ng) if ng > 0 else float("nan"),
            "ante_fresh": (fa / nf) if nf > 0 else float("nan"),
            "ante_fresh_gold": (sum(a for _, a in gold_recent) / ng) if ng > 0 else float("nan"),
            "win_pool": (pw / np_) if np_ > 0 else float("nan"),
            "ante_pool": (pa / np_) if np_ > 0 else float("nan"),
            "ante_gain_pool": (pgain / np_) if np_ > 0 else float("nan"),
            "start_share": (np_ / total_recent) if total_recent > 0 else float(self.start_frac),
            "fresh_games_total": self.total_fresh_games,
            "pool_games_total": self.total_pool_games,
            "deck_win_rates": deck_wr,
            "stake_win_rates": stake_wr,
            "stake_shares": stake_shares,
        }
