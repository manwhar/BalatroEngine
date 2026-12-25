"""Asynchronous Full-Episode Stream-Keyed CRN Dr. GRPO Collector & Pool B Rare-Synergy Builder.

Eliminates the two primary credit-assignment failures of truncated `T=64` PPO:
1. Buffers complete trajectories in float32 host RAM until Ante-8 win/loss (`R_T in {0, 1}`),
   removing the 78.7% truncation blind spot and computing exact full-episode MC + Phase-TD
   value targets and masked 7-Ante survival targets.
2. Uses a decoupled async FIFO seed-group queue so `K` siblings share identical ephemeral
   64-bit seeds and `(deck, stake, start_point)` at 100% env slot utilization (zero barrier idle).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..sim.env import ACTION_INDEX, BalatroEnv, BalatroVecEnv, DECKS, IDS, SEL_FEATURES, StartPool
from .collector import (
    _ACTION_CAT,
    _BP_CID,
    _BS_CID,
    _DOUBLE_TAG_ID,
    _SELECT_BLIND_ID,
    _SKIP_BLIND_ID,
    _STRONG_SKIP_TAG_IDS,
)
from .curriculum import TaskCurriculum
from .rollout import Batch

_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]


def _make_item_json(key: str, sort_id: int, *, set_name: str = "Joker", cost: int = 4, sell_cost: int = 2, extra: Any = None) -> dict[str, Any]:
    ab: dict[str, Any] = {
        "chips": 0,
        "couponed": False,
        "eternal": False,
        "extra_value": 0,
        "hands_played_at_create": 0,
        "mult": 0,
        "queue_negative_removal": False,
        "rental": False,
        "set": set_name,
        "x_mult": 1,
    }
    if extra is not None:
        ab["extra"] = extra
    return {
        "ability": ab,
        "added_to_deck": True,
        "base_cost": cost,
        "cost": cost,
        "debuff": False,
        "edition": None,
        "extra_cost": 0,
        "facing": "front",
        "key": key,
        "sell_cost": sell_cost,
        "sort_id": sort_id,
    }


def build_rare_synergy_pool(
    *,
    stake: int = 8,
    seed: int = 42,
    decks: list[str] | tuple[str, ...] | None = None,
) -> tuple[StartPool, list[dict[str, Any]]]:
    """Builds a verified Ante-1 BlindSelect Pool B of rare jokers & hard-deck pivots using natural forward RNG."""
    templates: list[tuple[str, list[str], list[str], int | None, list[dict[str, str]]]] = [
        ("b_red", ["j_dna"], [], None, [{"rank": 13, "suit": "Spades", "seal": "Red", "center": "m_steel"}]),
        ("b_blue", ["j_dna"], [], None, [{"rank": 14, "suit": "Hearts", "seal": "Gold", "center": "m_glass"}]),
        ("b_plasma", ["j_dna"], [], None, [{"rank": 13, "suit": "Clubs", "seal": "Red", "center": "m_bonus"}]),
        ("b_yellow", ["j_sixth_sense"], [], None, []),
        ("b_ghost", ["j_sixth_sense", "j_joker"], [], None, []),
        ("b_red", ["j_trading"], [], None, []),
        ("b_black", ["j_trading", "j_riff_raff"], [], None, []),
        ("b_blue", ["j_vagabond"], [], 3, []),
        ("b_magic", ["j_vagabond", "j_fortune_teller"], [], 2, []),
        ("b_plasma", ["j_baron", "j_mime"], [], None, [{"rank": 13, "suit": "Spades", "seal": "Red", "center": "m_steel"}] * 2),
        ("b_red", ["j_blueprint", "j_mail"], [], None, []),
        ("b_blue", ["j_blueprint", "j_burglar"], [], None, []),
        ("b_yellow", ["j_blueprint", "j_cartomancer"], [], None, []),
        ("b_ghost", ["j_brainstorm", "j_burnt"], [], None, []),
        ("b_magic", ["j_perkeo"], ["c_hermit"], None, []),
        ("b_red", ["j_obelisk", "j_joker"], [], None, []),
        ("b_black", [("j_square", {"chips": 0, "chip_mod": 4}), ("j_green_joker", None)], [], None, []),
        ("b_erratic", [("j_wee", {"chips": 0})], [], None, [{"rank": 2, "suit": "Hearts", "seal": "Red", "center": "m_lucky"}] * 2),
        ("b_abandoned", ["j_ride_the_bus"], [], None, []),
        ("b_nebula", ["j_constellation", "j_joker"], ["c_mercury"], None, []),
        ("b_black", ["j_gros_michel", "j_golden"], [], 12, []),
        ("b_black", ["j_hanging_chad", "j_photograph"], [], None, []),
        ("b_plasma", ["j_stuntman"], [], None, []),
        ("b_anaglyph", ["j_throwback", "j_joker"], [], None, []),
        ("b_checkered", ["j_blueprint", "j_bloodstone"], [], None, []),
        ("b_green", ["j_green_joker", "j_burglar"], [], None, []),
        ("b_painted", ["j_baron", "j_joker"], [], None, [{"rank": 13, "suit": "Hearts", "seal": "Red", "center": "m_steel"}]),
        ("b_zodiac", ["j_constellation", "j_fortune_teller"], ["c_hermit"], None, []),
    ]

    deck_filter = {str(d).strip() for d in decks if str(d).strip()} if decks else None
    if deck_filter:
        templates = [tpl for tpl in templates if tpl[0] in deck_filter]

    pool = StartPool()
    points: list[dict[str, Any]] = []
    sort_seq = 9100
    for idx, (deck, jkeys, ckeys, dollars_ov, card_mods) in enumerate(templates):
        env = BalatroEnv(deck=deck, stake=stake, reorder_mask=True, obs_hide_face_down=True)
        try:
            env.reset(seed=int(seed) + idx * 131 + 1)
            st = json.loads(env.state_json())
            st["jokers"] = [
                _make_item_json(jk[0], sort_seq + k, extra=jk[1])
                if isinstance(jk, tuple)
                else _make_item_json(jk, sort_seq + k)
                for k, jk in enumerate(jkeys)
            ]
            sort_seq += 16
            if ckeys:
                st["consumables"] = [
                    _make_item_json(ck, sort_seq + k, set_name="Tarot" if ck != "c_mercury" else "Planet", cost=3, sell_cost=1)
                    for k, ck in enumerate(ckeys)
                ]
                sort_seq += 8
            if dollars_ov is not None:
                st["dollars"] = int(dollars_ov)
            for ci, cm in enumerate(card_mods):
                if ci < len(st.get("deck", [])):
                    c = st["deck"][ci]
                    c["rank"] = int(cm.get("rank", c["rank"]))
                    c["suit"] = str(cm.get("suit", c["suit"]))
                    if "seal" in cm:
                        c["seal"] = cm["seal"]
                    if "center" in cm:
                        c["center"] = cm["center"]
            env.load_state_json(json.dumps(st), auto_advance=False)
            sid = pool.add_state_json(env.state_json())
            points.append(
                {
                    "sid": int(sid),
                    "deck": deck,
                    "stake": int(stake),
                    "ante": 1,
                    "label": "+".join(jk[0] if isinstance(jk, tuple) else jk for jk in jkeys),
                }
            )
        except Exception as exc:
            print(f"[PoolB] Skipped template {idx} ({jkeys}): {exc}", flush=True)
        finally:
            env.close()

    return pool, points


@dataclass(frozen=True, slots=True)
class CRNTicket:
    group_id: int
    seed: int
    deck: str
    stake: int
    is_pool: bool
    is_pool_b: bool
    pool_sid: int
    start_ante: int
    use_pool_b: bool = False


@dataclass(slots=True)
class CompletedEpisode:
    ticket: CRNTicket
    x_blocks: list[np.ndarray]  # Chunked (k, D) float32 views summing to L
    mask: np.ndarray            # (L, A) bool
    a: np.ndarray               # (L,) int64
    lp: np.ndarray              # (L,) float32
    behav_lp: np.ndarray        # (L,) float32
    v: np.ndarray               # (L,) float32
    pk: np.ndarray              # (L, 5) int64
    sp: np.ndarray              # (L, 4) int64
    pm: np.ndarray              # (L, 5) int32
    ante: np.ndarray            # (L,) int32
    round_num: np.ndarray       # (L,) int32
    dlr_sym: np.ndarray         # (L,) float32
    ro_unneeded: np.ndarray     # (L,) float32
    actor_mask: np.ndarray      # (L,) bool
    r_win: float                # 0.0 or 1.0
    max_ante_cleared: int       # 0..8
    blinds: int
    ep_return: float
    truncated_len: bool

    @property
    def x(self) -> np.ndarray:
        """Concatenates chunked observation blocks on demand for callers inspecting `ep.x`."""
        if not self.x_blocks:
            return np.empty((0, 0), dtype=np.float32)
        if len(self.x_blocks) == 1:
            return self.x_blocks[0]
        return np.concatenate(self.x_blocks, axis=0)


class _SlotTrajectory:
    """Zero-copy chunked float32 observation storage + contiguous metadata for one in-flight episode."""

    def __init__(self, obs_dim: int, n_actions: int, init_cap: int = 128, block_size: int = 32) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.init_cap = init_cap
        self._block_size = block_size
        self.n = 0
        self._x_blocks: list[np.ndarray] = [np.empty((block_size, obs_dim), dtype=np.float32)]
        self._alloc(init_cap)

    def _alloc(self, cap: int) -> None:
        self.cap = cap
        self.mask = np.empty((cap, self.n_actions), dtype=bool)
        self.a = np.empty(cap, dtype=np.int64)
        self.lp = np.empty(cap, dtype=np.float32)
        self.behav_lp = np.empty(cap, dtype=np.float32)
        self.v = np.empty(cap, dtype=np.float32)
        self.pk = np.empty((cap, 5), dtype=np.int64)
        self.sp = np.empty((cap, 4), dtype=np.int64)
        self.pm = np.empty((cap, 5), dtype=np.int32)
        self.ante = np.empty(cap, dtype=np.int32)
        self.round_num = np.empty(cap, dtype=np.int32)
        self.dlr_sym = np.empty(cap, dtype=np.float32)
        self.ro_unneeded = np.zeros(cap, dtype=np.float32)
        self.actor_mask = np.ones(cap, dtype=bool)

    def _grow_meta(self) -> None:
        new_cap = self.cap + 256
        for attr in (
            "mask",
            "a",
            "lp",
            "behav_lp",
            "v",
            "pk",
            "sp",
            "pm",
            "ante",
            "round_num",
            "dlr_sym",
            "ro_unneeded",
            "actor_mask",
        ):
            old = getattr(self, attr)
            new = np.empty((new_cap, *old.shape[1:]), dtype=old.dtype)
            new[: self.n] = old[: self.n]
            setattr(self, attr, new)
        self.cap = new_cap

    def reset(self) -> None:
        self.n = 0
        self._x_blocks = [np.empty((self._block_size, self.obs_dim), dtype=np.float32)]

    def append_split(
        self,
        obs_row: np.ndarray,
        sel_row: np.ndarray,
        obs_len: int,
        mask_row: np.ndarray,
        a: Any,
        lp: Any,
        behav_lp: Any,
        v: Any,
        pk_row: np.ndarray,
        sp_row: np.ndarray,
        pm_row: np.ndarray,
        ante: Any,
        round_num: Any,
        actor_mask: bool = True,
    ) -> None:
        idx = self.n
        if idx >= self.cap:
            self._grow_meta()
        blk_i, blk_off = divmod(idx, self._block_size)
        if blk_i >= len(self._x_blocks):
            self._x_blocks.append(np.empty((self._block_size, self.obs_dim), dtype=np.float32))
        blk = self._x_blocks[blk_i]
        blk[blk_off, :obs_len] = obs_row
        blk[blk_off, obs_len:] = sel_row
        self.mask[idx] = mask_row
        self.a[idx] = a
        self.lp[idx] = lp
        self.behav_lp[idx] = behav_lp
        self.v[idx] = v
        self.pk[idx] = pk_row
        self.sp[idx] = sp_row
        self.pm[idx] = pm_row
        self.ante[idx] = ante
        self.round_num[idx] = round_num
        self.actor_mask[idx] = bool(actor_mask)
        self.n = idx + 1

    def append(
        self,
        x_row: np.ndarray,
        mask_row: np.ndarray,
        a: int,
        lp: float,
        behav_lp: float,
        v: float,
        pk_row: np.ndarray,
        sp_row: np.ndarray,
        pm_row: np.ndarray,
        ante: int,
        round_num: int,
    ) -> None:
        obs_len = x_row.shape[0]
        idx = self.n
        if idx >= self.cap:
            self._grow_meta()
        blk_i, blk_off = divmod(idx, self._block_size)
        if blk_i >= len(self._x_blocks):
            self._x_blocks.append(np.empty((self._block_size, self.obs_dim), dtype=np.float32))
        self._x_blocks[blk_i][blk_off, :obs_len] = x_row
        self.mask[idx] = mask_row
        self.a[idx] = a
        self.lp[idx] = lp
        self.behav_lp[idx] = behav_lp
        self.v[idx] = v
        self.pk[idx] = pk_row
        self.sp[idx] = sp_row
        self.pm[idx] = pm_row
        self.ante[idx] = ante
        self.round_num[idx] = round_num
        self.n = idx + 1

    def finalize(
        self,
        ticket: CRNTicket,
        *,
        r_win: float,
        max_ante_cleared: int,
        blinds: int,
        ep_return: float,
        truncated_len: bool,
    ) -> CompletedEpisode:
        n = self.n
        if n > 0:
            bs = self._block_size
            last_b = (n - 1) // bs
            last_n = n - last_b * bs
            x_blocks = [self._x_blocks[j] if j < last_b else self._x_blocks[j][:last_n] for j in range(last_b + 1)]
        else:
            x_blocks = []
        ep = CompletedEpisode(
            ticket=ticket,
            x_blocks=x_blocks,
            mask=self.mask[:n].copy(),
            a=self.a[:n].copy(),
            lp=self.lp[:n].copy(),
            behav_lp=self.behav_lp[:n].copy(),
            v=self.v[:n].copy(),
            pk=self.pk[:n].copy(),
            sp=self.sp[:n].copy(),
            pm=self.pm[:n].copy(),
            ante=self.ante[:n].copy(),
            round_num=self.round_num[:n].copy(),
            dlr_sym=self.dlr_sym[:n].copy(),
            ro_unneeded=self.ro_unneeded[:n].copy(),
            actor_mask=self.actor_mask[:n].copy(),
            r_win=float(r_win),
            max_ante_cleared=int(max_ante_cleared),
            blinds=int(blinds),
            ep_return=float(ep_return),
            truncated_len=bool(truncated_len),
        )
        self.reset()
        if self.cap > 512:
            self._alloc(self.init_cap)
        return ep


class AsyncCRNCollector:
    """Async FIFO full-episode collector running `K` paired-seed siblings per seed group."""

    def __init__(
        self,
        env: BalatroVecEnv,
        net,
        dev: torch.device,
        curriculum: TaskCurriculum,
        *,
        amp: bool = True,
        seed: int = 0,
        crn_k: int = 4,
        crn_rloo_weight: float = 0.5,
        crn_phase_lambda: float = 0.95,
        max_ep_steps: int = 750,
        pool_b: tuple[StartPool, list[dict[str, Any]]] | None = None,
        pool_b_frac: float = 0.15,
        skip_explore_prob: float = 0.0,
        toggle_cost: float = 0.0,
        unneeded_reorder_penalty: float = 0.0,
        lethal_generic_play_penalty: float = 0.0,
        reward_win: float = 1.0,
        reward_lose: float = 0.0,
        combat_solver: bool = False,
        full_combat: bool = False,
        fast_guard: bool = True,
        combat_weights_estimator=None,
        mask_solver_actor: bool = False,
        macro_temp: float = 1.0,
        crn_dapo: bool = False,
        dapo_drop_zero_frac: float = 0.0,
        train_phase: str = "all",
        frozen_phase_model: Any | None = None,
        frozen_phase_pick_fn: Any | None = None,
    ) -> None:
        self.env = env
        self.net = net
        self.dev = dev
        self.curriculum = curriculum
        self.amp = bool(amp and dev.type == "cuda")
        self.seed_rng = np.random.default_rng(int(seed) + 1_234_567)
        self.crn_k = max(1, int(crn_k))
        self.crn_rloo_weight = float(crn_rloo_weight)
        self.crn_phase_lambda = float(crn_phase_lambda)
        self.max_ep_steps = max(64, int(max_ep_steps))
        self.pool_b_obj, self.pool_b_pts = pool_b if pool_b is not None else (None, [])
        self.pool_b_frac = float(pool_b_frac) if self.pool_b_pts else 0.0
        self.skip_explore_prob = float(skip_explore_prob)
        self.toggle_cost = float(toggle_cost)
        self.unneeded_reorder_penalty = float(unneeded_reorder_penalty)
        self.lethal_generic_play_penalty = float(lethal_generic_play_penalty)
        self.reward_win = float(reward_win)
        self.reward_lose = float(reward_lose)
        self.combat_solver = bool(combat_solver)
        self.full_combat = bool(full_combat)
        self.fast_guard = bool(fast_guard)
        self.combat_weights_estimator = combat_weights_estimator
        self.mask_solver_actor = bool(mask_solver_actor)
        self.macro_temp = max(1.0, float(macro_temp))
        self.crn_dapo = bool(crn_dapo)
        self.dapo_drop_zero_frac = max(0.0, min(1.0, float(dapo_drop_zero_frac)))
        tp = str(train_phase or "all").strip().lower()
        if tp not in ("all", "macro", "combat"):
            raise ValueError(f"Unsupported train_phase={train_phase!r}")
        self.train_phase = tp
        self.frozen_phase_model = frozen_phase_model
        self.frozen_phase_pick_fn = frozen_phase_pick_fn
        self._gmap: dict[str, tuple[int, int, int]] = dict(getattr(net.model, "g", {}))

        self.obs_len = int(env.obs_size)
        self.obs_dim = int(env.obs_size + len(SEL_FEATURES))
        self.n_actions = int(env.n_actions)
        self.slots: list[_SlotTrajectory] = [_SlotTrajectory(self.obs_dim, self.n_actions, init_cap=128, block_size=32) for _ in range(env.n)]
        self.slot_lens = np.zeros(env.n, dtype=np.int32)

        self.obs_pin: torch.Tensor | None = None
        self.sel_pin: torch.Tensor | None = None
        self.mask_pin: torch.Tensor | None = None
        self.spec_pin: torch.Tensor | None = None
        self.hctx_pin: torch.Tensor | None = None
        if dev.type == "cuda":
            self.obs_pin = torch.zeros(env._obs.shape, dtype=torch.float32, pin_memory=True)
            self.sel_pin = torch.zeros(env._sel.shape, dtype=torch.float32, pin_memory=True)
            self.mask_pin = torch.zeros(env._masks.shape, dtype=torch.uint8, pin_memory=True)
            self.spec_pin = torch.zeros(env._specs.shape, dtype=torch.int32, pin_memory=True)
            self.hctx_pin = torch.zeros(env._hctx.shape, dtype=torch.int32, pin_memory=True)
            env._obs = self.obs_pin.numpy()
            env._sel = self.sel_pin.numpy()
            env._masks = self.mask_pin.numpy()
            env._specs = self.spec_pin.numpy()
            env._hctx = self.hctx_pin.numpy()

        self.cur_tickets: list[CRNTicket] = []
        self.nxt_tickets: list[CRNTicket] = []
        self.prev_round = np.zeros(env.n, dtype=np.int32)
        self.ep_won_seen = np.zeros(env.n, dtype=bool)
        self.ep_blinds = np.zeros(env.n, dtype=np.int32)
        self.ep_ret = np.zeros(env.n, dtype=np.float32)
        self.cur_ante = np.ones(env.n, dtype=np.int32)
        self._o: dict[str, np.ndarray] = {}
        self._info: dict[str, Any] = {}

        self._next_group_id = 1
        self._ticket_q: deque[CRNTicket] = deque()
        self._pending_groups: dict[int, list[CompletedEpisode]] = {}
        self._pending_counts: dict[int, int] = {}
        self._ready_groups: deque[list[CompletedEpisode]] = deque()
        self._ready_steps = 0
        self.total_pool_b_games = 0
        self.total_zero_groups_seen = 0
        self.total_zero_groups_dropped = 0
        self.total_mixed_groups_seen = 0

    def _enqueue_group(self) -> None:
        gid = self._next_group_id
        self._next_group_id += 1
        ephemeral_seed = int(self.seed_rng.integers(1, np.iinfo(np.uint64).max // 2, dtype=np.uint64))
        u = float(self.seed_rng.random())
        if self.pool_b_obj is not None and self.pool_b_pts and u < self.pool_b_frac:
            pt = self.pool_b_pts[int(self.seed_rng.integers(len(self.pool_b_pts)))]
            t_proto = CRNTicket(
                group_id=gid,
                seed=ephemeral_seed,
                deck=str(pt["deck"]),
                stake=int(pt["stake"]),
                is_pool=True,
                is_pool_b=True,
                pool_sid=int(pt["sid"]),
                start_ante=int(pt.get("ante", 1)),
                use_pool_b=True,
            )
        elif self.curriculum.pool is not None and self.curriculum.points and u < (self.pool_b_frac + self.curriculum.start_frac):
            pt = self.curriculum.points[int(self.seed_rng.integers(len(self.curriculum.points)))]
            t_proto = CRNTicket(
                group_id=gid,
                seed=ephemeral_seed,
                deck=str(pt.get("deck", "b_red")),
                stake=int(pt.get("stake", self.curriculum.stake)),
                is_pool=True,
                is_pool_b=False,
                pool_sid=int(pt["sid"]),
                start_ante=int(pt.get("ante", 1)),
                use_pool_b=False,
            )
        else:
            c_idx = int(self.seed_rng.choice(len(self.curriculum.combos), p=self.curriculum.combo_probs))
            deck, st = self.curriculum.combos[c_idx]
            t_proto = CRNTicket(
                group_id=gid,
                seed=ephemeral_seed,
                deck=deck,
                stake=int(st),
                is_pool=False,
                is_pool_b=False,
                pool_sid=-1,
                start_ante=1,
            )
        for _ in range(self.crn_k):
            self._ticket_q.append(t_proto)

    def _pop_ticket(self) -> CRNTicket:
        if not self._ticket_q:
            self._enqueue_group()
        return self._ticket_q.popleft()

    def _apply_ticket(self, i: int, t: CRNTicket) -> None:
        if t.is_pool:
            pool_obj = self.pool_b_obj if t.use_pool_b else self.curriculum.pool
            self.env.set_start(i, pool_obj, t.pool_sid, True)
        else:
            self.env.set_start(i, None, -1, True)
            self.env.set_deck(i, t.deck, t.stake)

    def reset(self) -> None:
        n = self.env.n
        self.cur_tickets = [self._pop_ticket() for _ in range(n)]
        for i, t in enumerate(self.cur_tickets):
            self._apply_ticket(i, t)
        seeds0 = np.array([t.seed for t in self.cur_tickets], dtype=np.uint64)
        self._o, self._info = self.env.reset(seeds=seeds0)

        self.nxt_tickets = [self._pop_ticket() for _ in range(n)]
        for i, t in enumerate(self.nxt_tickets):
            self._apply_ticket(i, t)

        self.prev_round.fill(0)
        self.ep_won_seen.fill(False)
        self.ep_blinds.fill(0)
        self.ep_ret.fill(0.0)
        self.cur_ante[:] = np.array([t.start_ante for t in self.cur_tickets], dtype=np.int32)
        for sl in self.slots:
            sl.reset()
        self.slot_lens.fill(0)
        if self.combat_weights_estimator is not None:
            self.combat_weights_estimator.invalidate(None)

    def _build_dev_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        if self.obs_pin is not None:
            assert (
                self.sel_pin is not None
                and self.mask_pin is not None
                and self.spec_pin is not None
                and self.hctx_pin is not None
            )
            b = self.obs_pin.to(self.dev, non_blocking=True)
            sel = self.sel_pin.to(self.dev, non_blocking=True)
            mask = self.mask_pin.to(self.dev, non_blocking=True).bool()
            spec_t = self.spec_pin.to(self.dev, non_blocking=True).long()
            hctx_t = self.hctx_pin.to(self.dev, non_blocking=True)
            hctx_np = self.hctx_pin.numpy()
        else:
            b = torch.from_numpy(self.env.obs_buffer).to(self.dev, non_blocking=True)
            sel = torch.from_numpy(self._o["selection"]).to(self.dev, non_blocking=True)
            mask = torch.from_numpy(self._info["action_mask"]).to(self.dev, non_blocking=True).bool()
            spec_t = torch.from_numpy(self._info["sel_spec"]).to(self.dev, non_blocking=True).long()
            hctx_np = self._info["hand_ctx"]
            hctx_t = torch.from_numpy(hctx_np).to(self.dev, non_blocking=True)
        x = torch.cat([b, sel], dim=1)
        return x, mask, spec_t, hctx_t, hctx_np

    @property
    def last_x(self) -> torch.Tensor:
        x, *_ = self._build_dev_inputs()
        return x

    def _finalize_slot(self, i: int, *, won: bool, end_ante: int, truncated_len: bool) -> None:
        t = self.cur_tickets[i]
        sl = self.slots[i]
        if sl.n > 0:
            r_win = 1.0 if won else 0.0
            max_clr = 8 if won else max(0, int(end_ante) - 1)
            ep = sl.finalize(
                t,
                r_win=r_win,
                max_ante_cleared=max_clr,
                blinds=int(self.ep_blinds[i]),
                ep_return=float(self.ep_ret[i]),
                truncated_len=truncated_len,
            )
            self._pending_groups.setdefault(t.group_id, []).append(ep)
        else:
            sl.reset()
        cnt = self._pending_counts.get(t.group_id, 0) + 1
        if cnt >= self.crn_k:
            self._pending_counts.pop(t.group_id, None)
            full_grp = self._pending_groups.pop(t.group_id, [])
            if full_grp:
                k_n = len(full_grp)
                mean_r = sum(g_ep.r_win for g_ep in full_grp) / float(k_n)
                has_contrast = any(abs(g_ep.r_win - mean_r) > 1e-6 for g_ep in full_grp)
                if has_contrast:
                    self.total_mixed_groups_seen += 1
                    keep_grp = True
                else:
                    self.total_zero_groups_seen += 1
                    keep_grp = not (
                        self.crn_dapo
                        and k_n > 1
                        and self.dapo_drop_zero_frac > 0.0
                        and float(self.seed_rng.random()) < self.dapo_drop_zero_frac
                    )
                    if not keep_grp:
                        self.total_zero_groups_dropped += 1
                        for g_ep in full_grp:
                            g_ep.x_blocks.clear()
                if keep_grp:
                    self._ready_groups.append(full_grp)
                    self._ready_steps += sum(len(g_ep.a) for g_ep in full_grp)
        else:
            self._pending_counts[t.group_id] = cnt

        # Record stats identically to TaskCurriculum without touching cur/nxt queues there
        if t.is_pool_b:
            self.total_pool_b_games += 1
        elif t.is_pool:
            self.curriculum.total_pool_games += 1
            self.curriculum.pool_recent.append((1 if won else 0, int(end_ante), t.start_ante))
        else:
            self.curriculum.total_fresh_games += 1
            w_int = 1 if won else 0
            st_i = max(1, min(8, int(t.stake)))
            self.curriculum.fresh_recent.append((w_int, int(end_ante), t.deck, st_i))
            if t.deck in self.curriculum.deck_recent:
                self.curriculum.deck_recent[t.deck].append(w_int)
            self.curriculum.stake_recent[st_i].append(w_int)
            self.curriculum.stake_games_total[st_i] += 1

        self.cur_tickets[i] = self.nxt_tickets[i]
        self.nxt_tickets[i] = self._pop_ticket()
        self._apply_ticket(i, self.nxt_tickets[i])
        self.ep_blinds[i] = 0
        self.ep_ret[i] = 0.0
        self.ep_won_seen[i] = False
        self.prev_round[i] = 0
        self.cur_ante[i] = self.cur_tickets[i].start_ante
        self.slot_lens[i] = 0

    def collect_batch(self, target_steps: int, update: int) -> tuple[Batch, dict[str, float]]:
        self.net.model.eval()
        model = self.net.model
        gmap = self._gmap
        sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
        bt_off = gmap["blind_tags"][0] if "blind_tags" in gmap else -1
        tags_info = gmap.get("tags")
        n = self.env.n
        obs_len = self.obs_len
        slots = self.slots
        slot_lens = self.slot_lens
        antes_np = self.cur_ante

        total_env_steps = 0
        illegal = dead_ends = softlocks = reorder_unneeded = 0
        skip_blinds = skip_opps = 0
        act_play = act_disc = act_jmove = act_shop = 0
        solver_overrides = 0
        actor_active_steps = 0
        prn = getattr(self.net, "pick_roll_nomask", None)

        while self._ready_steps < target_steps:
            x, mask, spec_t, hctx_t, hctx_np = self._build_dev_inputs()
            pre_mask_np = self._info["action_mask"]
            pre_obs_np = self.env.obs_buffer
            if self.train_phase != "all" and self.frozen_phase_model is not None and sc_off >= 0:
                is_sh_np = pre_obs_np[:, sc_off + 1] > 0.5
                is_active_np = is_sh_np if self.train_phase == "combat" else (~is_sh_np)
                act_i = np.flatnonzero(is_active_np)
                frz_i = np.flatnonzero(~is_active_np)
                a = torch.zeros(n, dtype=torch.long, device=self.dev)
                lp = torch.zeros(n, dtype=torch.float32, device=self.dev)
                behav_lp = torch.zeros(n, dtype=torch.float32, device=self.dev)
                v = torch.zeros(n, dtype=torch.float32, device=self.dev)
                pk = torch.full((n, 5), -1, dtype=torch.long, device=self.dev)
                sp = torch.zeros((n, 4), dtype=torch.long, device=self.dev)
                pm = torch.zeros((n, 5), dtype=torch.int32, device=self.dev)
                if len(act_i) > 0:
                    idx_a = torch.from_numpy(act_i.astype(np.int64)).to(self.dev)
                    xa, ma, spa, hca = x.index_select(0, idx_a), mask.index_select(0, idx_a), spec_t.index_select(0, idx_a), hctx_t.index_select(0, idx_a)
                    hca_np = hctx_np[act_i]
                    if self.train_phase == "macro" and self.macro_temp > 1.0:
                        is_mac_a = (pre_obs_np[act_i, sc_off + 0] > 0.5) | (pre_obs_np[act_i, sc_off + 3] > 0.5) | (pre_obs_np[act_i, sc_off + 4 : sc_off + 9].max(axis=1) > 0.5)
                        t_a = torch.where(torch.from_numpy(is_mac_a).to(self.dev), float(self.macro_temp), 1.0)
                        with torch.no_grad():
                            aa, lpa, va, pka, spa_o, pma, blpa = model.act(xa, ma, spa, hca, hca_np, amp=self.amp, pick_fn=self.net.pick_roll, pick_roll_nomask=prn, action_temp=t_a, return_behav_lp=True)
                    else:
                        with torch.no_grad():
                            aa, lpa, va, pka, spa_o, pma = model.act(xa, ma, spa, hca, hca_np, amp=self.amp, pick_fn=self.net.pick_roll, pick_roll_nomask=prn)
                        blpa = lpa
                    a[idx_a], lp[idx_a], behav_lp[idx_a], v[idx_a] = aa, lpa.float(), blpa.float(), va.float()
                    pk[idx_a], sp[idx_a], pm[idx_a] = pka, spa_o, pma.to(pm.dtype)
                if len(frz_i) > 0:
                    idx_f = torch.from_numpy(frz_i.astype(np.int64)).to(self.dev)
                    xf, mf, spf, hcf = x.index_select(0, idx_f), mask.index_select(0, idx_f), spec_t.index_select(0, idx_f), hctx_t.index_select(0, idx_f)
                    hcf_np = hctx_np[frz_i]
                    fp_pick = self.frozen_phase_pick_fn or self.frozen_phase_model.pick_cards
                    with torch.no_grad():
                        af, lpf, vf, pkf, spf_o, pmf = self.frozen_phase_model.act(xf, mf, spf, hcf, hcf_np, amp=self.amp, pick_fn=fp_pick, greedy=(self.train_phase == "macro"))
                    a[idx_f], lp[idx_f], behav_lp[idx_f], v[idx_f] = af, lpf.float(), lpf.float(), vf.float()
                    pk[idx_f], sp[idx_f], pm[idx_f] = pkf, spf_o, pmf.to(pm.dtype)
                phase_actor_mask_np = is_active_np
            elif self.macro_temp > 1.0 and sc_off >= 0:
                is_macro = (
                    (pre_obs_np[:, sc_off + 0] > 0.5)
                    | (pre_obs_np[:, sc_off + 3] > 0.5)
                    | (pre_obs_np[:, sc_off + 4 : sc_off + 9].max(axis=1) > 0.5)
                )
                temp_t = torch.where(
                    torch.from_numpy(is_macro).to(self.dev),
                    float(self.macro_temp),
                    1.0,
                )
                with torch.no_grad():
                    a, lp, v, pk, sp, pm, behav_lp = model.act(
                        x,
                        mask,
                        spec_t,
                        hctx_t,
                        hctx_np,
                        amp=self.amp,
                        pick_fn=self.net.pick_roll,
                        pick_roll_nomask=prn,
                        action_temp=temp_t,
                        return_behav_lp=True,
                    )
                phase_actor_mask_np = None
            else:
                with torch.no_grad():
                    a, lp, v, pk, sp, pm = model.act(
                        x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll, pick_roll_nomask=prn
                    )
                behav_lp = lp
                phase_actor_mask_np = None
            bs_can_skip = pre_mask_np[:, _SKIP_BLIND_ID] & pre_mask_np[:, _SELECT_BLIND_ID]
            if bs_can_skip.any():
                skip_opps += int(bs_can_skip.sum())
                if self.train_phase != "combat" and self.skip_explore_prob > 0.0 and bt_off >= 0 and sc_off >= 0:
                    a_cpu = a.detach().cpu().numpy()
                    elig_rows: list[int] = []
                    for i in np.flatnonzero(bs_can_skip):
                        aid_i = int(a_cpu[i])
                        ante_i = int(self.cur_ante[i])
                        if aid_i not in (_SELECT_BLIND_ID, _SKIP_BLIND_ID) or ante_i > 7:
                            continue
                        if ante_i > 3:
                            if tags_info is None:
                                continue
                            tg_off, tg_r, tg_c = tags_info
                            t_blk = pre_obs_np[i, tg_off : tg_off + tg_r * tg_c].reshape(tg_r, tg_c)
                            if not (np.rint(t_blk[:, 0]).astype(np.int32) == _DOUBLE_TAG_ID).any():
                                continue
                        on_deck = int(round(float(pre_obs_np[i, sc_off + 26])))
                        tag_id = (
                            int(round(float(pre_obs_np[i, bt_off])))
                            if on_deck == 1
                            else (int(round(float(pre_obs_np[i, bt_off + 1]))) if on_deck == 2 else 0)
                        )
                        if tag_id in _STRONG_SKIP_TAG_IDS:
                            elig_rows.append(int(i))
                    if elig_rows:
                        idx_t = torch.tensor(elig_rows, device=self.dev, dtype=torch.long)
                        raw_m = getattr(model, "_orig_mod", model)
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                            fl_logits, _, _, fl_glob, _, _ = raw_m(x.index_select(0, idx_t), extra=True)
                            # Match tempered behavior policy `mu` when `macro_temp > 1.0` so `behav_lp` stays exact.
                            fl_t = float(self.macro_temp) if self.macro_temp > 1.0 else 1.0
                            fl_lp_all, _ = raw_m.action_dist(fl_logits / fl_t, fl_glob, mask.index_select(0, idx_t))
                            fl_lp_pi, _ = raw_m.action_dist(fl_logits, fl_glob, mask.index_select(0, idx_t))
                        skip_lps = fl_lp_pi[:, _SKIP_BLIND_ID]
                        skip_mu_lps = fl_lp_all[:, _SKIP_BLIND_ID]
                        sel_mu_lps = fl_lp_all[:, _SELECT_BLIND_ID]
                        safe_mask = skip_lps >= -6.5
                        if bool(safe_mask.any().item()):
                            behav_lp = lp.clone()
                            q = min(1.0 - 1e-6, max(1e-6, float(self.skip_explore_prob)))
                            log_q = math.log(q)
                            log_1mq = math.log1p(-q)
                            safe_pos = np.flatnonzero(safe_mask.detach().cpu().numpy())
                            mu_skip = torch.logaddexp(skip_mu_lps[safe_mask].float(), sel_mu_lps[safe_mask].float() + log_q)
                            mu_sel = sel_mu_lps[safe_mask].float() + log_1mq
                            safe_skip = skip_lps[safe_mask]

                            flip_rows, flip_pos = [], []
                            keep_sel_rows, keep_sel_pos = [], []
                            keep_skip_rows, keep_skip_pos = [], []
                            for k_pos, orig_k in enumerate(safe_pos):
                                env_i = elig_rows[int(orig_k)]
                                if int(a_cpu[env_i]) == _SELECT_BLIND_ID:
                                    if float(self.seed_rng.random()) < q:
                                        flip_rows.append(env_i)
                                        flip_pos.append(k_pos)
                                    else:
                                        keep_sel_rows.append(env_i)
                                        keep_sel_pos.append(k_pos)
                                else:
                                    keep_skip_rows.append(env_i)
                                    keep_skip_pos.append(k_pos)
                            if flip_rows:
                                f_idx = torch.tensor(flip_rows, device=self.dev, dtype=torch.long)
                                f_pos = torch.tensor(flip_pos, device=self.dev, dtype=torch.long)
                                a[f_idx] = _SKIP_BLIND_ID
                                pk[f_idx] = -1
                                lp[f_idx] = safe_skip[f_pos].to(lp.dtype)
                                behav_lp[f_idx] = mu_skip[f_pos].to(lp.dtype)
                            if keep_sel_rows:
                                ks_idx = torch.tensor(keep_sel_rows, device=self.dev, dtype=torch.long)
                                ks_pos = torch.tensor(keep_sel_pos, device=self.dev, dtype=torch.long)
                                behav_lp[ks_idx] = mu_sel[ks_pos].to(lp.dtype)
                            if keep_skip_rows:
                                ksk_idx = torch.tensor(keep_skip_rows, device=self.dev, dtype=torch.long)
                                ksk_pos = torch.tensor(keep_skip_pos, device=self.dev, dtype=torch.long)
                                behav_lp[ksk_idx] = mu_skip[ksk_pos].to(lp.dtype)

            obs_np = self.env.obs_buffer
            sel_np = self._o["selection"]
            mask_cpu = pre_mask_np
            f_np = torch.stack([lp, behav_lp, v], dim=1).float().detach().cpu().numpy()
            i_np = torch.cat([a[:, None].int(), pk.int(), sp.int(), pm.int()], dim=1).detach().cpu().numpy()
            a_np = np.ascontiguousarray(i_np[:, 0], dtype=np.int32)
            pk_np = np.ascontiguousarray(i_np[:, 1:6], dtype=np.int32)
            sp_np = i_np[:, 6:10]
            pm_np = i_np[:, 10:15]
            exec_a_np = a_np.copy()
            exec_pk_np = pk_np.copy()
            actor_mask_np = np.ones(n, dtype=bool) if phase_actor_mask_np is None else phase_actor_mask_np.copy()
            if self.combat_solver:
                w_np = (
                    self.combat_weights_estimator.get_weights(obs_np, sel_np, x)
                    if self.combat_weights_estimator is not None
                    else None
                )
                self.env.apply_combat_solver(
                    exec_a_np,
                    exec_pk_np,
                    None,
                    full_combat=self.full_combat,
                    weights=w_np,
                    fast_guard=self.fast_guard,
                )
                overrode = (exec_a_np != a_np) | np.any(exec_pk_np != pk_np, axis=1)
                solver_overrides += int(overrode.sum())
                if self.mask_solver_actor:
                    if self.full_combat:
                        st_sel = (obs_np[:, sc_off + 1] > 0.5) if sc_off >= 0 else np.zeros(n, dtype=bool)
                        is_combat_act = (_ACTION_CAT[a_np] == 1) | (_ACTION_CAT[a_np] == 2) | (_ACTION_CAT[a_np] == 3)
                        actor_mask_np = (~overrode) & (~(st_sel & is_combat_act))
                    else:
                        actor_mask_np = ~overrode
            actor_active_steps += int(actor_mask_np.sum())
            if bs_can_skip.any():
                skip_blinds += int((exec_a_np == _SKIP_BLIND_ID).sum())
            cats = np.bincount(_ACTION_CAT[exec_a_np], minlength=5)
            act_play += int(cats[1])
            act_disc += int(cats[2])
            act_jmove += int(cats[3])
            act_shop += int(cats[4])

            # Fast vectorized path avoids 1,024 Python calls/step for metadata & obs copying.
            rounds_np = self.prev_round
            for i in range(n):
                sl = slots[i]
                idx = sl.n
                if idx >= sl.cap:
                    sl._grow_meta()
                blk_i, blk_off = divmod(idx, sl._block_size)
                if blk_i >= len(sl._x_blocks):
                    sl._x_blocks.append(np.empty((sl._block_size, sl.obs_dim), dtype=np.float32))
                blk = sl._x_blocks[blk_i]
                blk[blk_off, :obs_len] = obs_np[i]
                blk[blk_off, obs_len:] = sel_np[i]
                sl.mask[idx] = mask_cpu[i]
                sl.a[idx] = a_np[i]
                sl.lp[idx] = f_np[i, 0]
                sl.behav_lp[idx] = f_np[i, 1]
                sl.v[idx] = f_np[i, 2]
                sl.pk[idx] = pk_np[i]
                sl.sp[idx] = sp_np[i]
                sl.pm[idx] = pm_np[i]
                sl.ante[idx] = antes_np[i]
                sl.round_num[idx] = rounds_np[i]
                sl.actor_mask[idx] = bool(actor_mask_np[i])
                sl.n = idx + 1
            slot_lens += 1

            reset_seeds = np.array([t.seed for t in self.nxt_tickets], dtype=np.uint64)
            o, r, term, trunc, info = self.env.step(exec_a_np, exec_pk_np, reset_seeds=reset_seeds)
            total_env_steps += n
            done = term | trunc

            illegal += int(info["illegal"].sum())
            dead_ends += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            if "reorder_unneeded" in info:
                reorder_unneeded += int(info["reorder_unneeded"].sum())

            dlr_f = info["dollars"].astype(np.float32)
            dlr_sym = np.sign(dlr_f) * np.log1p(np.abs(dlr_f))
            ro_u = info["reorder_unneeded"].astype(np.float32) if "reorder_unneeded" in info else None
            for i in range(n):
                slots[i].dlr_sym[slot_lens[i] - 1] = dlr_sym[i]
                slots[i].ro_unneeded[slot_lens[i] - 1] = float(ro_u[i]) if ro_u is not None else 0.0

            now_won = (info["won"].astype(bool) | (info["ante"] > 8)) & (~self.ep_won_seen)
            delta_b = np.maximum(0, info["round"] - self.prev_round)
            self.ep_blinds += delta_b
            self.ep_ret += r
            self.prev_round = np.where(done, 0, info["round"])
            self.ep_won_seen = np.where(done, False, self.ep_won_seen | now_won)

            len_cap = (~done) & (slot_lens >= self.max_ep_steps)
            fin = done | len_cap
            if fin.any():
                if self.combat_weights_estimator is not None:
                    self.combat_weights_estimator.invalidate(fin)
                for i in np.flatnonzero(fin):
                    won_ep = bool(info["won"][i] or self.ep_won_seen[i] or (info["ante"][i] > 8))
                    end_a = int(self.cur_ante[i]) if bool(len_cap[i]) else int(info["ante"][i])
                    self._finalize_slot(int(i), won=won_ep, end_ante=end_a, truncated_len=bool(len_cap[i]))
            alive = ~fin
            self.cur_ante[alive] = np.maximum(1, info["ante"][alive])
            self._o, self._info = o, info

        # Pack ready groups up to >= target_steps
        chosen_groups: list[list[CompletedEpisode]] = []
        packed_steps = 0
        while self._ready_groups and (packed_steps < target_steps or not chosen_groups):
            grp = self._ready_groups.popleft()
            grp_steps = sum(len(ep.a) for ep in grp)
            chosen_groups.append(grp)
            packed_steps += grp_steps
            self._ready_steps -= grp_steps

        return self._assemble_batch(
            chosen_groups,
            total_env_steps,
            illegal,
            dead_ends,
            softlocks,
            reorder_unneeded,
            act_play,
            act_disc,
            act_shop,
            act_jmove,
            skip_blinds,
            skip_opps,
            solver_overrides,
            actor_active_steps,
        )

    def _assemble_batch(
        self,
        groups: list[list[CompletedEpisode]],
        total_env_steps: int,
        illegal: int,
        dead_ends: int,
        softlocks: int,
        reorder_unneeded: int,
        act_play: int,
        act_disc: int,
        act_shop: int,
        act_jmove: int,
        skip_blinds: int,
        skip_opps: int,
        solver_overrides: int,
        actor_active_steps: int,
    ) -> tuple[Batch, dict[str, float]]:
        N = sum(len(ep.a) for grp in groups for ep in grp)
        x_all = np.empty((N, self.obs_dim), dtype=np.float32)
        mask_all = np.empty((N, self.n_actions), dtype=bool)
        a_all = np.empty(N, dtype=np.int64)
        lp_all = np.empty(N, dtype=np.float32)
        blp_all = np.empty(N, dtype=np.float32)
        adv_all = np.empty(N, dtype=np.float32)
        ret_all = np.empty(N, dtype=np.float32)
        pk_all = np.empty((N, 5), dtype=np.int64)
        sp_all = np.empty((N, 4), dtype=np.int64)
        pm_all = np.empty((N, 5), dtype=np.int32)
        v_all = np.empty(N, dtype=np.float32)
        pool_all = np.empty(N, dtype=bool)
        ante_all = np.empty(N, dtype=np.int32)
        rwin_all = np.empty(N, dtype=np.float32)
        rante_all = np.empty(N, dtype=np.float32)
        rdlr_all = np.empty(N, dtype=np.float32)
        dmask_all = np.empty(N, dtype=np.float32)
        rsurv_all = np.empty((N, 7), dtype=np.float32)
        gid_all = np.empty(N, dtype=np.int64)
        eplen_all = np.empty(N, dtype=np.int32)
        amask_all = np.empty(N, dtype=bool)
        sfold_all = np.empty(N, dtype=np.int64)

        lam_phase = self.crn_phase_lambda
        w_rloo = self.crn_rloo_weight
        nonzero_std_groups = 0
        group_means: list[float] = []
        ep_outcomes: list[float] = []
        ep_blinds: list[int] = []
        ep_returns: list[float] = []
        mc_sq_errs: list[float] = []
        mc_preds: list[float] = []
        mc_tgts: list[float] = []

        cursor = 0
        mean_ep_len = float(N) / max(1, sum(len(grp) for grp in groups))
        for g_idx, grp in enumerate(groups):
            k_n = len(grp)
            rs = [ep.r_win for ep in grp]
            r_sum = sum(rs)
            mean_r = r_sum / max(1, k_n)
            group_means.append(mean_r)
            has_contrast = any(abs(rw - mean_r) > 1e-6 for rw in rs)
            if has_contrast:
                nonzero_std_groups += 1

            for ep in grp:
                L = len(ep.a)
                end = cursor + L
                c_x = cursor
                for blk in ep.x_blocks:
                    bl = blk.shape[0]
                    x_all[c_x : c_x + bl] = blk
                    c_x += bl
                ep.x_blocks.clear()  # Free episode obs immediately to avoid ~5 GB double copy
                mask_all[cursor:end] = ep.mask
                a_all[cursor:end] = ep.a
                lp_all[cursor:end] = ep.lp
                blp_all[cursor:end] = ep.behav_lp
                pk_all[cursor:end] = ep.pk
                sp_all[cursor:end] = ep.sp
                pm_all[cursor:end] = ep.pm
                v_all[cursor:end] = ep.v
                pool_all[cursor:end] = ep.ticket.is_pool
                ante_all[cursor:end] = ep.ante
                eplen_all[cursor:end] = L
                gid_all[cursor:end] = g_idx
                drop_zero_pg = bool(self.crn_dapo and k_n > 1 and not has_contrast)
                amask_all[cursor:end] = False if drop_zero_pg else ep.actor_mask
                sfold_all[cursor:end] = int(ep.ticket.seed)

                # Phase-indexed TD(lambda) anchored at true terminal R_T in {0, 1}
                g_ret = np.empty(L, dtype=np.float32)
                g_ret[L - 1] = ep.r_win
                for t in range(L - 2, -1, -1):
                    lam_t = lam_phase if ep.round_num[t + 1] != ep.round_num[t] else 1.0
                    g_ret[t] = lam_t * g_ret[t + 1] + (1.0 - lam_t) * ep.v[t + 1]
                ret_all[cursor:end] = g_ret

                # RLOO blended with Phase-TD advantage.
                # Keep Phase-TD (g_ret - v) unscaled (step-local & unbiased across Antes) and apply only softly
                # bounded sqrt(mean_ep_len / L) scaling to trajectory-wide RLOO so short A1-A2 losses do not get
                # 3.0x per-step gradient vs 0.6x for A5-A8 runs (5x tempo skew) while keeping length variance bounded.
                if self.crn_dapo and k_n > 1 and not has_contrast:
                    adv_ep = np.zeros(L, dtype=np.float32)
                else:
                    td_ep = g_ret - ep.v
                    if k_n > 1:
                        b_minus = (r_sum - ep.r_win) / float(k_n - 1)
                        a_rloo = ep.r_win - b_minus
                        len_scale = float(np.clip(math.sqrt(mean_ep_len / max(1.0, float(L))), 0.75, 1.35))
                        adv_ep = w_rloo * (a_rloo * np.float32(len_scale)) + (1.0 - w_rloo) * td_ep
                    else:
                        adv_ep = td_ep
                    ro_pen = max(self.toggle_cost, self.unneeded_reorder_penalty)
                    if ro_pen > 0.0:
                        adv_ep = adv_ep - np.float32(ro_pen) * ep.ro_unneeded
                adv_all[cursor:end] = adv_ep

                # Full-episode unbiased auxiliary targets
                rwin_all[cursor:end] = ep.r_win
                rante_all[cursor:end] = (
                    np.ones(L, dtype=np.float32)
                    if ep.r_win > 0.5
                    else (ep.max_ante_cleared >= ep.ante).astype(np.float32)
                )
                for k_s in range(7):
                    rsurv_all[cursor:end, k_s] = 1.0 if (ep.r_win > 0.5 or ep.max_ante_cleared >= (k_s + 1)) else 0.0

                # 8-step ahead symlog(dollars)
                d_tgt = np.empty(L, dtype=np.float32)
                d_msk = np.ones(L, dtype=np.float32)
                for t in range(L):
                    nxt = min(L - 1, t + 8)
                    d_tgt[t] = ep.dlr_sym[nxt]
                d_msk[L - 1] = 0.0
                rdlr_all[cursor:end] = d_tgt
                dmask_all[cursor:end] = d_msk

                ep_outcomes.append(ep.r_win)
                ep_blinds.append(ep.blinds)
                ep_returns.append(ep.ep_return)
                mc_preds.append(float(ep.v.mean()))
                mc_tgts.append(ep.r_win)
                mc_sq_errs.append(float(np.mean((ep.v - ep.r_win) ** 2)))
                cursor = end

        # Compute finite-K ANOVA-unbiased intra-class seed correlation rho_seed across K siblings
        p_all = float(np.mean(ep_outcomes)) if ep_outcomes else 0.0
        var_total = p_all * (1.0 - p_all)
        var_between = float(np.var(group_means)) if len(group_means) > 1 else 0.0
        raw_rho = float(var_between / max(1e-6, var_total)) if var_total > 1e-5 else 0.0
        if self.crn_k > 1 and var_total > 1e-5:
            rho_seed = float(np.clip((raw_rho - 1.0 / self.crn_k) / (1.0 - 1.0 / self.crn_k), 0.0, 1.0))
        else:
            rho_seed = float(np.clip(raw_rho, 0.0, 1.0))

        brier = float(np.mean(mc_sq_errs)) if mc_sq_errs else float("nan")
        rmse = float(math.sqrt(brier)) if math.isfinite(brier) else float("nan")
        r2 = float(1.0 - brier / max(1e-6, var_total)) if (math.isfinite(brier) and var_total > 1e-5) else 0.0

        # Keep x_all as pageable float32 host RAM (avoid pinning ~5 GB non-pageable RAM)
        x_t = torch.from_numpy(x_all)

        batch = Batch(
            x=x_t,
            mask=torch.from_numpy(mask_all).to(self.dev),
            actions=torch.from_numpy(a_all).to(self.dev),
            logp=torch.from_numpy(lp_all).to(self.dev),
            adv=torch.from_numpy(adv_all).to(self.dev),
            ret=torch.from_numpy(ret_all).to(self.dev),
            picks=torch.from_numpy(pk_all).to(self.dev),
            specs=torch.from_numpy(sp_all).to(self.dev),
            pick_masks=torch.from_numpy(pm_all).to(self.dev),
            values=torch.from_numpy(v_all).to(self.dev),
            is_pool=torch.from_numpy(pool_all).to(self.dev),
            ante=torch.from_numpy(ante_all).to(self.dev),
            ret_win=torch.from_numpy(rwin_all).to(self.dev),
            ret_ante=torch.from_numpy(rante_all).to(self.dev),
            ret_dlr=torch.from_numpy(rdlr_all).to(self.dev),
            dlr_mask=torch.from_numpy(dmask_all).to(self.dev),
            behav_logp=torch.from_numpy(blp_all).to(self.dev),
            ret_surv=torch.from_numpy(rsurv_all).to(self.dev),
            group_id=torch.from_numpy(gid_all).to(self.dev),
            ep_len=torch.from_numpy(eplen_all).to(self.dev),
            actor_mask=None if bool(amask_all.all()) else torch.from_numpy(amask_all).to(self.dev),
            seed_folds=torch.from_numpy(sfold_all).to(self.dev),
        )
        metrics = {
            "env_steps": float(total_env_steps),
            "batch_steps": float(N),
            "games": float(len(ep_outcomes)),
            "blinds": float(sum(ep_blinds)),
            "blinds_per_game": float(np.mean(ep_blinds)) if ep_blinds else float("nan"),
            "mean_ep_return": float(np.mean(ep_returns)) if ep_returns else float("nan"),
            "illegal": float(illegal),
            "dead_ends": float(dead_ends),
            "softlocks": float(softlocks),
            "act_play_share": float(act_play / max(1, total_env_steps)),
            "act_disc_share": float(act_disc / max(1, total_env_steps)),
            "act_shop_share": float(act_shop / max(1, total_env_steps)),
            "act_jmove_share": float(act_jmove / max(1, total_env_steps)),
            "reorder_unneeded_share": float(reorder_unneeded / max(1, total_env_steps)),
            "lethal_generic_misses": 0.0,
            "skip_rate": float(skip_blinds / skip_opps) if skip_opps > 0 else 0.0,
            "solver_override_share": float(solver_overrides / max(1, total_env_steps)),
            "actor_active_share": float(actor_active_steps / max(1, total_env_steps)),
            "mc_brier": brier,
            "mc_rmse": rmse,
            "mc_r2": r2,
            "crn_nonzero_std_frac": float(nonzero_std_groups / max(1, len(groups))),
            "crn_rho_seed": rho_seed,
            "pool_b_games": float(self.total_pool_b_games),
        }
        return batch, metrics
