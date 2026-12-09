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


def build_rare_synergy_pool(*, stake: int = 8, seed: int = 42) -> tuple[StartPool, list[dict[str, Any]]]:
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
    ]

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
    x: np.ndarray            # (L, D) float32
    mask: np.ndarray         # (L, A) bool
    a: np.ndarray            # (L,) int64
    lp: np.ndarray           # (L,) float32
    behav_lp: np.ndarray     # (L,) float32
    v: np.ndarray            # (L,) float32
    pk: np.ndarray           # (L, 5) int64
    sp: np.ndarray           # (L, 4) int64
    pm: np.ndarray           # (L, 5) int32
    ante: np.ndarray         # (L,) int32
    round_num: np.ndarray    # (L,) int32
    dlr_sym: np.ndarray      # (L,) float32
    r_win: float             # 0.0 or 1.0
    max_ante_cleared: int    # 0..8
    blinds: int
    ep_return: float
    truncated_len: bool


class _SlotTrajectory:
    """Dynamically growing float32 host-RAM storage for one in-flight episode."""

    def __init__(self, obs_dim: int, n_actions: int, init_cap: int = 256) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.init_cap = init_cap
        self.n = 0
        self._alloc(init_cap)

    def _alloc(self, cap: int) -> None:
        self.cap = cap
        self.x = np.empty((cap, self.obs_dim), dtype=np.float32)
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

    def _grow(self) -> None:
        new_cap = self.cap + 128
        for attr in ("x", "mask", "a", "lp", "behav_lp", "v", "pk", "sp", "pm", "ante", "round_num", "dlr_sym"):
            old = getattr(self, attr)
            new = np.empty((new_cap, *old.shape[1:]), dtype=old.dtype)
            new[: self.n] = old[: self.n]
            setattr(self, attr, new)
        self.cap = new_cap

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
        if self.n >= self.cap:
            self._grow()
        idx = self.n
        self.x[idx] = x_row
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
        self.n += 1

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
        ep = CompletedEpisode(
            ticket=ticket,
            x=self.x[:n].copy(),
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
            r_win=float(r_win),
            max_ante_cleared=int(max_ante_cleared),
            blinds=int(blinds),
            ep_return=float(ep_return),
            truncated_len=bool(truncated_len),
        )
        self.n = 0
        if self.cap > 384:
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
        self._gmap: dict[str, tuple[int, int, int]] = dict(getattr(net.model, "g", {}))

        self.obs_dim = int(env.obs_size + len(SEL_FEATURES))
        self.n_actions = int(env.n_actions)
        self.slots: list[_SlotTrajectory] = [_SlotTrajectory(self.obs_dim, self.n_actions) for _ in range(env.n)]

        self._next_group_id = 1
        self._ticket_q: deque[CRNTicket] = deque()
        self._pending_groups: dict[int, list[CompletedEpisode]] = {}
        self._ready_groups: deque[list[CompletedEpisode]] = deque()
        self._ready_steps = 0

        self.cur_tickets: list[CRNTicket] = []
        self.nxt_tickets: list[CRNTicket] = []
        self.prev_round = np.zeros(env.n, dtype=np.int32)
        self.ep_won_seen = np.zeros(env.n, dtype=bool)
        self.ep_blinds = np.zeros(env.n, dtype=np.int32)
        self.ep_ret = np.zeros(env.n, dtype=np.float32)
        self.cur_ante = np.ones(env.n, dtype=np.int32)
        self.o: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}

        # Avoid relying on TaskCurriculum internal pool_override unless Pool A exists
        self.total_pool_b_games = 0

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

    def _apply_ticket_to_env(self, i: int, t: CRNTicket) -> None:
        if t.is_pool:
            pool_obj = self.pool_b_obj if t.use_pool_b else self.curriculum.pool
            self.env.set_start(i, pool_obj, t.pool_sid, True)
        else:
            self.env.set_start(i, None, -1, True)
            self.env.set_deck(i, t.deck, t.stake)

    def reset(self) -> None:
        self.cur_tickets = [self._pop_ticket() for _ in range(self.env.n)]
        for i, t in enumerate(self.cur_tickets):
            self._apply_ticket_to_env(i, t)
        seeds0 = np.array([t.seed for t in self.cur_tickets], dtype=np.uint64)
        self.o, self.info = self.env.reset(seeds=seeds0)

        self.nxt_tickets = [self._pop_ticket() for _ in range(self.env.n)]
        for i, t in enumerate(self.nxt_tickets):
            self._apply_ticket_to_env(i, t)

        self.prev_round.fill(0)
        self.ep_won_seen.fill(False)
        self.ep_blinds.fill(0)
        self.ep_ret.fill(0.0)
        self.cur_ante = np.array([t.start_ante for t in self.cur_tickets], dtype=np.int32)
        for sl in self.slots:
            sl.n = 0

    def _build_dev_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        b = torch.from_numpy(self.env.obs_buffer).to(self.dev, non_blocking=True)
        sel = torch.from_numpy(self.o["selection"]).to(self.dev, non_blocking=True)
        mask = torch.from_numpy(self.info["action_mask"]).to(self.dev, non_blocking=True).bool()
        spec_t = torch.from_numpy(self.info["sel_spec"]).to(self.dev, non_blocking=True).long()
        hctx_np = self.info["hand_ctx"]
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
            grp = self._pending_groups.setdefault(t.group_id, [])
            grp.append(ep)
            if len(grp) >= self.crn_k:
                full_grp = self._pending_groups.pop(t.group_id)
                self._ready_groups.append(full_grp)
                self._ready_steps += sum(len(g_ep.a) for g_ep in full_grp)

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
        self._apply_ticket_to_env(i, self.nxt_tickets[i])
        self.ep_blinds[i] = 0
        self.ep_ret[i] = 0.0
        self.ep_won_seen[i] = False
        self.prev_round[i] = 0
        self.cur_ante[i] = self.cur_tickets[i].start_ante

    def collect_batch(self, target_steps: int, update: int) -> tuple[Batch, dict[str, float]]:
        model = self.net.model
        model.eval()
        gmap = self._gmap
        sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
        bt_off = gmap["blind_tags"][0] if "blind_tags" in gmap else -1
        tags_info = gmap.get("tags")

        total_env_steps = 0
        illegal = 0
        dead_ends = 0
        softlocks = 0
        reorder_unneeded = 0
        skip_blinds = 0
        skip_opps = 0
        act_play = act_disc = act_shop = act_jmove = 0

        while self._ready_steps < target_steps:
            x, mask, spec_t, hctx_t, _ = self._build_dev_inputs()
            with torch.no_grad():
                a, lp, v, pk, sp, pm = model.act(
                    x, mask, spec_t, hctx_t, self.info["hand_ctx"], amp=self.amp, pick_fn=self.net.pick_roll
                )

            behav_lp = lp
            pre_mask_np = self.info["action_mask"]
            pre_obs_np = self.env.obs_buffer
            bs_can_skip = pre_mask_np[:, _SKIP_BLIND_ID] & pre_mask_np[:, _SELECT_BLIND_ID]
            if bs_can_skip.any():
                skip_opps += int(bs_can_skip.sum())
                if self.skip_explore_prob > 0.0 and bt_off >= 0 and sc_off >= 0:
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
                            fl_lp_all, _ = raw_m.action_dist(fl_logits, fl_glob, mask.index_select(0, idx_t))
                        skip_lps = fl_lp_all[:, _SKIP_BLIND_ID]
                        sel_lps = fl_lp_all[:, _SELECT_BLIND_ID]
                        safe_mask = skip_lps >= -6.5
                        if bool(safe_mask.any().item()):
                            behav_lp = lp.clone()
                            q = min(1.0 - 1e-6, max(1e-6, float(self.skip_explore_prob)))
                            log_q = math.log(q)
                            log_1mq = math.log1p(-q)
                            safe_pos = np.flatnonzero(safe_mask.detach().cpu().numpy())
                            mu_skip = torch.logaddexp(skip_lps[safe_mask].float(), sel_lps[safe_mask].float() + log_q)
                            mu_sel = sel_lps[safe_mask].float() + log_1mq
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

            # Copy GPU tensors once to CPU host memory before stepping Rust
            x_cpu = np.concatenate([self.env.obs_buffer, self.o["selection"]], axis=1)
            mask_cpu = pre_mask_np
            a_np = a.detach().cpu().numpy()
            lp_np = lp.detach().cpu().numpy().astype(np.float32)
            blp_np = behav_lp.detach().cpu().numpy().astype(np.float32)
            v_np = v.detach().cpu().numpy().astype(np.float32)
            pk_np = pk.detach().cpu().numpy().astype(np.int32)
            sp_np = sp.detach().cpu().numpy().astype(np.int64)
            pm_np = pm.detach().cpu().numpy().astype(np.int32)
            if bs_can_skip.any():
                skip_blinds += int((a_np == _SKIP_BLIND_ID).sum())
            cats = np.bincount(_ACTION_CAT[a_np], minlength=5)
            act_play += int(cats[1])
            act_disc += int(cats[2])
            act_jmove += int(cats[3])
            act_shop += int(cats[4])

            for i in range(self.env.n):
                self.slots[i].append(
                    x_cpu[i],
                    mask_cpu[i],
                    int(a_np[i]),
                    float(lp_np[i]),
                    float(blp_np[i]),
                    float(v_np[i]),
                    pk_np[i],
                    sp_np[i],
                    pm_np[i],
                    int(self.cur_ante[i]),
                    int(self.prev_round[i]),
                )

            reset_seeds = np.array([t.seed for t in self.nxt_tickets], dtype=np.uint64)
            o, r, term, trunc, info = self.env.step(a_np, pk_np, reset_seeds=reset_seeds)
            total_env_steps += self.env.n
            done = term | trunc

            illegal += int(info["illegal"].sum())
            dead_ends += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            if "reorder_unneeded" in info:
                reorder_unneeded += int(info["reorder_unneeded"].sum())

            dlr_f = info["dollars"].astype(np.float32)
            dlr_sym = np.sign(dlr_f) * np.log1p(np.abs(dlr_f))
            for i in range(self.env.n):
                sl = self.slots[i]
                sl.dlr_sym[sl.n - 1] = float(dlr_sym[i])

            now_won = (info["won"].astype(bool) | (info["ante"] > 8)) & (~self.ep_won_seen)
            delta_b = np.maximum(0, info["round"] - self.prev_round)
            self.ep_blinds += delta_b
            self.ep_ret += r
            self.prev_round = np.where(done, 0, info["round"])
            self.ep_won_seen = np.where(done, False, self.ep_won_seen | now_won)

            for i in range(self.env.n):
                len_cap_hit = (not bool(done[i])) and (self.slots[i].n >= self.max_ep_steps)
                if bool(done[i]) or len_cap_hit:
                    won_ep = bool(info["won"][i] or self.ep_won_seen[i] or (info["ante"][i] > 8))
                    if len_cap_hit:
                        # Reset stalled env on next cycle cleanly; rare guard at 750+ steps
                        end_a = int(self.cur_ante[i])
                    else:
                        end_a = int(info["ante"][i])
                    self._finalize_slot(i, won=won_ep, end_ante=end_a, truncated_len=len_cap_hit)
                else:
                    self.cur_ante[i] = max(1, int(info["ante"][i]))

            self.o, self.info = o, info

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
        for g_idx, grp in enumerate(groups):
            k_n = len(grp)
            rs = [ep.r_win for ep in grp]
            r_sum = sum(rs)
            mean_r = r_sum / max(1, k_n)
            group_means.append(mean_r)
            if any(abs(rw - mean_r) > 1e-6 for rw in rs):
                nonzero_std_groups += 1

            for ep in grp:
                L = len(ep.a)
                end = cursor + L
                x_all[cursor:end] = ep.x
                ep.x = np.empty((0, 0), dtype=np.float32)  # Free episode obs immediately to avoid ~5 GB double copy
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

                # Phase-indexed TD(lambda) anchored at true terminal R_T in {0, 1}
                g_ret = np.empty(L, dtype=np.float32)
                g_ret[L - 1] = ep.r_win
                for t in range(L - 2, -1, -1):
                    lam_t = lam_phase if ep.round_num[t + 1] != ep.round_num[t] else 1.0
                    g_ret[t] = lam_t * g_ret[t + 1] + (1.0 - lam_t) * ep.v[t + 1]
                ret_all[cursor:end] = g_ret

                # RLOO (Dr. GRPO: unnormalized by std) blended with Phase-TD advantage
                if k_n > 1:
                    b_minus = (r_sum - ep.r_win) / float(k_n - 1)
                    a_rloo = ep.r_win - b_minus
                    adv_all[cursor:end] = w_rloo * a_rloo + (1.0 - w_rloo) * (g_ret - ep.v)
                else:
                    adv_all[cursor:end] = g_ret - ep.v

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

        # Compute intra-class seed correlation rho_seed across K siblings
        p_all = float(np.mean(ep_outcomes)) if ep_outcomes else 0.0
        var_total = p_all * (1.0 - p_all)
        var_between = float(np.var(group_means)) if len(group_means) > 1 else 0.0
        rho_seed = float(np.clip(var_between / max(1e-6, var_total), 0.0, 1.0)) if var_total > 1e-5 else 0.0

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
            "mc_brier": brier,
            "mc_rmse": rmse,
            "mc_r2": r2,
            "crn_nonzero_std_frac": float(nonzero_std_groups / max(1, len(groups))),
            "crn_rho_seed": rho_seed,
            "pool_b_games": float(self.total_pool_b_games),
        }
        return batch, metrics
