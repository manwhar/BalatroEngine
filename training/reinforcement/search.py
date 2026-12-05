"""Risk-gated determinized lookahead (`Run95RoundSearch`) and Cross-Game Batched Gumbel Search (`BatchedSearchEngine`).

Supports both:
1. Legacy single-game risk-gated determinized search (`Run95RoundSearch`), preserved for
   existing callers (`eval.py --search`, `live_play.py --search`).
2. Phase 4 Cross-Game Multiplexed Gumbel Top-K Sequential Halving + Value-Bootstrapped
   Short-Horizon Shop Search (`BatchedSearchEngine`), multiplexing 128-512 concurrent games
   into a single asynchronously refilled `BalatroVecEnv` worker pool (`load_slots`) with a
   unified GPU forward queue and strict root-level determinization hygiene.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS
from .mcts import (
    MacroCandidate,
    build_macro_candidates_batch,
    decode_greedy_picks_batch,
    has_utility_reorder_opp,
    improved_policy_from_q,
    sequential_halving_stages,
    should_hold_risk_gate,
    sigma_transform,
    smooth_log_prior,
)

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_REROLL_BOSS_ID = ACTION_INDEX["REROLL_BOSS"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_CASH_OUT_ID = ACTION_INDEX["CASH_OUT"]
_ROLL_MAX = 80
_GAME_MAX = 800
_EG_ALPHA = 0.05


def detect_critic_is_pwin(weights_path: str | Any | None) -> bool:
    """Detects whether a checkpoint's main critic is calibrated on `[0, 1]` `P(win)`."""
    if not weights_path:
        return False
    from pathlib import Path
    import json

    p = Path(str(weights_path))
    wdir = p if p.is_dir() else p.parent
    candidates = [wdir / "config.json", wdir.parent.parent / "metrics" / wdir.name / "config.json"]
    for cj in candidates:
        if cj.exists():
            try:
                if json.loads(cj.read_text(encoding="utf-8")).get("pwin_mode", False):
                    return True
            except Exception:
                pass
    pt = (p / "best.pt") if p.is_dir() else p
    if pt.exists():
        try:
            blob = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(blob, dict):
                if blob.get("pwin_mode", False):
                    return True
                if blob.get("extra", {}).get("pwin_mode", False):
                    return True
                if blob.get("cfg", {}).get("pwin_mode", False):
                    return True
        except Exception:
            pass
    return False


def _world_seed(game_id: int, decision_id: int, world_idx: int, stage: int) -> int:
    """Deterministic resample seed derived solely from `(game_id, decision_id, world_idx, stage)`."""
    x = (
        (int(game_id) * 0x9E37_79B1)
        ^ (int(decision_id) * 0x85EB_CA77)
        ^ (int(world_idx) * 0xC2B2_AE3D)
        ^ (int(stage) * 0x27D4_EB2F)
    )
    return int(x & 0x7FFF_FFFF_FFFF_FFFF)


def _sign_test_p(a_wins: list[float], b_wins: list[float]) -> float:
    """One-sided exact sign test probability that `a` beats `b` by chance on discordant worlds."""
    wins_a = sum(1 for x, y in zip(a_wins, b_wins) if x > y)
    n_disc = sum(1 for x, y in zip(a_wins, b_wins) if x != y)
    if n_disc == 0:
        return 1.0
    return sum(math.comb(n_disc, k) for k in range(wins_a, n_disc + 1)) / float(2**n_disc)


@torch.no_grad()
def extract_pwin(
    model,
    ro: torch.Tensor,
    val_t: torch.Tensor,
    *,
    value_source: str = "auto",
    critic_is_pwin: bool = False,
) -> torch.Tensor:
    """Extracts a calibrated `[0, 1]` `P(win)` estimate cleanly across Phase 1-4 checkpoints."""
    v = val_t.float()
    if value_source == "value":
        return v.clamp(0.0, 1.0)
    if value_source == "aux" and getattr(model, "aux", None) is not None:
        lw, _, _ = model.aux(ro.float())
        return torch.sigmoid(lw)
    if critic_is_pwin:
        return v.clamp(0.0, 1.0)
    aux = getattr(model, "aux", None)
    if aux is not None and float(aux.net[2].weight.abs().sum().item()) > 1e-6:
        lw, _, _ = aux(ro.float())
        return torch.sigmoid(lw)
    return torch.sigmoid((v - 10.0) / 5.0)


@torch.no_grad()
def predict_pwin_from_obs(
    model,
    obs_t: torch.Tensor,
    *,
    amp: bool = False,
    value_source: str = "auto",
    critic_is_pwin: bool = False,
) -> torch.Tensor:
    """Batched GPU evaluation of `P(win)` on non-terminal leaf states."""
    use_amp = bool(amp and obs_t.device.type == "cuda")
    if value_source == "value" or (critic_is_pwin and value_source == "auto"):
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            _, val_t = model(obs_t, extra=False)
        return val_t.float().clamp(0.0, 1.0)
    v_pred, aux_preds = model.predict_value_and_aux(obs_t, amp=use_amp)
    if aux_preds is not None and (
        value_source == "aux"
        or float(model.aux.net[2].weight.abs().sum().item()) > 1e-6
    ):
        return aux_preds[0].float().clamp(0.0, 1.0)
    return torch.sigmoid((v_pred.float() - 10.0) / 5.0)


@dataclass(frozen=True, slots=True)
class SearchDecision:
    """Single-game search decision summary returned by `Run95RoundSearch.decide`."""

    action: int
    picks: list[int]
    confidence: float
    value: float
    top3_str: str
    used_search: bool = False
    overrode_greedy: bool = False
    greedy_clears: int = 0
    chosen_clears: int = 0
    worlds: int = 0
    note: str = ""


@dataclass(slots=True)
class SearchResult:
    """Full Phase 4 batched search result including improved Gumbel policy & pick specs."""

    action: int
    picks: list[int]
    sel_spec: np.ndarray      # shape (4,) int32 [vi, lo, hi, elig]
    pick_masks: np.ndarray    # shape (5,) int32
    pi_improved: np.ndarray   # shape (N_ACTIONS,) float32
    q_root: float
    v_prior: float
    conf: float
    used_search: bool
    overrode_greedy: bool
    cand_count: int = 0
    worlds_evaluated: int = 0
    top3_str: str = ""
    note: str = ""
    kl_prior: float = 0.0
    distill_action: int = -1
    distill_picks: list[int] | None = None
    distill_sel_spec: np.ndarray | None = None
    distill_pick_masks: np.ndarray | None = None


@dataclass(slots=True)
class _RolloutTask:
    game_slot: int          # index within active searching games (0..G_s-1)
    cand_idx: int
    action: int
    picks: tuple[int, ...]
    world_idx: int
    world_seed: int
    mode: str               # "round" or "shop"
    max_steps: int
    shop_horizon_blinds: int
    steps_taken: int = 0
    blinds_gained: int = 0
    just_loaded: bool = True
    force_cashout: bool = False


class BatchedSearchEngine:
    """Cross-game multiplexed Gumbel Top-K Sequential Halving + Value-Bootstrapped Shop Search."""

    def __init__(
        self,
        net,
        device: torch.device,
        *,
        max_workers: int = 1024,
        threads: int = 16,
        amp: bool = True,
        reorder_mask: bool = True,
        search_rounds: bool = True,
        search_shops: bool = True,
        gumbel_m: int = 10,
        round_sim_budget: int = 48,
        shop_sim_budget: int = 64,
        shop_horizon_blinds: int = 2,
        round_samples: int = 4,
        min_worlds: int = 4,
        max_final_worlds: int = 16,
        round_max_steps: int = 32,
        shop_max_steps: int = 110,
        c_visit: float = 50.0,
        c_scale: float = 2.0,
        risk_gate: bool = True,
        use_gumbel_noise: bool = True,
        bootstrap_round_pwin: bool = True,
        value_source: str = "auto",
        critic_is_pwin: bool = False,
        lp_prior_mix: float = 0.005,
        q_span_floor: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.net = net
        self.model = net.model
        self.device = device
        self.max_workers = max(64, int(max_workers))
        self.threads = int(threads)
        self.amp = bool(amp and device.type == "cuda")
        self.reorder_mask = bool(reorder_mask)
        self.search_rounds = bool(search_rounds)
        self.search_shops = bool(search_shops)
        self.gumbel_m = max(2, int(gumbel_m))
        self.round_sim_budget = max(4, int(round_sim_budget))
        self.shop_sim_budget = max(4, int(shop_sim_budget))
        self.shop_horizon_blinds = max(1, int(shop_horizon_blinds))
        self.round_samples = max(0, int(round_samples))
        self.min_worlds = max(1, int(min_worlds))
        self.max_final_worlds = max(2, int(max_final_worlds))
        self.round_max_steps = max(10, int(round_max_steps))
        self.shop_max_steps = max(20, int(shop_max_steps))
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.risk_gate = bool(risk_gate)
        self.use_gumbel_noise = bool(use_gumbel_noise)
        self.bootstrap_round_pwin = bool(bootstrap_round_pwin)
        self.value_source = str(value_source)
        self.critic_is_pwin = bool(critic_is_pwin)
        self.lp_prior_mix = float(lp_prior_mix)
        self.q_span_floor = float(q_span_floor)
        self.rng = np.random.default_rng(int(seed) + 123_457)

        self.gmap: dict[str, tuple[int, int, int]] = dict(getattr(self.model, "g", {}))
        self._sc_off: int | None = self.gmap["scalars"][0] if "scalars" in self.gmap else None
        self._vecs: dict[int, BalatroVecEnv] = {}

        # Telemetry counters
        self.total_searches = 0
        self.round_searches = 0
        self.shop_searches = 0
        self.gate_skips = 0
        self.overrides = 0
        self.total_rollout_steps = 0
        self.total_leaf_evals = 0

    def _ensure_vec(self, target_slots: int) -> BalatroVecEnv:
        """Selects the smallest power-of-2-tiered `BalatroVecEnv` fitting `target_slots`."""
        tiers = (64, 128, 256, 512, 1024, 2048, 4096)
        capped = min(self.max_workers, max(64, int(target_slots)))
        cap = capped
        for t in tiers:
            if t >= capped:
                cap = min(self.max_workers, t)
                break
        vec = self._vecs.get(cap)
        if vec is None:
            vec = BalatroVecEnv(
                cap,
                threads=min(self.threads, cap),
                max_steps=3000,
                endless_ante=8,
                reorder_mask=self.reorder_mask,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
            self._vecs[cap] = vec
        return vec

    def close(self) -> None:
        for vec in self._vecs.values():
            vec.close()
        self._vecs.clear()

    @staticmethod
    def _classify_state(
        st_name: str,
        mask_np: np.ndarray,
        is_term: bool,
        run_won: bool,
        *,
        search_rounds: bool,
        search_shops: bool,
        obs_row: np.ndarray | None = None,
        gmap: dict[str, tuple[int, int, int]] | None = None,
    ) -> str | None:
        """Returns `'round'`, `'shop'`, or `None` if state should run greedy directly."""
        if is_term or run_won:
            return None
        legal_n = int(mask_np.sum())
        if legal_n <= 1:
            return None
        if st_name == "SelectingHand" and search_rounds:
            return "round"
        if search_shops:
            if st_name in ("Shop", "Pack"):
                return "shop"
            if st_name == "BlindSelect" and (
                bool(mask_np[_SKIP_BLIND_ID])
                or bool(mask_np[_REROLL_BOSS_ID])
                or (
                    bool(mask_np[_REORDER_ID])
                    and obs_row is not None
                    and gmap is not None
                    and has_utility_reorder_opp(obs_row, gmap)
                )
            ):
                return "shop"
        return None

    @torch.no_grad()
    def _run_rollout_tasks(
        self,
        tasks: list[_RolloutTask],
        src_envs: Sequence[BalatroEnv],
    ) -> dict[tuple[int, int], list[tuple[float, bool, float]]]:
        """Executes all `tasks` in a shared `BalatroVecEnv` worker pool with async slot refilling.

        Returns `{(game_slot, cand_idx): [(q_score, cleared_flag, chip_frac), ...]}`.
        """
        out: dict[tuple[int, int], list[tuple[float, bool, float]]] = {}
        if not tasks:
            return out

        vec = self._ensure_vec(len(tasks))
        cap = vec.n
        slot_task: list[_RolloutTask | None] = [None] * cap
        free_slots: list[int] = list(range(cap))
        cursor = 0
        was_training = self.model.training
        prev_buckets = getattr(self.model, "len_buckets", 1)
        self.model.eval()
        use_amp = bool(self.amp and self.device.type == "cuda")

        def record(t: _RolloutTask, q_score: float, cleared: bool, frac: float) -> None:
            out.setdefault((t.game_slot, t.cand_idx), []).append((float(q_score), bool(cleared), float(frac)))

        try:
            while cursor < len(tasks) or any(t is not None for t in slot_task):
                # 1. Refill free worker slots asynchronously via Rust `load_slots`
                if free_slots and cursor < len(tasks):
                    batch_n = min(len(free_slots), len(tasks) - cursor)
                    load_idx = free_slots[:batch_n]
                    free_slots = free_slots[batch_n:]
                    load_envs = []
                    load_seeds = []
                    for s_i in load_idx:
                        t = tasks[cursor]
                        cursor += 1
                        t.just_loaded = True
                        slot_task[s_i] = t
                        load_envs.append(src_envs[t.game_slot])
                        load_seeds.append(t.world_seed)
                    vec.load_slots(load_idx, load_envs, load_seeds)

                active_slots = [i for i, t in enumerate(slot_task) if t is not None]
                if not active_slots:
                    break

                # 2. Prepare actions: first-step uses exact root candidate, continuing steps use batched GPU greedy policy
                a_np = np.zeros(cap, dtype=np.int32)
                pk_np = np.full((cap, 5), -1, dtype=np.int32)
                cont_slots: list[int] = []

                for i in active_slots:
                    t = slot_task[i]
                    assert t is not None
                    if t.just_loaded:
                        a_np[i] = t.action
                        for k_p, pv in enumerate(t.picks[:5]):
                            pk_np[i, k_p] = pv
                        t.just_loaded = False
                    elif t.force_cashout and bool(vec._masks[i, _CASH_OUT_ID]):
                        a_np[i] = _CASH_OUT_ID
                        t.force_cashout = False
                    else:
                        t.force_cashout = False
                        cont_slots.append(i)

                if cont_slots:
                    # Avoid splitting small micro-batches into tiny len_buckets kernels
                    if hasattr(self.model, "len_buckets"):
                        self.model.len_buckets = 1 if len(cont_slots) <= 64 else prev_buckets
                    c_arr = np.asarray(cont_slots, dtype=np.int64)
                    raw_t = torch.from_numpy(vec.obs_buffer[c_arr]).to(self.device)
                    sel_t = torch.from_numpy(vec._sel[c_arr]).to(self.device)
                    obs_t = torch.cat([raw_t, sel_t], dim=1)
                    mask_t = torch.from_numpy(vec._masks.view(bool)[c_arr]).to(self.device)
                    spec_t = torch.from_numpy(vec._specs[c_arr]).to(self.device).long()
                    hctx_np = vec._hctx[c_arr]
                    hctx_t = torch.from_numpy(hctx_np).to(self.device)

                    a_sub, _, _, pk_sub, _, _ = self.model.act(
                        obs_t,
                        mask_t,
                        spec_t,
                        hctx_t,
                        hctx_np,
                        amp=use_amp,
                        pick_fn=self.net.pick_roll,
                        greedy=True,
                    )
                    apk = torch.cat([a_sub[:, None], pk_sub], dim=1).cpu().numpy()
                    a_np[c_arr] = apk[:, 0]
                    pk_np[c_arr] = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

                # 3. Step all active workers in parallel on Rayon
                self.total_rollout_steps += len(active_slots)
                o, _, term, trunc, info = vec.step(a_np, pk_np)
                statuses = vec.game_statuses() if self._sc_off is None else None

                # 4. Detect finished workers & queue non-terminal leaf states for unified GPU P(win) evaluation
                leaf_slots: list[int] = []
                leaf_cleared: list[bool] = []
                leaf_frac: list[float] = []
                obs_buf = vec.obs_buffer
                sc_off = self._sc_off

                for i in active_slots:
                    t = slot_task[i]
                    assert t is not None
                    t.steps_taken += 1
                    t.blinds_gained += int(info["blinds"][i])
                    is_done = bool(term[i] or trunc[i])

                    if is_done:
                        won = bool(info["won"][i])
                        q_val = 1.0 if won else 0.0
                        record(t, q_val, won, 1.0 if won else 0.0)
                        slot_task[i] = None
                        free_slots.append(i)
                        continue

                    if sc_off is not None:
                        st_idx = int(np.argmax(obs_buf[i, sc_off : sc_off + 10]))
                        chips = float(obs_buf[i, sc_off + 15])
                        blind_chips = float(obs_buf[i, sc_off + 16])
                        rwon = bool(obs_buf[i, sc_off + 45] > 0.5)
                        is_term = st_idx == 9
                        is_selecting = st_idx == 1
                        is_round_eval = st_idx == 2
                    else:
                        assert statuses is not None
                        st_name, _, _, chips, blind_chips, rwon, is_term = statuses[i]
                        is_selecting = st_name == "SelectingHand"
                        is_round_eval = st_name == "RoundEval"

                    if rwon:
                        record(t, 1.0, True, 1.0)
                        slot_task[i] = None
                        free_slots.append(i)
                        continue
                    if is_term:
                        record(t, 0.0, False, 0.0)
                        slot_task[i] = None
                        free_slots.append(i)
                        continue

                    frac = min(1.0, float(chips / blind_chips)) if blind_chips > 0 else 1.0
                    if t.mode == "round":
                        cleared = (not is_selecting) or (t.blinds_gained > 0)
                        if cleared and is_round_eval and t.steps_taken < t.max_steps + 4:
                            t.force_cashout = True
                            continue
                        hit_limit = t.steps_taken >= t.max_steps
                        if cleared or hit_limit:
                            if self.bootstrap_round_pwin:
                                leaf_slots.append(i)
                                leaf_cleared.append(cleared)
                                leaf_frac.append(1.0 if cleared else frac)
                            else:
                                q_val = (1.0 if cleared else 0.0) + 0.01 * (1.0 if cleared else frac)
                                record(t, q_val, cleared, 1.0 if cleared else frac)
                                slot_task[i] = None
                                free_slots.append(i)
                    else:
                        # Short-horizon Shop Search advances past RoundEval CASH_OUT before leaf eval
                        reached_horizon = t.blinds_gained >= t.shop_horizon_blinds
                        if reached_horizon and is_round_eval and t.steps_taken < t.max_steps + 4:
                            t.force_cashout = True
                            continue
                        hit_limit = t.steps_taken >= t.max_steps
                        if reached_horizon or hit_limit:
                            leaf_slots.append(i)
                            leaf_cleared.append(reached_horizon)
                            leaf_frac.append(frac)

                if leaf_slots:
                    self.total_leaf_evals += len(leaf_slots)
                    l_arr = np.asarray(leaf_slots, dtype=np.int64)
                    raw_l = torch.from_numpy(vec.obs_buffer[l_arr]).to(self.device)
                    sel_l = torch.from_numpy(o["selection"][l_arr]).to(self.device)
                    obs_l = torch.cat([raw_l, sel_l], dim=1)
                    pwin_t = predict_pwin_from_obs(
                        self.model,
                        obs_l,
                        amp=use_amp,
                        value_source=self.value_source,
                        critic_is_pwin=self.critic_is_pwin,
                    )
                    for s_i, pv, cl, fr in zip(leaf_slots, pwin_t.tolist(), leaf_cleared, leaf_frac):
                        t = slot_task[s_i]
                        assert t is not None
                        if t.mode == "round":
                            # Ensure every blind clear strictly beats every timeout failure across all P(win) ranges
                            q_val = (0.05 + 0.95 * float(pv)) if cl else (0.04 * float(pv) + 1e-3 * float(fr))
                        else:
                            q_val = float(pv)
                        record(t, q_val, cl, fr)
                        slot_task[s_i] = None
                        free_slots.append(s_i)
        finally:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = prev_buckets
            if was_training:
                self.model.train()

        return out

    @torch.no_grad()
    def search_batch(
        self,
        envs: Sequence[BalatroEnv],
        infos: Sequence[dict[str, Any]],
        game_ids: Sequence[int],
        decision_ids: Sequence[int],
    ) -> list[SearchResult]:
        """Searches a batch of `B` concurrent games (`1..512`) and returns full `SearchResult`s."""
        bsz = len(envs)
        if bsz == 0:
            return []

        was_training = self.model.training
        self.model.eval()
        use_amp = bool(self.amp and self.device.type == "cuda")

        # 1. Unified prior GPU forward pass over all `B` games
        raw_np = np.stack([e.obs_buffer for e in envs], axis=0)
        sel_np = np.stack([e._selbuf for e in envs], axis=0)
        mask_np = np.stack([inf["action_mask"] for inf in infos], axis=0).astype(bool)
        spec_np = np.stack([inf["sel_spec"] for inf in infos], axis=0)
        hctx_np = np.stack([inf["hand_ctx"] for inf in infos], axis=0)

        x_t = torch.cat([torch.from_numpy(raw_np).to(self.device), torch.from_numpy(sel_np).to(self.device)], dim=1)
        mask_t = torch.from_numpy(mask_np).to(self.device)
        spec_t = torch.from_numpy(spec_np).to(self.device).long()
        hctx_t = torch.from_numpy(hctx_np).to(self.device)

        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            logits, val_t, hand_h, glob_h, hand_info, joker_h = self.model(x_t, extra=True)
            lp_a, _ = self.model.action_dist(logits, glob_h, mask_t)
            pwin_t = extract_pwin(
                self.model,
                glob_h[:, 0],
                val_t,
                value_source=self.value_source,
                critic_is_pwin=self.critic_is_pwin,
            )

        probs_t = lp_a.exp()
        greedy_a_t = lp_a.argmax(dim=-1)
        g_pk_t, g_sp_t, g_pm_t = decode_greedy_picks_batch(
            self.model,
            greedy_a_t,
            spec_t,
            hctx_t,
            hctx_np,
            hand_h,
            glob_h,
            hand_info,
            joker_h,
            amp=use_amp,
        )

        greedy_a_np = greedy_a_t.cpu().numpy()
        g_pk_np = g_pk_t.cpu().numpy()
        g_sp_np = g_sp_t.cpu().numpy()
        g_pm_np = g_pm_t.cpu().numpy()
        probs_np = probs_t.float().cpu().numpy()
        lp_np = lp_a.float().cpu().numpy()
        pwin_np = pwin_t.float().cpu().numpy()

        # Classify games: bypass vs round search vs shop search
        results: list[SearchResult | None] = [None] * bsz
        search_gi: list[int] = []
        search_modes: list[str] = []

        for i in range(bsz):
            st_name, _, _, _, _, run_won, is_term = envs[i].status()
            mode = self._classify_state(
                st_name,
                mask_np[i],
                is_term,
                run_won,
                search_rounds=self.search_rounds,
                search_shops=self.search_shops,
                obs_row=raw_np[i],
                gmap=self.gmap,
            )
            ga = int(greedy_a_np[i])

            if mode is None:
                p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                s_p = float(p_vec.sum())
                if s_p > 0.0:
                    p_vec /= s_p
                top3 = _format_top3(probs_np[i], mask_np[i])
                pks = [int(p) for p in g_pk_np[i] if int(p) >= 0]
                results[i] = SearchResult(
                    action=ga,
                    picks=pks,
                    sel_spec=g_sp_np[i].copy(),
                    pick_masks=g_pm_np[i].copy(),
                    pi_improved=p_vec,
                    q_root=float(pwin_np[i]),
                    v_prior=float(pwin_np[i]),
                    conf=float(probs_np[i, ga]),
                    used_search=False,
                    overrode_greedy=False,
                    top3_str=top3,
                    distill_action=ga,
                    distill_picks=list(pks),
                    distill_sel_spec=g_sp_np[i].copy(),
                    distill_pick_masks=g_pm_np[i].copy(),
                )
            else:
                search_gi.append(i)
                search_modes.append(mode)

        if not search_gi:
            if was_training:
                self.model.train()
            return [r for r in results if r is not None]

        # 2. Extract macro-action candidates per searching game
        idx_s = torch.tensor(search_gi, device=self.device, dtype=torch.long)
        is_combat_s = [m == "round" for m in search_modes]
        cands_batch, gumbels_batch = build_macro_candidates_batch(
            self.model,
            x_t.index_select(0, idx_s),
            mask_t.index_select(0, idx_s),
            spec_t.index_select(0, idx_s),
            hctx_t.index_select(0, idx_s),
            hctx_np[np.asarray(search_gi, dtype=np.int64)],
            lp_a.index_select(0, idx_s),
            hand_h.index_select(0, idx_s),
            glob_h.index_select(0, idx_s),
            tuple(t.index_select(0, idx_s) for t in hand_info),
            joker_h.index_select(0, idx_s),
            is_combat=is_combat_s,
            top_m=self.gumbel_m,
            samples_per_state=self.round_samples,
            rng=self.rng,
            gmap=self.gmap,
            amp=use_amp,
            pick_fn=self.net.pick_roll,
        )

        # Zero out Gumbel noise if pure deterministic test-time inference is requested
        if not self.use_gumbel_noise:
            gumbels_batch = [np.zeros_like(g) for g in gumbels_batch]

        # Initialize halving state per searching game
        n_s = len(search_gi)
        src_envs_s = [envs[gi] for gi in search_gi]
        surviving: list[list[int]] = [list(range(len(cands_batch[k]))) for k in range(n_s)]
        q_sums: list[dict[int, float]] = [{ci: 0.0 for ci in range(len(cands_batch[k]))} for k in range(n_s)]
        q_cnts: list[dict[int, int]] = [{ci: 0 for ci in range(len(cands_batch[k]))} for k in range(n_s)]
        clear_cnts: list[dict[int, int]] = [{ci: 0 for ci in range(len(cands_batch[k]))} for k in range(n_s)]
        stages_list: list[list[tuple[int, int]]] = []
        gate_passed = [False] * n_s
        world_cursor = [0] * n_s

        # 2a. Optional risk gate on `round` states (skip trivial 100%-clear turns unless utility/seal opps exist)
        if self.risk_gate:
            gate_tasks: list[_RolloutTask] = []
            gate_w = min(self.max_final_worlds, max(4, self.min_worlds * 2))
            for k in range(n_s):
                if search_modes[k] == "round" and len(cands_batch[k]) > 1:
                    c0 = cands_batch[k][0]
                    gi = search_gi[k]
                    if should_hold_risk_gate(raw_np[gi], c0.action, c0.picks, self.gmap):
                        continue
                    for w in range(gate_w):
                        ws = _world_seed(game_ids[gi], decision_ids[gi], w, 0)
                        gate_tasks.append(
                            _RolloutTask(
                                game_slot=k,
                                cand_idx=0,
                                action=c0.action,
                                picks=c0.picks,
                                world_idx=w,
                                world_seed=ws,
                                mode="round",
                                max_steps=self.round_max_steps,
                                shop_horizon_blinds=self.shop_horizon_blinds,
                            )
                        )
            if gate_tasks:
                gres = self._run_rollout_tasks(gate_tasks, src_envs_s)
                for (k, ci), vals in gres.items():
                    for qv, cl, _ in vals:
                        q_sums[k][ci] += qv
                        q_cnts[k][ci] += 1
                        clear_cnts[k][ci] += 1 if cl else 0
                    world_cursor[k] = gate_w
                    if clear_cnts[k][0] == len(vals):
                        gate_passed[k] = True
                        self.gate_skips += 1

        # Compute Sequential Halving schedules for games not skipped by gate
        for k in range(n_s):
            self.total_searches += 1
            if search_modes[k] == "round":
                self.round_searches += 1
            else:
                self.shop_searches += 1
            if gate_passed[k] or len(cands_batch[k]) <= 1:
                stages_list.append([])
            else:
                budget = self.round_sim_budget if search_modes[k] == "round" else self.shop_sim_budget
                stages_list.append(
                    sequential_halving_stages(
                        len(cands_batch[k]),
                        budget,
                        min_worlds=self.min_worlds,
                        max_final_worlds=self.max_final_worlds,
                    )
                )

        eff_lp_batch = [
            smooth_log_prior(lp_np[search_gi[k]], mask_np[search_gi[k]], prior_mix=self.lp_prior_mix)
            for k in range(n_s)
        ]

        # 3. Synchronized cross-game Sequential Halving rounds (ALL games multiplexed into one vec pool!)
        max_rounds = max((len(st) for st in stages_list), default=0)
        for st_idx in range(max_rounds):
            stage_tasks: list[_RolloutTask] = []
            for k in range(n_s):
                if st_idx >= len(stages_list[k]):
                    continue
                _, delta_w = stages_list[k][st_idx]
                gi = search_gi[k]
                mode = search_modes[k]
                max_st = self.round_max_steps if mode == "round" else self.shop_max_steps
                # Shared CRN world seeds for this stage across all surviving candidates of game k
                w_seeds = [
                    _world_seed(game_ids[gi], decision_ids[gi], world_cursor[k] + wi, st_idx + 1)
                    for wi in range(delta_w)
                ]
                for ci in surviving[k]:
                    cand = cands_batch[k][ci]
                    for wi, ws in enumerate(w_seeds):
                        stage_tasks.append(
                            _RolloutTask(
                                game_slot=k,
                                cand_idx=ci,
                                action=cand.action,
                                picks=cand.picks,
                                world_idx=world_cursor[k] + wi,
                                world_seed=ws,
                                mode=mode,
                                max_steps=max_st,
                                shop_horizon_blinds=self.shop_horizon_blinds,
                            )
                        )
                world_cursor[k] += delta_w

            if not stage_tasks:
                break

            sres = self._run_rollout_tasks(stage_tasks, src_envs_s)
            for (k, ci), vals in sres.items():
                for qv, cl, _ in vals:
                    q_sums[k][ci] += qv
                    q_cnts[k][ci] += 1
                    clear_cnts[k][ci] += 1 if cl else 0

            # Halve each active game cleanly using Danihelka et al. score `log_pi + g + sigma(Q)`
            for k in range(n_s):
                if st_idx >= len(stages_list[k]):
                    continue
                is_last_stage = (st_idx == len(stages_list[k]) - 1)
                gi = search_gi[k]
                max_n = max((q_cnts[k][ci] for ci in surviving[k]), default=1)
                q_arr = np.array(
                    [q_sums[k][ci] / max(1, q_cnts[k][ci]) for ci in surviving[k]],
                    dtype=np.float64,
                )
                span = max(self.q_span_floor, float(q_arr.max() - q_arr.min())) if self.q_span_floor > 0.0 else 1.0
                q_norm = (q_arr - q_arr.min()) / span
                sig = sigma_transform(q_norm, max_n, c_visit=self.c_visit, c_scale=self.c_scale)
                scored = []
                for pos, ci in enumerate(surviving[k]):
                    aid = cands_batch[k][ci].action
                    score = float(eff_lp_batch[k][aid] + gumbels_batch[k][aid] + sig[pos])
                    scored.append((score, ci))
                scored.sort(key=lambda x: x[0], reverse=True)
                keep_n = 1 if is_last_stage else max(2, (len(surviving[k]) + 1) // 2)
                surviving[k] = [ci for _, ci in scored[:keep_n]]

        # 4. Compute final chosen macro-action, noise-free distill target & improved Gumbel policy `pi_improved`
        for k in range(n_s):
            gi = search_gi[k]
            cands = cands_batch[k]
            visited_acts = [c.action for c in cands]
            cand_q = [
                (q_sums[k][ci] / q_cnts[k][ci]) if q_cnts[k][ci] > 0 else float(pwin_np[gi])
                for ci in range(len(cands))
            ]
            cand_n = [q_cnts[k][ci] for ci in range(len(cands))]

            greedy_a = int(greedy_a_np[gi])
            greedy_pks = [int(p) for p in g_pk_np[gi] if int(p) >= 0]

            if gate_passed[k]:
                # Unanimous risk-gate clear without searching rivals: keep exact masked prior to avoid v_mix inversion
                pi_imp = np.where(mask_np[gi], probs_np[gi], 0.0).astype(np.float32)
                s_p = float(pi_imp.sum())
                if s_p > 0.0:
                    pi_imp /= s_p
                chosen = cands[0]
                dist_cand = cands[0]
                overrode = False
                kl_val = 0.0
                q_root_val = float(cand_q[0])
            else:
                pi_imp = improved_policy_from_q(
                    lp_np[gi],
                    mask_np[gi],
                    float(pwin_np[gi]),
                    visited_acts,
                    cand_q,
                    cand_n,
                    c_visit=self.c_visit,
                    c_scale=self.c_scale,
                    prior_mix=self.lp_prior_mix,
                    q_span_floor=self.q_span_floor,
                )

                best_ci = surviving[k][0] if surviving[k] else 0
                chosen = cands[best_ci]

                # Select noise-free distillation candidate matching argmax(pi_improved)
                dist_aid = int(np.argmax(np.where(mask_np[gi], pi_imp, -1e9)))
                matching = [ci for ci, c in enumerate(cands) if c.action == dist_aid]
                if matching:
                    dist_ci = max(matching, key=lambda ci: (cand_n[ci] > 0, cand_q[ci], cand_n[ci]))
                    dist_cand = cands[dist_ci]
                else:
                    dist_cand = chosen

                overrode = (dist_cand.action != greedy_a) or (list(dist_cand.picks) != greedy_pks)
                if dist_cand.action != greedy_a:
                    self.overrides += 1

                pos_kl = mask_np[gi] & (pi_imp > 1e-12)
                if pos_kl.any():
                    lp_pos = np.maximum(-30.0, lp_np[gi][pos_kl].astype(np.float64))
                    pi_pos = pi_imp[pos_kl].astype(np.float64)
                    kl_val = float(np.clip(np.sum(pi_pos * (np.log(pi_pos) - lp_pos)), 0.0, 20.0))
                else:
                    kl_val = 0.0
                q_root_val = float(cand_q[best_ci])

            total_evals = sum(cand_n)
            results[gi] = SearchResult(
                action=int(chosen.action),
                picks=list(chosen.picks),
                sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
                pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
                pi_improved=pi_imp,
                q_root=q_root_val,
                v_prior=float(pwin_np[gi]),
                conf=float(probs_np[gi, chosen.action]),
                used_search=True,
                overrode_greedy=overrode,
                cand_count=len(cands),
                worlds_evaluated=total_evals,
                top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                note=f"{search_modes[k]} q={q_root_val:.3f} (v={pwin_np[gi]:.3f}, sims={total_evals})",
                kl_prior=kl_val,
                distill_action=int(dist_cand.action),
                distill_picks=list(dist_cand.picks),
                distill_sel_spec=np.asarray(dist_cand.sel_spec, dtype=np.int32),
                distill_pick_masks=np.asarray(dist_cand.pick_masks, dtype=np.int32),
            )

        if was_training:
            self.model.train()
        return [r for r in results if r is not None]


def _format_top3(probs_1d: np.ndarray, mask_1d: np.ndarray) -> str:
    legal = np.flatnonzero(mask_1d)
    if len(legal) == 0:
        return ""
    k = min(3, len(legal))
    order = legal[np.argsort(-probs_1d[legal])[:k]]
    return "  ".join(
        f"{rk}. {ACTIONS[int(ai)]} {float(probs_1d[ai]):.0%}"
        for rk, ai in enumerate(order, 1)
        if float(probs_1d[ai]) >= 0.005
    )


class Run95RoundSearch:
    """Risk-gated determinized round & optional endgame / Gumbel shop search for `run95` checkpoints."""

    def __init__(
        self,
        net,
        device: torch.device,
        *,
        gate: int = 16,
        final: int = 32,
        keep: int = 4,
        top_k: int = 5,
        samples: int = 12,
        min_ante: int = 1,
        endgame: bool = False,
        eg_gate: int = 8,
        eg_final: int = 32,
        eg_keep: int = 2,
        eg_min_ante: int = 8,
        shop_search: bool = False,
        shop_horizon_blinds: int = 2,
        gumbel_m: int = 10,
        threads: int = 16,
        amp: bool = True,
        reorder_mask: bool = True,
        critic_is_pwin: bool = False,
        lp_prior_mix: float = 0.005,
        q_span_floor: float = 0.0,
    ) -> None:
        self.net = net
        self.model = net.model
        self.device = device
        self.gate = max(1, int(gate))
        self.final = max(2, int(final))
        self.keep = max(1, int(keep))
        self.top_k = max(1, int(top_k))
        self.samples = max(0, int(samples))
        self.min_ante = int(min_ante)
        self.endgame = bool(endgame)
        self.eg_gate = max(1, int(eg_gate))
        self.eg_final = max(2, int(eg_final))
        self.eg_keep = max(1, int(eg_keep))
        self.eg_min_ante = int(eg_min_ante)
        self.shop_search = bool(shop_search)
        self.shop_horizon_blinds = max(1, int(shop_horizon_blinds))
        self.gumbel_m = max(2, int(gumbel_m))
        self.threads = int(threads)
        self.amp = bool(amp and device.type == "cuda")
        self.reorder_mask = bool(reorder_mask)
        self.critic_is_pwin = bool(critic_is_pwin)
        self.lp_prior_mix = float(lp_prior_mix)
        self.q_span_floor = float(q_span_floor)
        self._vec: BalatroVecEnv | None = None
        self._gumbel_engine: BatchedSearchEngine | None = None

        # Runtime accounting
        self.searches_round = 0
        self.gate_passes = 0
        self.overrides_round = 0
        self.searches_endgame = 0
        self.overrides_endgame = 0

    def _get_vec(self, min_slots: int) -> BalatroVecEnv:
        cap = max(64, int(min_slots))
        if self._vec is None or self._vec.n < cap:
            if self._vec is not None:
                self._vec.close()
            self._vec = BalatroVecEnv(
                cap,
                threads=min(self.threads, cap),
                max_steps=3000,
                endless_ante=8,
                reorder_mask=self.reorder_mask,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
        return self._vec

    def _get_engine(self) -> BatchedSearchEngine:
        if self._gumbel_engine is None:
            self._gumbel_engine = BatchedSearchEngine(
                self.net,
                self.device,
                threads=self.threads,
                amp=self.amp,
                reorder_mask=self.reorder_mask,
                search_rounds=True,
                search_shops=self.shop_search,
                gumbel_m=self.gumbel_m,
                round_sim_budget=max(32, self.gate * 3),
                shop_sim_budget=max(48, self.final * 2),
                shop_horizon_blinds=self.shop_horizon_blinds,
                round_samples=min(6, self.samples),
                min_worlds=max(4, min(6, self.gate // 4)),
                max_final_worlds=self.final,
                risk_gate=True,
                use_gumbel_noise=False,  # Deterministic search at test/live inference time
                critic_is_pwin=self.critic_is_pwin,
                lp_prior_mix=self.lp_prior_mix,
                q_span_floor=self.q_span_floor,
                c_scale=2.0,
            )
        else:
            self._gumbel_engine.net = self.net
            self._gumbel_engine.model = self.net.model
        return self._gumbel_engine

    def close(self) -> None:
        if self._vec is not None:
            self._vec.close()
            self._vec = None
        if self._gumbel_engine is not None:
            self._gumbel_engine.close()
            self._gumbel_engine = None

    @torch.no_grad()
    def _greedy_and_candidates(
        self,
        env: BalatroEnv,
        info: dict[str, Any],
        *,
        include_all_legal: bool = False,
    ) -> tuple[tuple[int, list[int]], float, float, str, list[tuple[int, tuple[int, ...]]]]:
        mask_np = info["action_mask"]
        legal_idxs = np.flatnonzero(mask_np)
        if len(legal_idxs) == 0:
            raise RuntimeError("No legal actions in state")

        x = torch.from_numpy(env.full_obs[None]).to(self.device)
        mask_t = torch.from_numpy(mask_np[None]).to(self.device)
        spec_t = torch.from_numpy(info["sel_spec"][None]).to(self.device).long()
        hctx_np = info["hand_ctx"][None]
        hctx_t = torch.from_numpy(hctx_np).to(self.device)

        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            out = self.model(x, extra=True)
            logits, val_t, hand_x, glob_h, hand_info, joker_h = out
            lp_a, _ = self.model.action_dist(logits, glob_h, mask_t)

        probs = lp_a[0].exp()
        greedy_a = int(lp_a.argmax(-1).item())
        conf = float(probs[greedy_a].item())
        val = float(val_t[0].float().item())

        k = min(3, len(legal_idxs))
        top_p, top_i = probs.topk(k)
        top3_str = "  ".join(
            f"{rk}. {ACTIONS[int(ai.item())]} {float(pi.item()):.0%}"
            for rk, (pi, ai) in enumerate(zip(top_p, top_i), 1)
            if float(pi.item()) >= 0.005
        )

        if include_all_legal:
            cand_acts = [int(i) for i in legal_idxs if int(i) != _REORDER_ID]
        else:
            top_n = min(self.top_k + 1, len(legal_idxs))
            cand_acts = [int(i) for i in probs.topk(top_n).indices.tolist() if int(i) != _REORDER_ID][: self.top_k]
        if greedy_a not in cand_acts and greedy_a != _REORDER_ID:
            cand_acts.insert(0, greedy_a)
        elif greedy_a in cand_acts and cand_acts[0] != greedy_a:
            cand_acts.remove(greedy_a)
            cand_acts.insert(0, greedy_a)

        cands: list[tuple[int, tuple[int, ...]]] = []
        seen: set[tuple[int, tuple[int, ...]]] = set()

        def add_cand(aid: int, pks: Sequence[int]) -> None:
            key = (int(aid), tuple(int(p) for p in pks if int(p) >= 0))
            if key not in seen:
                seen.add(key)
                cands.append(key)

        if cand_acts:
            a_b = torch.tensor(cand_acts, device=self.device, dtype=torch.long)
            pk_b, _, _ = decode_greedy_picks_batch(
                self.model,
                a_b,
                spec_t.expand(len(cand_acts), -1, -1),
                hctx_t.expand(len(cand_acts), -1),
                np.repeat(hctx_np, len(cand_acts), axis=0),
                hand_x.expand(len(cand_acts), *hand_x.shape[1:]),
                glob_h.expand(len(cand_acts), *glob_h.shape[1:]),
                tuple(t.expand(len(cand_acts), *t.shape[1:]) for t in hand_info),
                joker_h.expand(len(cand_acts), *joker_h.shape[1:]),
                amp=self.amp,
            )
            for aid, row in zip(cand_acts, pk_b.tolist()):
                add_cand(aid, row)

        greedy_pair = cands[0] if cands else (greedy_a, ())

        if not include_all_legal and self.samples > 0:
            ns = self.samples
            x_s = x.expand(ns, -1)
            mask_s = mask_t.expand(ns, -1)
            if _REORDER_ID < mask_s.shape[1]:
                mask_s = mask_s.clone()
                mask_s[:, _REORDER_ID] = False
            if mask_s.any():
                a_s, _, _, pk_s, _, _ = self.model.act(
                    x_s,
                    mask_s,
                    spec_t.expand(ns, -1, -1),
                    hctx_t.expand(ns, -1),
                    np.repeat(hctx_np, ns, axis=0),
                    amp=self.amp,
                    pick_fn=self.net.pick_roll,
                    greedy=False,
                )
                for aid, row in zip(a_s.tolist(), pk_s.tolist()):
                    if aid != _REORDER_ID:
                        add_cand(aid, row)

        return (greedy_pair[0], list(greedy_pair[1])), conf, val, top3_str, cands

    @torch.no_grad()
    def _rollout_candidates(
        self,
        env: BalatroEnv,
        cands: list[tuple[int, tuple[int, ...]]],
        world_seeds: list[int],
        *,
        mode: str,
    ) -> list[list[tuple[bool, float]]]:
        """Evaluates `len(cands)` initial actions across `len(world_seeds)` determinized worlds."""
        m = len(cands)
        w_n = len(world_seeds)
        n_total = m * w_n
        vec = self._get_vec(n_total)

        snap_list = [env for _ in range(n_total)]
        seed_list: list[int | None] = []
        init_a = np.zeros(vec.n, dtype=np.int32)
        init_pk = np.full((vec.n, 5), -1, dtype=np.int32)

        idx = 0
        for aid, pks in cands:
            for ws in world_seeds:
                seed_list.append(ws)
                init_a[idx] = aid
                for pj, pval in enumerate(pks[:5]):
                    init_pk[idx, pj] = pval
                idx += 1
        while len(snap_list) < vec.n:
            snap_list.append(env)
            seed_list.append(None)

        o, info = vec.load_from_envs(snap_list, seed_list)
        statuses0 = vec.game_statuses()
        last_frac = np.array(
            [min(1.0, st[3] / st[4]) if st[4] > 0 else 1.0 for st in statuses0[:n_total]],
            dtype=np.float32,
        )
        stopped = np.zeros(vec.n, dtype=bool)
        stopped[n_total:] = True
        won_flag = np.zeros(n_total, dtype=bool)
        max_roll = _ROLL_MAX if mode == "round" else _GAME_MAX

        for step_i in range(max_roll):
            if stopped[:n_total].all():
                break
            if step_i == 0:
                a_np = init_a
                pk_np = init_pk
            else:
                alive = np.flatnonzero(~stopped[:n_total])
                if len(alive) == 0:
                    break
                a_np = np.zeros(vec.n, dtype=np.int32)
                pk_np = np.full((vec.n, 5), -1, dtype=np.int32)

                raw_t = torch.from_numpy(vec.obs_buffer[alive]).to(self.device)
                sel_t = torch.from_numpy(o["selection"][alive]).to(self.device)
                obs_t = torch.cat([raw_t, sel_t], dim=1)
                mask_t = torch.from_numpy(info["action_mask"][alive]).to(self.device)
                spec_t = torch.from_numpy(info["sel_spec"][alive]).to(self.device).long()
                hctx_np = info["hand_ctx"][alive]
                hctx_t = torch.from_numpy(hctx_np).to(self.device)

                a_sub, _, _, pk_sub, _, _ = self.model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    hctx_np,
                    amp=self.amp,
                    pick_fn=self.net.pick_roll,
                    greedy=True,
                )
                apk = torch.cat([a_sub[:, None], pk_sub], dim=1).cpu().numpy()
                a_np[alive] = apk[:, 0]
                pk_np[alive] = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            statuses = vec.game_statuses()
            done = term | trunc

            for i in np.flatnonzero(~stopped[:n_total]):
                if done[i]:
                    w = bool(info["won"][i])
                    won_flag[i] = w
                    if w:
                        last_frac[i] = 1.0
                    stopped[i] = True
                else:
                    st_name, _, _, chips, blind_chips, rwon, is_term = statuses[i]
                    if mode == "round":
                        if rwon or st_name != "SelectingHand":
                            won_flag[i] = True
                            last_frac[i] = 1.0
                            stopped[i] = True
                        elif blind_chips > 0:
                            last_frac[i] = min(1.0, float(chips / blind_chips))
                    else:
                        if rwon:
                            won_flag[i] = True
                            last_frac[i] = 1.0
                            stopped[i] = True
                        elif is_term:
                            won_flag[i] = False
                            stopped[i] = True
                        elif blind_chips > 0:
                            last_frac[i] = min(1.0, float(chips / blind_chips))

        out: list[list[tuple[bool, float]]] = []
        for ci in range(m):
            base = ci * w_n
            out.append([(bool(won_flag[base + wi]), float(last_frac[base + wi])) for wi in range(w_n)])
        return out

    def decide(
        self,
        env: BalatroEnv,
        info: dict[str, Any],
        *,
        game_id: int = 0,
        decision_id: int = 0,
    ) -> SearchDecision:
        """Selects `(action, picks)` with gated determinized lookahead (or Value-Bootstrapped Shop Search)."""
        if self.shop_search:
            env_is_round = (env.status()[0] == "SelectingHand")
            eng = self._get_engine()
            res = eng.search_batch([env], [info], [game_id], [decision_id])[0]
            self.searches_round = eng.round_searches
            self.searches_endgame = eng.shop_searches
            self.gate_passes = eng.gate_skips
            if res.overrode_greedy:
                if env_is_round:
                    self.overrides_round += 1
                else:
                    self.overrides_endgame += 1
            return SearchDecision(
                res.action,
                res.picks,
                res.conf,
                res.q_root,
                res.top3_str,
                used_search=res.used_search,
                overrode_greedy=res.overrode_greedy,
                worlds=res.worlds_evaluated,
                note=res.note,
            )

        mask_np = info["action_mask"]
        legal_idxs = np.flatnonzero(mask_np)
        if len(legal_idxs) == 1:
            a0 = int(legal_idxs[0])
            if int(self.model.sel_vmap[a0].item()) < 0:
                return SearchDecision(a0, [], 1.0, float("nan"), f"1. {ACTIONS[a0]} 100% (forced)")

        st_name, ante, _, _, _, run_won, is_term = env.status()
        is_round = (
            st_name == "SelectingHand"
            and not is_term
            and ante >= self.min_ante
        )
        is_endgame = (
            self.endgame
            and not is_term
            and not run_won
            and self.eg_min_ante <= ante <= 8
            and (
                st_name in ("Shop", "Pack")
                or (st_name == "BlindSelect" and bool(mask_np[_REROLL_BOSS_ID]))
            )
        )

        (g_a, g_pks), conf, val, top3_str, cands = self._greedy_and_candidates(
            env, info, include_all_legal=is_endgame
        )
        if g_a == _REORDER_ID or (not is_round and not is_endgame):
            return SearchDecision(g_a, g_pks, conf, val, top3_str)

        mode = "round" if is_round else "endgame"
        gate_n = self.gate if is_round else self.eg_gate
        final_n = self.final if is_round else self.eg_final
        keep_n = self.keep if is_round else self.eg_keep

        if is_round:
            self.searches_round += 1
        else:
            self.searches_endgame += 1

        greedy_cand = (g_a, tuple(g_pks))
        if greedy_cand not in cands:
            cands.insert(0, greedy_cand)

        gate_seeds = [_world_seed(game_id, decision_id, wi, 0) for wi in range(gate_n)]
        g_only_res = self._rollout_candidates(env, [greedy_cand], gate_seeds, mode=mode)[0]
        g_clears = sum(1 for ok, _ in g_only_res if ok)

        if g_clears == gate_n or len(cands) <= 1:
            if is_round:
                self.gate_passes += 1
            return SearchDecision(
                g_a,
                g_pks,
                conf,
                val,
                top3_str,
                used_search=True,
                overrode_greedy=False,
                greedy_clears=g_clears,
                chosen_clears=g_clears,
                worlds=gate_n,
                note=f"gate {g_clears}/{gate_n}",
            )

        other_cands = [c for c in cands if c != greedy_cand]
        other_res = self._rollout_candidates(env, other_cands, gate_seeds, mode=mode)

        scored: list[tuple[tuple[int, float], tuple[int, tuple[int, ...]]]] = []
        for c, res in zip(other_cands, other_res):
            cl = sum(1 for ok, _ in res if ok)
            fr = sum(f for _, f in res)
            if (is_round and cl >= g_clears) or (not is_round and cl > 0):
                scored.append(((cl, fr), c))
        scored.sort(key=lambda item: item[0], reverse=True)
        finalists = [greedy_cand] + [c for _, c in scored[:keep_n]]

        if len(finalists) <= 1:
            return SearchDecision(
                g_a,
                g_pks,
                conf,
                val,
                top3_str,
                used_search=True,
                overrode_greedy=False,
                greedy_clears=g_clears,
                chosen_clears=g_clears,
                worlds=gate_n,
                note=f"gate {g_clears}/{gate_n} (no rival)",
            )

        final_seeds = [_world_seed(game_id, decision_id, wi, 1) for wi in range(final_n)]
        fin_res = self._rollout_candidates(env, finalists, final_seeds, mode=mode)
        g_fin = fin_res[0]
        g_fin_wins = [float(ok) for ok, _ in g_fin]
        g_fin_clears = sum(1 for ok, _ in g_fin if ok)
        g_fin_frac = sum(fr for _, fr in g_fin)

        best_idx = 0
        best_clears = g_fin_clears
        best_frac = g_fin_frac

        if is_round:
            for i in range(1, len(finalists)):
                cl = sum(1 for ok, _ in fin_res[i] if ok)
                fr = sum(f for _, f in fin_res[i])
                if (cl, fr) > (best_clears, best_frac):
                    best_idx, best_clears, best_frac = i, cl, fr
            if best_idx != 0:
                self.overrides_round += 1
        else:
            best_p = _EG_ALPHA
            for i in range(1, len(finalists)):
                cand_wins = [float(ok) for ok, _ in fin_res[i]]
                p_val = _sign_test_p(cand_wins, g_fin_wins)
                if p_val < best_p:
                    cl = sum(1 for ok, _ in fin_res[i] if ok)
                    fr = sum(f for _, f in fin_res[i])
                    best_idx, best_clears, best_frac, best_p = i, cl, fr, p_val
            if best_idx != 0:
                self.overrides_endgame += 1

        chosen_a, chosen_pks = finalists[best_idx]
        return SearchDecision(
            int(chosen_a),
            list(chosen_pks),
            conf,
            val,
            top3_str,
            used_search=True,
            overrode_greedy=(best_idx != 0),
            greedy_clears=g_fin_clears,
            chosen_clears=best_clears,
            worlds=final_n,
            note=f"{mode} {g_fin_clears}/{final_n} -> {best_clears}/{final_n}",
        )


def evaluate_batched_search(
    net,
    device: torch.device,
    *,
    episodes: int = 150,
    stake: int = 8,
    decks: Sequence[str] = DECKS,
    seed: int = 200_000,
    batch_games: int = 128,
    max_workers: int = 1024,
    search_rounds: bool = True,
    search_shops: bool = True,
    gumbel_m: int = 10,
    round_sim_budget: int = 48,
    shop_sim_budget: int = 64,
    shop_horizon_blinds: int = 2,
    samples: int = 4,
    max_steps: int = 2000,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
    critic_is_pwin: bool = False,
    lp_prior_mix: float = 0.005,
    q_span_floor: float = 0.0,
    c_scale: float = 2.0,
    min_worlds: int = 4,
) -> dict[str, Any]:
    """High-throughput multiplexed search benchmark over `episodes` full games (15 decks balanced)."""
    t0 = time.perf_counter()
    decks_list = list(decks)
    n_conc = min(max(1, int(batch_games)), int(episodes))
    eng = BatchedSearchEngine(
        net,
        device,
        max_workers=max_workers,
        threads=threads,
        amp=amp,
        reorder_mask=reorder_mask,
        search_rounds=search_rounds,
        search_shops=search_shops,
        gumbel_m=gumbel_m,
        round_sim_budget=round_sim_budget,
        shop_sim_budget=shop_sim_budget,
        shop_horizon_blinds=shop_horizon_blinds,
        round_samples=samples,
        min_worlds=min_worlds,
        c_scale=c_scale,
        risk_gate=True,
        use_gumbel_noise=False,
        critic_is_pwin=critic_is_pwin,
        lp_prior_mix=lp_prior_mix,
        q_span_floor=q_span_floor,
        seed=seed,
    )

    envs: list[BalatroEnv] = []
    infos: list[dict[str, Any]] = []
    game_ids: list[int] = []
    dec_ids: list[int] = []
    ep_decks: list[str] = []
    prev_rounds: list[int] = []
    ep_blinds: list[int] = []
    per_deck: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in decks_list
    }
    next_gi = 0

    try:
        for slot in range(n_conc):
            dk = decks_list[next_gi % len(decks_list)]
            ev = BalatroEnv(
                deck=dk,
                stake=stake,
                max_steps=max_steps,
                endless_ante=8,
                reorder_mask=reorder_mask,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
            _, inf = ev.reset(seed=int(seed) + next_gi)
            envs.append(ev)
            infos.append(inf)
            game_ids.append(next_gi)
            dec_ids.append(0)
            ep_decks.append(dk)
            prev_rounds.append(0)
            ep_blinds.append(0)
            next_gi += 1

        active_slots = list(range(n_conc))
        while active_slots:
            sub_envs = [envs[s] for s in active_slots]
            sub_infs = [infos[s] for s in active_slots]
            sub_gids = [game_ids[s] for s in active_slots]
            sub_dids = [dec_ids[s] for s in active_slots]

            sres_list = eng.search_batch(sub_envs, sub_infs, sub_gids, sub_dids)
            next_active: list[int] = []
            for s, sres in zip(active_slots, sres_list):
                dec_ids[s] += 1
                _, _, term, trunc, inf = envs[s].step((sres.action, sres.picks))
                rnd = int(inf.get("round", prev_rounds[s]))
                if rnd > prev_rounds[s]:
                    ep_blinds[s] += rnd - prev_rounds[s]
                prev_rounds[s] = rnd

                if term or trunc:
                    dk = ep_decks[s]
                    ds = per_deck[dk]
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if bool(inf.get("won", False)) else 0.0
                    ds["ante_sum"] += float(inf.get("ante", 1))
                    ds["blinds_sum"] += float(ep_blinds[s])

                    if next_gi < episodes:
                        ndk = decks_list[next_gi % len(decks_list)]
                        envs[s].set_deck(ndk, stake)
                        _, ninf = envs[s].reset(seed=int(seed) + next_gi)
                        infos[s] = ninf
                        game_ids[s] = next_gi
                        dec_ids[s] = 0
                        ep_decks[s] = ndk
                        prev_rounds[s] = 0
                        ep_blinds[s] = 0
                        next_gi += 1
                        next_active.append(s)
                else:
                    infos[s] = inf
                    next_active.append(s)
            active_slots = next_active
    finally:
        for ev in envs:
            ev.close()
        eng.close()

    wins = int(sum(v["wins"] for v in per_deck.values()))
    games = int(sum(v["games"] for v in per_deck.values()))
    ante_sum = sum(v["ante_sum"] for v in per_deck.values())
    blinds_sum = sum(v["blinds_sum"] for v in per_deck.values())
    from .eval import wilson_ci

    wr, lo, hi = wilson_ci(wins, games)
    for d, v in per_deck.items():
        g = max(1.0, v["games"])
        per_deck[d] = {
            "games": v["games"],
            "wins": v["wins"],
            "win_rate": v["wins"] / g if v["games"] > 0 else 0.0,
            "mean_ante": v["ante_sum"] / g if v["games"] > 0 else 0.0,
            "mean_blinds": v["blinds_sum"] / g if v["games"] > 0 else 0.0,
        }
    return {
        "search_win": wr,
        "search_ci": (lo, hi),
        "search_ante": ante_sum / max(1, games),
        "search_blinds": blinds_sum / max(1, games),
        "search_games": games,
        "search_per_deck": per_deck,
        "searches_round": eng.round_searches,
        "searches_shop": eng.shop_searches,
        "gate_passes": eng.gate_skips,
        "overrides_round": eng.overrides,
        "searches_endgame": eng.shop_searches,
        "overrides_endgame": 0,
        "elapsed_sec": time.perf_counter() - t0,
    }


def evaluate_with_search(
    net,
    device: torch.device,
    *,
    episodes: int = 150,
    stake: int = 8,
    decks: Sequence[str] = DECKS,
    seed: int = 200_000,
    gate: int = 16,
    final: int = 32,
    samples: int = 12,
    endgame: bool = False,
    shop_search: bool = False,
    shop_horizon_blinds: int = 2,
    gumbel_m: int = 10,
    batched: bool = False,
    batch_games: int = 128,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
    critic_is_pwin: bool = False,
) -> dict[str, Any]:
    """Benchmarks lookahead search across `episodes` full games (dispatches batched Gumbel/Shop when requested)."""
    if shop_search or batched:
        return evaluate_batched_search(
            net,
            device,
            episodes=episodes,
            stake=stake,
            decks=decks,
            seed=seed,
            batch_games=batch_games,
            search_rounds=True,
            search_shops=bool(shop_search),
            gumbel_m=gumbel_m,
            round_sim_budget=max(32, gate * 3),
            shop_sim_budget=max(48, final * 2),
            shop_horizon_blinds=shop_horizon_blinds,
            samples=min(6, samples),
            reorder_mask=reorder_mask,
            threads=threads,
            amp=amp,
            critic_is_pwin=critic_is_pwin,
        )

    t0 = time.perf_counter()
    decks_list = list(decks)
    searcher = Run95RoundSearch(
        net,
        device,
        gate=gate,
        final=final,
        samples=samples,
        endgame=endgame,
        reorder_mask=reorder_mask,
        threads=threads,
        amp=amp,
    )
    env = BalatroEnv(
        deck=decks_list[0],
        stake=stake,
        max_steps=3000,
        endless_ante=8,
        reorder_mask=reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    per_deck: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in decks_list
    }
    try:
        for gi in range(episodes):
            dk = decks_list[gi % len(decks_list)]
            env.set_deck(dk, stake)
            _, info = env.reset(seed=int(seed) + gi)
            prev_round = 0
            ep_blinds = 0
            dec_id = 0
            while True:
                dec = searcher.decide(env, info, game_id=gi, decision_id=dec_id)
                dec_id += 1
                _, _, term, trunc, info = env.step((dec.action, dec.picks))
                rnd = int(info.get("round", prev_round))
                if rnd > prev_round:
                    ep_blinds += rnd - prev_round
                prev_round = rnd
                if term or trunc:
                    ds = per_deck[dk]
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if bool(info.get("won", False)) else 0.0
                    ds["ante_sum"] += float(info.get("ante", 1))
                    ds["blinds_sum"] += float(ep_blinds)
                    break
    finally:
        env.close()
        searcher.close()

    wins = int(sum(v["wins"] for v in per_deck.values()))
    games = int(sum(v["games"] for v in per_deck.values()))
    ante_sum = sum(v["ante_sum"] for v in per_deck.values())
    blinds_sum = sum(v["blinds_sum"] for v in per_deck.values())
    from .eval import wilson_ci

    wr, lo, hi = wilson_ci(wins, games)
    for d, v in per_deck.items():
        g = max(1.0, v["games"])
        per_deck[d] = {
            "games": v["games"],
            "wins": v["wins"],
            "win_rate": v["wins"] / g if v["games"] > 0 else 0.0,
            "mean_ante": v["ante_sum"] / g if v["games"] > 0 else 0.0,
            "mean_blinds": v["blinds_sum"] / g if v["games"] > 0 else 0.0,
        }
    return {
        "search_win": wr,
        "search_ci": (lo, hi),
        "search_ante": ante_sum / max(1, games),
        "search_blinds": blinds_sum / max(1, games),
        "search_games": games,
        "search_per_deck": per_deck,
        "searches_round": searcher.searches_round,
        "gate_passes": searcher.gate_passes,
        "overrides_round": searcher.overrides_round,
        "searches_endgame": searcher.searches_endgame,
        "overrides_endgame": searcher.overrides_endgame,
        "elapsed_sec": time.perf_counter() - t0,
    }
